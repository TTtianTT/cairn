from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from cairn.agent import parser as _parser
from cairn.agent import prompts as _prompts
from cairn.agent.actions import align_action
from cairn.agent.prompts import HistoryRecord
from cairn.agent.skill_executor import execute_skill
from cairn.agent.skills import SkillStore
from cairn.utils.tokenizer import count_tokens

if TYPE_CHECKING:
    from cairn.utils.logger import TrajectoryLogger
    from cairn.utils.model import ModelWrapper


# ---------------------------------------------------------------------------
# Public result + per-episode state
# ---------------------------------------------------------------------------


@dataclass
class EpisodeResult:
    reward: float
    n_steps: int
    n_rewrites: int
    n_parse_failures: int
    n_skill_writes: int
    n_skill_calls: int
    tokens_used: int
    task_id: str = ""


@dataclass
class EpisodeState:
    """Mutable per-episode state threaded through the step state machine."""

    obs: dict = field(default_factory=dict)
    memory: str = ""
    history: list[HistoryRecord] = field(default_factory=list)
    window_id: int = 0
    step: int = 0
    done: bool = False
    reward: float = 0.0
    n_rewrites: int = 0
    n_parse_failures: int = 0
    n_skill_writes: int = 0
    n_skill_calls: int = 0
    total_tokens: int = 0
    task_id: str = ""


# ---------------------------------------------------------------------------
# WindowAgent
# ---------------------------------------------------------------------------


class WindowAgent:
    """Sliding-window prompted agent over a 4K context budget.

    Supports two calling modes:
    - `run_episode(env)` — blocking single-episode loop (uses generate).
    - State-machine API: `init_state / needs_rewrite / rewrite_prompt /
      apply_rewrite / step_prompt / apply_step_output / to_result`
      used by VectorizedRollout to drive batched vllm inference.
    """

    def __init__(
        self,
        model: ModelWrapper,
        skills: SkillStore,
        *,
        logger: TrajectoryLogger | None = None,
        budget: int = 4096,
        rewrite_trigger: int = 3400,
        max_steps: int = 50,
        top_k_skills: int = 10,
        retrieval_mode: Literal["recency", "hybrid"] = "recency",
        use_memory: bool = True,
        use_skills: bool = True,
    ) -> None:
        self._model = model
        self._skills = skills
        self._logger = logger
        self._budget = budget
        self._rewrite_trigger = rewrite_trigger
        self._max_steps = max_steps
        self._top_k_skills = top_k_skills
        self._retrieval_mode = retrieval_mode
        self._use_memory = use_memory
        self._use_skills = use_skills

    # ------------------------------------------------------------------
    # Blocking single-episode loop (convenience wrapper)
    # ------------------------------------------------------------------

    def run_episode(self, env: Any, task_id: str | None = None) -> EpisodeResult:
        state = self.init_state(env, task_id)

        if self._logger:
            self._logger.log("obs", state.obs["text"], step=0, window_id=0)

        while not state.done and state.step < self._max_steps:
            if self.needs_rewrite(state):
                rw_prompt = self.rewrite_prompt(state)
                rw_out = self._model.generate(rw_prompt, max_new_tokens=512, stop=None)
                state = self.apply_rewrite(state, rw_out)

            sp = self.step_prompt(state)
            raw = self._model.generate(sp, max_new_tokens=684, stop=["</json>"])
            state = self.apply_step_output(state, raw, env)

        if self._logger:
            self._logger.close()
        return self.to_result(state)

    # ------------------------------------------------------------------
    # State-machine API (used by VectorizedRollout)
    # ------------------------------------------------------------------

    def init_state(self, env: Any, task_id: str | None = None) -> EpisodeState:
        obs = env.reset(task_id)
        return EpisodeState(obs=obs, task_id=obs.get("task_id", ""))

    def needs_rewrite(self, state: EpisodeState) -> bool:
        if not self._use_memory:
            return False
        skill_index = self._skills.list_top(k=self._top_k_skills, by="recency")
        prompt = _prompts.build_prompt(state.memory, skill_index, state.history, state.obs)
        n = len(count_tokens(prompt, self._model.model_name))
        return n > self._rewrite_trigger

    def rewrite_prompt(self, state: EpisodeState) -> str:
        return _prompts.build_rewrite_prompt(state.memory, state.history)

    def apply_rewrite(self, state: EpisodeState, rewrite_output: str) -> EpisodeState:
        state.memory = self._clamp_memory(rewrite_output)
        state.history = state.history[-2:]
        state.window_id += 1
        state.n_rewrites += 1
        if self._logger:
            self._logger.log("memory", state.memory, step=state.step, window_id=state.window_id)
        return state

    def step_prompt(self, state: EpisodeState) -> str:
        memory = state.memory if self._use_memory else ""
        if not self._use_skills:
            skill_index = []
        elif self._retrieval_mode == "hybrid":
            query = f"{state.obs.get('text', '')} {memory}"
            k_sim = max(1, self._top_k_skills - 3)
            k_success = min(3, self._top_k_skills)
            skill_index = self._skills.search_hybrid(query, k_sim=k_sim, k_success=k_success)
        else:
            skill_index = self._skills.list_top(k=self._top_k_skills, by="recency")
        prompt = _prompts.build_prompt(memory, skill_index, state.history, state.obs)
        state.total_tokens += len(count_tokens(prompt, self._model.model_name))
        return prompt

    def apply_step_output(
        self, state: EpisodeState, raw: str, env: Any, *, retry_raw: str | None = None
    ) -> EpisodeState:
        """Parse raw output, apply schema fields, step the env, update state."""
        # Re-attach stop-stripped closing tag
        if "<json>" in raw and "</json>" not in raw:
            raw = raw + "</json>"

        out = self._parse(raw, state)

        if out is None and retry_raw is not None:
            if "<json>" in retry_raw and "</json>" not in retry_raw:
                retry_raw = retry_raw + "</json>"
            out = self._parse(retry_raw, state, is_retry=True)

        # Apply schema fields
        action_str = self._apply_schema(out, state)

        # Action alignment + env step
        admissible = state.obs.get("admissible_actions", [])
        if action_str is None:
            action_str = random.choice(admissible) if admissible else "look"
        aligned, _ = align_action(action_str, admissible)
        final_action = aligned if aligned is not None else (admissible[0] if admissible else "look")

        if self._logger:
            self._logger.log("action", final_action, step=state.step, window_id=state.window_id)

        state.obs, state.reward, state.done, _ = env.step(final_action)
        state.step += 1
        state.history.append(HistoryRecord(
            obs_text=state.obs["text"], action=final_action, step=state.step
        ))

        if self._logger:
            self._logger.log("obs", state.obs["text"], step=state.step, window_id=state.window_id)
        return state

    def to_result(self, state: EpisodeState) -> EpisodeResult:
        return EpisodeResult(
            reward=float(state.reward),
            n_steps=state.step,
            n_rewrites=state.n_rewrites,
            n_parse_failures=state.n_parse_failures,
            n_skill_writes=state.n_skill_writes,
            n_skill_calls=state.n_skill_calls,
            tokens_used=state.total_tokens,
            task_id=state.task_id,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse(
        self, raw: str, state: EpisodeState, *, is_retry: bool = False
    ) -> _parser.AgentOutput | None:
        try:
            out = _parser.parse(raw)
            return out
        except _parser.ParseError:
            state.n_parse_failures += 1
            _parser.PARSE_FAILURE_COUNTER["total"] += 1
            if is_retry:
                _parser.PARSE_FAILURE_COUNTER["retry_fail"] += 1
            return None

    def _apply_schema(
        self, out: _parser.AgentOutput | None, state: EpisodeState
    ) -> str | None:
        if out is None:
            return None

        if self._logger and out.thought:
            self._logger.log("thought", out.thought, step=state.step, window_id=state.window_id)

        if self._use_memory and out.memory_rewrite:
            state.memory = self._clamp_memory(out.memory_rewrite)
            if self._logger:
                self._logger.log("memory", state.memory, step=state.step, window_id=state.window_id)

        if self._use_skills and out.skill_write:
            sw = out.skill_write
            self._skills.add(sw.name, sw.description, sw.body)
            state.n_skill_writes += 1
            if self._logger:
                self._logger.log(
                    "skill", f"[write] {sw.name}: {sw.description}",
                    step=state.step, window_id=state.window_id,
                )

        if self._use_skills and out.skill_call:
            sc = out.skill_call
            skill = self._skills.get(sc.name)
            if skill is not None:
                skill_result = execute_skill(self._model, skill, str(sc.args))
                state.n_skill_calls += 1
                if self._logger:
                    self._logger.log(
                        "skill", f"[call] {sc.name} → {skill_result[:80]}",
                        step=state.step, window_id=state.window_id,
                    )

        return out.action.content if out.action else None

    def _clamp_memory(self, text: str, budget: int = 512) -> str:
        tokens = count_tokens(text, self._model.model_name)
        if len(tokens) <= budget:
            return text
        from cairn.utils.tokenizer import get_tokenizer
        tok = get_tokenizer(self._model.model_name)
        return tok.decode(tokens[:budget], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Vectorized rollout — runs B episodes simultaneously, one vllm call per step
# ---------------------------------------------------------------------------


class VectorizedRollout:
    """Drive B simultaneous episodes with batched model inference.

    At each global step T:
      1. Identify episodes that need a memory rewrite → batch rewrite call.
      2. Build step prompts for all active episodes → single batched call.
      3. Parse outputs; for parse failures → second batched retry call.
      4. Apply outputs, step each env independently.

    This reduces vllm calls from O(B * T) individual calls to O(T) batched
    calls (plus small retry/rewrite batches).
    """

    def __init__(
        self,
        agent: WindowAgent,
        envs: list[Any],
        task_ids: list[str | None],
    ) -> None:
        assert len(envs) == len(task_ids)
        self._agent = agent
        self._envs = envs
        self._task_ids = task_ids

    def run(self) -> list[EpisodeResult]:
        model = self._agent._model
        max_steps = self._agent._max_steps

        states = [
            self._agent.init_state(env, tid)
            for env, tid in zip(self._envs, self._task_ids)
        ]

        while True:
            active_idx = [
                i for i, s in enumerate(states)
                if not s.done and s.step < max_steps
            ]
            if not active_idx:
                break

            # ---- Phase 1: batch rewrite for episodes that need it ----
            rewrite_idx = [i for i in active_idx if self._agent.needs_rewrite(states[i])]
            if rewrite_idx:
                rw_prompts = [self._agent.rewrite_prompt(states[i]) for i in rewrite_idx]
                rw_outputs = model.generate_batch(rw_prompts, max_new_tokens=512, stop=None)
                for i, rw_out in zip(rewrite_idx, rw_outputs):
                    states[i] = self._agent.apply_rewrite(states[i], rw_out)

            # ---- Phase 2: main step batch ----
            step_prompts = [self._agent.step_prompt(states[i]) for i in active_idx]
            raw_outputs = model.generate_batch(step_prompts, max_new_tokens=684, stop=["</json>"])

            # ---- Phase 3: parse; collect failures for retry batch ----
            parse_ok: list[_parser.AgentOutput | None] = []
            failed_local: list[int] = []  # index into active_idx

            for local, raw in enumerate(raw_outputs):
                if "<json>" in raw and "</json>" not in raw:
                    raw = raw + "</json>"
                try:
                    parse_ok.append(_parser.parse(raw))
                except _parser.ParseError:
                    _parser.PARSE_FAILURE_COUNTER["total"] += 1
                    states[active_idx[local]].n_parse_failures += 1
                    parse_ok.append(None)
                    failed_local.append(local)

            # ---- Phase 3b: retry batch for failures ----
            if failed_local:
                retry_prompts = []
                for local in failed_local:
                    i = active_idx[local]
                    raw = raw_outputs[local]
                    raw_with_tag = raw + ("</json>" if "<json>" in raw and "</json>" not in raw else "")
                    retry_prompts.append(
                        step_prompts[local]
                        + raw_with_tag
                        + "\n\nYour previous output was invalid. "
                        "Return ONLY a valid <json>...</json> block."
                    )
                retry_outputs = model.generate_batch(retry_prompts, max_new_tokens=684, stop=["</json>"])
                for local, retry_raw in zip(failed_local, retry_outputs):
                    if "<json>" in retry_raw and "</json>" not in retry_raw:
                        retry_raw = retry_raw + "</json>"
                    try:
                        parse_ok[local] = _parser.parse(retry_raw)
                        _parser.PARSE_FAILURE_COUNTER["retry_success"] += 1
                    except _parser.ParseError:
                        _parser.PARSE_FAILURE_COUNTER["retry_fail"] += 1
                        parse_ok[local] = None

            # ---- Phase 4: apply outputs and step each env ----
            for local, i in enumerate(active_idx):
                out = parse_ok[local]
                action_str = self._agent._apply_schema(out, states[i])
                admissible = states[i].obs.get("admissible_actions", [])
                if action_str is None:
                    action_str = random.choice(admissible) if admissible else "look"
                aligned, _ = align_action(action_str, admissible)
                final_action = aligned if aligned is not None else (admissible[0] if admissible else "look")

                states[i].obs, states[i].reward, states[i].done, _ = self._envs[i].step(final_action)
                states[i].step += 1
                states[i].history.append(HistoryRecord(
                    obs_text=states[i].obs["text"], action=final_action, step=states[i].step
                ))

        return [self._agent.to_result(s) for s in states]
