"""Multi-path rollout sampler for RLOO training.

Runs K independent episodes on the same task using the WindowAgent state
machine, batching all K vllm calls at each step for efficiency.

Each episode is tracked as a ``Trajectory`` of ``TrajectoryStep`` objects
that record the (prompt, completion) pairs needed for policy-gradient loss
computation.  Rewards are shaped per the Phase 3 spec.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cairn.utils.tokenizer import count_tokens

if TYPE_CHECKING:
    from cairn.utils.model import ModelWrapper


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryStep:
    """One generation step inside a trajectory."""

    prompt: str
    completion: str       # includes </json> if stripped by stop sequence
    window_id: int
    step_idx: int


@dataclass
class Trajectory:
    task_id: str
    rollout_id: int       # 0 .. K-1
    steps: list[TrajectoryStep] = field(default_factory=list)
    outcome: float = 0.0  # raw 0/1 from env
    reward: float = 0.0   # shaped total reward
    n_steps: int = 0
    n_rewrites: int = 0
    n_parse_failures: int = 0
    n_skill_calls: int = 0
    skill_reuse: bool = False   # called ≥1 skill and succeeded


@dataclass
class RolloutBatch:
    task_id: str
    trajectories: list[Trajectory]  # length K
    rewards: list[float]             # shaped reward per trajectory, length K


# ---------------------------------------------------------------------------
# Curriculum filter
# ---------------------------------------------------------------------------


def filter_informative_batches(
    batches: list[RolloutBatch], *, min_reward_spread: float = 1e-4
) -> list[RolloutBatch]:
    """Drop tasks where all K rewards are effectively identical.

    Uses a min_reward_spread threshold rather than exact equality so that
    floating-point near-ties are also filtered out.
    """
    def _has_spread(b: RolloutBatch) -> bool:
        return (max(b.rewards) - min(b.rewards)) >= min_reward_spread

    return [b for b in batches if _has_spread(b)]


# ---------------------------------------------------------------------------
# Rollout sampler
# ---------------------------------------------------------------------------


class RolloutSampler:
    """Run K stochastic rollouts per task using the WindowAgent state machine.

    The model is called with temperature > 0 so each of the K paths explores
    differently.  At each global step, all K active episodes are batched into
    a single model call (matching VectorizedRollout's approach from Phase 1).
    """

    def __init__(
        self,
        model: ModelWrapper,
        skills_root: str,
        *,
        k: int = 8,
        budget: int = 4096,
        rewrite_trigger: int = 3400,
        max_steps: int = 50,
        top_k_skills: int = 10,
        temperature: float = 1.0,
        top_p: float = 0.95,
        # Reward shaping
        skill_reuse_bonus: float = 0.05,
        memory_excess_penalty: float = 0.001,
        parse_failure_penalty: float = 0.01,
        memory_budget: int = 256,    # tokens above this threshold incur penalty
        step_efficiency_bonus: float = 0.01,  # per saved step on success
        retrieval_mode: str = "recency",
    ) -> None:
        self._model = model
        self._skills_root = skills_root
        self._k = k
        self._budget = budget
        self._rewrite_trigger = rewrite_trigger
        self._max_steps = max_steps
        self._top_k_skills = top_k_skills
        self._temperature = temperature
        self._top_p = top_p
        self._skill_reuse_bonus = skill_reuse_bonus
        self._memory_excess_penalty = memory_excess_penalty
        self._parse_failure_penalty = parse_failure_penalty
        self._memory_budget = memory_budget
        self._step_efficiency_bonus = step_efficiency_bonus
        self._retrieval_mode = retrieval_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_task(
        self,
        task_id: str,
        env_factory: Callable[[], Any],
    ) -> RolloutBatch:
        """Run K episodes on *task_id* and return a RolloutBatch."""
        from cairn.agent.skills import SkillStore
        from cairn.agent.window import WindowAgent

        # Each rollout gets its own env instance + skill store (isolated state)
        skills_root = Path(self._skills_root)
        envs = [env_factory() for _ in range(self._k)]
        skill_stores = [
            SkillStore(root=str(skills_root / f"rollout_{i}"))
            for i in range(self._k)
        ]
        agents = [
            WindowAgent(
                self._model,
                ss,
                budget=self._budget,
                rewrite_trigger=self._rewrite_trigger,
                max_steps=self._max_steps,
                top_k_skills=self._top_k_skills,
                retrieval_mode=self._retrieval_mode,
            )
            for ss in skill_stores
        ]

        states = [agent.init_state(env, task_id) for agent, env in zip(agents, envs)]
        step_logs: list[list[TrajectoryStep]] = [[] for _ in range(self._k)]
        memory_tok_lengths: list[list[int]] = [[] for _ in range(self._k)]

        while True:
            active = [
                i for i, s in enumerate(states)
                if not s.done and s.step < self._max_steps
            ]
            if not active:
                break

            # ---- Rewrite phase ----
            needs_rw = [i for i in active if agents[i].needs_rewrite(states[i])]
            if needs_rw:
                rw_prompts = [agents[i].rewrite_prompt(states[i]) for i in needs_rw]
                rw_outs = self._model.generate_batch(
                    rw_prompts, max_new_tokens=512, stop=None,
                    temperature=self._temperature, top_p=self._top_p,
                )
                for i, rw_out in zip(needs_rw, rw_outs):
                    states[i] = agents[i].apply_rewrite(states[i], rw_out)

            # ---- Main generation ----
            prompts = [agents[i].step_prompt(states[i]) for i in active]
            raws = self._model.generate_batch(
                prompts, max_new_tokens=684, stop=["</json>"],
                temperature=self._temperature, top_p=self._top_p,
            )

            # ---- Record + apply ----
            for i, (prompt, raw) in zip(active, zip(prompts, raws)):
                completion = raw
                if "<json>" in completion and "</json>" not in completion:
                    completion += "</json>"

                step_logs[i].append(
                    TrajectoryStep(
                        prompt=prompt,
                        completion=completion,
                        window_id=states[i].window_id,
                        step_idx=states[i].step,
                    )
                )
                # Track memory length for shaping (before this step updates it)
                mem_len = len(count_tokens(states[i].memory, self._model.model_name))
                memory_tok_lengths[i].append(mem_len)

                states[i] = agents[i].apply_step_output(states[i], raw, envs[i])

        # ---- Build trajectories ----
        trajectories: list[Trajectory] = []
        rewards: list[float] = []
        for i in range(self._k):
            result = agents[i].to_result(states[i])
            outcome = float(result.reward > 0)
            shaped = self._shape_reward(outcome, result, memory_tok_lengths[i])
            traj = Trajectory(
                task_id=task_id,
                rollout_id=i,
                steps=step_logs[i],
                outcome=outcome,
                reward=shaped,
                n_steps=result.n_steps,
                n_rewrites=result.n_rewrites,
                n_parse_failures=result.n_parse_failures,
                n_skill_calls=result.n_skill_calls,
                skill_reuse=(result.n_skill_calls > 0 and outcome == 1.0),
            )
            trajectories.append(traj)
            rewards.append(shaped)

        return RolloutBatch(task_id=task_id, trajectories=trajectories, rewards=rewards)

    def sample_batch(
        self,
        task_ids: list[str],
        env_factory: Callable[[], Any],
    ) -> list[RolloutBatch]:
        """Run K rollouts for each task in *task_ids*, sequentially."""
        return [self.sample_task(tid, env_factory) for tid in task_ids]

    # ------------------------------------------------------------------
    # Reward shaping
    # ------------------------------------------------------------------

    def _shape_reward(
        self,
        outcome: float,
        result: Any,
        memory_tok_lengths: list[int],
    ) -> float:
        r = outcome

        # Step-efficiency bonus on success: reward shorter paths.
        # Saves up to max_steps * step_efficiency_bonus for a 1-step win.
        # This creates reward variance among rollouts that all succeed, so
        # RLOO has a learning signal even when success rate is 100%.
        if outcome == 1.0:
            r += self._step_efficiency_bonus * (self._max_steps - result.n_steps)

        # Skill-reuse bonus: called ≥1 existing skill and succeeded
        if result.n_skill_calls > 0 and outcome == 1.0:
            r += self._skill_reuse_bonus

        # Memory excess penalty: mean per-step excess above memory_budget tokens
        if memory_tok_lengths:
            excess_vals = [max(0, ml - self._memory_budget) for ml in memory_tok_lengths]
            r -= self._memory_excess_penalty * (sum(excess_vals) / len(excess_vals))

        # Parse failure penalty
        r -= self._parse_failure_penalty * result.n_parse_failures

        return float(r)


# ---------------------------------------------------------------------------
# Rollout model weight sync helper
# ---------------------------------------------------------------------------


def sync_rollout_model(
    policy_model: Any,
    rollout_model: ModelWrapper,
    tmpdir: str | None = None,
) -> None:
    """Merge LoRA weights from *policy_model* and reload *rollout_model* (vllm).

    Steps:
    1. Save merged (base + LoRA) weights to *tmpdir*.
    2. Destroy current vllm engine.
    3. Reload vllm from merged checkpoint.

    This is ~30-60 s per sync; call only every `rollout_sync_steps` steps.
    """
    if tmpdir is None:
        tmpdir = tempfile.mkdtemp(prefix="cairn_rollout_sync_")
    policy_model.merge_and_save(tmpdir)
    rollout_model.reload_from(tmpdir)
