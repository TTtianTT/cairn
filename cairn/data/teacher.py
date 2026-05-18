"""Teacher model wrappers and episode collection.

The teacher (strong model) runs through the same WindowAgent state machine as the
student so that its trajectories respect the 4K sliding-window budget.  Token
counting always uses the student's Qwen2.5-7B-Instruct tokenizer, regardless of
which underlying model generates the text.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from cairn.agent.parser import ParseError, parse
from cairn.agent.skills import SkillStore
from cairn.agent.window import WindowAgent

_STUDENT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


# ---------------------------------------------------------------------------
# Teacher model wrappers
# ---------------------------------------------------------------------------


class ClaudeTeacher:
    """Anthropic Claude via API.

    ``model_name`` is pinned to the student tokenizer so that
    WindowAgent's ``count_tokens`` calls use the 4K Qwen budget.
    """

    model_name: str = _STUDENT_MODEL_NAME

    def __init__(
        self,
        api_model: str = "claude-opus-4-5",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        import anthropic

        self._client = anthropic.Anthropic()
        self._api_model = api_model
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 684,
        stop: list[str] | None = None,
    ) -> str:
        import anthropic

        for attempt in range(self._max_retries):
            try:
                kwargs: dict[str, Any] = dict(
                    model=self._api_model,
                    max_tokens=max_new_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                if stop:
                    kwargs["stop_sequences"] = stop
                msg = self._client.messages.create(**kwargs)
                return msg.content[0].text
            except anthropic.RateLimitError:
                if attempt == self._max_retries - 1:
                    raise
                time.sleep(self._retry_delay * (2**attempt))
            except Exception:
                if attempt == self._max_retries - 1:
                    raise
                time.sleep(self._retry_delay)
        return ""  # unreachable

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 684,
        stop: list[str] | None = None,
    ) -> list[str]:
        return [self.generate(p, max_new_tokens, stop) for p in prompts]

    def destroy(self) -> None:
        pass


class LocalVLLMTeacher:
    """Large local model (e.g. Qwen2.5-72B) served via vllm.

    ``model_name`` is set to the student tokenizer for budget accounting;
    the underlying ModelWrapper uses the actual large-model tokenizer only
    for its own prompt-length guard (which uses the same Qwen vocab).
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-72B-Instruct",
        max_len: int = 4096,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 4,
    ) -> None:
        from cairn.utils.model import ModelWrapper

        self._wrapper = ModelWrapper(
            model_name=model_path,
            backend="vllm",
            max_len=max_len,
            disable_rope_scaling=False,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
        )
        # Use student tokenizer for all budget calculations inside WindowAgent
        self.model_name: str = _STUDENT_MODEL_NAME

    def generate(
        self, prompt: str, max_new_tokens: int = 684, stop: list[str] | None = None
    ) -> str:
        return self._wrapper.generate(prompt, max_new_tokens, stop)

    def generate_batch(
        self, prompts: list[str], max_new_tokens: int = 684, stop: list[str] | None = None
    ) -> list[str]:
        return self._wrapper.generate_batch(prompts, max_new_tokens, stop)

    def destroy(self) -> None:
        self._wrapper.destroy()


# ---------------------------------------------------------------------------
# Episode collection
# ---------------------------------------------------------------------------


def collect_episode(
    agent: WindowAgent,
    env: Any,
    task_id: str,
) -> tuple[dict, list[dict]]:
    """Drive one episode with the teacher via the WindowAgent state machine.

    Returns ``(episode_meta, steps)`` where each step dict contains the prompt
    and completion as seen by/returned from the teacher model.
    """
    state = agent.init_state(env, task_id)
    episode_id = str(uuid.uuid4())
    steps: list[dict] = []

    while not state.done and state.step < agent._max_steps:
        # Forced rewrite when context approaches the budget ceiling
        if agent.needs_rewrite(state):
            rw_prompt = agent.rewrite_prompt(state)
            rw_raw = agent._model.generate(rw_prompt, max_new_tokens=512, stop=None)
            state = agent.apply_rewrite(state, rw_raw)

        # Main generation step
        prompt = agent.step_prompt(state)
        raw = agent._model.generate(prompt, max_new_tokens=684, stop=["</json>"])

        # Normalise: re-attach closing tag stripped by stop sequence
        completion = raw
        if "<json>" in completion and "</json>" not in completion:
            completion = completion + "</json>"

        # Validate schema — only valid JSON completions become training samples
        is_valid = True
        has_memory_rewrite = False
        has_skill_write = False
        try:
            out = parse(completion)
            has_memory_rewrite = out.memory_rewrite is not None
            has_skill_write = out.skill_write is not None
        except ParseError:
            is_valid = False

        steps.append(
            {
                "episode_id": episode_id,
                "task_id": task_id,
                "step": state.step,
                "window_id": state.window_id,
                "prompt": prompt,
                "completion": completion,
                "is_valid": is_valid,
                "has_memory_rewrite": has_memory_rewrite,
                "has_skill_write": has_skill_write,
                # outcome filled in after episode finishes
                "outcome": -1,
            }
        )

        state = agent.apply_step_output(state, raw, env)

    result = agent.to_result(state)
    outcome = int(result.reward > 0)

    # Back-fill outcome into every step record
    for s in steps:
        s["outcome"] = outcome

    episode_meta = {
        "episode_id": episode_id,
        "task_id": task_id,
        "outcome": outcome,
        "n_steps": result.n_steps,
        "n_rewrites": result.n_rewrites,
        "n_parse_failures": result.n_parse_failures,
    }
    return episode_meta, steps


def collect_trajectories(
    teacher: Any,
    task_ids: list[str],
    *,
    out_dir: str,
    budget: int = 4096,
    rewrite_trigger: int = 3400,
    max_steps: int = 50,
    top_k_skills: int = 10,
) -> dict:
    """Collect teacher trajectories across *task_ids*, saving raw step JSONL.

    Each successful (and failed) episode produces:
    - ``ep_{uuid}.jsonl``  — one line per generation step
    - ``ep_{uuid}.meta.json`` — episode summary

    Returns a summary dict with ``n_episodes``, ``n_success``, ``n_steps_total``.
    """
    from cairn.envs.alfworld_env import AlfworldEnv

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_success = 0
    n_steps_total = 0

    for task_id in task_ids:
        skills = SkillStore(root=str(out_path / "_skills_tmp"))
        agent = WindowAgent(
            teacher,
            skills,
            budget=budget,
            rewrite_trigger=rewrite_trigger,
            max_steps=max_steps,
            top_k_skills=top_k_skills,
        )
        env = AlfworldEnv()

        try:
            meta, steps = collect_episode(agent, env, task_id)
        except Exception as exc:
            print(f"  [teacher] SKIP task={task_id[-35:]!r}: {exc}")
            continue

        ep_id = meta["episode_id"]

        steps_path = out_path / f"ep_{ep_id}.jsonl"
        with open(steps_path, "w") as f:
            for step in steps:
                f.write(json.dumps(step) + "\n")

        (out_path / f"ep_{ep_id}.meta.json").write_text(json.dumps(meta, indent=2))

        n_success += meta["outcome"]
        n_steps_total += meta["n_steps"]
        print(
            f"  [teacher] task={task_id[-35:]!r} "
            f"{'WIN' if meta['outcome'] else 'FAIL'} "
            f"steps={meta['n_steps']} rewrites={meta['n_rewrites']}"
        )

    return {
        "n_episodes": len(task_ids),
        "n_success": n_success,
        "n_steps_total": n_steps_total,
    }


# ---------------------------------------------------------------------------
# Data augmentation helpers
# ---------------------------------------------------------------------------

_MEMORY_VARIANT_PROMPT = """\
You wrote the following compressed memory summary for an ALFWorld task:

{original}

The game state at that moment (prompt context):
---
{prompt_excerpt}
---

Write {n} ALTERNATIVE memory summaries that are equally good but worded differently.
Return a JSON array and nothing else: ["summary 1", "summary 2", ...]
"""

_COUNTERFACTUAL_PROMPT = """\
In the following ALFWorld game state, the agent took an action that led to overall task failure.

{prompt}

The agent chose: {action_taken}
Final outcome: FAILURE (task not completed in {n_steps} steps)

Imagine replaying this exact step. Given the same observation, output a BETTER response
that is more likely to lead to task success. Respond with a valid <json>...</json> block only.
"""


def augment_memory_variants(
    teacher: Any,
    step: dict,
    n: int = 2,
) -> list[dict]:
    """Generate *n* alternative memory_rewrite completions for a step that has one."""
    import json as _json

    if not step.get("has_memory_rewrite"):
        return []
    try:
        out = parse(step["completion"])
    except ParseError:
        return []
    if out.memory_rewrite is None:
        return []

    aug_prompt = _MEMORY_VARIANT_PROMPT.format(
        original=out.memory_rewrite,
        prompt_excerpt=step["prompt"][-800:],
        n=n,
    )
    raw = teacher.generate(aug_prompt, max_new_tokens=512, stop=None)

    try:
        variants = _json.loads(raw.strip())
        if not isinstance(variants, list):
            return []
    except (_json.JSONDecodeError, ValueError):
        return []

    augmented = []
    for variant in variants[:n]:
        if not isinstance(variant, str) or not variant.strip():
            continue
        new_out = out.model_copy(update={"memory_rewrite": variant})
        new_completion = f"<json>\n{new_out.model_dump_json(indent=2)}\n</json>"
        try:
            parse(new_completion)
        except ParseError:
            continue
        new_step = dict(step)
        new_step["completion"] = new_completion
        new_step["augmentation"] = "memory_variant"
        augmented.append(new_step)

    return augmented


def augment_counterfactuals(
    teacher: Any,
    steps: list[dict],
    episode_meta: dict,
) -> list[dict]:
    """For a failed episode, generate better completions for each step."""
    if episode_meta.get("outcome", 0) == 1:
        return []

    augmented = []
    for step in steps:
        if not step.get("is_valid"):
            continue
        try:
            out = parse(step["completion"])
        except ParseError:
            continue
        action_taken = out.action.content if out.action else "(none)"

        cf_prompt = _COUNTERFACTUAL_PROMPT.format(
            prompt=step["prompt"],
            action_taken=action_taken,
            n_steps=episode_meta.get("n_steps", "?"),
        )
        raw = teacher.generate(cf_prompt, max_new_tokens=684, stop=["</json>"])
        completion = raw
        if "<json>" in completion and "</json>" not in completion:
            completion = completion + "</json>"

        try:
            cf_out = parse(completion)
        except ParseError:
            continue

        new_step = dict(step)
        new_step["completion"] = completion
        new_step["outcome"] = 1  # synthetic success signal
        new_step["has_memory_rewrite"] = cf_out.memory_rewrite is not None
        new_step["has_skill_write"] = cf_out.skill_write is not None
        new_step["augmentation"] = "counterfactual"
        augmented.append(new_step)

    return augmented
