"""Tests for cairn.data.teacher — no real API calls, no GPU."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from cairn.data.teacher import (
    ClaudeTeacher,
    augment_counterfactuals,
    augment_memory_variants,
    collect_episode,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_VALID_ACTION_COMPLETION = (
    '<json>\n{"thought": "test", "action": {"type": "interact", "content": "look"}}\n</json>'
)

_VALID_MEMORY_COMPLETION = (
    '<json>\n{"thought": "compress", "memory_rewrite": "I am in the kitchen.", '
    '"action": {"type": "interact", "content": "look"}}\n</json>'
)


def _make_stub_agent(completions: list[str], *, done_after: int = 1):
    """Return a WindowAgent-like stub that replays *completions* and signals done."""

    call_count = {"n": 0}

    class _StubModel:
        model_name = "Qwen/Qwen2.5-7B-Instruct"

        def generate(self, prompt, max_new_tokens=684, stop=None):
            idx = min(call_count["n"], len(completions) - 1)
            call_count["n"] += 1
            return completions[idx]

        def generate_batch(self, prompts, max_new_tokens=684, stop=None):
            return [self.generate(p, max_new_tokens, stop) for p in prompts]

    class _StubSkillStore:
        def list_top(self, k, by=None):
            return []

        def search(self, q, k):
            return []

        def add(self, name, desc, body):
            pass

        def update_usage(self, name, success=True):
            pass

    from cairn.agent.window import WindowAgent

    model = _StubModel()
    skills = _StubSkillStore()
    agent = WindowAgent(model, skills, budget=4096, rewrite_trigger=3400, max_steps=done_after + 1)
    return agent


def _make_stub_env(*, done_after: int = 1):
    step_count = {"n": 0}

    class _StubEnv:
        def reset(self, task_id=None):
            return {"text": "You are in a room.", "admissible_actions": ["look", "go north"]}

        def step(self, action):
            step_count["n"] += 1
            done = step_count["n"] >= done_after
            return (
                {"text": "Next obs.", "admissible_actions": ["look"], "task_id": "t1"},
                1.0 if done else 0.0,
                done,
                {},
            )

        def close(self):
            pass

    return _StubEnv()


# ---------------------------------------------------------------------------
# collect_episode
# ---------------------------------------------------------------------------


def test_collect_episode_returns_meta_and_steps():
    agent = _make_stub_agent([_VALID_ACTION_COMPLETION], done_after=1)
    env = _make_stub_env(done_after=1)
    meta, steps = collect_episode(agent, env, task_id="task_001")

    assert "episode_id" in meta
    assert "outcome" in meta
    assert isinstance(steps, list)
    assert len(steps) >= 1


def test_collect_episode_marks_valid_steps():
    agent = _make_stub_agent([_VALID_ACTION_COMPLETION], done_after=1)
    env = _make_stub_env(done_after=1)
    _, steps = collect_episode(agent, env, task_id="task_002")

    valid_steps = [s for s in steps if s["is_valid"]]
    assert len(valid_steps) >= 1


def test_collect_episode_outcome_backfilled():
    agent = _make_stub_agent([_VALID_ACTION_COMPLETION], done_after=1)
    env = _make_stub_env(done_after=1)
    meta, steps = collect_episode(agent, env, task_id="task_003")

    for s in steps:
        assert s["outcome"] == meta["outcome"]


def test_collect_episode_has_memory_rewrite_flag():
    agent = _make_stub_agent([_VALID_MEMORY_COMPLETION], done_after=1)
    env = _make_stub_env(done_after=1)
    _, steps = collect_episode(agent, env, task_id="task_004")

    mem_steps = [s for s in steps if s["has_memory_rewrite"]]
    assert len(mem_steps) >= 1


# ---------------------------------------------------------------------------
# augment_memory_variants
# ---------------------------------------------------------------------------


def test_augment_memory_variants_returns_list():
    step = {
        "completion": _VALID_MEMORY_COMPLETION,
        "prompt": "some prompt",
        "has_memory_rewrite": True,
    }

    mock_teacher = MagicMock()
    mock_teacher.generate.return_value = '["variant A", "variant B"]'

    result = augment_memory_variants(mock_teacher, step, n=2)
    assert isinstance(result, list)
    assert len(result) == 2
    for r in result:
        assert r["augmentation"] == "memory_variant"
        assert "completion" in r


def test_augment_memory_variants_skips_non_memory_step():
    step = {
        "completion": _VALID_ACTION_COMPLETION,
        "prompt": "some prompt",
        "has_memory_rewrite": False,
    }
    mock_teacher = MagicMock()
    result = augment_memory_variants(mock_teacher, step, n=2)
    assert result == []
    mock_teacher.generate.assert_not_called()


def test_augment_memory_variants_handles_bad_json():
    step = {
        "completion": _VALID_MEMORY_COMPLETION,
        "prompt": "some prompt",
        "has_memory_rewrite": True,
    }
    mock_teacher = MagicMock()
    mock_teacher.generate.return_value = "not valid json"

    result = augment_memory_variants(mock_teacher, step, n=2)
    assert result == []


# ---------------------------------------------------------------------------
# augment_counterfactuals
# ---------------------------------------------------------------------------


def test_augment_counterfactuals_skips_success():
    steps = [{"completion": _VALID_ACTION_COMPLETION, "prompt": "p", "is_valid": True}]
    meta = {"outcome": 1, "n_steps": 5}
    mock_teacher = MagicMock()
    result = augment_counterfactuals(mock_teacher, steps, meta)
    assert result == []
    mock_teacher.generate.assert_not_called()


def test_augment_counterfactuals_generates_for_failure():
    steps = [
        {
            "completion": _VALID_ACTION_COMPLETION,
            "prompt": "some prompt",
            "is_valid": True,
        }
    ]
    meta = {"outcome": 0, "n_steps": 50}
    mock_teacher = MagicMock()
    mock_teacher.generate.return_value = (
        '<json>\n{"thought": "better", "action": {"type": "interact", "content": "go north"}}\n</json>'
    )

    result = augment_counterfactuals(mock_teacher, steps, meta)
    assert len(result) == 1
    assert result[0]["augmentation"] == "counterfactual"
    assert result[0]["outcome"] == 1


# ---------------------------------------------------------------------------
# ClaudeTeacher (unit, no real API)
# ---------------------------------------------------------------------------


def test_claude_teacher_model_name_is_student():
    with patch("anthropic.Anthropic"):
        t = ClaudeTeacher()
    assert t.model_name == "Qwen/Qwen2.5-7B-Instruct"


def test_claude_teacher_generate_batch_delegates():
    with patch("anthropic.Anthropic"):
        t = ClaudeTeacher()
    with patch.object(t, "generate", return_value="ok") as mock_gen:
        results = t.generate_batch(["p1", "p2"])
    assert results == ["ok", "ok"]
    assert mock_gen.call_count == 2
