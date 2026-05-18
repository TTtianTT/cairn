"""Tests for cairn.eval.memory_probe — no GPU required."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from cairn.eval.memory_probe import (
    MemoryProbe,
    _format_history,
    probe_memory_retention,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StubHistoryRecord:
    def __init__(self, obs_text: str, action: str, step: int) -> None:
        self.obs_text = obs_text
        self.action = action
        self.step = step


def _make_model(answer: str = "go north") -> MagicMock:
    m = MagicMock()
    m.model_name = "Qwen/Qwen2.5-7B-Instruct"
    m.generate.return_value = answer
    return m


def _make_obs() -> dict:
    return {"text": "You are in a room.", "admissible_actions": ["look", "go north"]}


def _make_history() -> list[_StubHistoryRecord]:
    return [
        _StubHistoryRecord("Room obs", "look", 1),
        _StubHistoryRecord("After look", "go north", 2),
    ]


# ---------------------------------------------------------------------------
# _format_history
# ---------------------------------------------------------------------------


def test_format_history_empty():
    result = _format_history([])
    assert result == "(no history)"


def test_format_history_nonempty():
    history = _make_history()
    result = _format_history(history)
    assert "go north" in result
    assert "Step 1" in result or "Step 2" in result


# ---------------------------------------------------------------------------
# probe_memory_retention
# ---------------------------------------------------------------------------


def test_probe_returns_float():
    model = _make_model("The agent should go north.")

    # Patch the embedding to return identical vectors → retention_rate = 1.0
    with patch("cairn.eval.memory_probe._embed_sentence", return_value=[1.0, 0.0, 0.0]):
        rate = probe_memory_retention(
            model,
            memory="I found a key.",
            history=_make_history(),
            task_description="Pick up the key and place it in the chest.",
            obs=_make_obs(),
        )

    assert isinstance(rate, float)
    assert 0.0 <= rate <= 1.0 + 1e-6


def test_probe_identical_answers_rate_one():
    model = _make_model("go north to find the key")
    with patch("cairn.eval.memory_probe._embed_sentence", return_value=[1.0, 0.0, 0.0]):
        rate = probe_memory_retention(
            model,
            memory="key is to the north",
            history=_make_history(),
            task_description="Find and collect the key.",
            obs=_make_obs(),
        )
    assert abs(rate - 1.0) < 1e-5


def test_probe_orthogonal_answers_rate_near_zero():
    model = _make_model("whatever")
    embeddings = iter([[1.0, 0.0], [0.0, 1.0]])
    with patch("cairn.eval.memory_probe._embed_sentence", side_effect=lambda _: next(embeddings)):
        rate = probe_memory_retention(
            model,
            memory="some memory",
            history=_make_history(),
            task_description="some task",
            obs=_make_obs(),
        )
    assert abs(rate) < 1e-5


def test_probe_empty_answer_returns_zero():
    model = _make_model("")
    rate = probe_memory_retention(
        model,
        memory="memory",
        history=[],
        task_description="task",
        obs={"text": "obs", "admissible_actions": []},
    )
    assert rate == 0.0


# ---------------------------------------------------------------------------
# MemoryProbe
# ---------------------------------------------------------------------------


def test_memory_probe_records_on_probe_step():
    model = _make_model("go north")
    probe = MemoryProbe(model, "pick up the key", probe_every_n_steps=2)

    with patch("cairn.eval.memory_probe._embed_sentence", return_value=[1.0, 0.0]):
        result = probe.maybe_probe(step=2, memory="key found", history=[], obs=_make_obs())

    assert result is not None
    assert len(probe.records) == 1


def test_memory_probe_skips_non_probe_step():
    model = _make_model("look")
    probe = MemoryProbe(model, "task", probe_every_n_steps=5)

    result = probe.maybe_probe(step=3, memory="m", history=[], obs=_make_obs())

    assert result is None
    assert len(probe.records) == 0


def test_memory_probe_summary_keys():
    model = _make_model("look")
    probe = MemoryProbe(model, "task", probe_every_n_steps=1)

    with patch("cairn.eval.memory_probe._embed_sentence", return_value=[1.0, 0.0]):
        probe.maybe_probe(step=1, memory="m1", history=[], obs=_make_obs())
        probe.maybe_probe(step=2, memory="m2", history=[], obs=_make_obs())

    summary = probe.summary()
    assert "mean_retention" in summary
    assert "n_probes" in summary
    assert summary["n_probes"] == 2


def test_memory_probe_mean_retention_no_records():
    model = _make_model()
    probe = MemoryProbe(model, "task")
    assert probe.mean_retention() == 0.0
    assert probe.summary()["n_probes"] == 0
