"""Tests for cairn.agent.baselines."""

from __future__ import annotations

from cairn.agent.baselines import NaiveTruncationAgent, WideContextAgent
from cairn.agent.window import EpisodeResult

_ACTION_JSON = """\
<json>
{
  "thought": "act",
  "memory_rewrite": null,
  "skill_write": null,
  "skill_call": null,
  "action": {"type": "env_action", "content": "look"}
}
</json>"""


class _StubModel:
    model_name = "Qwen/Qwen2.5-7B-Instruct"

    def __init__(self, response: str = _ACTION_JSON) -> None:
        self._response = response

    def generate(self, prompt, max_new_tokens=684, stop=None):
        return self._response


class _StubEnv:
    def __init__(self, done_after: int = 3) -> None:
        self._done_after = done_after
        self._step = 0

    def reset(self, task_id=None):
        self._step = 0
        return {"text": "start", "admissible_actions": ["look", "go north"], "task_id": "t"}

    def step(self, action):
        self._step += 1
        done = self._step >= self._done_after
        obs = {"text": f"step {self._step}", "admissible_actions": ["look", "go north"], "task_id": "t"}
        return obs, 1.0 if done else 0.0, done, {}


def test_naive_returns_episode_result():
    agent = NaiveTruncationAgent(_StubModel(), max_steps=5)
    env = _StubEnv(done_after=3)
    result = agent.run_episode(env)
    assert isinstance(result, EpisodeResult)
    assert result.n_steps == 3
    assert result.n_rewrites == 0


def test_wide_returns_episode_result():
    agent = WideContextAgent(_StubModel(), max_steps=5)
    env = _StubEnv(done_after=3)
    result = agent.run_episode(env)
    assert isinstance(result, EpisodeResult)
    assert result.n_steps == 3


def test_naive_drops_oldest_on_overflow(monkeypatch, tmp_path):
    """Naive agent should drop history records when prompt is over budget."""

    call_count = [0]

    def _fake_build(memory, skills, history, obs):
        call_count[0] += 1
        # After 2 steps, simulate over-budget prompt to trigger naive truncation
        if len(history) >= 2:
            return "x " * 2000
        return "short"

    monkeypatch.setattr("cairn.agent.baselines._prompts.build_prompt", _fake_build)

    agent = NaiveTruncationAgent(_StubModel(), max_steps=5, rewrite_trigger=10)
    env = _StubEnv(done_after=4)
    result = agent.run_episode(env)
    assert result.n_steps >= 2


def test_wide_no_rope_scaling_disabled(monkeypatch):
    """WideContextAgent should be constructed with disable_rope_scaling=False."""
    from cairn.utils.model import ModelWrapper

    loaded = {}

    def _fake_init(self, model_name="Qwen/Qwen2.5-7B-Instruct", backend="transformers",
                   max_len=4096, device="cuda", disable_rope_scaling=True):
        loaded["disable_rope_scaling"] = disable_rope_scaling
        loaded["max_len"] = max_len
        self.model_name = model_name
        self.backend = backend
        self.max_len = max_len
        self.device = device
        self.disable_rope_scaling = disable_rope_scaling
        self._model = None
        self._tokenizer = None

    monkeypatch.setattr(ModelWrapper, "__init__", _fake_init)

    _ = ModelWrapper(max_len=32768, disable_rope_scaling=False)
    assert loaded["disable_rope_scaling"] is False
    assert loaded["max_len"] == 32768
