"""Tests for cairn.agent.window.WindowAgent — uses mock model and env."""

from __future__ import annotations

from cairn.agent.skills import SkillStore
from cairn.agent.window import EpisodeResult, WindowAgent

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_ACTION_JSON = """\
<json>
{
  "thought": "I should look around.",
  "memory_rewrite": null,
  "skill_write": null,
  "skill_call": null,
  "action": {"type": "env_action", "content": "look"}
}
</json>"""

_SKILL_WRITE_JSON = """\
<json>
{
  "thought": "Save a skill.",
  "memory_rewrite": null,
  "skill_write": {"name": "look_around", "description": "Look around the room.", "body": "Use the look command."},
  "skill_call": null,
  "action": {"type": "env_action", "content": "look"}
}
</json>"""

_MEMORY_JSON = """\
<json>
{
  "thought": "Compress memory.",
  "memory_rewrite": "Task: place apple in fridge. Apple on counter.",
  "skill_write": null,
  "skill_call": null,
  "action": {"type": "env_action", "content": "look"}
}
</json>"""

_SKILL_CALL_JSON = """\
<json>
{
  "thought": "Call a skill.",
  "memory_rewrite": null,
  "skill_write": null,
  "skill_call": {"name": "look_around", "args": {}},
  "action": null
}
</json>"""


class _StubModel:
    """Mock model that cycles through canned responses."""

    model_name = "Qwen/Qwen2.5-7B-Instruct"

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._idx = 0

    def generate(self, prompt: str, max_new_tokens: int = 684, stop=None) -> str:
        r = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return r


class _StubEnv:
    """Minimal env mock: done after `done_after` steps."""

    def __init__(self, done_after: int = 3, admissible: list[str] | None = None) -> None:
        self._done_after = done_after
        self._step = 0
        self._admissible = admissible or ["look", "go north", "take apple 1"]

    def reset(self, task_id=None):
        self._step = 0
        return {
            "text": "You are in a kitchen.",
            "admissible_actions": self._admissible,
            "task_id": "task_0",
        }

    def step(self, action: str):
        self._step += 1
        done = self._step >= self._done_after
        obs = {
            "text": f"Step {self._step}. You see: apple.",
            "admissible_actions": self._admissible,
            "task_id": "task_0",
        }
        return obs, 1.0 if done else 0.0, done, {"won": [done]}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_happy_path_3_steps(tmp_path):
    model = _StubModel([_ACTION_JSON])
    skills = SkillStore(root=str(tmp_path / "skills"))
    agent = WindowAgent(model, skills, max_steps=10)
    env = _StubEnv(done_after=3)

    result = agent.run_episode(env)

    assert isinstance(result, EpisodeResult)
    assert result.n_steps == 3
    assert result.reward == 1.0
    assert result.n_parse_failures == 0


def test_forced_rewrite_triggers(tmp_path, monkeypatch):
    """Rewrite should fire when prompt exceeds rewrite_trigger tokens."""
    import cairn.agent.window as wmod

    call_log = []

    def _fake_build_prompt(memory, skill_index, history, obs):
        # Return a huge pseudo-prompt on step 1 to trigger rewrite
        if len(history) >= 1 and not call_log:
            call_log.append("over_budget")
            return "x " * 2000  # ~2000 tokens, exceeds rewrite_trigger=10
        return "short prompt"

    monkeypatch.setattr(wmod._prompts, "build_prompt", _fake_build_prompt)
    monkeypatch.setattr(wmod._prompts, "build_rewrite_prompt", lambda m, h: "rewrite prompt")

    model = _StubModel([_ACTION_JSON, "compressed memory", _ACTION_JSON, _ACTION_JSON])
    skills = SkillStore(root=str(tmp_path / "skills"))
    agent = WindowAgent(model, skills, max_steps=5, rewrite_trigger=10)
    env = _StubEnv(done_after=2)

    result = agent.run_episode(env)
    assert result.n_rewrites >= 1


def test_parse_failure_falls_back_to_random(tmp_path):
    model = _StubModel(["not valid json at all"])
    skills = SkillStore(root=str(tmp_path / "skills"))
    agent = WindowAgent(model, skills, max_steps=3)
    env = _StubEnv(done_after=3, admissible=["look"])

    result = agent.run_episode(env)
    assert result.n_parse_failures > 0
    assert result.n_steps == 3  # completed despite failures


def test_skill_write_persists_in_store(tmp_path):
    model = _StubModel([_SKILL_WRITE_JSON, _ACTION_JSON, _ACTION_JSON])
    skills = SkillStore(root=str(tmp_path / "skills"))
    agent = WindowAgent(model, skills, max_steps=10)
    env = _StubEnv(done_after=3)

    agent.run_episode(env)

    assert skills.get("look_around") is not None


def test_skill_call_appended_to_next_obs(tmp_path):
    """skill_call → execute_skill → result injected (plain text, no crash)."""
    # First add a skill to the store
    skills = SkillStore(root=str(tmp_path / "skills"))
    skills.add("look_around", "Look around the room.", "Use the look command.")

    model = _StubModel([_SKILL_CALL_JSON, "skill result text", _ACTION_JSON, _ACTION_JSON])
    agent = WindowAgent(model, skills, max_steps=10)
    env = _StubEnv(done_after=3)

    result = agent.run_episode(env)
    assert result.n_skill_calls >= 1
