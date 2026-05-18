"""Tests for cairn.envs.swebench_env — no Docker required (MockSwebenchEnv)."""

from __future__ import annotations

from cairn.envs.swebench_env import MockSwebenchEnv, _truncate

# ---------------------------------------------------------------------------
# _truncate helper
# ---------------------------------------------------------------------------


def test_truncate_short_text_unchanged():
    text = "hello"
    assert _truncate(text, limit=100) == text


def test_truncate_long_text():
    text = "x" * 1000
    result = _truncate(text, limit=100)
    assert len(result) < len(text)
    assert "truncated" in result


# ---------------------------------------------------------------------------
# MockSwebenchEnv
# ---------------------------------------------------------------------------


def test_mock_reset_returns_obs_dict():
    env = MockSwebenchEnv()
    obs = env.reset("django__django-11099")
    assert "text" in obs
    assert "admissible_actions" in obs
    assert obs["task_id"] == "django__django-11099"
    assert obs["done"] is False


def test_mock_step_returns_tuple():
    env = MockSwebenchEnv(n_steps_to_done=2)
    env.reset("task_0")
    obs, reward, done, info = env.step("bash ls")
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert "action" in info


def test_mock_done_after_n_steps():
    env = MockSwebenchEnv(n_steps_to_done=3)
    env.reset("task_0")
    for _ in range(2):
        _, _, done, _ = env.step("bash ls")
        assert not done
    _, reward, done, _ = env.step("run_tests")
    assert done
    assert reward == 1.0


def test_mock_step_after_done_noop():
    env = MockSwebenchEnv(n_steps_to_done=1)
    env.reset("task_0")
    env.step("bash ls")
    obs, reward, done, _ = env.step("bash ls")  # extra step after done
    assert done
    assert reward == 0.0


def test_mock_admissible_actions_present():
    env = MockSwebenchEnv()
    obs = env.reset("task_0")
    assert len(obs["admissible_actions"]) > 0
    assert any("bash" in a for a in obs["admissible_actions"])


def test_mock_all_task_ids():
    ids = MockSwebenchEnv.all_task_ids()
    assert len(ids) == 10
    assert all(isinstance(i, str) for i in ids)


def test_mock_close_is_noop():
    env = MockSwebenchEnv()
    env.reset("task_0")
    env.close()  # should not raise


def test_mock_reset_clears_state():
    env = MockSwebenchEnv(n_steps_to_done=1)
    env.reset("task_a")
    env.step("bash ls")  # done now
    obs = env.reset("task_b")
    assert not obs["done"]
    assert obs["task_id"] == "task_b"
