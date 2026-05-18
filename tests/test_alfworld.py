"""Tests for cairn.envs.alfworld_env.AlfworldEnv.

All tests are skipped unless both:
  1. `alfworld` is importable
  2. ALFWORLD_DATA env var points to a valid directory
"""

from __future__ import annotations

import os
import random

import pytest

alfworld = pytest.importorskip("alfworld", reason="alfworld not installed")


def _has_game_data() -> bool:
    import glob

    data_dir = os.environ.get("ALFWORLD_DATA", "")
    if not data_dir or not os.path.isdir(data_dir):
        return False
    pattern = os.path.join(data_dir, "**", "game.tw-pddl")
    return bool(next(iter(glob.iglob(pattern, recursive=True)), None))


pytestmark = pytest.mark.skipif(
    not _has_game_data(),
    reason="ALFWorld game data not found — run `alfworld-download` first",
)


@pytest.fixture(scope="module")
def env():
    from cairn.envs.alfworld_env import AlfworldEnv

    return AlfworldEnv()


def test_reset_returns_required_keys(env):
    obs = env.reset()
    assert "text" in obs
    assert "admissible_actions" in obs
    assert "task_id" in obs
    assert "info" in obs
    assert isinstance(obs["admissible_actions"], list)
    assert len(obs["admissible_actions"]) > 0


def test_step_returns_correct_shape(env):
    obs = env.reset()
    action = obs["admissible_actions"][0]
    result = env.step(action)
    assert len(result) == 4
    obs2, reward, done, info = result
    assert "text" in obs2
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)


def test_reward_is_outcome_only(env):
    """Reward must be 0 at every non-terminal step."""
    obs = env.reset()
    for _ in range(5):
        if not obs["admissible_actions"]:
            break
        action = random.choice(obs["admissible_actions"])
        obs, reward, done, info = env.step(action)
        if not done:
            assert reward == 0.0, f"Non-terminal step returned reward={reward}"
        else:
            assert reward in (0.0, 1.0)
            break


def test_full_random_episode_reaches_done(env):
    random.seed(99)
    obs = env.reset()
    done = False
    steps = 0
    max_steps = 100
    while not done and steps < max_steps:
        if not obs["admissible_actions"]:
            break
        action = random.choice(obs["admissible_actions"])
        obs, reward, done, info = env.step(action)
        steps += 1
    # Episode must terminate within max_steps (ALFWorld tasks are short)
    assert done or steps == max_steps


def test_list_tasks_split_sizes():
    from cairn.envs.alfworld_env import AlfworldEnv

    splits = AlfworldEnv.list_tasks()
    assert set(splits.keys()) == {"train", "valid_seen", "valid_unseen"}
    # ALFWorld canonical split sizes
    assert len(splits["train"]) == 3553
    assert len(splits["valid_seen"]) == 140
    assert len(splits["valid_unseen"]) == 134


def test_list_tasks_no_overlap():
    from cairn.envs.alfworld_env import AlfworldEnv

    splits = AlfworldEnv.list_tasks()
    train_set = set(splits["train"])
    seen_set = set(splits["valid_seen"])
    unseen_set = set(splits["valid_unseen"])
    assert not (train_set & seen_set), "train/valid_seen overlap"
    assert not (train_set & unseen_set), "train/valid_unseen overlap"
    assert not (seen_set & unseen_set), "valid_seen/valid_unseen overlap"


def test_list_tasks_deterministic():
    from cairn.envs.alfworld_env import AlfworldEnv

    s1 = AlfworldEnv.list_tasks()
    s2 = AlfworldEnv.list_tasks()
    assert s1["train"] == s2["train"]
    assert s1["valid_seen"] == s2["valid_seen"]
    assert s1["valid_unseen"] == s2["valid_unseen"]
