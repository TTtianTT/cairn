"""Regression tests for AlfworldEnv.reset(task_id) routing.

Pre-2026-05-19 bug: reset() ignored task_id, always loading the same first
game from a seed-1234-shuffled train iterator. Every evaluation episode ran
on the identical kitchen; 100% success was an artifact.

These tests pin the fix: different task_ids must load different games, and
the same task_id must be deterministic.

Tests are skipped unless ALFWORLD_DATA points to downloaded game data.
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


def _sample_tasks(n: int, split: str = "train", seed: int = 42) -> list[str]:
    from cairn.envs.alfworld_env import AlfworldEnv

    splits = AlfworldEnv.list_tasks()
    rng = random.Random(seed)
    pool = splits[split]
    return rng.sample(pool, min(n, len(pool)))


def _first_obs(task_id: str) -> str:
    """Create a fresh env and return the first obs text for task_id."""
    from cairn.envs.alfworld_env import AlfworldEnv

    env = AlfworldEnv()
    obs = env.reset(task_id=task_id)
    return obs["text"]


def _reported_task_id(task_id: str) -> str:
    """Return the task_id that the env reports after reset(task_id)."""
    from cairn.envs.alfworld_env import AlfworldEnv

    env = AlfworldEnv()
    obs = env.reset(task_id=task_id)
    return obs["task_id"]


# ---------------------------------------------------------------------------
# Core routing correctness
# ---------------------------------------------------------------------------


def test_distinct_task_ids_produce_distinct_obs():
    """10 different task_ids from train must yield pairwise distinct initial obs.

    If reset() ignores task_id (the pre-fix bug), all 10 calls load game[0]
    of the shuffled iterator and return the same obs, causing this test to fail.
    """
    task_ids = _sample_tasks(10, split="train", seed=7)
    assert len(task_ids) == 10, "Need at least 10 train tasks"

    obs_texts = [_first_obs(tid) for tid in task_ids]

    # All observations must be pairwise distinct
    assert len(set(obs_texts)) == len(obs_texts), (
        f"Expected 10 distinct observations for 10 distinct task_ids, "
        f"but got {len(set(obs_texts))} unique obs.\n"
        f"Duplicate obs indicates reset() is not routing task_ids correctly.\n"
        f"Unique obs count: {len(set(obs_texts))}"
    )


def test_same_task_id_produces_same_obs():
    """Resetting to the same task_id twice must return the same initial obs.

    Uses two independent AlfworldEnv instances to verify that the routing
    is deterministic and not position-dependent in the iterator.
    """
    task_ids = _sample_tasks(3, split="train", seed=99)

    for tid in task_ids:
        obs1 = _first_obs(tid)
        obs2 = _first_obs(tid)
        obs2_snip = repr(obs2[:120])
        assert obs1 == obs2, (
            f"reset(task_id={tid!r}) returned different obs on two calls:\n"
            f"  call 1: {obs1[:120]!r}\n"
            f"  call 2: {obs2_snip}"
        )


def test_reported_task_id_matches_requested():
    """The task_id in the returned obs must match what was requested.

    The env populates obs['task_id'] from extra.gamefile; if that doesn't
    match the requested path, the wrong game was loaded.
    """
    task_ids = _sample_tasks(10, split="train", seed=13)

    for requested in task_ids:
        reported = _reported_task_id(requested)
        assert reported == requested, (
            f"Requested task_id={requested!r}\n"
            f"but env loaded  task_id={reported!r}\n"
            "reset() is loading the wrong game."
        )


# ---------------------------------------------------------------------------
# Cross-split routing
# ---------------------------------------------------------------------------


def test_valid_seen_routing():
    """valid_seen task_ids must load the correct games."""
    task_ids = _sample_tasks(5, split="valid_seen", seed=17)
    for tid in task_ids:
        reported = _reported_task_id(tid)
        assert reported == tid, (
            f"valid_seen routing failed: requested {tid!r}, got {reported!r}"
        )


def test_valid_unseen_routing():
    """valid_unseen task_ids must load the correct games (key OOD eval split)."""
    task_ids = _sample_tasks(5, split="valid_unseen", seed=23)
    for tid in task_ids:
        reported = _reported_task_id(tid)
        assert reported == tid, (
            f"valid_unseen routing failed: requested {tid!r}, got {reported!r}"
        )


def test_cross_split_obs_differ():
    """One task from each split must produce distinct obs from the others.

    Guards against all splits accidentally resolving to the same game.
    """
    train_ids = _sample_tasks(2, split="train", seed=31)
    seen_ids = _sample_tasks(2, split="valid_seen", seed=31)
    unseen_ids = _sample_tasks(2, split="valid_unseen", seed=31)

    all_ids = train_ids + seen_ids + unseen_ids
    all_obs = [_first_obs(tid) for tid in all_ids]

    # With 6 different game files, at least 5 of the 6 obs should be distinct
    # (some room templates repeat across splits, so strict ==6 is too tight)
    assert len(set(all_obs)) >= 5, (
        f"Expected ≥5 distinct obs across 6 tasks from 3 splits, "
        f"got {len(set(all_obs))}. Cross-split routing may be broken."
    )


# ---------------------------------------------------------------------------
# Sequential reuse on the same env instance
# ---------------------------------------------------------------------------


def test_sequential_resets_on_same_env_route_correctly():
    """Calling reset(tid) multiple times on the same env must route each time.

    Verifies the iterator-prepend approach works for repeated reset() calls
    on a single env instance, not just across fresh instances.
    """
    from cairn.envs.alfworld_env import AlfworldEnv

    task_ids = _sample_tasks(5, split="train", seed=55)
    env = AlfworldEnv()

    for tid in task_ids:
        obs = env.reset(task_id=tid)
        assert obs["task_id"] == tid, (
            f"Sequential reset failed on task {tid!r}: got {obs['task_id']!r}"
        )
