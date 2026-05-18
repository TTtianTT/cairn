"""Tests for cairn.agent.skills.SkillStore."""

from __future__ import annotations

import pytest


@pytest.fixture
def store(tmp_path):
    from cairn.agent.skills import SkillStore

    return SkillStore(root=str(tmp_path / "skills"))


def test_add_and_get(store):
    store.add("navigate", "Move to a target location", "goto(target)")
    got = store.get("navigate")
    assert got is not None
    assert got.name == "navigate"
    assert got.description == "Move to a target location"
    assert got.n_calls == 0
    assert len(got.embedding) > 0


def test_get_missing_returns_none(store):
    assert store.get("nonexistent") is None


def test_persistence_across_instances(tmp_path):
    from cairn.agent.skills import SkillStore

    root = str(tmp_path / "skills")
    s1 = SkillStore(root=root)
    s1.add("pick", "Pick up an object", "pick(obj)")

    s2 = SkillStore(root=root)
    skill = s2.get("pick")
    assert skill is not None
    assert skill.name == "pick"


def test_update_usage(store):
    store.add("drop", "Drop held object", "drop()")
    store.update_usage("drop", success=True)
    store.update_usage("drop", success=False)
    s = store.get("drop")
    assert s.n_calls == 2
    assert s.n_success == 1
    assert s.last_used > 0


def test_update_usage_missing_raises(store):
    with pytest.raises(KeyError):
        store.update_usage("ghost", success=True)


def test_list_top_by_recency(store):
    import time

    store.add("a", "first", "a()")
    time.sleep(0.01)
    store.add("b", "second", "b()")
    top = store.list_top(k=5, by="recency")
    assert top[0].name == "b"


def test_search_returns_ranked(store):
    store.add("navigate", "Move agent to a target location", "goto()")
    store.add("pick_up", "Pick up an object from floor", "pick()")
    store.add("freeze_food", "Freeze food in the freezer by placing it inside", "freeze()")
    results = store.search("navigate move go to target location", k=3)
    assert len(results) == 3
    scores = [r[1] for r in results]
    # Scores are descending
    assert scores[0] >= scores[1] >= scores[2]
    # The "navigate" skill should be most similar to the navigation query
    assert results[0][0].name == "navigate"


def test_list_top_by_success_rate(store):
    store.add("x", "desc x", "x()")
    store.add("y", "desc y", "y()")
    store.update_usage("x", success=True)
    store.update_usage("x", success=True)
    store.update_usage("y", success=False)
    top = store.list_top(k=5, by="success_rate")
    assert top[0].name == "x"
