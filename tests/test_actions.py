"""Tests for cairn.agent.actions."""

from __future__ import annotations

from cairn.agent.actions import align_action


def test_exact_match_wins():
    admissible = ["take apple 1", "go north", "look"]
    matched, score = align_action("take apple 1", admissible)
    assert matched == "take apple 1"
    assert score == 100


def test_exact_match_case_insensitive():
    admissible = ["Take Apple 1", "go north"]
    matched, score = align_action("take apple 1", admissible)
    assert matched == "Take Apple 1"
    assert score == 100


def test_close_fuzzy_match_returns_top_candidate():
    admissible = ["pick up apple", "go to kitchen", "look around"]
    matched, score = align_action("pickup apple", admissible, threshold=50)
    assert matched == "pick up apple"
    assert score >= 50


def test_below_threshold_returns_none():
    admissible = ["go north", "look", "examine table"]
    matched, score = align_action("completely unrelated xyz", admissible, threshold=95)
    assert matched is None
    assert score == 0


def test_empty_admissible_returns_none():
    matched, score = align_action("look", [])
    assert matched is None
    assert score == 0
