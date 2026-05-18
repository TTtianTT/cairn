"""Tests for cairn.agent.prompts."""

from __future__ import annotations

from cairn.agent.prompts import (
    FEW_SHOT,
    SYSTEM_PROMPT,
    HistoryRecord,
    build_prompt,
    build_rewrite_prompt,
)
from cairn.utils.tokenizer import count_tokens


def test_system_plus_few_shot_token_budget():
    full = SYSTEM_PROMPT + "\n" + "\n".join(FEW_SHOT)
    n = len(count_tokens(full))
    assert n <= 1000, f"System+few-shot is {n} tokens, expected ≤1000"


def test_build_user_turn_contains_obs_memory_skills():
    from types import SimpleNamespace

    skills = [
        SimpleNamespace(name="pick_up", description="Pick up an object"),
        SimpleNamespace(name="navigate", description="Move to location"),
    ]
    history = [HistoryRecord(obs_text="You are in a kitchen.", action="look", step=0)]
    obs = {"text": "You see an apple.", "admissible_actions": ["take apple 1", "go north"]}

    prompt = build_prompt("Task: cool the apple.", skills, history, obs)

    assert "cool the apple" in prompt
    assert "pick_up" in prompt
    assert "navigate" in prompt
    assert "You are in a kitchen" in prompt
    assert "You see an apple" in prompt


def test_build_user_turn_admissible_actions_present():
    obs = {"text": "obs text", "admissible_actions": ["take apple 1", "go north", "look"]}
    prompt = build_prompt("", [], [], obs)
    assert "take apple 1" in prompt
    assert "go north" in prompt


def test_rewrite_prompt_is_plain_text_only():
    history = [HistoryRecord(obs_text="In kitchen.", action="look", step=0)]
    prompt = build_rewrite_prompt("old memory", history)
    # Should NOT instruct model to output JSON
    assert "<json>" not in prompt.lower() or "no json" in prompt.lower()
    assert "plain" in prompt.lower() or "plain text" in prompt.lower()


def test_build_prompt_empty_history_ok():
    obs = {"text": "You start here.", "admissible_actions": ["look"]}
    prompt = build_prompt("", [], [], obs)
    assert "You start here" in prompt


def test_build_rewrite_prompt_includes_memory_and_history():
    history = [
        HistoryRecord(obs_text="Kitchen seen.", action="go east", step=1),
        HistoryRecord(obs_text="Bedroom seen.", action="look", step=2),
    ]
    prompt = build_rewrite_prompt("Old: task is X.", history)
    assert "Old: task is X." in prompt
    assert "Kitchen seen" in prompt
    assert "go east" in prompt
