"""Tests for cairn.agent.parser."""

from __future__ import annotations

import pytest

from cairn.agent.parser import (
    PARSE_FAILURE_COUNTER,
    AgentOutput,
    ParseError,
    parse,
    parse_with_retry,
)

# ---------------------------------------------------------------------------
# parse() tests
# ---------------------------------------------------------------------------

_VALID_JSON = """\
<json>
{
  "thought": "I see an apple.",
  "memory_rewrite": null,
  "skill_write": null,
  "skill_call": null,
  "action": {"type": "env_action", "content": "take apple 1"}
}
</json>"""


def test_parse_valid_roundtrip():
    out = parse(_VALID_JSON)
    assert isinstance(out, AgentOutput)
    assert out.action is not None
    assert out.action.content == "take apple 1"
    assert out.skill_call is None


def test_parse_extraction_with_noise():
    noisy = "Some preamble text.\n" + _VALID_JSON + "\nSome trailing text."
    out = parse(noisy)
    assert out.action.content == "take apple 1"


def test_parse_fallback_no_tags():
    raw = '{"thought": "ok", "action": {"type": "env_action", "content": "look"}}'
    out = parse(raw)
    assert out.action.content == "look"


def test_parse_rejects_both_skill_call_and_action():
    both = """\
<json>
{
  "thought": "bad",
  "skill_call": {"name": "foo", "args": {}},
  "action": {"type": "env_action", "content": "look"}
}
</json>"""
    with pytest.raises(ParseError, match="skill_call and action"):
        parse(both)


def test_parse_raises_on_no_json():
    with pytest.raises(ParseError):
        parse("This is plain text with no JSON at all.")


def test_parse_failure_counter_increments():
    PARSE_FAILURE_COUNTER["total"] = 0

    class _FakeModel:
        model_name = "Qwen/Qwen2.5-7B-Instruct"

        def generate(self, prompt, max_new_tokens=684, stop=None):
            return "not json at all"

    with pytest.raises(ParseError):
        parse_with_retry(_FakeModel(), "prompt", max_retries=0)

    assert PARSE_FAILURE_COUNTER["total"] >= 1


# ---------------------------------------------------------------------------
# parse_with_retry() tests
# ---------------------------------------------------------------------------


def test_parse_with_retry_succeeds_on_second_attempt():
    calls = []

    class _RetryModel:
        model_name = "Qwen/Qwen2.5-7B-Instruct"

        def generate(self, prompt, max_new_tokens=684, stop=None):
            calls.append(1)
            if len(calls) == 1:
                return "garbage"
            return _VALID_JSON

    out, n = parse_with_retry(_RetryModel(), "prompt", max_retries=1)
    assert out.action.content == "take apple 1"
    assert n == 2


def test_parse_with_retry_raises_after_exhaustion():
    class _BadModel:
        model_name = "Qwen/Qwen2.5-7B-Instruct"

        def generate(self, prompt, max_new_tokens=684, stop=None):
            return "still garbage"

    with pytest.raises(ParseError):
        parse_with_retry(_BadModel(), "prompt", max_retries=1)


def test_parse_memory_rewrite_field():
    raw = """\
<json>
{
  "thought": "compress",
  "memory_rewrite": "Kitchen explored. Apple on counter.",
  "skill_write": null,
  "skill_call": null,
  "action": null
}
</json>"""
    out = parse(raw)
    assert out.memory_rewrite == "Kitchen explored. Apple on counter."
    assert out.action is None
