from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, model_validator

PARSE_FAILURE_COUNTER: dict[str, int] = {
    "total": 0,
    "retry_success": 0,
    "retry_fail": 0,
}


class ParseError(Exception):
    def __init__(self, reason: str, raw: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.raw = raw


class SkillWritePayload(BaseModel):
    name: str
    description: str
    body: str


class SkillCallPayload(BaseModel):
    name: str
    args: dict[str, Any] = {}


class ActionPayload(BaseModel):
    type: str
    content: str


class AgentOutput(BaseModel):
    thought: str | None = None
    memory_rewrite: str | None = None
    skill_write: SkillWritePayload | None = None
    skill_call: SkillCallPayload | None = None
    action: ActionPayload | None = None

    @model_validator(mode="after")
    def _check_mutual_exclusion(self) -> AgentOutput:
        if self.skill_call is not None and self.action is not None:
            raise ValueError("skill_call and action cannot both be non-null")
        return self


def _extract_json_str(text: str) -> str:
    """Extract the JSON string from text, preferring <json>...</json> tags."""
    m = re.search(r"<json>(.*?)</json>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: find first balanced {...}
    start = text.find("{")
    if start == -1:
        raise ParseError("no JSON object found", text)
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ParseError("unbalanced braces in JSON", text)


def parse(text: str) -> AgentOutput:
    """Parse model output into AgentOutput, raising ParseError on failure."""
    try:
        json_str = _extract_json_str(text)
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"extraction failed: {e}", text) from e

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ParseError(f"JSON decode error: {e}", text) from e

    try:
        return AgentOutput.model_validate(data)
    except Exception as e:
        raise ParseError(f"schema validation failed: {e}", text) from e


def parse_with_retry(
    model: Any,
    prompt: str,
    *,
    max_retries: int = 1,
) -> tuple[AgentOutput, int]:
    """Call model.generate then parse; retry up to max_retries times on failure.

    Returns (AgentOutput, n_attempts) where n_attempts counts generate calls made.
    """
    raw = model.generate(prompt, max_new_tokens=684, stop=["</json>"])
    if "<json>" in raw and "</json>" not in raw:
        raw = raw + "</json>"

    try:
        return parse(raw), 1
    except ParseError as first_err:
        PARSE_FAILURE_COUNTER["total"] += 1
        if max_retries <= 0:
            raise

        retry_prompt = (
            prompt
            + raw
            + f"\n\nYour previous output was invalid: {first_err.reason}\n"
            "Raw output above. Return ONLY a valid <json>...</json> block."
        )
        retry_raw = model.generate(retry_prompt, max_new_tokens=684, stop=["</json>"])
        if "<json>" in retry_raw and "</json>" not in retry_raw:
            retry_raw = retry_raw + "</json>"

        try:
            result = parse(retry_raw)
            PARSE_FAILURE_COUNTER["retry_success"] += 1
            return result, 2
        except ParseError:
            PARSE_FAILURE_COUNTER["retry_fail"] += 1
            raise
