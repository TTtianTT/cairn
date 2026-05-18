"""Skill execution dispatch for prompt and code skills (Phase 5)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cairn.utils.tokenizer import count_tokens, get_tokenizer

if TYPE_CHECKING:
    from cairn.agent.skills import Skill

# Deny patterns — order matters; checked top to bottom against the rendered command
_DENY_PATTERNS: list[re.Pattern] = [
    re.compile(r"\brm\s+.*-[a-zA-Z]*[rR]"),  # rm -r / rm -rf / rm -Rf ...
    re.compile(r"\brm\s+--?recursive", re.IGNORECASE),
    re.compile(r">\s*/dev/"),               # redirect into /dev/
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\b.*\bif="),
    re.compile(r"\bnc\b[\s\-]"),            # netcat
    re.compile(r"\bssh\b\s+"),
    re.compile(r"\bwget\b"),
    re.compile(r"\bcurl\b"),
    # Block outbound network except pip
    re.compile(r"\bpip\s+install\b.*--index-url\s+(?!https://pypi\.org)"),
]


def _is_safe(cmd: str) -> bool:
    """Return True iff cmd contains no deny-listed patterns."""
    for pat in _DENY_PATTERNS:
        if pat.search(cmd):
            return False
    return True


def execute_code_skill(
    skill: Skill,
    args: dict[str, str],
    executor_fn: Callable[[str, int], str],
    *,
    timeout: int = 30,
) -> str:
    """Render skill.body as a bash template, safety-check, and execute.

    ``executor_fn(cmd, timeout)`` must run cmd in a sandbox and return stdout/stderr.
    Missing template keys are left as-is (KeyError → partial format).
    """
    try:
        cmd = skill.body.format(**args)
    except KeyError:
        # skill.body references keys the caller didn't supply; leave them as literals
        cmd = skill.body
        for k, v in args.items():
            cmd = cmd.replace(f"{{{k}}}", v)

    if not _is_safe(cmd):
        return f"[BLOCKED] Unsafe command blocked by safety policy: {cmd[:120]}"

    try:
        return executor_fn(cmd, timeout)
    except Exception as exc:  # noqa: BLE001
        return f"[ERROR] Execution failed: {exc}"


def _execute_prompt_skill(
    model: Any,
    skill: Skill,
    query: str,
    *,
    max_new_tokens: int = 256,
) -> str:
    """Run a prompt skill as a sub-prompt and return plain text."""
    prompt = (
        f"You invoked skill {skill.name}.\n"
        f"Skill body:\n{skill.body}\n"
        f"Context/query:\n{query}\n"
        "Return a short plain-text result (no JSON)."
    )
    result = model.generate(prompt, max_new_tokens=max_new_tokens, stop=None)
    tokens = count_tokens(result, getattr(model, "model_name", None))
    if len(tokens) > max_new_tokens:
        tok = get_tokenizer(getattr(model, "model_name", None))
        result = tok.decode(tokens[:max_new_tokens], skip_special_tokens=True)
    return result


def execute_skill(
    model: Any,
    skill: Skill,
    query: str,
    *,
    executor_fn: Callable[[str, int], str] | None = None,
    max_new_tokens: int = 256,
) -> str:
    """Dispatch to code or prompt execution based on skill.type.

    For code skills, ``executor_fn`` is required; if absent, falls back to prompt execution.
    """
    if skill.type == "code" and executor_fn is not None:
        args = {"query": query}
        return execute_code_skill(skill, args, executor_fn)
    return _execute_prompt_skill(model, skill, query, max_new_tokens=max_new_tokens)
