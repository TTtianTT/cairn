"""Tests for cairn.agent.skill_executor — no GPU, no Docker required."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from cairn.agent.skill_executor import (
    _is_safe,
    execute_code_skill,
    execute_skill,
)
from cairn.agent.skills import Skill

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_prompt_skill(name: str = "my_skill") -> Skill:
    return Skill(name=name, description="desc", body="Do something with {query}.", type="prompt")


def _make_code_skill(body: str = "echo {query}") -> Skill:
    return Skill(name="code_skill", description="bash skill", body=body, type="code")


def _executor_fn(cmd: str, timeout: int) -> str:
    return f"output: {cmd}"


# ---------------------------------------------------------------------------
# _is_safe
# ---------------------------------------------------------------------------


def test_safe_commands_allowed():
    assert _is_safe("ls -la /tmp") is True
    assert _is_safe("python -m pytest") is True
    assert _is_safe("pip install numpy") is True
    assert _is_safe("git diff HEAD") is True
    assert _is_safe("grep -r 'foo' .") is True


def test_rm_recursive_blocked():
    assert _is_safe("rm -rf /") is False
    assert _is_safe("rm -r /some/dir") is False
    assert _is_safe("rm -Rf /etc") is False
    assert _is_safe("rm --recursive /home") is False


def test_mkfs_blocked():
    assert _is_safe("mkfs.ext4 /dev/sda") is False


def test_dd_blocked():
    assert _is_safe("dd if=/dev/zero of=/dev/sda") is False


def test_netcat_blocked():
    assert _is_safe("nc -l 4444") is False


def test_ssh_blocked():
    assert _is_safe("ssh user@host") is False


def test_wget_blocked():
    assert _is_safe("wget http://example.com") is False


def test_curl_blocked():
    assert _is_safe("curl http://attacker.com") is False


# ---------------------------------------------------------------------------
# execute_code_skill
# ---------------------------------------------------------------------------


def test_code_skill_renders_and_executes():
    skill = _make_code_skill("echo {query}")
    result = execute_code_skill(skill, {"query": "hello"}, _executor_fn)
    assert "echo hello" in result


def test_code_skill_partial_args():
    skill = _make_code_skill("echo {a} {b}")
    result = execute_code_skill(skill, {"a": "foo"}, _executor_fn)
    assert "foo" in result
    assert "{b}" in result  # unreplaced placeholder stays


def test_code_skill_blocks_unsafe():
    skill = _make_code_skill("rm -rf {query}")
    result = execute_code_skill(skill, {"query": "/tmp"}, _executor_fn)
    assert result.startswith("[BLOCKED]")


def test_code_skill_executor_exception():
    def bad_executor(cmd: str, timeout: int) -> str:
        raise RuntimeError("sandbox error")

    skill = _make_code_skill("ls {query}")
    result = execute_code_skill(skill, {"query": "."}, bad_executor)
    assert result.startswith("[ERROR]")


def test_code_skill_timeout_passed():
    received = {}

    def recording_executor(cmd: str, timeout: int) -> str:
        received["timeout"] = timeout
        return "ok"

    skill = _make_code_skill("ls")
    execute_code_skill(skill, {}, recording_executor, timeout=42)
    assert received["timeout"] == 42


# ---------------------------------------------------------------------------
# execute_skill dispatch
# ---------------------------------------------------------------------------


def test_execute_skill_dispatches_code():
    skill = _make_code_skill("echo {query}")
    result = execute_skill(None, skill, "hello", executor_fn=_executor_fn)
    assert "echo hello" in result


def test_execute_skill_dispatches_prompt():
    model = MagicMock()
    model.model_name = "Qwen/Qwen2.5-7B-Instruct"
    model.generate.return_value = "result text"

    skill = _make_prompt_skill()

    with patch("cairn.agent.skill_executor.count_tokens", return_value=list(range(5))):
        result = execute_skill(model, skill, "my query")

    assert result == "result text"
    model.generate.assert_called_once()


def test_execute_skill_code_falls_back_to_prompt_without_executor():
    """Code skill without executor_fn → prompt execution."""
    model = MagicMock()
    model.model_name = "Qwen/Qwen2.5-7B-Instruct"
    model.generate.return_value = "prompt fallback"

    skill = _make_code_skill("echo {query}")

    with patch("cairn.agent.skill_executor.count_tokens", return_value=list(range(5))):
        result = execute_skill(model, skill, "test")

    assert result == "prompt fallback"
    model.generate.assert_called_once()
