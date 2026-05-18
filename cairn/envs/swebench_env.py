"""SWE-bench Lite environment with Docker harness (Phase 5).

Each instance is a GitHub issue + repository snapshot. The agent interacts via:
  bash <command>       — run a shell command in the docker sandbox
  read_file <path>     — read a file
  write_file <path> <content>  — write/overwrite a file
  run_tests [<filter>] — run the repository test suite

Observation dict:
  {"text": str, "file_tree": str, "shell_output": str,
   "admissible_actions": list[str], "task_id": str, "done": bool}

Reward: 1.0 if all required test changes pass, else 0.0 (binary, per SWE-bench).
"""

from __future__ import annotations

import shlex
import subprocess
from typing import Any

_DOCKER_IMAGE = "swebench/sweb.eval.x86_64.cairn:latest"
_DEFAULT_WORKDIR = "/testbed"
_OBS_TRUNCATE = 3000   # chars — docker output can be huge

# Admissible action templates shown to the agent (tuple prevents accidental mutation)
_ADMISSIBLE: tuple[str, ...] = (
    "bash <command>",
    "read_file <path>",
    "write_file <path> <content>",
    "run_tests",
)


def _truncate(text: str, limit: int = _OBS_TRUNCATE) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n...[{len(text) - limit} chars truncated]...\n" + text[-half:]


class SwebenchEnv:
    """ALFWorld-compatible env wrapping SWE-bench Lite Docker instances.

    Usage::

        env = SwebenchEnv()
        obs = env.reset("django__django-11099")
        obs, reward, done, info = env.step("bash git log --oneline -5")
    """

    def __init__(
        self,
        *,
        image: str = _DOCKER_IMAGE,
        workdir: str = _DEFAULT_WORKDIR,
        timeout: int = 120,
    ) -> None:
        self._image = image
        self._workdir = workdir
        self._timeout = timeout
        self._container_id: str | None = None
        self._task_id: str | None = None
        self._done = False

    # ------------------------------------------------------------------
    # Public interface (mirrors AlfworldEnv)
    # ------------------------------------------------------------------

    def reset(self, task_id: str) -> dict[str, Any]:
        """Spin up a fresh Docker container for *task_id* and return initial obs."""
        self._stop_container()
        self._task_id = task_id
        self._done = False

        container_id = self._start_container(task_id)
        self._container_id = container_id

        file_tree = self._run_in_container("find /testbed -maxdepth 3 -type f | head -60")
        issue_text = self._run_in_container(
            "cat /testbed/.swe_issue 2>/dev/null || echo '(no issue file)'"
        )
        obs_text = f"Task: {task_id}\nIssue:\n{issue_text}\n"
        return self._make_obs(obs_text, file_tree, "")

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict]:
        """Execute *action* string and return (obs, reward, done, info)."""
        if self._done:
            return self._make_obs("Episode already done.", "", ""), 0.0, True, {}
        if self._container_id is None:
            raise RuntimeError("Call reset() before step()")

        verb, *rest = action.strip().split(None, 1)
        arg = rest[0] if rest else ""

        shell_out = ""
        if verb == "bash":
            shell_out = self._run_in_container(arg)
        elif verb == "read_file":
            shell_out = self._run_in_container(f"cat {shlex.quote(arg)}")
        elif verb == "write_file":
            # write_file <path> <content> — content is everything after the path
            parts = arg.split(None, 1)
            if len(parts) < 2:
                shell_out = "[ERROR] write_file requires <path> and <content>"
            else:
                path, content = parts
                escaped = content.replace("'", "'\\''")
                shell_out = self._run_in_container(
                    f"mkdir -p $(dirname {shlex.quote(path)}) && "
                    f"printf '%s' '{escaped}' > {shlex.quote(path)} && echo '[OK]'"
                )
        elif verb == "run_tests":
            cmd = f"cd /testbed && python -m pytest {arg} --tb=short -q 2>&1 | tail -50" if arg else \
                  "cd /testbed && python -m pytest --tb=short -q 2>&1 | tail -50"
            shell_out = self._run_in_container(cmd)
        else:
            shell_out = f"[ERROR] Unknown action verb: {verb!r}. Use: bash, read_file, write_file, run_tests"

        reward, done = self._check_done(verb, shell_out)
        self._done = done
        file_tree = self._run_in_container("find /testbed -maxdepth 3 -name '*.py' | head -40") if done else ""
        obs = self._make_obs("", file_tree, shell_out)
        return obs, reward, done, {"action": action}

    def close(self) -> None:
        self._stop_container()

    @staticmethod
    def all_task_ids(split: str = "test") -> list[str]:
        """Return SWE-bench Lite instance IDs for *split*."""
        try:
            from datasets import load_dataset  # type: ignore[import-untyped]

            ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=split)
            return [row["instance_id"] for row in ds]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _start_container(self, task_id: str) -> str:
        """Launch a detached docker container pre-configured for *task_id*."""
        cmd = [
            "docker", "run", "-d",
            "--rm",
            "-e", f"TASK_ID={task_id}",
            "-w", self._workdir,
            self._image,
            "tail", "-f", "/dev/null",   # keep container alive
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"docker run failed: {result.stderr.strip()}")
        return result.stdout.strip()

    def _run_in_container(self, cmd: str) -> str:
        if not self._container_id:
            return "[ERROR] No container"
        exec_cmd = ["docker", "exec", self._container_id, "bash", "-c", cmd]
        try:
            result = subprocess.run(
                exec_cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
            out = result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            out = f"[TIMEOUT] Command timed out after {self._timeout}s"
        return _truncate(out)

    def _stop_container(self) -> None:
        if self._container_id:
            subprocess.run(
                ["docker", "stop", self._container_id],
                capture_output=True,
                timeout=30,
            )
            self._container_id = None

    def _check_done(self, verb: str, shell_out: str) -> tuple[float, bool]:
        """Binary reward: only run_tests success terminates an episode.
        Other actions cannot trigger done, keeping the agent responsible for
        explicitly running tests before finishing."""
        if verb == "run_tests":
            lower = shell_out.lower()
            if "passed" in lower and "failed" not in lower and "error" not in lower:
                return 1.0, True
        return 0.0, False

    def _make_obs(self, text: str, file_tree: str, shell_output: str) -> dict[str, Any]:
        # shell_output already truncated by _run_in_container; no second pass needed
        return {
            "text": text,
            "file_tree": file_tree,
            "shell_output": shell_output,
            "admissible_actions": _ADMISSIBLE,
            "task_id": self._task_id or "",
            "done": self._done,
        }


# ---------------------------------------------------------------------------
# Mock environment (no Docker, for tests)
# ---------------------------------------------------------------------------


class MockSwebenchEnv:
    """Deterministic mock for unit tests — no Docker required."""

    def __init__(self, *, n_steps_to_done: int = 3) -> None:
        self._n_steps = n_steps_to_done
        self._step_count = 0
        self._task_id: str | None = None
        self._done = False

    def reset(self, task_id: str) -> dict[str, Any]:
        self._task_id = task_id
        self._step_count = 0
        self._done = False
        return self._make_obs(
            f"Mock task: {task_id}",
            "/testbed/repo/__init__.py\n/testbed/repo/bug.py",
            "",
        )

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict]:
        if self._done:
            return self._make_obs("", "", ""), 0.0, True, {}
        self._step_count += 1
        done = self._step_count >= self._n_steps
        reward = 1.0 if done else 0.0
        self._done = done
        return self._make_obs("", "", f"step {self._step_count} output"), reward, done, {"action": action}

    def close(self) -> None:
        pass

    @staticmethod
    def all_task_ids(split: str = "test") -> list[str]:
        return [f"mock_task_{i}" for i in range(10)]

    def _make_obs(self, text: str, file_tree: str, shell_output: str) -> dict[str, Any]:
        return {
            "text": text or f"Mock task: {self._task_id} step {self._step_count}",
            "file_tree": file_tree,
            "shell_output": shell_output,
            "admissible_actions": list(_ADMISSIBLE),
            "task_id": self._task_id or "",
            "done": self._done,
        }
