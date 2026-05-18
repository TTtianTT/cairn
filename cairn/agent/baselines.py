from __future__ import annotations

import random
from typing import TYPE_CHECKING

from cairn.agent import parser as _parser
from cairn.agent import prompts as _prompts
from cairn.agent.actions import align_action
from cairn.agent.prompts import HistoryRecord
from cairn.agent.window import EpisodeResult
from cairn.utils.tokenizer import count_tokens

if TYPE_CHECKING:
    from cairn.utils.model import ModelWrapper

_NAIVE_TRIGGER = 3400


class NaiveTruncationAgent:
    """No memory, no skills. On overflow, drop the oldest history record."""

    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_steps: int = 50,
        rewrite_trigger: int = _NAIVE_TRIGGER,
    ) -> None:
        self._model = model
        self._max_steps = max_steps
        self._rewrite_trigger = rewrite_trigger

    def run_episode(self, env, task_id: str | None = None) -> EpisodeResult:
        obs = env.reset(task_id)
        history: list[HistoryRecord] = []
        step = 0
        done = False
        reward = 0.0
        n_parse_failures = 0
        total_tokens = 0

        while not done and step < self._max_steps:
            prompt = _prompts.build_prompt("", [], history, obs)

            # Naive truncation: drop oldest record until within budget
            while (
                len(count_tokens(prompt, self._model.model_name)) > self._rewrite_trigger
                and history
            ):
                history.pop(0)
                prompt = _prompts.build_prompt("", [], history, obs)

            total_tokens += len(count_tokens(prompt, self._model.model_name))

            action_str: str | None = None
            try:
                out, n_attempts = _parser.parse_with_retry(
                    self._model, prompt, max_retries=1
                )
                if n_attempts > 1:
                    n_parse_failures += 1
                if out.action:
                    action_str = out.action.content
            except _parser.ParseError:
                n_parse_failures += 1

            admissible = obs.get("admissible_actions", [])
            if action_str is None:
                action_str = random.choice(admissible) if admissible else "look"

            aligned, _ = align_action(action_str, admissible)
            final_action = aligned if aligned is not None else (admissible[0] if admissible else "look")

            obs, reward, done, _ = env.step(final_action)
            step += 1
            history.append(HistoryRecord(obs_text=obs["text"], action=final_action, step=step))

        return EpisodeResult(
            reward=float(reward),
            n_steps=step,
            n_rewrites=0,
            n_parse_failures=n_parse_failures,
            n_skill_writes=0,
            n_skill_calls=0,
            tokens_used=total_tokens,
            task_id=obs.get("task_id", ""),
        )


class WideContextAgent:
    """No memory, no skills. Uses full history up to 32K context."""

    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_steps: int = 50,
    ) -> None:
        self._model = model
        self._max_steps = max_steps

    def run_episode(self, env, task_id: str | None = None) -> EpisodeResult:
        obs = env.reset(task_id)
        history: list[HistoryRecord] = []
        step = 0
        done = False
        reward = 0.0
        n_parse_failures = 0
        total_tokens = 0

        while not done and step < self._max_steps:
            prompt = _prompts.build_prompt("", [], history, obs)
            total_tokens += len(count_tokens(prompt, self._model.model_name))

            action_str: str | None = None
            try:
                out, n_attempts = _parser.parse_with_retry(
                    self._model, prompt, max_retries=1
                )
                if n_attempts > 1:
                    n_parse_failures += 1
                if out.action:
                    action_str = out.action.content
            except _parser.ParseError:
                n_parse_failures += 1

            admissible = obs.get("admissible_actions", [])
            if action_str is None:
                action_str = random.choice(admissible) if admissible else "look"

            aligned, _ = align_action(action_str, admissible)
            final_action = aligned if aligned is not None else (admissible[0] if admissible else "look")

            obs, reward, done, _ = env.step(final_action)
            step += 1
            history.append(HistoryRecord(obs_text=obs["text"], action=final_action, step=step))

        return EpisodeResult(
            reward=float(reward),
            n_steps=step,
            n_rewrites=0,
            n_parse_failures=n_parse_failures,
            n_skill_writes=0,
            n_skill_calls=0,
            tokens_used=total_tokens,
            task_id=obs.get("task_id", ""),
        )
