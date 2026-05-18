"""Memory quality probe — evaluation only, not a training signal.

Measures information retention in the compressed memory string M:
  1. Construct a *sparse* prompt: task description + M + current obs.
  2. Construct a *full* prompt: task description + M + complete history + obs.
  3. Ask both "what should the agent do next?" and generate short answers.
  4. Compute embedding cosine similarity between the two answers.

  retention_rate = cos_sim(embed(answer_sparse), embed(answer_full))

A rate ≥ 0.70 means M preserves most of the information in the raw history.

Usage::

    probe = MemoryProbe(model)
    rate = probe.measure(memory, history, task_description, obs)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass


_PROBE_QUESTION = (
    "Based on the context above, what specific action should the agent take next, "
    "and why? Answer in 1-2 sentences."
)

_SPARSE_TEMPLATE = """\
Task: {task_description}

Memory (compressed summary):
{memory}

Current observation:
{obs_text}

Admissible actions: {admissible}

{question}"""

_FULL_TEMPLATE = """\
Task: {task_description}

Memory (compressed summary):
{memory}

Episode history:
{history_text}

Current observation:
{obs_text}

Admissible actions: {admissible}

{question}"""


def _format_history(history: list[Any]) -> str:
    lines = []
    for rec in history:
        obs = getattr(rec, "obs_text", str(rec))
        action = getattr(rec, "action", "")
        step = getattr(rec, "step", "")
        lines.append(f"  Step {step}: obs={obs!r}  action={action!r}")
    return "\n".join(lines) if lines else "(no history)"


def _embed_sentence(text: str) -> list[float]:
    from cairn.agent.skills import _embed_model

    vec = _embed_model().encode(text, normalize_embeddings=True)
    return vec.tolist()


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return 0.0 if denom == 0 else float(np.dot(va, vb) / denom)


# ---------------------------------------------------------------------------
# Standalone function
# ---------------------------------------------------------------------------


def probe_memory_retention(
    model: Any,
    memory: str,
    history: list[Any],
    task_description: str,
    obs: dict,
    *,
    max_answer_tokens: int = 128,
) -> float:
    """Return information retention rate for *memory* in [0, 1].

    ``model`` must implement ``generate(prompt, max_new_tokens, stop) -> str``.
    ``history`` is a list of ``HistoryRecord``-like objects.
    ``obs`` is the current observation dict (keys: ``text``, ``admissible_actions``).
    """
    obs_text = obs.get("text", "")
    admissible = ", ".join(obs.get("admissible_actions", [])[:5])

    sparse_prompt = _SPARSE_TEMPLATE.format(
        task_description=task_description,
        memory=memory or "(empty)",
        obs_text=obs_text,
        admissible=admissible,
        question=_PROBE_QUESTION,
    )
    full_prompt = _FULL_TEMPLATE.format(
        task_description=task_description,
        memory=memory or "(empty)",
        history_text=_format_history(history),
        obs_text=obs_text,
        admissible=admissible,
        question=_PROBE_QUESTION,
    )

    answer_sparse = model.generate(sparse_prompt, max_new_tokens=max_answer_tokens, stop=None)
    answer_full = model.generate(full_prompt, max_new_tokens=max_answer_tokens, stop=None)

    if not answer_sparse.strip() or not answer_full.strip():
        return 0.0

    e_sparse = _embed_sentence(answer_sparse)
    e_full = _embed_sentence(answer_full)
    return _cosine(e_sparse, e_full)


# ---------------------------------------------------------------------------
# Stateful probe (for use during eval episodes)
# ---------------------------------------------------------------------------


@dataclass
class ProbeRecord:
    step: int
    retention_rate: float
    memory_len_tokens: int
    history_len: int


class MemoryProbe:
    """Records mid-episode memory quality probes across an evaluation run."""

    def __init__(
        self,
        model: Any,
        task_description: str = "",
        *,
        probe_every_n_steps: int = 5,
        max_answer_tokens: int = 128,
    ) -> None:
        self._model = model
        self._task_description = task_description
        self._probe_every = probe_every_n_steps
        self._max_tokens = max_answer_tokens
        self.records: list[ProbeRecord] = field(default_factory=list)  # type: ignore[assignment]
        self.records = []

    def maybe_probe(
        self,
        step: int,
        memory: str,
        history: list[Any],
        obs: dict,
    ) -> float | None:
        """Run probe if ``step`` is a probe step; else return None."""
        if step % self._probe_every != 0:
            return None
        rate = probe_memory_retention(
            self._model,
            memory,
            history,
            self._task_description,
            obs,
            max_answer_tokens=self._max_tokens,
        )
        from cairn.utils.tokenizer import count_tokens

        mem_toks = len(count_tokens(memory, getattr(self._model, "model_name", None)))
        self.records.append(
            ProbeRecord(
                step=step,
                retention_rate=rate,
                memory_len_tokens=mem_toks,
                history_len=len(history),
            )
        )
        return rate

    def mean_retention(self) -> float:
        if not self.records:
            return 0.0
        return sum(r.retention_rate for r in self.records) / len(self.records)

    def summary(self) -> dict:
        if not self.records:
            return {"mean_retention": 0.0, "n_probes": 0}
        return {
            "mean_retention": self.mean_retention(),
            "n_probes": len(self.records),
            "min_retention": min(r.retention_rate for r in self.records),
            "max_retention": max(r.retention_rate for r in self.records),
            "mean_memory_len_tokens": sum(r.memory_len_tokens for r in self.records) / len(self.records),
        }
