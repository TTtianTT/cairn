"""Window slicer: converts raw teacher episode JSONL into training samples.

Each valid generation step in a teacher episode becomes one training sample:
    {"prompt": str, "completion": str,
     "metadata": {window_id, episode_id, outcome, task_id,
                  has_memory_rewrite, has_skill_write}}

Weights for WeightedRandomSampler:
    memory_rewrite step  -> weight 2
    skill_write step     -> weight 3
    plain action step    -> weight 1
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

# ---------------------------------------------------------------------------
# Sample weight constants
# ---------------------------------------------------------------------------

WEIGHT_DEFAULT = 1
WEIGHT_MEMORY_REWRITE = 2
WEIGHT_SKILL_WRITE = 3


def _sample_weight(step: dict) -> int:
    """Return sampling weight for a single step dict."""
    if step.get("has_skill_write"):
        return WEIGHT_SKILL_WRITE
    if step.get("has_memory_rewrite"):
        return WEIGHT_MEMORY_REWRITE
    return WEIGHT_DEFAULT


# ---------------------------------------------------------------------------
# Core slicing logic
# ---------------------------------------------------------------------------


def iter_samples(episode_jsonl: Path) -> Iterator[dict]:
    """Yield training samples from a single episode JSONL file.

    Only steps with ``is_valid=True`` are yielded.  Augmented steps
    (``step["augmentation"]`` present) are treated identically to original
    steps — the augmentation type is preserved in metadata.
    """
    with open(episode_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            step = json.loads(line)
            if not step.get("is_valid", False):
                continue
            yield {
                "prompt": step["prompt"],
                "completion": step["completion"],
                "metadata": {
                    "window_id": step.get("window_id", 0),
                    "episode_id": step["episode_id"],
                    "outcome": step["outcome"],
                    "task_id": step["task_id"],
                    "has_memory_rewrite": bool(step.get("has_memory_rewrite", False)),
                    "has_skill_write": bool(step.get("has_skill_write", False)),
                    "augmentation": step.get("augmentation", None),
                },
                "weight": _sample_weight(step),
            }


def slice_directory(
    episode_dir: str | Path,
    *,
    min_outcome: int = 0,
    augmented: bool = True,
) -> list[dict]:
    """Read all ``ep_*.jsonl`` files in *episode_dir* and return a flat sample list.

    Parameters
    ----------
    episode_dir:
        Directory written by ``collect_trajectories``.
    min_outcome:
        If 1, only include steps from successful episodes (outcome==1).
        Default 0 keeps all steps.
    augmented:
        If False, skip steps that have an ``augmentation`` key in metadata.
    """
    episode_dir = Path(episode_dir)
    samples: list[dict] = []
    for jsonl_path in sorted(episode_dir.glob("ep_*.jsonl")):
        for sample in iter_samples(jsonl_path):
            if min_outcome and sample["metadata"]["outcome"] < min_outcome:
                continue
            if not augmented and sample["metadata"]["augmentation"] is not None:
                continue
            samples.append(sample)
    return samples


def slice_to_file(
    episode_dir: str | Path,
    out_path: str | Path,
    *,
    min_outcome: int = 0,
    augmented: bool = True,
) -> dict:
    """Slice *episode_dir* and write samples to *out_path* (one JSON per line).

    Returns a summary dict with ``n_samples``, ``n_memory_rewrite``,
    ``n_skill_write``, ``n_plain``, ``n_augmented``.
    """
    samples = slice_directory(episode_dir, min_outcome=min_outcome, augmented=augmented)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    n_memory = sum(1 for s in samples if s["metadata"]["has_memory_rewrite"])
    n_skill = sum(1 for s in samples if s["metadata"]["has_skill_write"])
    n_aug = sum(1 for s in samples if s["metadata"]["augmentation"] is not None)

    return {
        "n_samples": len(samples),
        "n_memory_rewrite": n_memory,
        "n_skill_write": n_skill,
        "n_plain": len(samples) - n_memory - n_skill,
        "n_augmented": n_aug,
    }


def load_samples(jsonl_path: str | Path) -> list[dict]:
    """Load a sliced sample file written by ``slice_to_file``."""
    samples = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def get_weights(samples: list[dict]) -> list[int]:
    """Return a parallel list of integer sampling weights for *samples*."""
    return [s.get("weight", WEIGHT_DEFAULT) for s in samples]
