"""Skill library governance: deduplication, dormancy marking, and snapshots.

Call ``govern(store)`` every N training steps to keep the skill library
compact and high-quality.

Deduplication logic:
  Skills are sorted by success rate (best first).  Greedy clustering: a skill
  is archived if its embedding cosine-similarity to any existing cluster
  representative is ≥ threshold.  The representative is always the higher-
  success-rate skill (established by sort order).

Dormancy logic:
  A skill is marked dormant if it has not been used in > ``days`` days AND
  has fewer than ``min_calls`` total calls.  Dormant skills stay in the store
  (can be explicitly retrieved) but are excluded from the automatic skill_index
  injected into prompts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cairn.agent.skills import SkillStore

_COSINE_THRESHOLD_DEFAULT = 0.85
_DORMANT_DAYS_DEFAULT = 7
_DORMANT_MIN_CALLS_DEFAULT = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return 0.0 if denom == 0 else float(np.dot(va, vb) / denom)


def _success_rate(skill) -> float:
    return skill.n_success / skill.n_calls if skill.n_calls else 0.0


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def deduplicate(
    store: SkillStore,
    threshold: float = _COSINE_THRESHOLD_DEFAULT,
) -> dict:
    """Archive duplicate skills, keeping the highest-success-rate representative.

    Returns a summary dict with ``n_archived``, ``n_clusters``, ``archived_names``.
    """
    # Only consider non-archived skills (dormant skills can still be deduplicated)
    skills = store._all(include_archived=False, include_dormant=True)
    skills_with_emb = [s for s in skills if s.embedding]

    if len(skills_with_emb) < 2:
        return {
            "n_archived": 0,
            "n_clusters": len(skills_with_emb),
            "archived_names": [],
        }

    # Sort best-first so cluster representatives are the highest-quality skills
    skills_sorted = sorted(skills_with_emb, key=_success_rate, reverse=True)

    representatives: list = []
    to_archive: list[str] = []

    for skill in skills_sorted:
        merged = False
        for rep in representatives:
            if _cosine(skill.embedding, rep.embedding) >= threshold:
                to_archive.append(skill.name)
                merged = True
                break
        if not merged:
            representatives.append(skill)

    for name in to_archive:
        store.set_archived(name, True)

    return {
        "n_archived": len(to_archive),
        "n_clusters": len(representatives),
        "archived_names": to_archive,
    }


# ---------------------------------------------------------------------------
# Dormancy marking
# ---------------------------------------------------------------------------


def mark_dormant(
    store: SkillStore,
    days: int = _DORMANT_DAYS_DEFAULT,
    min_calls: int = _DORMANT_MIN_CALLS_DEFAULT,
) -> dict:
    """Mark stale, low-usage skills as dormant.

    A skill becomes dormant when:
    - It has not been used (or created) in more than ``days`` days, AND
    - Its total call count is below ``min_calls``.

    Returns a summary dict with ``n_newly_dormant`` and ``dormant_names``.
    """
    now = time.time()
    cutoff_secs = days * 86400

    # Work on active (non-archived, non-dormant) skills
    skills = store._all(include_archived=False, include_dormant=False)

    newly_dormant: list[str] = []
    for skill in skills:
        reference_time = skill.last_used if skill.last_used > 0 else skill.created_at
        age = now - reference_time
        if age > cutoff_secs and skill.n_calls < min_calls:
            store.set_dormant(skill.name, True)
            newly_dormant.append(skill.name)

    return {
        "n_newly_dormant": len(newly_dormant),
        "dormant_names": newly_dormant,
    }


# ---------------------------------------------------------------------------
# Combined governance pass
# ---------------------------------------------------------------------------


def govern(
    store: SkillStore,
    *,
    dedup_threshold: float = _COSINE_THRESHOLD_DEFAULT,
    dormant_days: int = _DORMANT_DAYS_DEFAULT,
    dormant_min_calls: int = _DORMANT_MIN_CALLS_DEFAULT,
) -> dict:
    """Run a full governance pass: deduplication then dormancy marking.

    Returns a combined summary dict.
    """
    dedup_result = deduplicate(store, threshold=dedup_threshold)
    dormant_result = mark_dormant(store, days=dormant_days, min_calls=dormant_min_calls)

    n_active = store.count(include_archived=False, include_dormant=False)
    n_total = store.count(include_archived=True, include_dormant=True)

    return {
        "n_active": n_active,
        "n_total": n_total,
        **{f"dedup_{k}": v for k, v in dedup_result.items()},
        **{f"dormant_{k}": v for k, v in dormant_result.items()},
    }


# ---------------------------------------------------------------------------
# Long-term memory snapshot
# ---------------------------------------------------------------------------


def snapshot_dormant(
    store: SkillStore,
    snapshot_path: str | Path,
) -> dict:
    """Save all dormant skills to a JSON snapshot file for transfer/inspection.

    Returns a summary dict with ``n_snapshotted`` and the output path.
    """
    dormant_skills = store._all(include_archived=False, include_dormant=True)
    dormant_skills = [s for s in dormant_skills if s.dormant]

    snapshot_path = Path(snapshot_path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)

    records = [json.loads(s.model_dump_json()) for s in dormant_skills]
    snapshot_path.write_text(json.dumps(records, indent=2))

    return {
        "n_snapshotted": len(records),
        "snapshot_path": str(snapshot_path),
    }
