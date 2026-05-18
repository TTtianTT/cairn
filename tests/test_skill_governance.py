"""Tests for skill governance: deduplication, dormancy, and snapshots."""

from __future__ import annotations

import json
import time
from pathlib import Path

from cairn.agent.skill_governance import (
    deduplicate,
    govern,
    mark_dormant,
    snapshot_dormant,
)
from cairn.agent.skills import Skill, SkillStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> SkillStore:
    return SkillStore(root=str(tmp_path / "skills"))


def _add_skill(store: SkillStore, name: str, embedding: list[float], **kwargs) -> Skill:
    skill = Skill(
        name=name,
        description=f"desc_{name}",
        body=f"body_{name}",
        embedding=embedding,
        **kwargs,
    )
    store._path(name).write_text(skill.model_dump_json(indent=2))
    return skill


def _unit_vec(dim: int, idx: int) -> list[float]:
    """Unit vector with a 1 at position idx (orthogonal basis)."""
    v = [0.0] * dim
    v[idx % dim] = 1.0
    return v


def _similar_vecs(dim: int = 8) -> tuple[list[float], list[float]]:
    """Two very similar vectors (cos_sim ≈ 0.999)."""
    base = [1.0] + [0.0] * (dim - 1)
    perturbed = [1.0] + [0.001] + [0.0] * (dim - 2)
    import numpy as np

    def norm(v):
        a = np.array(v, dtype=np.float32)
        return (a / np.linalg.norm(a)).tolist()

    return norm(base), norm(perturbed)


# ---------------------------------------------------------------------------
# deduplicate
# ---------------------------------------------------------------------------


def test_dedup_archives_near_duplicate(tmp_path):
    store = _make_store(tmp_path)
    v1, v2 = _similar_vecs()
    # v1 has better success rate → becomes representative
    _add_skill(store, "skill_a", v1, n_calls=5, n_success=5)
    _add_skill(store, "skill_b", v2, n_calls=2, n_success=1)

    result = deduplicate(store, threshold=0.85)

    assert result["n_archived"] == 1
    assert result["n_clusters"] == 1
    # skill_b should be archived (lower success rate)
    assert store.get("skill_b").archived is True
    assert store.get("skill_a").archived is False


def test_dedup_keeps_orthogonal_skills(tmp_path):
    store = _make_store(tmp_path)
    dim = 4
    for i in range(4):
        _add_skill(store, f"skill_{i}", _unit_vec(dim, i))

    result = deduplicate(store, threshold=0.85)

    assert result["n_archived"] == 0
    assert result["n_clusters"] == 4


def test_dedup_idempotent(tmp_path):
    store = _make_store(tmp_path)
    v1, v2 = _similar_vecs()
    _add_skill(store, "a", v1, n_calls=5, n_success=5)
    _add_skill(store, "b", v2, n_calls=1, n_success=0)

    r1 = deduplicate(store, threshold=0.85)
    r2 = deduplicate(store, threshold=0.85)

    assert r1["n_archived"] == 1
    # Second run: b is already archived, nothing new to archive
    assert r2["n_archived"] == 0


def test_dedup_single_skill_no_op(tmp_path):
    store = _make_store(tmp_path)
    _add_skill(store, "only_skill", _unit_vec(4, 0))
    result = deduplicate(store, threshold=0.85)
    assert result["n_archived"] == 0
    assert result["n_clusters"] == 1


# ---------------------------------------------------------------------------
# mark_dormant
# ---------------------------------------------------------------------------


def test_mark_dormant_stale_low_usage(tmp_path):
    store = _make_store(tmp_path)
    old_time = time.time() - 10 * 86400  # 10 days ago
    _add_skill(store, "stale_skill", _unit_vec(4, 0),
               created_at=old_time, last_used=old_time, n_calls=1)

    result = mark_dormant(store, days=7, min_calls=3)

    assert result["n_newly_dormant"] == 1
    assert store.get("stale_skill").dormant is True


def test_mark_dormant_recent_skill_stays_active(tmp_path):
    store = _make_store(tmp_path)
    _add_skill(store, "fresh_skill", _unit_vec(4, 0),
               last_used=time.time(), n_calls=1)

    result = mark_dormant(store, days=7, min_calls=3)

    assert result["n_newly_dormant"] == 0
    assert store.get("fresh_skill").dormant is False


def test_mark_dormant_high_usage_not_dormant(tmp_path):
    store = _make_store(tmp_path)
    old_time = time.time() - 10 * 86400
    _add_skill(store, "popular_old_skill", _unit_vec(4, 0),
               created_at=old_time, last_used=old_time, n_calls=10, n_success=8)

    result = mark_dormant(store, days=7, min_calls=3)

    assert result["n_newly_dormant"] == 0
    assert store.get("popular_old_skill").dormant is False


# ---------------------------------------------------------------------------
# govern
# ---------------------------------------------------------------------------


def test_govern_returns_combined_summary(tmp_path):
    store = _make_store(tmp_path)
    _add_skill(store, "active", _unit_vec(4, 0), n_calls=5, n_success=5)

    result = govern(store)

    assert "n_active" in result
    assert "n_total" in result
    assert "dedup_n_archived" in result
    assert "dormant_n_newly_dormant" in result


def test_govern_active_count(tmp_path):
    store = _make_store(tmp_path)
    for i in range(3):
        _add_skill(store, f"skill_{i}", _unit_vec(4, i))

    result = govern(store)
    assert result["n_active"] == 3


# ---------------------------------------------------------------------------
# snapshot_dormant
# ---------------------------------------------------------------------------


def test_snapshot_dormant_writes_json(tmp_path):
    store = _make_store(tmp_path)
    old_time = time.time() - 10 * 86400
    _add_skill(store, "old_skill", _unit_vec(4, 0),
               created_at=old_time, last_used=old_time, n_calls=0)

    # Mark it dormant first
    mark_dormant(store, days=7, min_calls=3)

    snap_path = tmp_path / "snapshot.json"
    result = snapshot_dormant(store, snap_path)

    assert snap_path.exists()
    data = json.loads(snap_path.read_text())
    assert isinstance(data, list)
    assert result["n_snapshotted"] == 1


def test_snapshot_empty_when_no_dormant(tmp_path):
    store = _make_store(tmp_path)
    _add_skill(store, "active_skill", _unit_vec(4, 0), last_used=time.time())

    snap_path = tmp_path / "snapshot.json"
    result = snapshot_dormant(store, snap_path)
    assert result["n_snapshotted"] == 0
    data = json.loads(snap_path.read_text())
    assert data == []


# ---------------------------------------------------------------------------
# search_hybrid
# ---------------------------------------------------------------------------


def test_search_hybrid_excludes_archived(tmp_path):
    from unittest.mock import patch

    store = _make_store(tmp_path)
    v = _unit_vec(4, 0)
    _add_skill(store, "active", v)
    _add_skill(store, "archived_skill", v, archived=True)

    with patch("cairn.agent.skills._embed", return_value=_unit_vec(4, 0)):
        results = store.search_hybrid("query", k_sim=5, k_success=3)
    names = [s.name for s in results]

    assert "active" in names
    assert "archived_skill" not in names


def test_search_hybrid_excludes_dormant(tmp_path):
    from unittest.mock import patch

    store = _make_store(tmp_path)
    _add_skill(store, "active", _unit_vec(4, 0))
    _add_skill(store, "dormant_skill", _unit_vec(4, 1), dormant=True)

    with patch("cairn.agent.skills._embed", return_value=_unit_vec(4, 0)):
        results = store.search_hybrid("query", k_sim=5, k_success=3)
    names = [s.name for s in results]

    assert "active" in names
    assert "dormant_skill" not in names


def test_search_hybrid_no_duplicates(tmp_path):
    from unittest.mock import patch

    store = _make_store(tmp_path)
    for i in range(6):
        _add_skill(store, f"skill_{i}", _unit_vec(8, i), n_calls=i, n_success=i)

    with patch("cairn.agent.skills._embed", return_value=_unit_vec(8, 0)):
        results = store.search_hybrid("query", k_sim=3, k_success=3)
    names = [s.name for s in results]
    assert len(names) == len(set(names))
