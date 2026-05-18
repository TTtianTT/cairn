"""Tests for cairn.data.slicer."""

from __future__ import annotations

import json
from pathlib import Path

from cairn.data.slicer import (
    WEIGHT_DEFAULT,
    WEIGHT_MEMORY_REWRITE,
    WEIGHT_SKILL_WRITE,
    get_weights,
    iter_samples,
    load_samples,
    slice_directory,
    slice_to_file,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_episode(tmp_path: Path, steps: list[dict], meta: dict | None = None) -> Path:
    ep_id = "aabbccdd-0000-0000-0000-000000000001"
    jsonl = tmp_path / f"ep_{ep_id}.jsonl"
    with open(jsonl, "w") as f:
        for s in steps:
            s.setdefault("episode_id", ep_id)
            s.setdefault("task_id", "task_001")
            s.setdefault("window_id", 0)
            s.setdefault("outcome", 1)
            f.write(json.dumps(s) + "\n")
    if meta is not None:
        (tmp_path / f"ep_{ep_id}.meta.json").write_text(json.dumps(meta))
    return jsonl


def _valid_step(**kwargs) -> dict:
    base = {
        "prompt": "some prompt",
        "completion": "<json>{}</json>",
        "is_valid": True,
        "has_memory_rewrite": False,
        "has_skill_write": False,
    }
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# iter_samples
# ---------------------------------------------------------------------------


def test_iter_samples_yields_valid_only(tmp_path):
    steps = [
        _valid_step(is_valid=True),
        _valid_step(is_valid=False),
        _valid_step(is_valid=True),
    ]
    jsonl = _write_episode(tmp_path, steps)
    samples = list(iter_samples(jsonl))
    assert len(samples) == 2


def test_iter_samples_includes_required_keys(tmp_path):
    steps = [_valid_step(is_valid=True)]
    jsonl = _write_episode(tmp_path, steps)
    sample = next(iter_samples(jsonl))
    assert "prompt" in sample
    assert "completion" in sample
    assert "metadata" in sample
    assert "weight" in sample
    meta = sample["metadata"]
    for key in ("window_id", "episode_id", "outcome", "task_id",
                 "has_memory_rewrite", "has_skill_write"):
        assert key in meta, f"Missing metadata key: {key}"


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def test_weight_plain_action(tmp_path):
    jsonl = _write_episode(tmp_path, [_valid_step(is_valid=True)])
    sample = next(iter_samples(jsonl))
    assert sample["weight"] == WEIGHT_DEFAULT


def test_weight_memory_rewrite(tmp_path):
    jsonl = _write_episode(tmp_path, [_valid_step(is_valid=True, has_memory_rewrite=True)])
    sample = next(iter_samples(jsonl))
    assert sample["weight"] == WEIGHT_MEMORY_REWRITE


def test_weight_skill_write(tmp_path):
    jsonl = _write_episode(tmp_path, [_valid_step(is_valid=True, has_skill_write=True)])
    sample = next(iter_samples(jsonl))
    assert sample["weight"] == WEIGHT_SKILL_WRITE


def test_skill_write_beats_memory_rewrite(tmp_path):
    """skill_write takes priority over memory_rewrite in weight assignment."""
    jsonl = _write_episode(
        tmp_path,
        [_valid_step(is_valid=True, has_memory_rewrite=True, has_skill_write=True)],
    )
    sample = next(iter_samples(jsonl))
    assert sample["weight"] == WEIGHT_SKILL_WRITE


# ---------------------------------------------------------------------------
# slice_directory / min_outcome
# ---------------------------------------------------------------------------


def test_slice_directory_all_outcomes(tmp_path):
    success_step = _valid_step(is_valid=True, outcome=1)
    fail_step = _valid_step(is_valid=True, outcome=0)
    _write_episode(tmp_path, [success_step, fail_step])
    samples = slice_directory(tmp_path, min_outcome=0)
    assert len(samples) == 2


def test_slice_directory_success_only(tmp_path):
    success_step = _valid_step(is_valid=True, outcome=1)
    fail_step = _valid_step(is_valid=True, outcome=0)
    _write_episode(tmp_path, [success_step, fail_step])
    samples = slice_directory(tmp_path, min_outcome=1)
    # Both steps belong to the same episode; outcome is episode-level
    # so all steps in a success episode pass the filter
    assert all(s["metadata"]["outcome"] >= 1 for s in samples)


def test_slice_directory_no_augmented(tmp_path):
    steps = [
        _valid_step(is_valid=True),
        _valid_step(is_valid=True, augmentation="memory_variant"),
    ]
    # augmentation key: iter_samples preserves it in metadata
    steps[1]["augmentation"] = "memory_variant"
    _write_episode(tmp_path, steps)
    samples = slice_directory(tmp_path, augmented=False)
    assert all(s["metadata"]["augmentation"] is None for s in samples)


# ---------------------------------------------------------------------------
# slice_to_file / load_samples / get_weights
# ---------------------------------------------------------------------------


def test_slice_to_file_writes_jsonl(tmp_path):
    _write_episode(tmp_path, [_valid_step(is_valid=True), _valid_step(is_valid=True)])
    out = tmp_path / "out.jsonl"
    summary = slice_to_file(tmp_path, out)
    assert out.exists()
    assert summary["n_samples"] == 2


def test_slice_to_file_summary_counts(tmp_path):
    steps = [
        _valid_step(is_valid=True),
        _valid_step(is_valid=True, has_memory_rewrite=True),
        _valid_step(is_valid=True, has_skill_write=True),
    ]
    _write_episode(tmp_path, steps)
    out = tmp_path / "out.jsonl"
    summary = slice_to_file(tmp_path, out)
    assert summary["n_memory_rewrite"] == 1
    assert summary["n_skill_write"] == 1
    assert summary["n_plain"] == 1


def test_load_samples_round_trips(tmp_path):
    _write_episode(tmp_path, [_valid_step(is_valid=True)])
    out = tmp_path / "out.jsonl"
    slice_to_file(tmp_path, out)
    samples = load_samples(out)
    assert len(samples) == 1
    assert "prompt" in samples[0]
    assert "completion" in samples[0]
    assert "metadata" in samples[0]


def test_get_weights_parallel_to_samples(tmp_path):
    steps = [
        _valid_step(is_valid=True),
        _valid_step(is_valid=True, has_memory_rewrite=True),
        _valid_step(is_valid=True, has_skill_write=True),
    ]
    _write_episode(tmp_path, steps)
    out = tmp_path / "out.jsonl"
    slice_to_file(tmp_path, out)
    samples = load_samples(out)
    weights = get_weights(samples)
    assert len(weights) == len(samples)
    assert set(weights) <= {WEIGHT_DEFAULT, WEIGHT_MEMORY_REWRITE, WEIGHT_SKILL_WRITE}
