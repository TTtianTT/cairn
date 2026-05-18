"""Tests for cairn.utils.logger."""

from __future__ import annotations

import pytest


@pytest.fixture
def logger(tmp_path):
    from cairn.utils.logger import TrajectoryLogger

    return TrajectoryLogger("run0", "ep0", root=str(tmp_path))


def test_log_and_reload(tmp_path):
    from cairn.utils.logger import TrajectoryLogger, load_traj

    lg = TrajectoryLogger("r1", "e1", root=str(tmp_path))
    r = lg.log("obs", "You are in a kitchen.", step=0, window_id=0)
    lg.log("action", "go north", step=0, window_id=0)
    lg.close()

    records = load_traj("r1", "e1", root=str(tmp_path))
    assert len(records) == 2
    assert records[0].role == "obs"
    assert records[1].role == "action"
    assert records[0].n_tokens == r.n_tokens


def test_n_tokens_accuracy(logger):
    from cairn.utils.tokenizer import count_tokens

    text = "Hello world, this is a test."
    record = logger.log("thought", text, step=0, window_id=0)
    expected = len(count_tokens(text))
    assert record.n_tokens == expected
    assert len(record.tokens) == expected


def test_stats_correctness(tmp_path):
    from cairn.utils.logger import TrajectoryLogger, traj_stats

    lg = TrajectoryLogger("r2", "e2", root=str(tmp_path))
    lg.log("obs", "obs text", step=0, window_id=0)
    lg.log("action", "go north", step=0, window_id=0)
    lg.log("obs", "more obs", step=1, window_id=0)
    lg.close()

    stats = traj_stats("r2", "e2", root=str(tmp_path))
    assert stats["n_records"] == 3
    assert stats["n_steps"] == 2
    assert stats["n_tokens_total"] == sum(
        v for v in stats["role_breakdown"].values()
    )
    assert stats["role_breakdown"]["obs"] > 0
    assert stats["role_breakdown"]["action"] > 0


def test_meta_json_written(tmp_path):
    import json
    from pathlib import Path

    from cairn.utils.logger import TrajectoryLogger

    lg = TrajectoryLogger("r3", "e3", root=str(tmp_path))
    lg.log("obs", "hello", step=0, window_id=0)
    lg.close()

    meta_path = Path(str(tmp_path)) / "r3" / "trajs" / "e3.meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert "n_tokens_total" in meta
    assert "role_breakdown" in meta


def test_records_property(logger):
    logger.log("obs", "first", step=0, window_id=0)
    logger.log("thought", "thinking", step=0, window_id=0)
    assert len(logger.records) == 2
