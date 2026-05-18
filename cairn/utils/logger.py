from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from cairn.utils.tokenizer import count_tokens

Role = Literal["obs", "memory", "skill", "thought", "action"]


class Record(BaseModel):
    step: int
    window_id: int
    role: Role
    text: str
    tokens: list[int]
    n_tokens: int
    ts: float


class TrajectoryLogger:
    def __init__(self, run_id: str, episode_id: str | int, root: str = "runs") -> None:
        self._path = Path(root) / run_id / "trajs" / f"{episode_id}.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[Record] = []
        self._run_id = run_id
        self._episode_id = str(episode_id)

    def log(
        self,
        role: Role,
        text: str,
        *,
        step: int,
        window_id: int = 0,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    ) -> Record:
        tokens = count_tokens(text, model_name)
        record = Record(
            step=step,
            window_id=window_id,
            role=role,
            text=text,
            tokens=tokens,
            n_tokens=len(tokens),
            ts=time.time(),
        )
        with open(self._path, "a") as fh:
            fh.write(record.model_dump_json() + "\n")
        self._records.append(record)
        return record

    def close(self) -> None:
        meta = {
            "run_id": self._run_id,
            "episode_id": self._episode_id,
            "n_steps": len({r.step for r in self._records}),
            "n_records": len(self._records),
            "n_tokens_total": sum(r.n_tokens for r in self._records),
            "role_breakdown": {
                role: sum(r.n_tokens for r in self._records if r.role == role)
                for role in ("obs", "memory", "skill", "thought", "action")
            },
        }
        meta_path = self._path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2))

    @property
    def records(self) -> list[Record]:
        return list(self._records)


def load_traj(run_id: str, episode_id: str | int, root: str = "runs") -> list[Record]:
    path = Path(root) / run_id / "trajs" / f"{episode_id}.jsonl"
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(Record.model_validate_json(line))
    return records


def traj_stats(run_id: str, episode_id: str | int, root: str = "runs") -> dict:
    records = load_traj(run_id, episode_id, root)
    return {
        "n_steps": len({r.step for r in records}),
        "n_records": len(records),
        "n_tokens_total": sum(r.n_tokens for r in records),
        "role_breakdown": {
            role: sum(r.n_tokens for r in records if r.role == role)
            for role in ("obs", "memory", "skill", "thought", "action")
        },
    }
