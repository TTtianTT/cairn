from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

_DEFAULT_ROOT = "data_cache/skills"
_EMBED_MODEL = "all-MiniLM-L6-v2"


class Skill(BaseModel):
    name: str
    description: str
    body: str
    created_at: float = Field(default_factory=time.time)
    n_calls: int = 0
    n_success: int = 0
    last_used: float = 0.0
    embedding: list[float] = Field(default_factory=list)
    # Governance fields (Phase 4)
    archived: bool = False   # duplicate — not shown in skill_index
    dormant: bool = False    # stale — not shown in skill_index, but retrievable
    # Code skill fields (Phase 5)
    type: Literal["prompt", "code"] = "prompt"
    args_schema: dict[str, str] = Field(default_factory=dict)  # arg_name → type hint


@lru_cache(maxsize=1)
def _embed_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_EMBED_MODEL)


def _embed(text: str) -> list[float]:
    vec = _embed_model().encode(text, normalize_embeddings=True)
    return vec.tolist()


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


class SkillStore:
    def __init__(self, root: str = _DEFAULT_ROOT) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self._root / f"{name}.json"

    def add(self, name: str, description: str, body: str) -> Skill:
        skill = Skill(
            name=name,
            description=description,
            body=body,
            embedding=_embed(f"{name}: {description}"),
        )
        self._path(name).write_text(skill.model_dump_json(indent=2))
        return skill

    def get(self, name: str) -> Skill | None:
        p = self._path(name)
        if not p.exists():
            return None
        return Skill.model_validate_json(p.read_text())

    def update_usage(self, name: str, success: bool) -> None:
        skill = self.get(name)
        if skill is None:
            raise KeyError(f"Skill {name!r} not found")
        skill.n_calls += 1
        if success:
            skill.n_success += 1
        skill.last_used = time.time()
        self._path(name).write_text(skill.model_dump_json(indent=2))

    def _all(
        self,
        *,
        include_archived: bool = True,
        include_dormant: bool = True,
    ) -> list[Skill]:
        skills = []
        for p in self._root.glob("*.json"):
            try:
                s = Skill.model_validate_json(p.read_text())
                if not include_archived and s.archived:
                    continue
                if not include_dormant and s.dormant:
                    continue
                skills.append(s)
            except Exception:
                continue
        return skills

    def set_archived(self, name: str, archived: bool) -> None:
        skill = self.get(name)
        if skill is None:
            raise KeyError(f"Skill {name!r} not found")
        skill.archived = archived
        self._path(name).write_text(skill.model_dump_json(indent=2))

    def set_dormant(self, name: str, dormant: bool) -> None:
        skill = self.get(name)
        if skill is None:
            raise KeyError(f"Skill {name!r} not found")
        skill.dormant = dormant
        self._path(name).write_text(skill.model_dump_json(indent=2))

    def list_top(
        self,
        k: int = 20,
        by: Literal["recency", "success_rate", "n_calls"] = "recency",
        *,
        include_archived: bool = False,
        include_dormant: bool = False,
    ) -> list[Skill]:
        skills = self._all(include_archived=include_archived, include_dormant=include_dormant)
        if by == "recency":
            skills.sort(key=lambda s: s.last_used if s.last_used else s.created_at, reverse=True)
        elif by == "n_calls":
            skills.sort(key=lambda s: s.n_calls, reverse=True)
        elif by == "success_rate":
            skills.sort(
                key=lambda s: s.n_success / s.n_calls if s.n_calls else 0.0,
                reverse=True,
            )
        return skills[:k]

    def search(self, query: str, k: int = 5) -> list[tuple[Skill, float]]:
        q_vec = _embed(query)
        skills = self._all(include_archived=False, include_dormant=False)
        scored = [(s, _cosine(q_vec, s.embedding)) for s in skills if s.embedding]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def search_hybrid(
        self,
        query: str,
        k_sim: int = 5,
        k_success: int = 3,
    ) -> list[Skill]:
        """Retrieve top-k_sim by similarity UNION top-k_success by success rate.

        Active skills only (archived=False, dormant=False).  De-duplicates
        between the two lists so total size ≤ k_sim + k_success.
        """
        active = [s for s in self._all(include_archived=False, include_dormant=False) if s.embedding]
        if not active:
            return []

        q_vec = _embed(query)
        by_sim = sorted(active, key=lambda s: _cosine(q_vec, s.embedding), reverse=True)[:k_sim]
        sim_names = {s.name for s in by_sim}

        by_success = sorted(
            [s for s in active if s.name not in sim_names],
            key=lambda s: s.n_success / s.n_calls if s.n_calls else 0.0,
            reverse=True,
        )[:k_success]

        return by_sim + by_success

    def count(self, *, include_archived: bool = True, include_dormant: bool = True) -> int:
        return len(self._all(include_archived=include_archived, include_dormant=include_dormant))
