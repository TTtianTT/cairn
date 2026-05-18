"""Cross-task transfer experiment (Phase 5).

Transfers abstract skills from an ALFWorld skill library to SWE-bench and measures
sample efficiency compared to starting with an empty skill library.

The experiment:
  1. Load a pre-trained ALFWorld skill library.
  2. Filter to "abstract" skills (body has no domain-specific ALFWorld keywords).
  3. Copy filtered skills into a fresh SWE-bench skill store.
  4. Run N SWE-bench episodes and record sample efficiency curve.
  5. Repeat with empty skill store as baseline.
  6. Output: success_rate vs n_episodes_seen for both conditions.

Usage
-----
  python scripts/run_transfer.py \\
      --alfworld-skills data/_skills_alfworld \\
      --checkpoint runs/latest/policy \\
      --n-tasks 50 --seeds 1,2,3 --out runs/transfer
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

# Keywords that indicate an ALFWorld-specific skill body
_ALFWORLD_KEYWORDS = re.compile(
    r"\b(pick up|put in|open|close|go to|examine|heat|cool|slice|"
    r"gotorecep|receptacle|desk|drawer|cabinet|fridge|microwave|"
    r"stoveburner|countertop|shelf|sinkbasin|toilet|bathtubbasin)\b",
    re.IGNORECASE,
)


def _is_abstract(skill) -> bool:
    """Return True if the skill body has no ALFWorld-specific vocabulary."""
    return not bool(_ALFWORLD_KEYWORDS.search(skill.body))


def _copy_skills(src_store, dst_store, *, only_abstract: bool = True) -> int:
    """Copy skills from src → dst, optionally filtering to abstract-only.
    Preserves embeddings directly (skips re-embedding that SkillStore.add would do)."""
    skills = src_store._all(include_archived=False, include_dormant=False)
    copied = 0
    for s in skills:
        if only_abstract and not _is_abstract(s):
            continue
        dst_store._path(s.name).write_text(s.model_dump_json(indent=2))
        copied += 1
    return copied


def _run_swebench_episodes(
    agent,
    task_ids: list[str],
    seeds: list[int],
    out_dir: Path,
    label: str,
) -> list[dict]:
    from cairn.envs.swebench_env import SwebenchEnv

    env = SwebenchEnv()
    results = []
    ep_file = out_dir / f"transfer_{label}.jsonl"
    with ep_file.open("w") as fh:
        for seed in seeds:
            random.seed(seed)
            for tid in task_ids:
                r = agent.run_episode(env, tid)
                row = asdict(r)
                row.update({"label": label, "seed": seed})
                fh.write(json.dumps(row) + "\n")
                results.append(row)
    env.close() if hasattr(env, "close") else None
    return results


def _efficiency_curve(results: list[dict]) -> list[dict]:
    """Compute cumulative success rate as episodes accumulate."""
    curve = []
    successes = 0
    for i, r in enumerate(results, 1):
        if r["reward"] >= 1.0:
            successes += 1
        curve.append({"n_episodes": i, "success_rate": successes / i})
    return curve


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-task skill transfer experiment")
    p.add_argument("--alfworld-skills", required=True,
                   help="Path to ALFWorld SkillStore root")
    p.add_argument("--checkpoint", default=None,
                   help="Path to trained model checkpoint")
    p.add_argument("--n-tasks", type=int, default=20,
                   help="Number of SWE-bench tasks")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--out", default=None)
    p.add_argument("--budget", type=int, default=4096)
    args = p.parse_args()

    ts = int(time.time())
    out_dir = Path(args.out) if args.out else Path(f"runs/transfer_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(",")]

    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.swebench_env import SwebenchEnv
    from cairn.utils.model import ModelWrapper

    src_store = SkillStore(root=args.alfworld_skills)
    task_ids = SwebenchEnv.all_task_ids("test")[: args.n_tasks]

    model = ModelWrapper(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        max_len=args.budget,
    )
    if args.checkpoint:
        model.reload_from(args.checkpoint)

    summary = {}

    for condition in ("transfer", "baseline"):
        skill_root = out_dir / f"skills_{condition}"
        skill_root.mkdir(exist_ok=True)
        dst_store = SkillStore(root=str(skill_root))

        if condition == "transfer":
            n_copied = _copy_skills(src_store, dst_store, only_abstract=True)
            print(f"[transfer] Copied {n_copied} abstract skills from ALFWorld → SWE-bench")
        else:
            print("[transfer] Baseline: empty skill library")

        agent = WindowAgent(model, dst_store, budget=args.budget)
        results = _run_swebench_episodes(agent, task_ids, seeds, out_dir, condition)
        curve = _efficiency_curve(results)
        summary[condition] = {
            "n_episodes": len(results),
            "final_success_rate": curve[-1]["success_rate"] if curve else 0.0,
            "curve": curve,
        }
        print(f"[transfer] {condition}: final success_rate={summary[condition]['final_success_rate']:.3f}")

    out_path = out_dir / "transfer_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[transfer] Written to {out_path}")

    try:
        model.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    main()
