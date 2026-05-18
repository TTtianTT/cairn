"""Window size scaling experiment (Phase 5).

Compares CAIRN at W ∈ {2K, 4K, 8K} context budgets on ALFWorld test tasks.
Metrics: success_rate, avg_steps, avg_tokens_per_step, mean_rewrites.

Usage
-----
  python scripts/run_scaling.py \\
      --checkpoint runs/latest/policy \\
      --windows 2048,4096,8192 \\
      --n-tasks 30 --seeds 1,2,3 --out runs/scaling
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path


def _episode_summary(results: list[dict], **extra) -> dict:
    n = len(results)
    total_steps = sum(r["n_steps"] for r in results)
    return {
        **extra,
        "n_episodes": n,
        "success_rate": sum(r["reward"] >= 1.0 for r in results) / n if n else 0.0,
        "avg_steps": total_steps / n if n else 0.0,
        "avg_tokens_per_step": sum(r["tokens_used"] for r in results) / max(1, total_steps),
        "mean_rewrites": sum(r["n_rewrites"] for r in results) / n if n else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Window size scaling experiment")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--windows", default="2048,4096,8192",
                   help="Comma-separated window sizes in tokens")
    p.add_argument("--n-tasks", type=int, default=10)
    p.add_argument("--seeds", default="1")
    p.add_argument("--skills-root", default="data_cache/skills")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    ts = int(time.time())
    out_dir = Path(args.out) if args.out else Path(f"runs/scaling_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    windows = [int(w) for w in args.windows.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.alfworld_env import AlfworldEnv
    from cairn.utils.model import ModelWrapper

    env = AlfworldEnv()
    task_ids = env.all_task_ids("test")[: args.n_tasks]

    all_summaries = []
    for budget in windows:
        rewrite_trigger = int(budget * 0.83)  # same ratio as default 3400/4096
        print(f"\n[scaling] window={budget} rewrite_trigger={rewrite_trigger}")

        model = ModelWrapper(
            model_name="Qwen/Qwen2.5-7B-Instruct",
            max_len=budget,
            disable_rope_scaling=True,
        )
        if args.checkpoint:
            model.reload_from(args.checkpoint)

        skills = SkillStore(root=args.skills_root)
        agent = WindowAgent(
            model, skills,
            budget=budget,
            rewrite_trigger=rewrite_trigger,
        )

        results = []
        ep_file = out_dir / f"scaling_w{budget}.jsonl"
        with ep_file.open("w") as fh:
            for seed in seeds:
                random.seed(seed)
                for tid in task_ids:
                    r = agent.run_episode(env, tid)
                    row = asdict(r)
                    row["window"] = budget
                    row["seed"] = seed
                    fh.write(json.dumps(row) + "\n")
                    results.append(row)

        summary = _episode_summary(results, window=budget)
        all_summaries.append(summary)
        print(json.dumps(summary, indent=2))

        try:
            model.destroy()
        except Exception:
            pass

    env.close() if hasattr(env, "close") else None

    out_path = out_dir / "scaling_summary.json"
    out_path.write_text(json.dumps(all_summaries, indent=2))
    print(f"\n[scaling] Written to {out_path}")


if __name__ == "__main__":
    main()
