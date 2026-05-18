"""Ablation matrix runner (Phase 5).

Variants
--------
A0: no memory, no skills, no RL       (baseline)
A1: memory only (no skills, no RL)
A2: skills only (no memory, no RL)
A3: memory + skills (no RL)
A4: full CAIRN (memory + skills + RL) [default checkpoint]
W:  wide-context (32K, no memory, no skills, no RL)
W+: wide-context + method (32K, memory + skills + RL)

Each variant × 2 task sets × 3 seeds = 42 episodes (smoke) or up to 420+ (full).

Usage
-----
  python scripts/run_ablation.py --mode smoke --checkpoint runs/latest/policy
  python scripts/run_ablation.py --mode full  --checkpoint runs/latest/policy \\
      --n-tasks 50 --seeds 1,2,3
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

_VARIANT_SPECS = {
    "A0": dict(use_memory=False, use_skills=False, wide_ctx=False),
    "A1": dict(use_memory=True,  use_skills=False, wide_ctx=False),
    "A2": dict(use_memory=False, use_skills=True,  wide_ctx=False),
    "A3": dict(use_memory=True,  use_skills=True,  wide_ctx=False),
    "A4": dict(use_memory=True,  use_skills=True,  wide_ctx=False),
    "W":  dict(use_memory=False, use_skills=False, wide_ctx=True),
    "W+": dict(use_memory=True,  use_skills=True,  wide_ctx=True),
}

def _episode_summary(results: list[dict], **extra) -> dict:
    n = len(results)
    total_steps = sum(r["n_steps"] for r in results)
    return {
        **extra,
        "n_episodes": n,
        "success_rate": sum(r["reward"] >= 1.0 for r in results) / n if n else 0.0,
        "avg_steps": total_steps / n if n else 0.0,
        "avg_tokens_per_step": sum(r["tokens_used"] for r in results) / max(1, total_steps),
    }


def _make_env(task_set: str):
    if task_set == "alfworld":
        from cairn.envs.alfworld_env import AlfworldEnv
        return AlfworldEnv()
    elif task_set == "swebench":
        from cairn.envs.swebench_env import SwebenchEnv
        return SwebenchEnv()
    raise ValueError(f"Unknown task_set: {task_set!r}")


def _load_agent(variant: str, spec: dict, checkpoint: str | None, budget: int, skills_root: str):
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.utils.model import ModelWrapper

    wide_ctx = spec["wide_ctx"]
    max_len = 32768 if wide_ctx else 4096
    disable_rope = not wide_ctx

    model = ModelWrapper(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        max_len=max_len,
        disable_rope_scaling=disable_rope,
    )
    if checkpoint:
        model.reload_from(checkpoint)

    skills = SkillStore(root=skills_root)
    agent = WindowAgent(
        model,
        skills,
        budget=budget,
        use_memory=spec["use_memory"],
        use_skills=spec["use_skills"],
    )
    return model, agent


def _run_variant(
    variant: str,
    spec: dict,
    task_set: str,
    task_ids: list[str],
    seeds: list[int],
    checkpoint: str | None,
    budget: int,
    skills_root: str,
    out_dir: Path,
) -> dict:
    model, agent = _load_agent(variant, spec, checkpoint, budget, skills_root)
    env = _make_env(task_set)

    results = []
    ep_file = out_dir / f"{variant}_{task_set}.jsonl"
    with ep_file.open("w") as fh:
        for seed in seeds:
            random.seed(seed)
            for tid in task_ids:
                r = agent.run_episode(env, tid)
                row = asdict(r)
                row.update({"variant": variant, "task_set": task_set, "seed": seed})
                fh.write(json.dumps(row) + "\n")
                results.append(row)

    env.close() if hasattr(env, "close") else None
    try:
        model.destroy()
    except Exception:
        pass

    return _episode_summary(results, variant=variant, task_set=task_set)


def main() -> None:
    p = argparse.ArgumentParser(description="CAIRN ablation matrix runner")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--variants", default="A0,A1,A2,A3,A4",
                   help="Comma-separated variant names (default: A0-A4)")
    p.add_argument("--task-sets", default="alfworld",
                   help="Comma-separated task sets: alfworld,swebench")
    p.add_argument("--seeds", default="1", help="Comma-separated seeds")
    p.add_argument("--n-tasks", type=int, default=None,
                   help="Number of tasks per set (default: 3 smoke, 50 full)")
    p.add_argument("--checkpoint", default=None, help="Path to LoRA checkpoint dir")
    p.add_argument("--skills-root", default="data_cache/skills")
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--out", default=None, help="Output directory (default: runs/<ts>)")
    args = p.parse_args()

    ts = int(time.time())
    out_dir = Path(args.out) if args.out else Path(f"runs/ablation_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.variants.split(",")]
    task_sets = [t.strip() for t in args.task_sets.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    n_tasks = args.n_tasks or (3 if args.mode == "smoke" else 50)

    for spec_name in variants:
        if spec_name not in _VARIANT_SPECS:
            raise ValueError(f"Unknown variant: {spec_name!r}. Choose from {list(_VARIANT_SPECS)}")

    all_results = []
    for task_set in task_sets:
        if task_set == "alfworld":
            from cairn.envs.alfworld_env import AlfworldEnv
            env_tmp = AlfworldEnv()
            task_ids = env_tmp.all_task_ids("test")[:n_tasks]
            env_tmp.close() if hasattr(env_tmp, "close") else None
        else:
            from cairn.envs.swebench_env import SwebenchEnv
            task_ids = SwebenchEnv.all_task_ids("test")[:n_tasks]

        for variant in variants:
            spec = _VARIANT_SPECS[variant]
            print(f"\n[ablation] variant={variant} task_set={task_set} "
                  f"n_tasks={n_tasks} seeds={seeds}")
            summary = _run_variant(
                variant, spec, task_set, task_ids, seeds,
                args.checkpoint, args.budget, args.skills_root, out_dir,
            )
            all_results.append(summary)
            print(json.dumps(summary, indent=2))

    summary_path = out_dir / "ablation_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[ablation] Summary written to {summary_path}")


if __name__ == "__main__":
    main()
