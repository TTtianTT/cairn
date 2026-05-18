"""Teacher capability probe — 5 tasks per ALFWorld task type (30 total).

Runs the teacher model on a stratified sample of valid_unseen tasks and
reports per-type success rates. This tells us:
  - Which task types the teacher can solve at all.
  - Realistic upper bounds for SFT performance per type.
  - Whether we need a stronger teacher for specific types, or
    whether those types are RL-only territory.

Usage:
    python scripts/teacher_probe.py \
        --teacher claude \
        --api-model claude-sonnet-4-6 \
        --n-per-type 5 \
        --out runs/teacher_probe_v2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

ALFWORLD_TASK_TYPES = [
    "look_at_obj_in_light",
    "pick_and_place_simple",
    "pick_clean_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_two_obj_and_place",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="claude", choices=["claude", "local"])
    p.add_argument("--api-model", default="claude-sonnet-4-6")
    p.add_argument("--model-path", default="runs/sft_v2_merged",
                   help="Path for local teacher model")
    p.add_argument("--n-per-type", type=int, default=5)
    p.add_argument("--split", default="valid_unseen",
                   choices=["train", "valid_seen", "valid_unseen"])
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--out", default=None)
    p.add_argument("--max-retries", type=int, default=3)
    # local teacher options
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    return p.parse_args()


def _task_type(task_id: str) -> str:
    for part in Path(task_id).parts:
        if part.startswith(("pick_", "look_", "examine_")):
            return part.split("-")[0]
    return "unknown"


def _stratified_sample(task_ids: list[str], n_per_type: int, seed: int) -> list[str]:
    """Sample exactly n_per_type tasks per task type (or all available if fewer)."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for tid in task_ids:
        by_type[_task_type(tid)].append(tid)

    rng = random.Random(seed)
    selected = []
    missing = []
    for ttype in ALFWORLD_TASK_TYPES:
        ids = by_type.get(ttype, [])
        shuffled = list(ids)
        rng.shuffle(shuffled)
        if len(shuffled) < n_per_type:
            missing.append(f"{ttype}: only {len(shuffled)} available (need {n_per_type})")
        selected.extend(shuffled[:n_per_type])

    if missing:
        for m in missing:
            print(f"  WARNING: {m}")

    return selected


def _build_teacher(args: argparse.Namespace):
    from cairn.data.teacher import ClaudeTeacher, LocalVLLMTeacher

    if args.teacher == "claude":
        return ClaudeTeacher(api_model=args.api_model, max_retries=args.max_retries)
    else:
        return LocalVLLMTeacher(
            model_path=args.model_path,
            max_len=args.budget,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )


def main():
    args = parse_args()

    out_dir = Path(args.out) if args.out else Path("runs") / f"teacher_probe_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    from cairn.envs.alfworld_env import AlfworldEnv

    all_ids = AlfworldEnv.list_tasks()[args.split]
    task_ids = _stratified_sample(all_ids, args.n_per_type, args.seed)

    print(f"Teacher probe: {len(task_ids)} tasks ({args.n_per_type} per type) from {args.split}")
    print(f"Teacher: {args.teacher} / {args.api_model if args.teacher == 'claude' else args.model_path}")

    teacher = _build_teacher(args)

    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.data.teacher import collect_episode

    results = []
    failed_episodes = []

    for i, task_id in enumerate(task_ids):
        ttype = _task_type(task_id)
        env = AlfworldEnv()
        skills = SkillStore()
        agent = WindowAgent(
            teacher, skills,
            max_steps=args.max_steps,
            budget=args.budget,
            rewrite_trigger=3400,
            top_k_skills=10,
        )

        try:
            meta, steps = collect_episode(agent, env, task_id)
            won = meta.get("outcome", 0) > 0
            n_steps = meta.get("n_steps", len(steps))
        except Exception as exc:
            print(f"  [{i+1:2d}/{len(task_ids)}] SKIP {ttype[:35]:35} error: {exc}")
            results.append({
                "task_id": task_id, "task_type": ttype,
                "won": False, "n_steps": 0, "error": str(exc),
            })
            continue

        results.append({
            "task_id": task_id,
            "task_type": ttype,
            "won": won,
            "n_steps": n_steps,
        })

        if not won:
            failed_episodes.append({"meta": meta, "steps": steps})

        print(
            f"  [{i+1:2d}/{len(task_ids)}] {ttype[:35]:35}  "
            f"won={won}  steps={n_steps:3d}"
        )

    # Save all results (including failed trajectories for counterfactual augmentation)
    (out_dir / "probe_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results)
    )
    (out_dir / "failed_episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in failed_episodes)
    )

    # Per-type summary
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_type[r["task_type"]].append(r)

    print("\n" + "="*65)
    print("TEACHER CAPABILITY PROBE — PER-TYPE RESULTS")
    print("="*65)

    type_summary = {}
    overall_won = 0
    for ttype in ALFWORLD_TASK_TYPES:
        rlist = by_type.get(ttype, [])
        if not rlist:
            print(f"  {ttype:42}  NO DATA")
            continue
        n = len(rlist)
        n_won = sum(r["won"] for r in rlist)
        avg_steps = sum(r["n_steps"] for r in rlist) / n
        overall_won += n_won

        verdict = ""
        if n_won == 0:
            verdict = " ← RL-only territory"
        elif n_won == n:
            verdict = " ← teacher solves all"
        else:
            verdict = f" ← {n_won}/{n} solves"

        print(f"  {ttype:42}  {n_won}/{n} = {n_won/n:.0%}  avg_steps={avg_steps:.0f}{verdict}")
        type_summary[ttype] = {
            "n": n, "n_won": n_won,
            "success_rate": n_won / n,
            "avg_steps": avg_steps,
        }

    n_total = len(results)
    print(f"\n  Overall: {overall_won}/{n_total} = {overall_won/n_total:.0%}")
    print(f"  Failed trajectories saved: {len(failed_episodes)} (for counterfactual augmentation)")

    full_summary = {
        "teacher": args.teacher,
        "api_model": args.api_model,
        "split": args.split,
        "n_per_type": args.n_per_type,
        "seed": args.seed,
        "overall_success_rate": overall_won / n_total if n_total else 0,
        "per_type": type_summary,
        "ts": time.time(),
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, indent=2))
    print(f"\nResults written to {out_dir}/summary.json")

    # Recommendation
    print("\n" + "="*65)
    print("RECOMMENDATIONS")
    print("="*65)
    zero_types = [t for t, s in type_summary.items() if s["success_rate"] == 0]
    low_types = [t for t, s in type_summary.items() if 0 < s["success_rate"] < 0.4]
    if zero_types:
        print(f"  RL-only (teacher 0%): {', '.join(zero_types)}")
        print("  → Do not include these in SFT v3; they are the RLOO learning signal.")
    if low_types:
        print(f"  Low teacher success (<40%): {', '.join(low_types)}")
        print("  → Collect all available wins + consider stronger teacher or RL augmentation.")
    if not zero_types and not low_types:
        print("  Teacher solves all types at ≥40%; SFT v3 should cover all types.")


if __name__ == "__main__":
    main()
