"""Re-evaluate all Phase 1 baselines on the fixed env with proper task_id routing.

Variants:
  naive     — NaiveTruncationAgent on base Qwen2.5-7B-Instruct
  wide      — WideContextAgent on base Qwen2.5-7B-Instruct (32K)
  sft_v2    — WindowAgent on runs/sft_v2_merged

Dev set: 30 tasks sampled from valid_unseen (seed=99, matching train_rl.py convention),
stratified to include all 6 ALFWorld task types.

Usage:
    python scripts/run_baselines.py --variants naive,wide,sft_v2 \
        --out runs/baselines_fixed
    python scripts/run_baselines.py --variants sft_v2 \
        --sft-model runs/sft_v2_merged --out runs/baselines_fixed
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="naive,wide,sft_v2")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--sft-model", default="runs/sft_v2_merged")
    p.add_argument("--n-tasks", type=int, default=30,
                   help="Number of tasks per variant (stratified across types)")
    p.add_argument("--split", default="valid_unseen",
                   choices=["train", "valid_seen", "valid_unseen"])
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--out", default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpus", default=None)
    return p.parse_args()


def _task_type(task_id: str) -> str:
    for part in Path(task_id).parts:
        if part.startswith(("pick_", "look_", "examine_")):
            return part.split("-")[0]
    return "unknown"


def _stratified_sample(task_ids: list[str], n: int, seed: int) -> list[str]:
    """Sample n tasks stratified by task type.

    If a type has fewer than n//n_types tasks, takes all available for that
    type and backfills with random samples from other types.
    """
    by_type: dict[str, list[str]] = defaultdict(list)
    for tid in task_ids:
        by_type[_task_type(tid)].append(tid)

    n_types = len(by_type)
    per_type = max(1, n // n_types)
    rng = random.Random(seed)

    selected = []
    remainder = []
    for ttype, ids in sorted(by_type.items()):
        rng_ids = list(ids)
        rng.shuffle(rng_ids)
        selected.extend(rng_ids[:per_type])
        remainder.extend(rng_ids[per_type:])

    # Fill up to n from remainder
    if len(selected) < n:
        rng.shuffle(remainder)
        selected.extend(remainder[: n - len(selected)])

    return selected[:n]


def _build_model(model_name: str, max_len: int, disable_rope: bool,
                 gpu_mem: float, tp_size: int):
    from cairn.utils.model import ModelWrapper

    return ModelWrapper(
        model_name=model_name,
        backend="vllm",
        max_len=max_len,
        disable_rope_scaling=disable_rope,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
    )


def _run_variant(
    variant: str,
    task_ids: list[str],
    base_model: str,
    sft_model: str,
    gpu_mem: float,
    tp_size: int,
) -> list[dict]:
    from cairn.agent.baselines import NaiveTruncationAgent, WideContextAgent
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.alfworld_env import AlfworldEnv

    if variant == "naive":
        model = _build_model(base_model, max_len=4096, disable_rope=True,
                             gpu_mem=gpu_mem, tp_size=tp_size)
        agent_factory = lambda: NaiveTruncationAgent(model, max_steps=50)
    elif variant == "wide":
        model = _build_model(base_model, max_len=32768, disable_rope=False,
                             gpu_mem=gpu_mem, tp_size=tp_size)
        agent_factory = lambda: WideContextAgent(model, max_steps=50)
    elif variant == "sft_v2":
        model = _build_model(sft_model, max_len=4096, disable_rope=True,
                             gpu_mem=gpu_mem, tp_size=tp_size)
        def agent_factory():
            return WindowAgent(model, SkillStore(), max_steps=50,
                               budget=4096, rewrite_trigger=3400)
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    results = []
    for tid in task_ids:
        env = AlfworldEnv()
        agent = agent_factory()
        ep = agent.run_episode(env, task_id=tid)
        ttype = _task_type(tid)
        results.append({
            "variant": variant,
            "task_id": tid,
            "task_type": ttype,
            "reward": ep.reward,
            "n_steps": ep.n_steps,
            "n_rewrites": ep.n_rewrites,
            "n_parse_failures": ep.n_parse_failures,
            "tokens_used": ep.tokens_used,
        })
        print(
            f"  [{variant}] {ttype[:35]:35} won={ep.reward > 0}  "
            f"steps={ep.n_steps:3d}  rewrites={ep.n_rewrites}"
        )

    if hasattr(model, "destroy"):
        model.destroy()
    import gc, time as _t
    del model
    gc.collect()
    _t.sleep(3)

    return results


def _aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    n = len(results)
    steps = [r["n_steps"] for r in results]
    return {
        "n_episodes": n,
        "success_rate": sum(r["reward"] > 0 for r in results) / n,
        "avg_steps": sum(steps) / n,
        "steps_min": min(steps),
        "steps_max": max(steps),
        "schema_parse_rate": 1.0 - sum(r["n_parse_failures"] for r in results) / max(sum(steps), 1),
        "mean_rewrites": sum(r["n_rewrites"] for r in results) / n,
    }


def _per_type(results: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_type[r["task_type"]].append(r)

    out = {}
    for ttype, rlist in sorted(by_type.items()):
        n = len(rlist)
        out[ttype] = {
            "n": n,
            "success_rate": sum(r["reward"] > 0 for r in rlist) / n,
            "avg_steps": sum(r["n_steps"] for r in rlist) / n,
        }
    return out


def main():
    args = parse_args()

    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    variants = [v.strip() for v in args.variants.split(",")]

    out_dir = Path(args.out) if args.out else Path("runs") / f"baselines_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    from cairn.envs.alfworld_env import AlfworldEnv

    all_ids = AlfworldEnv.list_tasks()[args.split]
    task_ids = _stratified_sample(all_ids, args.n_tasks, args.seed)

    # Print task type distribution
    by_type: dict[str, int] = defaultdict(int)
    for tid in task_ids:
        by_type[_task_type(tid)] += 1
    print(f"\nDev set ({len(task_ids)} tasks from {args.split}):")
    for ttype, cnt in sorted(by_type.items()):
        print(f"  {ttype}: {cnt}")

    # Save task list for reproducibility
    (out_dir / "task_ids.json").write_text(json.dumps({
        "split": args.split, "seed": args.seed, "task_ids": task_ids
    }, indent=2))

    all_results: dict[str, list] = {}
    summary: dict[str, dict] = {}

    for variant in variants:
        print(f"\n{'='*65}")
        print(f"Variant: {variant}")
        print(f"{'='*65}")
        ep_results = _run_variant(
            variant, task_ids, args.base_model, args.sft_model,
            args.gpu_memory_utilization, args.tensor_parallel_size,
        )
        all_results[variant] = ep_results

        agg = _aggregate(ep_results)
        per_type = _per_type(ep_results)
        summary[variant] = {"aggregate": agg, "per_type": per_type}

        print(f"\n  === {variant} aggregate ===")
        print(f"  success_rate={agg['success_rate']:.1%}  "
              f"avg_steps={agg['avg_steps']:.1f}  "
              f"parse_rate={agg['schema_parse_rate']:.1%}")
        print(f"  Per-type breakdown:")
        for ttype, s in sorted(per_type.items()):
            print(f"    {ttype:40} {s['success_rate']:.0%} ({s['n']} tasks, {s['avg_steps']:.0f} avg steps)")

        ep_path = out_dir / f"{variant}_episodes.jsonl"
        with open(ep_path, "w") as f:
            for r in ep_results:
                f.write(json.dumps(r) + "\n")

    full_summary = {
        "split": args.split,
        "n_tasks": len(task_ids),
        "seed": args.seed,
        "variants": summary,
        "ts": time.time(),
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, indent=2))
    print(f"\nResults written to {out_dir}/summary.json")

    # Print final comparison table
    print("\n" + "="*65)
    print("BASELINE COMPARISON SUMMARY")
    print("="*65)
    for variant in variants:
        agg = summary[variant]["aggregate"]
        print(f"  {variant:12} success={agg['success_rate']:.1%}  "
              f"steps={agg['avg_steps']:.1f}")

    if os.environ.get("WANDB_API_KEY"):
        import wandb
        run = wandb.init(project="cairn", name=f"baselines-fixed-{int(time.time())}",
                         config={"split": args.split, "n_tasks": len(task_ids)})
        for variant, s in summary.items():
            wandb.log({f"{variant}/{k}": v for k, v in s["aggregate"].items()})
        run.finish()


if __name__ == "__main__":
    main()
