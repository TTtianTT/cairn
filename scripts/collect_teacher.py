"""Collect teacher trajectories for SFT cold-start.

Usage
-----
# Primary: Claude via API (default)
python scripts/collect_teacher.py --out data/teacher_raw --n-tasks 200

# Local fallback: Qwen2.5-72B via vllm
python scripts/collect_teacher.py --teacher local --model-path Qwen/Qwen2.5-72B-Instruct \\
    --out data/teacher_raw --n-tasks 200

# Smoke (3 tasks, API teacher)
python scripts/collect_teacher.py --mode smoke --out data/teacher_raw_smoke

After collection, run the slicer:
    python scripts/collect_teacher.py --slice-only --out data/teacher_raw \\
        --samples-out data/sft_samples.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_task_ids(n: int, seed: int = 42) -> list[str]:
    """Return *n* ALFWorld train task IDs."""
    from cairn.envs.alfworld_env import AlfworldEnv

    all_ids = AlfworldEnv.list_tasks()["train"]

    rng = random.Random(seed)
    if len(all_ids) <= n:
        return all_ids
    return rng.sample(all_ids, n)


def _build_teacher(args: argparse.Namespace):
    from cairn.data.teacher import ClaudeTeacher, LocalVLLMTeacher

    if args.teacher == "claude":
        return ClaudeTeacher(
            api_model=args.api_model,
            max_retries=args.max_retries,
        )
    elif args.teacher == "local":
        return LocalVLLMTeacher(
            model_path=args.model_path,
            max_len=args.budget,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )
    else:
        raise ValueError(f"Unknown teacher: {args.teacher!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Collect CAIRN teacher trajectories")

    p.add_argument("--mode", choices=["smoke", "full"], default="full",
                   help="smoke=3 tasks, full=--n-tasks tasks (default 200)")
    p.add_argument("--teacher", choices=["claude", "local"], default="claude")
    p.add_argument("--api-model", default="claude-opus-4-5",
                   help="Claude model name (used when --teacher=claude)")
    p.add_argument("--model-path", default="Qwen/Qwen2.5-72B-Instruct",
                   help="Local model path (used when --teacher=local)")
    p.add_argument("--out", required=True, help="Output directory for episode files")
    p.add_argument("--n-tasks", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--rewrite-trigger", type=int, default=3400)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--top-k-skills", type=int, default=10)
    p.add_argument("--max-retries", type=int, default=3,
                   help="API call retries (claude teacher)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--tensor-parallel-size", type=int, default=4)

    # Augmentation
    p.add_argument("--augment", action="store_true", default=True,
                   help="Run memory-variant and counterfactual augmentation")
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--memory-variants", type=int, default=2,
                   help="Number of alternative memory summaries per step")

    # Slice-only mode: convert existing raw dir to training samples
    p.add_argument("--slice-only", action="store_true",
                   help="Skip collection; only slice --out into --samples-out")
    p.add_argument("--samples-out", default=None,
                   help="Output path for sliced samples JSONL")

    args = p.parse_args()

    if args.mode == "smoke":
        args.n_tasks = 3

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Slice-only path
    # ------------------------------------------------------------------
    if args.slice_only:
        from cairn.data.slicer import slice_to_file

        samples_out = args.samples_out or str(out_dir / "sft_samples.jsonl")
        summary = slice_to_file(out_dir, samples_out)
        print(json.dumps(summary, indent=2))
        print(f"Samples written to: {samples_out}")
        return

    # ------------------------------------------------------------------
    # Collection path
    # ------------------------------------------------------------------
    task_ids = _load_task_ids(args.n_tasks, seed=args.seed)
    print(f"Collecting {len(task_ids)} tasks with teacher={args.teacher!r}")

    teacher = _build_teacher(args)

    try:
        from cairn.data.teacher import collect_trajectories

        summary = collect_trajectories(
            teacher,
            task_ids,
            out_dir=str(out_dir),
            budget=args.budget,
            rewrite_trigger=args.rewrite_trigger,
            max_steps=args.max_steps,
            top_k_skills=args.top_k_skills,
        )
    finally:
        teacher.destroy()

    print("\n=== Collection summary ===")
    print(json.dumps(summary, indent=2))

    # ------------------------------------------------------------------
    # Augmentation
    # ------------------------------------------------------------------
    if args.augment and summary["n_success"] > 0:
        print("\n=== Augmenting trajectories ===")
        teacher2 = _build_teacher(args)
        try:
            _run_augmentation(teacher2, out_dir, n_variants=args.memory_variants)
        finally:
            teacher2.destroy()

    # ------------------------------------------------------------------
    # Slice to training samples
    # ------------------------------------------------------------------
    samples_out = args.samples_out or str(out_dir / "sft_samples.jsonl")
    from cairn.data.slicer import slice_to_file

    slice_summary = slice_to_file(out_dir, samples_out)
    print("\n=== Slice summary ===")
    print(json.dumps(slice_summary, indent=2))
    print(f"Samples written to: {samples_out}")


def _run_augmentation(teacher, out_dir: Path, n_variants: int = 2) -> None:
    """Augment existing episode files in-place (appends augmented steps to JSONL)."""
    import uuid

    from cairn.data.teacher import augment_counterfactuals, augment_memory_variants

    meta_files = sorted(out_dir.glob("ep_*.meta.json"))
    n_aug_total = 0

    for meta_path in meta_files:
        meta = json.loads(meta_path.read_text())
        ep_id = meta["episode_id"]
        steps_path = out_dir / f"ep_{ep_id}.jsonl"
        if not steps_path.exists():
            continue

        steps = []
        with open(steps_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    steps.append(json.loads(line))

        augmented: list[dict] = []

        # Memory variants for successful steps
        if meta.get("outcome", 0) == 1:
            for step in steps:
                variants = augment_memory_variants(teacher, step, n=n_variants)
                augmented.extend(variants)

        # Counterfactuals for failed episodes
        if meta.get("outcome", 0) == 0:
            cfs = augment_counterfactuals(teacher, steps, meta)
            augmented.extend(cfs)

        if augmented:
            with open(steps_path, "a") as f:
                for aug_step in augmented:
                    # ensure augmented steps have a fresh step-level id for dedup
                    aug_step.setdefault("aug_id", str(uuid.uuid4()))
                    f.write(json.dumps(aug_step) + "\n")
            n_aug_total += len(augmented)
            print(f"  augmented ep={ep_id[-8:]!r}: +{len(augmented)} steps")

    print(f"Augmentation done: {n_aug_total} extra samples written")


if __name__ == "__main__":
    main()
