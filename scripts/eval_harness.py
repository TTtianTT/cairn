"""Phase 1 evaluation harness.

Usage:
  python scripts/eval_harness.py --mode smoke          # 3 tasks x 1 seed x 3 variants
  python scripts/eval_harness.py --mode full           # 30 tasks x 3 seeds x 3 variants
  python scripts/eval_harness.py --variants cairn,naive
  python scripts/eval_harness.py --batch-size 8       # run 8 episodes simultaneously (vllm)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--variants", default="cairn,naive,wide")
    p.add_argument("--seeds", default="42")
    p.add_argument("--n-tasks", type=int, default=None)
    p.add_argument("--split", default="valid_seen",
                   choices=["train", "valid_seen", "valid_unseen"],
                   help="Task split to evaluate on")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--backend", default="vllm", choices=["transformers", "vllm"])
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of episodes to run simultaneously. "
             "Defaults to n_tasks (all tasks in one batch) for vllm, 1 for transformers.",
    )
    p.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU indices to use (sets CUDA_VISIBLE_DEVICES). "
             "E.g. --gpus 0,1 to use GPUs 0 and 1 only.",
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Fraction of GPU memory vllm may use (default: from config, usually 0.90).",
    )
    p.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Number of GPUs for tensor parallelism (default: from config, usually 1).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Override the model path from config (e.g. a merged SFT checkpoint dir).",
    )
    return p.parse_args()


def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _build_agent(variant: str, cfg: dict, backend: str, gpu_memory_utilization: float, tensor_parallel_size: int, model_override: str | None = None):
    from cairn.agent.baselines import NaiveTruncationAgent, WideContextAgent
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.utils.model import ModelWrapper

    model_name = model_override or cfg["model"]["name"]
    agent_cfg = cfg["agent"]
    vllm_kwargs = dict(
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
    )

    if variant == "cairn":
        model = ModelWrapper(model_name=model_name, backend=backend, max_len=4096,
                             disable_rope_scaling=True, **vllm_kwargs)
        skills = SkillStore()
        return WindowAgent(
            model, skills,
            budget=agent_cfg["budget"],
            rewrite_trigger=agent_cfg["rewrite_trigger"],
            max_steps=agent_cfg["max_steps"],
            top_k_skills=agent_cfg["top_k_skills"],
        )
    elif variant == "naive":
        model = ModelWrapper(model_name=model_name, backend=backend, max_len=4096,
                             disable_rope_scaling=True, **vllm_kwargs)
        return NaiveTruncationAgent(model, max_steps=agent_cfg["max_steps"])
    elif variant == "wide":
        model = ModelWrapper(model_name=model_name, backend=backend, max_len=32768,
                             disable_rope_scaling=False, **vllm_kwargs)
        return WideContextAgent(model, max_steps=agent_cfg["max_steps"])
    else:
        raise ValueError(f"Unknown variant: {variant!r}")


def _run_variant_batched(
    variant: str,
    agent,
    task_ids: list[str],
    seeds: list[int],
    env_factory,
    batch_size: int,
) -> list[dict]:
    """Run all (task, seed) pairs using VectorizedRollout chunks of batch_size."""
    from cairn.agent import parser as _parser
    from cairn.agent.window import VectorizedRollout, WindowAgent

    pairs = [(tid, seed) for tid in task_ids for seed in seeds]
    results = []

    # VectorizedRollout only applies to WindowAgent (cairn variant).
    # NaiveTruncation / WideContext still run sequentially (they also benefit
    # from the underlying generate_batch via generate, just one episode at a time).
    use_vectorized = isinstance(agent, WindowAgent)

    for chunk_start in range(0, len(pairs), batch_size):
        chunk = pairs[chunk_start : chunk_start + batch_size]
        random.seed(chunk[0][1])  # seed from first pair in chunk
        _parser.PARSE_FAILURE_COUNTER["total"] = 0
        _parser.PARSE_FAILURE_COUNTER["retry_success"] = 0
        _parser.PARSE_FAILURE_COUNTER["retry_fail"] = 0

        if use_vectorized and len(chunk) > 1:
            envs = [env_factory() for _ in chunk]
            task_chunk = [tid for tid, _ in chunk]
            rollout = VectorizedRollout(agent, envs, task_chunk)
            ep_results = rollout.run()
        else:
            env = env_factory()
            ep_results = [agent.run_episode(env, task_id=tid) for tid, _ in chunk]

        for (tid, seed), ep in zip(chunk, ep_results):
            results.append({
                "variant": variant,
                "task_id": tid,
                "seed": seed,
                "reward": ep.reward,
                "n_steps": ep.n_steps,
                "n_rewrites": ep.n_rewrites,
                "n_parse_failures": ep.n_parse_failures,
                "n_skill_writes": ep.n_skill_writes,
                "n_skill_calls": ep.n_skill_calls,
                "tokens_used": ep.tokens_used,
            })
            print(
                f"  [{variant}] task={tid[-20:]!r} seed={seed} "
                f"won={ep.reward > 0} steps={ep.n_steps} rewrites={ep.n_rewrites}"
            )

    return results


def _aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    n = len(results)
    n_steps_total = sum(r["n_steps"] for r in results)
    return {
        "n_episodes": n,
        "success_rate": sum(r["reward"] > 0 for r in results) / n,
        "avg_steps": n_steps_total / n,
        "avg_tokens_per_step": sum(r["tokens_used"] for r in results) / max(n_steps_total, 1),
        "schema_parse_rate": 1.0 - sum(r["n_parse_failures"] for r in results) / max(n_steps_total, 1),
        "mean_rewrites": sum(r["n_rewrites"] for r in results) / n,
        "mean_skill_writes": sum(r["n_skill_writes"] for r in results) / n,
    }


def main() -> None:
    args = parse_args()

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    cfg = _load_config(args.config)

    gpu_memory_utilization = (
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else cfg["model"].get("gpu_memory_utilization", 0.90)
    )
    tensor_parallel_size = (
        args.tensor_parallel_size
        if args.tensor_parallel_size is not None
        else cfg["model"].get("tensor_parallel_size", 1)
    )

    variants = [v.strip() for v in args.variants.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    n_tasks = args.n_tasks or (3 if args.mode == "smoke" else 30)
    if args.mode == "smoke":
        seeds = seeds[:1]

    batch_size = args.batch_size
    if batch_size is None:
        batch_size = n_tasks if args.backend == "vllm" else 1

    out_dir = Path(args.out) if args.out else Path("runs") / f"eval_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    from cairn.envs.alfworld_env import AlfworldEnv
    splits = AlfworldEnv.list_tasks()
    task_ids = splits[args.split][:n_tasks]

    # One env factory per batch so each VectorizedRollout gets fresh envs
    def env_factory():
        return AlfworldEnv()

    all_results: dict[str, list] = {}
    summary: dict[str, dict] = {}

    for variant in variants:
        print(f"\n=== variant: {variant} (batch_size={batch_size}) ===")
        agent = _build_agent(variant, cfg, args.backend, gpu_memory_utilization, tensor_parallel_size, model_override=args.model)
        ep_results = _run_variant_batched(
            variant, agent, task_ids, seeds, env_factory, batch_size
        )
        all_results[variant] = ep_results
        summary[variant] = _aggregate(ep_results)
        print(f"  summary: {summary[variant]}")

        # Explicitly shut down the model so the vllm EngineCore subprocess
        # exits and releases GPU memory before the next variant loads.
        if args.backend == "vllm":
            agent._model.destroy()
            del agent
            time.sleep(5)  # allow the EngineCore subprocess to fully exit

    for variant, results in all_results.items():
        ep_path = out_dir / f"{variant}_episodes.jsonl"
        with open(ep_path, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    full_summary = {
        "mode": args.mode,
        "n_tasks": n_tasks,
        "seeds": seeds,
        "batch_size": batch_size,
        "variants": summary,
        "ts": time.time(),
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, indent=2))
    print(f"\nResults written to {out_dir}/summary.json")

    if os.environ.get("WANDB_API_KEY"):
        import wandb
        run = wandb.init(project="cairn", name=f"eval-{args.mode}-{int(time.time())}",
                         config={"mode": args.mode, "n_tasks": n_tasks, "batch_size": batch_size})
        for variant, s in summary.items():
            wandb.log({f"{variant}/{k}": v for k, v in s.items()})
        run.finish()


if __name__ == "__main__":
    main()
