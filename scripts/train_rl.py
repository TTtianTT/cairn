"""RLOO Outcome-Reward RL training script.

Loads a SFT LoRA checkpoint as the initial policy, then trains with
leave-one-out advantage estimates from K=8 rollouts per task.

Usage — single GPU (dev / smoke):
    python scripts/train_rl.py \\
        --sft-checkpoint runs/sft_out \\
        --out runs/rl_out \\
        --mode smoke

Usage — multi-GPU with DeepSpeed ZeRO-3:
    torchrun --nproc_per_node=4 scripts/train_rl.py \\
        --sft-checkpoint runs/sft_out \\
        --out runs/rl_out \\
        --deepspeed configs/ds_zero2.json

Architecture:
  - Rollout model:  separate ModelWrapper (vllm, temperature 1.0)
  - Policy model:   transformers + LoRA (PeftModel), trained with AdamW
  - Ref model:      frozen copy of policy (synced every --ref-sync-steps steps)
  - Rollout sync:   every --rollout-sync-steps, merge LoRA → save → reload vllm
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_task_ids(n: int, seed: int = 42, split: str = "train") -> list[str]:
    from cairn.envs.alfworld_env import AlfworldEnv

    all_ids = AlfworldEnv.list_tasks()[split]
    rng = random.Random(seed)
    if len(all_ids) <= n:
        return all_ids
    return rng.sample(all_ids, n)


def _load_dev_task_ids(n: int = 30, seed: int = 99) -> list[str]:
    # Use valid_unseen for dev eval — genuinely OOD rooms the policy
    # hasn't seen, giving a meaningful generalization signal.
    return _load_task_ids(n, seed=seed, split="valid_unseen")


def _build_policy_and_ref(args: argparse.Namespace):
    """Load SFT LoRA checkpoint → policy + frozen ref clone."""
    import copy

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    policy = PeftModel.from_pretrained(base, args.sft_checkpoint, is_trainable=True)
    policy.train()

    # PeftModel.from_pretrained may not always propagate requires_grad through
    # device_map=auto dispatch hooks — set it explicitly on LoRA params.
    for name, param in policy.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Frozen reference model: deep copy before any gradient updates
    ref_model = copy.deepcopy(policy)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable:,}")

    return policy, ref_model, tokenizer


def _build_rollout_model(args: argparse.Namespace, merged_checkpoint: str):
    """Load vllm rollout model from *merged_checkpoint*.

    If ``args.rollout_gpu`` is set, the vllm EngineCore subprocess is spawned
    with that GPU exposed as cuda:0.  The training process keeps its own CUDA
    context on the original device.  vllm communicates via IPC (not tensor
    sharing), so the two processes can sit on different physical GPUs safely.
    """
    import os

    from cairn.utils.model import ModelWrapper

    orig_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.rollout_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.rollout_gpu
    try:
        model = ModelWrapper(
            model_name=merged_checkpoint,
            backend="vllm",
            max_len=args.budget,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            disable_rope_scaling=True,
        )
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda
    return model



def _evaluate(rollout_sampler, dev_ids: list[str], env_factory, n_sample: int = 10) -> dict:
    """Quick dev evaluation: run one (greedy) rollout per task."""
    import random as _random


    # Temporarily lower temperature for greedy eval
    orig_temp = rollout_sampler._temperature
    orig_k = rollout_sampler._k
    rollout_sampler._temperature = 0.0
    rollout_sampler._k = 1

    sample = _random.sample(dev_ids, min(n_sample, len(dev_ids)))
    batches = rollout_sampler.sample_batch(sample, env_factory)

    rollout_sampler._temperature = orig_temp
    rollout_sampler._k = orig_k

    n_success = sum(b.trajectories[0].outcome for b in batches)
    avg_steps = sum(b.trajectories[0].n_steps for b in batches) / max(len(batches), 1)
    skill_calls = sum(b.trajectories[0].n_skill_calls for b in batches)

    return {
        "success_rate": n_success / max(len(batches), 1),
        "avg_steps": avg_steps,
        "n_tasks_eval": len(batches),
        "skill_calls_total": skill_calls,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="CAIRN RLOO RL training")

    p.add_argument("--sft-checkpoint", required=True,
                   help="Path to SFT LoRA checkpoint (output of train_sft.py)")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--mode", choices=["smoke", "full"], default="full",
                   help="smoke=3 tasks, 10 steps; full=full config")

    # Rollout
    p.add_argument("--k", type=int, default=8, help="Rollouts per task")
    p.add_argument("--batch-tasks", type=int, default=16, help="Tasks per training step")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85,
                   help="vllm GPU fraction for rollout model")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--rollout-gpu", default=None,
                   help="Physical GPU index for vllm rollout (e.g. '3'). "
                        "Training stays on the GPU set by CUDA_VISIBLE_DEVICES. "
                        "Uses spawn IPC so policy and rollout can be on separate GPUs.")

    # Training
    p.add_argument("--total-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--kl-beta-start", type=float, default=0.02)
    p.add_argument("--kl-beta-end", type=float, default=0.005)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Sync intervals
    p.add_argument("--ref-sync-steps", type=int, default=200,
                   help="Sync π_ref ← π every N steps")
    p.add_argument("--rollout-sync-steps", type=int, default=50,
                   help="Sync vllm rollout model every N steps")
    p.add_argument("--eval-steps", type=int, default=50,
                   help="Dev eval every N steps")
    p.add_argument("--n-eval-tasks", type=int, default=10)

    # DeepSpeed
    p.add_argument("--deepspeed", default=None)

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-to", default="none", choices=["none", "wandb"])
    p.add_argument("--n-train-tasks", type=int, default=200)

    args = p.parse_args()

    if args.mode == "smoke":
        args.total_steps = 10
        args.batch_tasks = 3
        args.k = 2
        args.eval_steps = 5
        args.rollout_sync_steps = 9999  # skip sync in smoke
        args.ref_sync_steps = 9999

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = str(out_dir / "merged_rollout")

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    print("Loading policy + ref from SFT checkpoint...")
    policy, ref_model, tokenizer = _build_policy_and_ref(args)

    print("Merging LoRA weights for initial rollout model...")
    # Need a thin ModelWrapper shell to call merge_and_save without loading a model
    from cairn.utils.model import ModelWrapper  # noqa: N814

    policy_mw = ModelWrapper.__new__(ModelWrapper)
    policy_mw.backend = "transformers"
    policy_mw._model = policy
    policy_mw._tokenizer = tokenizer
    policy_mw.model_name = args.model
    policy_mw.merge_and_save(merged_dir)

    print("Loading vllm rollout model...")
    rollout_model = _build_rollout_model(args, merged_dir)

    # ------------------------------------------------------------------
    # Optimizer + scheduler
    # ------------------------------------------------------------------
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LinearLR

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr)
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1,
                         total_iters=args.total_steps)

    # ------------------------------------------------------------------
    # RLOO trainer + rollout sampler
    # ------------------------------------------------------------------
    from cairn.training.rloo import RLOOTrainer, linear_kl_schedule
    from cairn.training.rollout import RolloutSampler, filter_informative_batches

    kl_fn = lambda step: linear_kl_schedule(  # noqa: E731
        step,
        total_steps=args.total_steps,
        beta_start=args.kl_beta_start,
        beta_end=args.kl_beta_end,
    )

    skills_root = str(out_dir / "_skills_rl")
    sampler = RolloutSampler(
        rollout_model,
        skills_root,
        k=args.k,
        budget=args.budget,
        max_steps=args.max_steps,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    trainer = RLOOTrainer(
        policy, ref_model, tokenizer, optimizer, scheduler,
        kl_beta_fn=kl_fn,
        grad_clip=args.grad_clip,
    )

    # ------------------------------------------------------------------
    # Task pools
    # ------------------------------------------------------------------
    train_ids = _load_task_ids(args.n_train_tasks, seed=args.seed)
    dev_ids = _load_dev_task_ids(30, seed=args.seed + 1)

    from cairn.envs.alfworld_env import AlfworldEnv

    def env_factory():
        return AlfworldEnv()

    # ------------------------------------------------------------------
    # wandb
    # ------------------------------------------------------------------
    use_wandb = args.report_to == "wandb"
    if use_wandb:
        import wandb
        wandb.init(project="cairn-rl", config=vars(args), dir=str(out_dir))

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    log_path = out_dir / "rl_log.jsonl"
    rng = random.Random(args.seed)

    for step in range(args.total_steps):
        t0 = time.time()

        # Sample task batch
        task_batch = rng.sample(train_ids, min(args.batch_tasks, len(train_ids)))

        # Rollout
        rollout_batches = sampler.sample_batch(task_batch, env_factory)

        # Curriculum: drop zero-variance tasks
        informative = filter_informative_batches(rollout_batches)
        n_dropped = len(rollout_batches) - len(informative)

        # Train step
        metrics = trainer.train_step(informative or rollout_batches)

        elapsed = time.time() - t0
        log_entry = {
            "step": step,
            "loss": metrics.loss,
            "kl": metrics.kl,
            "kl_beta": metrics.kl_beta,
            "mean_advantage": metrics.mean_advantage,
            "mean_outcome": metrics.mean_outcome,
            "n_steps_trained": metrics.n_steps_trained,
            "n_tasks_dropped": n_dropped,
            "elapsed_s": round(elapsed, 1),
        }

        # Dev eval
        if (step + 1) % args.eval_steps == 0:
            eval_metrics = _evaluate(sampler, dev_ids, env_factory, args.n_eval_tasks)
            log_entry.update(eval_metrics)
            print(
                f"[step {step+1:04d}] loss={metrics.loss:.4f}  "
                f"kl={metrics.kl:.4f}  "
                f"success={eval_metrics['success_rate']:.2%}  "
                f"mean_outcome={metrics.mean_outcome:.2%}"
            )

        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        if use_wandb:
            import wandb
            wandb.log(log_entry, step=step)

        # π_ref sync
        if (step + 1) % args.ref_sync_steps == 0:
            print(f"  [step {step+1}] syncing π_ref ← π")
            trainer.sync_ref()

        # Rollout model sync
        if (step + 1) % args.rollout_sync_steps == 0:
            print(f"  [step {step+1}] syncing rollout model (vllm reload)...")
            import os
            from cairn.training.rollout import sync_rollout_model

            orig_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if args.rollout_gpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = args.rollout_gpu
            try:
                sync_rollout_model(policy_mw, rollout_model, merged_dir)
            finally:
                os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda

    # ------------------------------------------------------------------
    # Save final policy
    # ------------------------------------------------------------------
    policy.save_pretrained(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    print(f"Training complete. Final checkpoint → {out_dir / 'final'}")

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
