"""SFT cold-start training script.

Usage
-----
# Single GPU (no DeepSpeed)
python scripts/train_sft.py \\
    --samples data/sft_samples.jsonl \\
    --out runs/sft_out

# Multi-GPU with DeepSpeed ZeRO-2
torchrun --nproc_per_node=4 scripts/train_sft.py \\
    --samples data/sft_samples.jsonl \\
    --out runs/sft_out \\
    --deepspeed configs/ds_zero2.json

# Quick smoke (1 epoch, tiny batch)
python scripts/train_sft.py \\
    --samples data/sft_samples.jsonl \\
    --out runs/sft_smoke \\
    --epochs 1 --batch-size 1 --grad-accum 1 \\
    --report-to none
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="CAIRN SFT cold-start training")

    p.add_argument("--samples", required=True,
                   help="Path to sliced samples JSONL (from collect_teacher.py)")
    p.add_argument("--out", required=True, help="Output directory for checkpoints")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # Training
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4,
                   help="Per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=16,
                   help="Gradient accumulation steps (effective bs = batch-size × grad-accum × n_gpus)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-length", type=int, default=4096)

    # DeepSpeed
    p.add_argument("--deepspeed", default=None,
                   help="Path to DeepSpeed config JSON (enables ZeRO-2)")

    # Misc
    p.add_argument("--report-to", default="none",
                   choices=["none", "wandb", "tensorboard"])
    p.add_argument("--save-strategy", default="epoch",
                   choices=["epoch", "steps", "no"])
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")

    args = p.parse_args()

    samples_path = Path(args.samples)
    if not samples_path.exists():
        print(f"ERROR: samples file not found: {samples_path}", file=sys.stderr)
        sys.exit(1)

    from cairn.training.sft import SFTTrainConfig, run_sft

    cfg = SFTTrainConfig(
        model_name=args.model,
        output_dir=args.out,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        max_seq_length=args.max_seq_length,
        bf16=args.bf16,
        report_to=args.report_to,
        save_strategy=args.save_strategy,
        logging_steps=args.logging_steps,
        deepspeed=args.deepspeed,
    )

    print(f"Training on {args.samples}  →  {args.out}")
    print(f"  model={args.model}  epochs={args.epochs}  "
          f"eff_batch={args.batch_size * args.grad_accum}  lr={args.lr}")

    result = run_sft(samples_path, cfg=cfg, ds_config_path=args.deepspeed)

    print("\n=== Training complete ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
