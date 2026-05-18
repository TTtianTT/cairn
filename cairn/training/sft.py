"""SFT cold-start trainer for CAIRN.

Uses trl 1.4+ SFTTrainer with:
- LoRA r=32, alpha=64 on q/k/v/o/gate/up/down_proj
- completion_only_loss=True (prompt tokens masked from loss)
- DeepSpeed ZeRO-2 (passed as ds_config path)
- WeightedRandomSampler to oversample memory_rewrite (×2) and skill_write (×3) steps

Dataset format expected by SFTTrainer when completion_only_loss=True:
    {"prompt": str, "completion": str}
The "weight" and "metadata" columns are dropped before training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


@dataclass
class SFTTrainConfig:
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    output_dir: str = "runs/sft_out"

    # LoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )

    # Training hyper-params
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 16  # effective bs = 64 on 1 GPU
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    max_seq_length: int = 4096

    # Misc
    bf16: bool = True
    tf32: bool = True
    dataloader_num_workers: int = 0
    save_strategy: str = "epoch"
    logging_steps: int = 10
    report_to: str = "none"  # set to "wandb" to enable

    # DeepSpeed
    deepspeed: str | None = None  # path to ds_zero2.json


# ---------------------------------------------------------------------------
# WeightedSFTTrainer
# ---------------------------------------------------------------------------


class WeightedSFTTrainer:
    """Wraps trl.SFTTrainer with upfront weighted oversampling.

    Rather than patching the DataLoader after the fact (which conflicts with
    SFTTrainer's internal tokenized dataset state), we replicate samples in-place
    proportional to their weights before handing the dataset to SFTTrainer.
    """

    def __init__(
        self,
        cfg: SFTTrainConfig,
        samples: list[dict],
        weights: list[int],
        ds_config: dict | None = None,
    ) -> None:
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

        self._cfg = cfg

        # ------------------------------------------------------------------
        # Tokenizer
        # ------------------------------------------------------------------
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ------------------------------------------------------------------
        # Dataset — oversample by weight so higher-weight steps appear more
        # often per epoch without needing a custom sampler at DataLoader time.
        # ------------------------------------------------------------------
        min_w = min(weights) if weights else 1
        oversampled = []
        for s, w in zip(samples, weights):
            repeats = max(1, round(w / min_w))
            for _ in range(repeats):
                oversampled.append({"prompt": s["prompt"], "completion": s["completion"]})
        dataset = Dataset.from_list(oversampled)

        # ------------------------------------------------------------------
        # Model + LoRA
        # ------------------------------------------------------------------
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            dtype=torch.bfloat16 if cfg.bf16 else torch.float32,
            trust_remote_code=True,
        )
        if cfg.tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        # ------------------------------------------------------------------
        # SFTConfig
        # ------------------------------------------------------------------
        sft_config_kwargs: dict[str, Any] = dict(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type=cfg.lr_scheduler_type,
            warmup_ratio=cfg.warmup_ratio,
            bf16=cfg.bf16,
            tf32=cfg.tf32 and torch.cuda.is_available(),
            dataloader_num_workers=cfg.dataloader_num_workers,
            save_strategy=cfg.save_strategy,
            logging_steps=cfg.logging_steps,
            report_to=cfg.report_to,
            max_length=cfg.max_seq_length,
            completion_only_loss=True,
            remove_unused_columns=True,
        )
        if cfg.deepspeed:
            sft_config_kwargs["deepspeed"] = cfg.deepspeed
        if ds_config is not None:
            sft_config_kwargs["deepspeed"] = ds_config

        sft_config = SFTConfig(**sft_config_kwargs)

        self._trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=dataset,
            processing_class=tokenizer,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> dict:
        """Run training. Returns a summary dict with final loss."""
        result = self._trainer.train()
        metrics = result.metrics if hasattr(result, "metrics") else {}
        self._trainer.save_model()
        return {
            "train_loss": metrics.get("train_loss", None),
            "train_runtime": metrics.get("train_runtime", None),
            "output_dir": self._cfg.output_dir,
        }


# ---------------------------------------------------------------------------
# Convenience entry-point
# ---------------------------------------------------------------------------


def run_sft(
    samples_path: str | Path,
    cfg: SFTTrainConfig | None = None,
    ds_config_path: str | Path | None = None,
) -> dict:
    """Load sliced samples from *samples_path* and run SFT.

    Parameters
    ----------
    samples_path:
        Path to the JSONL file written by ``slicer.slice_to_file``.
    cfg:
        Training config.  Defaults to ``SFTTrainConfig()``.
    ds_config_path:
        Optional path to a DeepSpeed JSON config.  Overrides ``cfg.deepspeed``.
    """
    from cairn.data.slicer import get_weights, load_samples

    samples = load_samples(samples_path)
    if not samples:
        raise ValueError(f"No samples found in {samples_path}")

    weights = get_weights(samples)
    cfg = cfg or SFTTrainConfig()

    ds_config: dict | None = None
    if ds_config_path is not None:
        import json
        with open(ds_config_path) as f:
            ds_config = json.load(f)
    elif cfg.deepspeed and Path(cfg.deepspeed).exists():
        import json
        with open(cfg.deepspeed) as f:
            ds_config = json.load(f)

    trainer = WeightedSFTTrainer(cfg, samples, weights, ds_config=ds_config)
    return trainer.train()
