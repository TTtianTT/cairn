"""SFT validation: Gates 1 (artifact+load) and 2 (supervised heldout).

Usage:
  python scripts/validate_sft.py \
      --checkpoint runs/sft_v1 \
      --samples data/teacher_raw_smoke/sft_samples.jsonl \
      --out runs/sft_v1/spotcheck.md
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path


# ---------------------------------------------------------------------------
# Gate 1 helpers
# ---------------------------------------------------------------------------

def gate1_load_and_generate(checkpoint: str, model_name: str, sample_prompt: str) -> dict:
    """Load PEFT adapter, run one generation, check JSON validity."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n[Gate 1] Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"[Gate 1] Applying PEFT adapter from {checkpoint} ...")
    model = PeftModel.from_pretrained(base, checkpoint)
    model.eval()

    inputs = tokenizer(sample_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=684,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_toks = out[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True)

    from cairn.agent.parser import ParseError, parse
    try:
        parsed = parse(raw)
        valid = True
        reason = "ok"
    except ParseError as e:
        parsed = None
        valid = False
        reason = str(e)

    print(f"[Gate 1] Generation (first 300 chars): {raw[:300]!r}")
    print(f"[Gate 1] JSON valid: {valid}  reason: {reason}")

    result = {
        "gate": 1,
        "passed": valid,
        "raw_output": raw,
        "parse_reason": reason,
        "adapter_path": checkpoint,
        "base_model": model_name,
    }

    # Free GPU memory before returning so Gate 2 loads cleanly.
    import gc
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ---------------------------------------------------------------------------
# Gate 2 helpers
# ---------------------------------------------------------------------------

def _compute_completion_loss(model, tokenizer, prompt: str, completion: str) -> float | None:
    """Cross-entropy loss on completion tokens only (prompt tokens masked)."""
    import torch

    full = prompt + completion
    enc_full = tokenizer(full, return_tensors="pt", truncation=True, max_length=4096)
    enc_prompt = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)

    input_ids = enc_full["input_ids"].to(model.device)
    n_prompt = enc_prompt["input_ids"].shape[1]

    labels = input_ids.clone()
    labels[:, :n_prompt] = -100  # mask prompt tokens from loss

    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
    return out.loss.item() if out.loss is not None else None


def _eval_sample(model, tokenizer, prompt: str, max_new_tokens: int = 684) -> dict:
    """Generate a completion and evaluate its validity."""
    import torch
    from cairn.agent.parser import ParseError, parse

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3900).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    new_toks = out[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True)
    # Attach missing closing tag if model stopped early
    if "<json>" in raw and "</json>" not in raw:
        raw = raw + "</json>"

    try:
        parsed = parse(raw)
        schema_valid = True
        action_valid = parsed.action is not None
        memory_valid = parsed.memory_rewrite is None or isinstance(parsed.memory_rewrite, str)
        skill_valid = (
            (parsed.skill_write is None or hasattr(parsed.skill_write, "name"))
            and (parsed.skill_call is None or hasattr(parsed.skill_call, "name"))
        )
    except ParseError:
        schema_valid = False
        action_valid = False
        memory_valid = False
        skill_valid = False

    return {
        "raw": raw[:600],
        "schema_valid": schema_valid,
        "action_valid": action_valid,
        "memory_valid": memory_valid,
        "skill_valid": skill_valid,
    }


def gate2_heldout_eval(checkpoint: str, model_name: str, samples_path: str, out_md: Path) -> dict:
    """80/20 split, evaluate base vs SFT on val prompts."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # --- Load samples and split ---
    with open(samples_path) as f:
        samples = [json.loads(l) for l in f if l.strip()]

    rng = random.Random(42)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    n_val = max(1, len(indices) // 5)
    val_idx = indices[:n_val]
    val_samples = [samples[i] for i in val_idx]
    print(f"\n[Gate 2] Val set: {len(val_samples)}/{len(samples)} samples")

    # --- Load tokenizer + base model ---
    print("[Gate 2] Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.eval()

    # --- Evaluate base model ---
    print("[Gate 2] Evaluating base model on val set...")
    base_results = []
    base_losses = []
    for s in val_samples:
        r = _eval_sample(base_model, tokenizer, s["prompt"])
        base_results.append(r)
        loss = _compute_completion_loss(base_model, tokenizer, s["prompt"], s["completion"])
        if loss is not None:
            base_losses.append(loss)

    # --- Swap to SFT model ---
    print(f"[Gate 2] Applying SFT adapter from {checkpoint} ...")
    sft_model = PeftModel.from_pretrained(base_model, checkpoint)
    sft_model.eval()

    # --- Evaluate SFT model ---
    print("[Gate 2] Evaluating SFT model on val set...")
    sft_results = []
    sft_losses = []
    for s in val_samples:
        r = _eval_sample(sft_model, tokenizer, s["prompt"])
        sft_results.append(r)
        loss = _compute_completion_loss(sft_model, tokenizer, s["prompt"], s["completion"])
        if loss is not None:
            sft_losses.append(loss)

    def _agg(results: list[dict]) -> dict:
        n = len(results)
        return {
            "schema_parse_rate": sum(r["schema_valid"] for r in results) / n,
            "action_valid_rate": sum(r["action_valid"] for r in results) / n,
            "memory_valid_rate": sum(r["memory_valid"] for r in results) / n,
            "skill_valid_rate": sum(r["skill_valid"] for r in results) / n,
        }

    base_agg = _agg(base_results)
    sft_agg = _agg(sft_results)
    base_agg["mean_loss"] = sum(base_losses) / len(base_losses) if base_losses else None
    sft_agg["mean_loss"] = sum(sft_losses) / len(sft_losses) if sft_losses else None

    print(f"[Gate 2] Base: {base_agg}")
    print(f"[Gate 2] SFT:  {sft_agg}")

    # --- Write spotcheck.md ---
    lines = [
        "# SFT Gate 2 — Heldout Validation Spotcheck",
        "",
        f"**Val samples**: {len(val_samples)} / {len(samples)} total (80/20 split, seed=42)",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Base | SFT |",
        "|--------|------|-----|",
    ]
    all_keys = ["mean_loss", "schema_parse_rate", "action_valid_rate",
                "memory_valid_rate", "skill_valid_rate"]
    for k in all_keys:
        bv = base_agg.get(k)
        sv = sft_agg.get(k)
        bfmt = f"{bv:.4f}" if bv is not None else "N/A"
        sfmt = f"{sv:.4f}" if sv is not None else "N/A"
        lines.append(f"| {k} | {bfmt} | {sfmt} |")

    lines += ["", "## Sample spotchecks (first 5 val items)", ""]
    for i, (s, br, sr) in enumerate(zip(val_samples[:5], base_results[:5], sft_results[:5])):
        lines += [
            f"### Sample {i+1}",
            f"**Weight**: {s['weight']}  "
            f"**has_memory_rewrite**: {s['metadata']['has_memory_rewrite']}  "
            f"**has_skill_write**: {s['metadata']['has_skill_write']}",
            "",
            "**Prompt tail (last 200 chars)**:",
            "```",
            s["prompt"][-200:],
            "```",
            "",
            "**Reference completion**:",
            "```",
            s["completion"][:400],
            "```",
            "",
            f"**Base output** (schema_valid={br['schema_valid']}, action_valid={br['action_valid']}):",
            "```",
            br["raw"][:400],
            "```",
            "",
            f"**SFT output** (schema_valid={sr['schema_valid']}, action_valid={sr['action_valid']}):",
            "```",
            sr["raw"][:400],
            "```",
            "",
        ]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    print(f"[Gate 2] Spotcheck written to {out_md}")

    passed = sft_agg["schema_parse_rate"] >= base_agg["schema_parse_rate"] - 0.05
    return {
        "gate": 2,
        "passed": passed,
        "n_val": len(val_samples),
        "base": base_agg,
        "sft": sft_agg,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="PEFT adapter directory (runs/sft_v1)")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--samples", required=True, help="Sliced JSONL samples file")
    p.add_argument("--out", default=None, help="Path for spotcheck.md (default: <checkpoint>/spotcheck.md)")
    args = p.parse_args()

    out_md = Path(args.out) if args.out else Path(args.checkpoint) / "spotcheck.md"

    # Pick a representative prompt from samples for Gate 1
    with open(args.samples) as f:
        first_sample = json.loads(f.readline())
    sample_prompt = first_sample["prompt"]

    # Gate 1
    g1 = gate1_load_and_generate(args.checkpoint, args.model, sample_prompt)
    print(f"\n[Gate 1] {'PASS' if g1['passed'] else 'FAIL'}")

    # Ensure GPU is fully cleared before Gate 2 loads a fresh base model.
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # Gate 2
    g2 = gate2_heldout_eval(args.checkpoint, args.model, args.samples, out_md)
    print(f"\n[Gate 2] {'PASS' if g2['passed'] else 'FAIL'}")

    print("\n=== Gates 1+2 Summary ===")
    print(json.dumps({"gate1": g1, "gate2": g2}, indent=2))

    summary_path = Path(args.checkpoint) / "gates_1_2_summary.json"
    summary_path.write_text(json.dumps({"gate1": g1, "gate2": g2}, indent=2))
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
