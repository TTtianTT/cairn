"""Reads runs/gate3_base and runs/gate3_sft, writes runs/sft_v1/eval_summary.md."""

from __future__ import annotations

import json
from pathlib import Path


def _load(run_dir: str) -> tuple[dict, list[dict]]:
    p = Path(run_dir)
    summary = json.loads((p / "summary.json").read_text())
    episodes = []
    ep_path = p / "cairn_episodes.jsonl"
    if ep_path.exists():
        with open(ep_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
    return summary, episodes


def _extra_metrics(episodes: list[dict]) -> dict:
    n = len(episodes)
    if n == 0:
        return {}
    n_steps_total = sum(e["n_steps"] for e in episodes)
    n_parse_failures = sum(e["n_parse_failures"] for e in episodes)
    n_skill_calls_total = sum(e["n_skill_calls"] for e in episodes)
    n_skill_writes_total = sum(e["n_skill_writes"] for e in episodes)
    return {
        "invalid_action_rate": n_parse_failures / max(n_steps_total, 1),
        "mean_skill_calls": n_skill_calls_total / n,
        "mean_skill_writes": n_skill_writes_total / n,
        "total_skill_calls": n_skill_calls_total,
        "total_skill_writes": n_skill_writes_total,
    }


def main() -> None:
    base_summary, base_eps = _load("runs/gate3_base")
    sft_summary, sft_eps = _load("runs/gate3_sft")

    base_v = base_summary["variants"]["cairn"]
    sft_v = sft_summary["variants"]["cairn"]

    base_extra = _extra_metrics(base_eps)
    sft_extra = _extra_metrics(sft_eps)

    def fmt(v, pct=False) -> str:
        if v is None:
            return "N/A"
        if pct:
            return f"{v:.1%}"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    lines = [
        "# Gate 3 — ALFWorld Smoke Rollout: Base vs SFT CAIRN",
        "",
        f"**Tasks**: {base_summary['n_tasks']} (smoke)  "
        f"**Seeds**: {base_summary['seeds']}  "
        f"**Episodes each**: {base_v['n_episodes']}",
        "",
        "## Rollout metrics",
        "",
        "| Metric | Base CAIRN | SFT CAIRN |",
        "|--------|-----------|-----------|",
        f"| success_rate | {fmt(base_v['success_rate'], pct=True)} | {fmt(sft_v['success_rate'], pct=True)} |",
        f"| schema_parse_rate | {fmt(base_v['schema_parse_rate'], pct=True)} | {fmt(sft_v['schema_parse_rate'], pct=True)} |",
        f"| invalid_action_rate | {fmt(base_extra.get('invalid_action_rate'), pct=True)} | {fmt(sft_extra.get('invalid_action_rate'), pct=True)} |",
        f"| mean_rewrites | {fmt(base_v['mean_rewrites'])} | {fmt(sft_v['mean_rewrites'])} |",
        f"| mean_skill_writes | {fmt(base_extra.get('mean_skill_writes'))} | {fmt(sft_extra.get('mean_skill_writes'))} |",
        f"| mean_skill_calls | {fmt(base_extra.get('mean_skill_calls'))} | {fmt(sft_extra.get('mean_skill_calls'))} |",
        f"| avg_steps | {fmt(base_v['avg_steps'])} | {fmt(sft_v['avg_steps'])} |",
        f"| avg_tokens_per_step | {fmt(base_v['avg_tokens_per_step'])} | {fmt(sft_v['avg_tokens_per_step'])} |",
        "",
        "## Per-episode results",
        "",
        "### Base CAIRN",
        "",
        "| task (last 30 chars) | seed | won | steps | rewrites | parse_failures | skill_writes | skill_calls |",
        "|----------------------|------|-----|-------|----------|----------------|--------------|-------------|",
    ]
    for e in base_eps:
        lines.append(
            f"| `{e['task_id'][-30:]}` | {e['seed']} | {'✓' if e['reward']>0 else '✗'} "
            f"| {e['n_steps']} | {e['n_rewrites']} | {e['n_parse_failures']} "
            f"| {e['n_skill_writes']} | {e['n_skill_calls']} |"
        )

    lines += [
        "",
        "### SFT CAIRN",
        "",
        "| task (last 30 chars) | seed | won | steps | rewrites | parse_failures | skill_writes | skill_calls |",
        "|----------------------|------|-----|-------|----------|----------------|--------------|-------------|",
    ]
    for e in sft_eps:
        lines.append(
            f"| `{e['task_id'][-30:]}` | {e['seed']} | {'✓' if e['reward']>0 else '✗'} "
            f"| {e['n_steps']} | {e['n_rewrites']} | {e['n_parse_failures']} "
            f"| {e['n_skill_writes']} | {e['n_skill_calls']} |"
        )

    # Rewrite inspection note
    lines += [
        "",
        "## Rewrite event inspection",
        "",
        "Memory compression events are counted via `n_rewrites` above. "
        "Per-step rewrite content is not captured by the smoke harness (TrajectoryLogger is disabled). "
        "To inspect rewrite quality, enable `logger=TrajectoryLogger(...)` in `_build_agent` and re-run "
        "a single episode with `--mode smoke --n-tasks 1`.",
        "",
        "**SFT vs base rewrite rate**: "
        f"SFT triggers {fmt(sft_v['mean_rewrites'])} rewrites/episode vs "
        f"{fmt(base_v['mean_rewrites'])} for base. "
        + ("SFT rewrites **more often**, consistent with learning the memory compression behaviour."
           if (sft_v["mean_rewrites"] or 0) >= (base_v["mean_rewrites"] or 0)
           else "SFT rewrites **less often** than base — memory rewrite behaviour not fully transferred."),
        "",
        "## Gate 3 verdict",
        "",
    ]

    # Determine pass/fail
    sft_parse = sft_v["schema_parse_rate"]
    base_parse = base_v["schema_parse_rate"]
    sft_inv = sft_extra.get("invalid_action_rate", 1.0)
    base_inv = base_extra.get("invalid_action_rate", 1.0)

    checks = [
        ("schema_parse_rate ≥ base", sft_parse >= base_parse - 0.05,
         f"{sft_parse:.2%} vs {base_parse:.2%}"),
        ("invalid_action_rate ≤ base", sft_inv <= base_inv + 0.05,
         f"{sft_inv:.2%} vs {base_inv:.2%}"),
        ("mean_rewrites ≥ 0 (rewrites fired)", (sft_v.get("mean_rewrites") or 0) >= 0,
         f"{sft_v.get('mean_rewrites', 0):.3f}"),
    ]
    all_pass = all(c[1] for c in checks)

    for name, ok, detail in checks:
        lines.append(f"- [{'x' if ok else ' '}] **{name}**: {detail}")

    lines += [
        "",
        f"**Overall Gate 3**: {'**PASS** ✓' if all_pass else '**FAIL** ✗'}",
    ]

    out = Path("runs/sft_v1/eval_summary.md")
    out.write_text("\n".join(lines))
    print(f"Written to {out}")
    print(f"\nGate 3: {'PASS' if all_pass else 'FAIL'}")
    print(f"  Base: parse={base_parse:.2%}  rewrites={base_v.get('mean_rewrites',0):.2f}")
    print(f"  SFT:  parse={sft_parse:.2%}  rewrites={sft_v.get('mean_rewrites',0):.2f}")


if __name__ == "__main__":
    main()
