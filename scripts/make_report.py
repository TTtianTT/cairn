"""Generate Phase 5 evaluation report with charts and LaTeX tables.

Reads output from run_ablation.py, run_transfer.py, run_scaling.py.

Outputs (to --out directory):
  ablation_table.tex      — LaTeX table for the ablation matrix
  transfer_curve.png      — success_rate vs n_episodes for transfer experiment
  scaling_curve.png       — success_rate vs window_size
  skill_tsne.png          — t-SNE of skill embeddings
  case_study.txt          — selected trajectories from JSONL logs

Usage
-----
  python scripts/make_report.py \\
      --ablation  runs/ablation/ablation_summary.json \\
      --transfer  runs/transfer/transfer_summary.json \\
      --scaling   runs/scaling/scaling_summary.json \\
      --skills    data_cache/skills \\
      --trajs     runs/ablation \\
      --out       report/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------


def _ablation_table(data: list[dict]) -> str:
    rows = []
    for r in data:
        rows.append(
            f"{r['variant']} & {r['task_set']} & "
            f"{r['success_rate']:.2%} & "
            f"{r['avg_steps']:.1f} & "
            f"{r['avg_tokens_per_step']:.0f} \\\\"
        )
    header = (
        r"\begin{tabular}{llrrr}" + "\n"
        r"\toprule" + "\n"
        r"Variant & Task set & Success & Avg steps & Tokens/step \\" + "\n"
        r"\midrule" + "\n"
    )
    footer = r"\bottomrule" + "\n" + r"\end{tabular}"
    return header + "\n".join(rows) + "\n" + footer


# ---------------------------------------------------------------------------
# Transfer curve
# ---------------------------------------------------------------------------


def _transfer_curve(data: dict, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[report] matplotlib not installed — skipping transfer_curve.png")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color in [("transfer", "tab:blue"), ("baseline", "tab:orange")]:
        if label not in data:
            continue
        curve = data[label]["curve"]
        xs = [pt["n_episodes"] for pt in curve]
        ys = [pt["success_rate"] for pt in curve]
        ax.plot(xs, ys, color=color, label=label.capitalize())
    ax.set_xlabel("Episodes seen")
    ax.set_ylabel("Success rate")
    ax.set_title("Cross-task skill transfer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[report] Saved {out_path}")


# ---------------------------------------------------------------------------
# Scaling curve
# ---------------------------------------------------------------------------


def _scaling_curve(data: list[dict], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[report] matplotlib not installed — skipping scaling_curve.png")
        return

    windows = [d["window"] for d in data]
    success = [d["success_rate"] for d in data]
    tokens = [d["avg_tokens_per_step"] for d in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(windows, success, marker="o", color="tab:blue")
    ax1.set_xlabel("Context window (tokens)")
    ax1.set_ylabel("Success rate")
    ax1.set_title("Success vs window size")
    ax1.set_xscale("log", base=2)

    ax2.plot(windows, tokens, marker="s", color="tab:green")
    ax2.set_xlabel("Context window (tokens)")
    ax2.set_ylabel("Tokens / step")
    ax2.set_title("Token efficiency vs window size")
    ax2.set_xscale("log", base=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[report] Saved {out_path}")


# ---------------------------------------------------------------------------
# Skill t-SNE
# ---------------------------------------------------------------------------


def _skill_tsne(skills_root: str, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.manifold import TSNE
    except ImportError:
        print("[report] matplotlib/sklearn not installed — skipping skill_tsne.png")
        return

    from cairn.agent.skills import SkillStore

    store = SkillStore(root=skills_root)
    skills = store._all(include_archived=False, include_dormant=False)
    if len(skills) < 5:
        print(f"[report] Only {len(skills)} skills — skipping t-SNE (need ≥5)")
        return

    embs = [s.embedding for s in skills if s.embedding]
    if not embs:
        print("[report] No embeddings found — skipping t-SNE")
        return

    emb_matrix = np.array(embs, dtype=np.float32)  # noqa: N806 — shape (n, d)
    perplexity = min(30, len(embs) - 1)
    coords = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(emb_matrix)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(coords[:, 0], coords[:, 1], s=30, alpha=0.7)
    for i, s in enumerate(skills[:len(embs)]):
        if len(s.name) <= 20:
            ax.annotate(s.name, coords[i], fontsize=6, alpha=0.6)
    ax.set_title("Skill embedding t-SNE")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[report] Saved {out_path}")


# ---------------------------------------------------------------------------
# Case study
# ---------------------------------------------------------------------------


def _case_study(trajs_dir: str, out_path: Path, n: int = 3) -> None:
    traj_files = sorted(Path(trajs_dir).rglob("*.jsonl"))[:n]
    lines = []
    for tf in traj_files:
        lines.append(f"=== {tf.name} ===")
        for line in tf.read_text().splitlines()[:20]:
            lines.append(line)
        lines.append("")
    out_path.write_text("\n".join(lines))
    print(f"[report] Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="CAIRN Phase 5 report generator")
    p.add_argument("--ablation", default=None, help="ablation_summary.json path")
    p.add_argument("--transfer", default=None, help="transfer_summary.json path")
    p.add_argument("--scaling",  default=None, help="scaling_summary.json path")
    p.add_argument("--skills",   default=None, help="SkillStore root for t-SNE")
    p.add_argument("--trajs",    default=None, help="Directory containing episode JSONL files")
    p.add_argument("--out",      default="report")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation and Path(args.ablation).exists():
        data = json.loads(Path(args.ablation).read_text())
        tex = _ablation_table(data)
        (out_dir / "ablation_table.tex").write_text(tex)
        print(f"[report] Saved {out_dir / 'ablation_table.tex'}")
    else:
        print("[report] --ablation not provided or file missing — skipping LaTeX table")

    if args.transfer and Path(args.transfer).exists():
        data = json.loads(Path(args.transfer).read_text())
        _transfer_curve(data, out_dir / "transfer_curve.png")
    else:
        print("[report] --transfer not provided — skipping transfer curve")

    if args.scaling and Path(args.scaling).exists():
        data = json.loads(Path(args.scaling).read_text())
        _scaling_curve(data, out_dir / "scaling_curve.png")
    else:
        print("[report] --scaling not provided — skipping scaling curve")

    if args.skills:
        _skill_tsne(args.skills, out_dir / "skill_tsne.png")

    if args.trajs:
        _case_study(args.trajs, out_dir / "case_study.txt")

    print(f"[report] Done. Output in {out_dir}/")


if __name__ == "__main__":
    main()
