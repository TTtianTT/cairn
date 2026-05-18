"""Skill library governance CLI.

Usage
-----
# Full governance pass (dedup + dormancy)
python scripts/govern_skills.py --store data/_skills_rl --report

# Dedup only
python scripts/govern_skills.py --store data/_skills_rl --dedup-only

# Snapshot dormant skills for inspection
python scripts/govern_skills.py --store data/_skills_rl \\
    --snapshot data/dormant_skills.json

# Preview what would be archived (dry-run)
python scripts/govern_skills.py --store data/_skills_rl --dry-run
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(description="CAIRN skill library governance")
    p.add_argument("--store", required=True, help="Path to SkillStore root directory")
    p.add_argument("--dedup-threshold", type=float, default=0.85,
                   help="Cosine similarity threshold for deduplication (default 0.85)")
    p.add_argument("--dormant-days", type=int, default=7,
                   help="Skills unused for N days are marked dormant")
    p.add_argument("--dormant-min-calls", type=int, default=3,
                   help="Skills with fewer than N calls are eligible for dormancy")
    p.add_argument("--dedup-only", action="store_true",
                   help="Run deduplication only (skip dormancy marking)")
    p.add_argument("--dormant-only", action="store_true",
                   help="Run dormancy marking only (skip deduplication)")
    p.add_argument("--snapshot", default=None,
                   help="If given, save dormant skills to this JSON file after governance")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute what would be changed without writing to disk")
    p.add_argument("--report", action="store_true",
                   help="Print a human-readable report of the current skill library")
    args = p.parse_args()

    from cairn.agent.skill_governance import (
        deduplicate,
        govern,
        mark_dormant,
        snapshot_dormant,
    )
    from cairn.agent.skills import SkillStore

    store = SkillStore(root=args.store)

    # ------------------------------------------------------------------
    # Report only
    # ------------------------------------------------------------------
    if args.report:
        all_skills = store._all(include_archived=True, include_dormant=True)
        active = [s for s in all_skills if not s.archived and not s.dormant]
        archived = [s for s in all_skills if s.archived]
        dormant = [s for s in all_skills if s.dormant and not s.archived]

        print(f"Skill library: {args.store}")
        print(f"  Total:    {len(all_skills)}")
        print(f"  Active:   {len(active)}")
        print(f"  Archived: {len(archived)}")
        print(f"  Dormant:  {len(dormant)}")
        if active:
            print("\nTop 10 active skills (by success rate):")
            top = sorted(active, key=lambda s: s.n_success / s.n_calls if s.n_calls else 0, reverse=True)[:10]
            for s in top:
                rate = f"{s.n_success / s.n_calls:.0%}" if s.n_calls else "n/a"
                print(f"  {s.name[:40]:<40} calls={s.n_calls} success={rate}")
        return

    # ------------------------------------------------------------------
    # Dry run
    # ------------------------------------------------------------------
    if args.dry_run:

        from cairn.agent.skill_governance import _cosine, _success_rate

        skills = store._all(include_archived=False, include_dormant=True)
        skills_with_emb = [s for s in skills if s.embedding]
        skills_sorted = sorted(skills_with_emb, key=_success_rate, reverse=True)

        representatives = []
        would_archive = []
        for skill in skills_sorted:
            merged = False
            for rep in representatives:
                if _cosine(skill.embedding, rep.embedding) >= args.dedup_threshold:
                    would_archive.append(skill.name)
                    merged = True
                    break
            if not merged:
                representatives.append(skill)

        print(f"Dry-run deduplication (threshold={args.dedup_threshold}):")
        print(f"  Would archive {len(would_archive)} skills: {would_archive}")
        print(f"  Would keep {len(representatives)} cluster representatives")
        return

    # ------------------------------------------------------------------
    # Actual governance
    # ------------------------------------------------------------------
    if args.dedup_only:
        result = deduplicate(store, threshold=args.dedup_threshold)
    elif args.dormant_only:
        result = mark_dormant(store, days=args.dormant_days, min_calls=args.dormant_min_calls)
    else:
        result = govern(
            store,
            dedup_threshold=args.dedup_threshold,
            dormant_days=args.dormant_days,
            dormant_min_calls=args.dormant_min_calls,
        )

    print(json.dumps(result, indent=2))

    # ------------------------------------------------------------------
    # Optional snapshot
    # ------------------------------------------------------------------
    if args.snapshot:
        snap_result = snapshot_dormant(store, args.snapshot)
        print(f"Snapshot: {snap_result['n_snapshotted']} dormant skills → {snap_result['snapshot_path']}")


if __name__ == "__main__":
    main()
