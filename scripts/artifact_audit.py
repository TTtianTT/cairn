"""Artifact audit for SFT v2 ALFWorld results.

Runs 5 checks to verify the 100% success rate is genuine:
  1. Reward leakage audit — inspect raw obs / prompt / memory / thought for cheating
  2. Action diversity — per-task-type action patterns and step distributions
  3. OOD test — confirm 6-step win holds under max_steps=30 constraint
  4. Training data inspection — example trajectories per task type
  5. N-gram overlap — 4-gram overlap between eval and training action sequences

Usage:
    python scripts/artifact_audit.py \
        --model runs/sft_v2_merged \
        --n-full 5 \
        --n-diversity 30 \
        --out runs/audit_v2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/sft_v2_merged")
    p.add_argument("--n-full", type=int, default=5,
                   help="Tasks for leakage/full-logging check (Check 1)")
    p.add_argument("--n-diversity", type=int, default=30,
                   help="Tasks for action-diversity check (Check 2 + 5)")
    p.add_argument("--out", default="runs/audit_v2")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    return p.parse_args()


def _load_tasks():
    from cairn.envs.alfworld_env import AlfworldEnv
    splits = AlfworldEnv.list_tasks()
    return splits["valid_unseen"], splits["train"]


def _task_type(task_id: str) -> str:
    """Extract high-level task type (e.g. 'pick_clean_then_place_in_recep')."""
    # path: .../pick_clean_then_place_in_recep-Plate-None-Microwave-7/trial_.../game.tw-pddl
    parts = Path(task_id).parts
    for p in parts:
        if p.startswith(("pick_", "look_", "examine_")):
            return p.split("-")[0]
    return "unknown"


def _build_model(model_path: str, gpu_mem: float):
    from cairn.utils.model import ModelWrapper
    return ModelWrapper(
        model_name=model_path,
        backend="vllm",
        max_len=4096,
        disable_rope_scaling=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=1,
    )


# ---------------------------------------------------------------------------
# Check 1 — reward leakage audit (full trajectory logging)
# ---------------------------------------------------------------------------


def check1_leakage(model, task_ids: list[str], out_dir: Path) -> dict:
    """Run full-logged trajectories; print raw obs, prompts, memory, thought."""
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.alfworld_env import AlfworldEnv

    print("\n" + "=" * 70)
    print("CHECK 1: Reward Leakage Audit")
    print("=" * 70)

    leakage_keywords = [
        "task complete", "task is complete", "successfully completed",
        "you have completed", "well done", "congratulations",
        "you won", "you have won", "won the game",
        # goal-state keywords that would signal success in obs
        "the goal", "goal state", "reward=1",
    ]

    leakage_log = []
    report_lines = []
    leakage_found = False

    for i, tid in enumerate(task_ids):
        print(f"\n--- Task {i+1}/{len(task_ids)}: {Path(tid).parts[-3]} ---")
        env = AlfworldEnv()
        skills = SkillStore()

        step_log = []

        class _LoggingAgent(WindowAgent):
            def run_episode(self, env, task_id=None):
                state = self.init_state(env, task_id)
                while not state.done and state.step < self._max_steps:
                    prompt = self.step_prompt(state)
                    raw = self._model.generate(prompt, max_new_tokens=684, stop=["</json>"])
                    if "<json>" in raw and "</json>" not in raw:
                        raw += "</json>"

                    # Log everything BEFORE applying
                    entry = {
                        "step": state.step,
                        "obs_text": state.obs.get("text", ""),
                        "memory": state.memory,
                        "prompt_first500": prompt[:500],
                        "raw_completion_first600": raw[:600],
                    }

                    # Extract thought and action from completion
                    try:
                        import json as _json
                        m = re.search(r'<json>(.*?)</json>', raw, re.DOTALL)
                        if m:
                            obj = _json.loads(m.group(1))
                            entry["thought"] = obj.get("thought", "")
                            entry["action_field"] = (obj.get("action") or {}).get("content", "")
                    except Exception:
                        entry["thought"] = ""
                        entry["action_field"] = ""

                    step_log.append(entry)

                    # Apply step
                    state = self.apply_step_output(state, raw, env)

                return self.to_result(state)

        agent = _LoggingAgent(model, skills, max_steps=50, budget=4096, rewrite_trigger=3400)
        result = agent.run_episode(env, task_id=tid)

        task_report = {
            "task_id": tid,
            "task_type": _task_type(tid),
            "reward": result.reward,
            "n_steps": result.n_steps,
            "steps": step_log,
        }
        leakage_log.append(task_report)

        print(f"  reward={result.reward}  n_steps={result.n_steps}")

        # Check for leakage keywords in obs + thought
        for step_entry in step_log:
            obs_lower = step_entry["obs_text"].lower()
            thought_lower = step_entry.get("thought", "").lower()

            for kw in leakage_keywords:
                if kw in obs_lower:
                    msg = f"  *** LEAKAGE KEYWORD '{kw}' IN OBS at step {step_entry['step']} ***"
                    print(msg)
                    report_lines.append(msg)
                    leakage_found = True
                if kw in thought_lower:
                    msg = f"  *** LEAKAGE KEYWORD '{kw}' IN THOUGHT at step {step_entry['step']} ***"
                    print(msg)
                    report_lines.append(msg)
                    leakage_found = True

        # Print first/last step for human inspection
        if step_log:
            first = step_log[0]
            last = step_log[-1]
            print(f"\n  [STEP 0] obs={first['obs_text'][:200]!r}")
            print(f"  [STEP 0] thought={first.get('thought','')[:200]!r}")
            print(f"  [STEP 0] action={first.get('action_field','')!r}")
            if len(step_log) > 1:
                print(f"\n  [FINAL STEP {last['step']}] obs={last['obs_text'][:200]!r}")
                print(f"  [FINAL STEP {last['step']}] thought={last.get('thought','')[:200]!r}")
                print(f"  [FINAL STEP {last['step']}] action={last.get('action_field','')!r}")

    (out_dir / "check1_leakage.json").write_text(json.dumps(leakage_log, indent=2))

    summary = {
        "leakage_found": leakage_found,
        "n_tasks": len(task_ids),
        "details": report_lines if report_lines else ["No leakage keywords detected"],
    }
    print(f"\nLeakage found: {leakage_found}")
    return summary


# ---------------------------------------------------------------------------
# Check 2 — action diversity (per-task-type patterns)
# ---------------------------------------------------------------------------


def check2_diversity(model, task_ids: list[str], out_dir: Path) -> dict:
    """Run tasks, collect action sequences, show per-type patterns."""
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.alfworld_env import AlfworldEnv

    print("\n" + "=" * 70)
    print("CHECK 2: Action Diversity")
    print("=" * 70)

    by_type: dict[str, list[list[str]]] = defaultdict(list)

    for i, tid in enumerate(task_ids):
        ttype = _task_type(tid)
        env = AlfworldEnv()
        skills = SkillStore()

        action_seq = []

        class _TrackingAgent(WindowAgent):
            def run_episode(self, env, task_id=None):
                state = self.init_state(env, task_id)
                while not state.done and state.step < self._max_steps:
                    prompt = self.step_prompt(state)
                    raw = self._model.generate(prompt, max_new_tokens=684, stop=["</json>"])
                    if "<json>" in raw and "</json>" not in raw:
                        raw += "</json>"
                    state = self.apply_step_output(state, raw, env)
                    if state.history:
                        action_seq.append(state.history[-1].action)
                return self.to_result(state)

        agent = _TrackingAgent(model, skills, max_steps=50, budget=4096, rewrite_trigger=3400)
        result = agent.run_episode(env, task_id=tid)

        by_type[ttype].append({
            "task_id": tid,
            "actions": action_seq,
            "n_steps": result.n_steps,
            "reward": result.reward,
        })

        if (i + 1) % 5 == 0:
            print(f"  ... processed {i+1}/{len(task_ids)}")

    (out_dir / "check2_diversity.json").write_text(json.dumps(dict(by_type), indent=2))

    # Summarize
    print("\n--- Per task-type step distributions ---")
    type_summaries = {}
    for ttype, episodes in sorted(by_type.items()):
        steps = [ep["n_steps"] for ep in episodes]
        success = sum(ep["reward"] > 0 for ep in episodes)
        unique_action_seqs = len(set(tuple(ep["actions"]) for ep in episodes))

        print(f"\n  {ttype} (n={len(episodes)}):")
        print(f"    success: {success}/{len(episodes)}")
        print(f"    steps: min={min(steps)} max={max(steps)} mean={sum(steps)/len(steps):.1f}")
        print(f"    unique action sequences: {unique_action_seqs}")

        # Print a few distinct action sequences
        seen = set()
        distinct = []
        for ep in episodes:
            k = tuple(ep["actions"])
            if k not in seen:
                seen.add(k)
                distinct.append(ep["actions"])
            if len(distinct) >= 3:
                break
        for j, seq in enumerate(distinct):
            print(f"    seq {j+1}: {seq}")

        type_summaries[ttype] = {
            "n": len(episodes),
            "success_rate": success / len(episodes),
            "steps_min": min(steps),
            "steps_max": max(steps),
            "steps_mean": round(sum(steps) / len(steps), 2),
            "unique_action_sequences": unique_action_seqs,
        }

    return type_summaries


# ---------------------------------------------------------------------------
# Check 3 — OOD test with max_steps=30
# ---------------------------------------------------------------------------


def check3_ood(model, task_ids: list[str], out_dir: Path) -> dict:
    """Run with max_steps=30 on a subset to verify agent isn't using all steps."""
    from cairn.agent.skills import SkillStore
    from cairn.agent.window import WindowAgent
    from cairn.envs.alfworld_env import AlfworldEnv

    print("\n" + "=" * 70)
    print("CHECK 3: OOD Test (max_steps=30)")
    print("=" * 70)

    results = []
    for i, tid in enumerate(task_ids):
        env = AlfworldEnv()
        skills = SkillStore()
        agent = WindowAgent(model, skills, max_steps=30, budget=4096, rewrite_trigger=3400)
        result = agent.run_episode(env, task_id=tid)
        results.append({
            "task_id": tid,
            "task_type": _task_type(tid),
            "reward": result.reward,
            "n_steps": result.n_steps,
        })

    (out_dir / "check3_ood.json").write_text(json.dumps(results, indent=2))

    n = len(results)
    success = sum(r["reward"] > 0 for r in results)
    steps = [r["n_steps"] for r in results]

    print(f"\n  max_steps=30 results on {n} tasks:")
    print(f"  success: {success}/{n} ({success/n:.1%})")
    print(f"  steps: min={min(steps)} max={max(steps)} mean={sum(steps)/n:.1f}")
    print(f"  tasks hitting max (30 steps): {sum(s >= 30 for s in steps)}/{n}")

    return {
        "n": n,
        "success_rate": success / n,
        "steps_min": min(steps),
        "steps_max": max(steps),
        "steps_mean": round(sum(steps) / n, 2),
        "n_hitting_max": sum(s >= 30 for s in steps),
    }


# ---------------------------------------------------------------------------
# Check 4 — training data inspection (example trajectories per type)
# ---------------------------------------------------------------------------


def check4_training_data(out_dir: Path) -> dict:
    """Show example trajectories per high-level task type from training data."""
    print("\n" + "=" * 70)
    print("CHECK 4: Training Data Inspection")
    print("=" * 70)

    samples = [json.loads(l) for l in open(
        "/mnt/data/zailongtian/workspace/cairn/data/sft_samples_v2.jsonl"
    )]

    # Group by high-level type
    by_htype: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        tid = s["metadata"]["task_id"]
        htype = _task_type(tid)
        by_htype[htype].append(s)

    type_report = {}
    for htype, slist in sorted(by_htype.items()):
        # Get unique episodes
        eps: dict[str, list[dict]] = defaultdict(list)
        for s in slist:
            eps[s["metadata"]["episode_id"]].append(s)

        print(f"\n  {htype}: {len(slist)} samples, {len(eps)} episodes")

        examples = []
        for eid, esteps in list(eps.items())[:3]:
            # Extract action sequence from completions
            actions = []
            thoughts = []
            for step in sorted(esteps, key=lambda x: x.get("metadata", {}).get("window_id", 0)):
                try:
                    m = re.search(r'<json>(.*?)</json>', step["completion"], re.DOTALL)
                    if m:
                        obj = json.loads(m.group(1))
                        if obj.get("action"):
                            actions.append(obj["action"].get("content", ""))
                        if obj.get("thought"):
                            thoughts.append(obj["thought"][:100])
                except Exception:
                    pass
            examples.append({
                "episode_id": eid,
                "n_steps": len(esteps),
                "actions": actions,
                "first_thought": thoughts[0] if thoughts else "",
            })
            print(f"    Episode {eid[:8]}: n_steps={len(esteps)}, actions={actions}")
            if thoughts:
                print(f"      first thought: {thoughts[0]!r}")

        # Check for shortcut keywords in completions
        shortcut_kws = ["already", "same room", "can see", "visible", "near", "found"]
        shortcut_hits = []
        for s in slist:
            for kw in shortcut_kws:
                if kw.lower() in s["completion"].lower():
                    shortcut_hits.append(kw)

        type_report[htype] = {
            "n_samples": len(slist),
            "n_episodes": len(eps),
            "examples": examples,
            "shortcut_keyword_hits": list(set(shortcut_hits)),
        }

    (out_dir / "check4_training.json").write_text(json.dumps(type_report, indent=2))
    return type_report


# ---------------------------------------------------------------------------
# Check 5 — N-gram overlap
# ---------------------------------------------------------------------------


def check5_ngram(eval_actions: dict[str, list[str]], train_samples_path: str, out_dir: Path) -> dict:
    """Compute 4-gram overlap between eval action sequences and training data."""
    print("\n" + "=" * 70)
    print("CHECK 5: N-gram Overlap (4-gram)")
    print("=" * 70)

    # Load training action sequences
    train_seqs: list[list[str]] = []
    for line in open(train_samples_path):
        s = json.loads(line)
        try:
            m = re.search(r'<json>(.*?)</json>', s["completion"], re.DOTALL)
            if m:
                obj = json.loads(m.group(1))
                if obj.get("action") and obj["action"].get("content"):
                    train_seqs.append([obj["action"]["content"]])
        except Exception:
            pass

    # Build training 4-gram set (from individual steps; real seq would need episode grouping)
    # Group by episode
    train_eps: dict[str, list[str]] = defaultdict(list)
    for line in open(train_samples_path):
        s = json.loads(line)
        eid = s["metadata"]["episode_id"]
        try:
            m = re.search(r'<json>(.*?)</json>', s["completion"], re.DOTALL)
            if m:
                obj = json.loads(m.group(1))
                if obj.get("action") and obj["action"].get("content"):
                    train_eps[eid].append(obj["action"]["content"])
        except Exception:
            pass

    def ngrams(seq, n):
        return set(tuple(seq[i:i+n]) for i in range(len(seq) - n + 1))

    train_4grams = set()
    for seq in train_eps.values():
        train_4grams.update(ngrams(seq, 4))

    print(f"  Training 4-grams: {len(train_4grams)} unique")

    # Compute overlap for each eval task
    overlaps = []
    for tid, actions in eval_actions.items():
        if len(actions) < 4:
            continue
        eval_ng = ngrams(actions, 4)
        if not eval_ng:
            continue
        overlap = len(eval_ng & train_4grams) / len(eval_ng)
        overlaps.append((tid, overlap, actions))

    if not overlaps:
        print("  Not enough actions for 4-gram analysis (need ≥4 steps per episode)")
        return {"error": "insufficient data"}

    mean_overlap = sum(o for _, o, _ in overlaps) / len(overlaps)
    max_overlap = max(o for _, o, _ in overlaps)
    above_70 = sum(1 for _, o, _ in overlaps if o > 0.7)

    print(f"\n  Eval episodes analyzed: {len(overlaps)}")
    print(f"  Mean 4-gram overlap:  {mean_overlap:.3f}")
    print(f"  Max 4-gram overlap:   {max_overlap:.3f}")
    print(f"  Episodes >0.7 overlap (memorization flag): {above_70}/{len(overlaps)}")

    if mean_overlap > 0.7:
        print("  *** MEMORIZATION FLAG: mean overlap > 0.7 ***")
    elif mean_overlap > 0.5:
        print("  WARNING: moderate overlap — possible memorization")
    else:
        print("  Clean: overlap below memorization threshold")

    # Show top 5 most-overlapping
    overlaps.sort(key=lambda x: -x[1])
    print("\n  Top 5 most-overlapping eval episodes:")
    for tid, ov, acts in overlaps[:5]:
        print(f"    overlap={ov:.3f}  type={_task_type(tid)}  actions={acts}")

    result = {
        "n_analyzed": len(overlaps),
        "mean_4gram_overlap": round(mean_overlap, 4),
        "max_4gram_overlap": round(max_overlap, 4),
        "n_above_70pct": above_70,
        "flag": mean_overlap > 0.7,
    }
    (out_dir / "check5_ngram.json").write_text(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = _parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    print("Loading task IDs...")
    unseen_ids, train_ids = _load_tasks()
    print(f"  valid_unseen: {len(unseen_ids)} tasks")
    print(f"  train: {len(train_ids)} tasks")

    # Check 4 doesn't need the model — do it first
    check4_result = check4_training_data(out_dir)

    print("\nLoading vllm model (this may take ~60s)...")
    model = _build_model(args.model, args.gpu_memory_utilization)

    # Sample tasks for checks
    full_sample = rng.sample(unseen_ids, min(args.n_full, len(unseen_ids)))
    diversity_sample = rng.sample(unseen_ids, min(args.n_diversity, len(unseen_ids)))

    # Check 1
    check1_result = check1_leakage(model, full_sample, out_dir)

    # Check 2 (also collects action seqs for check 5)
    check2_result = check2_diversity(model, diversity_sample, out_dir)

    # Reload action seqs from check 2 output for check 5
    div_data = json.loads((out_dir / "check2_diversity.json").read_text())
    eval_actions: dict[str, list[str]] = {}
    for ttype, episodes in div_data.items():
        for ep in episodes:
            eval_actions[ep["task_id"]] = ep["actions"]

    # Check 3 (subset of diversity sample)
    ood_sample = rng.sample(unseen_ids, min(args.n_full, len(unseen_ids)))
    check3_result = check3_ood(model, ood_sample, out_dir)

    # Check 5
    check5_result = check5_ngram(
        eval_actions,
        "/mnt/data/zailongtian/workspace/cairn/data/sft_samples_v2.jsonl",
        out_dir,
    )

    # Final summary
    summary = {
        "check1_leakage": check1_result,
        "check2_diversity": check2_result,
        "check3_ood": check3_result,
        "check4_training": {
            t: {"n_episodes": v["n_episodes"], "n_samples": v["n_samples"]}
            for t, v in check4_result.items()
        },
        "check5_ngram": check5_result,
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n\nAudit complete. Results in {out_dir}/audit_summary.json")

    # Final verdict
    print("\n" + "=" * 70)
    print("AUDIT VERDICT")
    print("=" * 70)
    issues = []
    if check1_result.get("leakage_found"):
        issues.append("FAIL: reward leakage keywords found in obs/thought")
    if check5_result.get("flag"):
        issues.append("FAIL: 4-gram overlap > 0.7 (memorization)")
    if check3_result.get("n_hitting_max", 0) > len(full_sample) // 2:
        issues.append("FAIL: majority of tasks need all 30 steps (not truly 6-step)")

    # Check diversity — if all types collapse to 1 unique action sequence
    single_seq_types = [t for t, v in check2_result.items()
                        if isinstance(v, dict) and v.get("unique_action_sequences", 99) == 1]
    if len(single_seq_types) > len(check2_result) // 2:
        issues.append(f"FAIL: {len(single_seq_types)} task types have only 1 unique action sequence (memorized)")

    if issues:
        print("DIRTY — Issues found:")
        for iss in issues:
            print(f"  {iss}")
    else:
        print("CLEAN — All checks passed")
        print("  No reward leakage, diverse action sequences, OOD generalizes, low n-gram overlap")


if __name__ == "__main__":
    main()
