"""Random-policy smoke test for Phase 0 infrastructure validation."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAIRN smoke test (random policy)")
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--split", default="train",
                   choices=["train", "valid_seen", "valid_unseen"])
    p.add_argument("--run-id", default="smoke")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    from cairn.envs.alfworld_env import AlfworldEnv
    from cairn.utils.logger import TrajectoryLogger

    # Sample distinct task_ids so each episode tests a different game.
    # This also exercises task_id routing (the pre-2026-05-19 bug would make
    # all episodes run the same game regardless of the task_id passed here).
    all_ids = AlfworldEnv.list_tasks()[args.split]
    task_ids = rng.sample(all_ids, min(args.n_episodes, len(all_ids)))

    results = []
    obs_texts = []
    for ep, task_id in enumerate(task_ids):
        env = AlfworldEnv()
        logger = TrajectoryLogger(args.run_id, ep)
        obs = env.reset(task_id=task_id)

        # Routing check: env must load the requested game.
        loaded_id = obs.get("task_id", "")
        if loaded_id != task_id:
            print(f"  WARNING ep {ep}: requested {task_id!r} but got {loaded_id!r}")

        obs_texts.append(obs["text"])
        step = 0
        done = False
        won = False

        logger.log("obs", obs["text"], step=step, window_id=0)

        while not done and step < args.max_steps:
            actions = obs["admissible_actions"]
            if not actions:
                break
            action = rng.choice(actions)
            logger.log("action", action, step=step, window_id=0)

            obs, reward, done, info = env.step(action)
            step += 1
            logger.log("obs", obs["text"], step=step, window_id=0)

            if done:
                won = reward > 0

        logger.close()
        results.append({"episode": ep, "task_id": task_id, "steps": step, "won": won})
        print(f"  ep {ep:3d}  steps={step:3d}  won={won}  task={Path(task_id).parts[-3]}")

    n_won = sum(r["won"] for r in results)
    mean_steps = sum(r["steps"] for r in results) / len(results)

    # Diversity check: distinct task_ids should produce distinct initial obs.
    n_unique_obs = len(set(obs_texts))
    routing_ok = n_unique_obs == len(task_ids)
    if not routing_ok:
        print(
            f"\n  ROUTING WARNING: {n_unique_obs}/{len(task_ids)} unique initial obs "
            f"for {len(task_ids)} distinct task_ids. "
            "If <expected, reset() may not be routing task_ids correctly."
        )
    else:
        print(f"\n  Routing check: {n_unique_obs}/{len(task_ids)} distinct obs — OK")

    summary = {
        "run_id": args.run_id,
        "split": args.split,
        "n_episodes": len(results),
        "random_success_rate": n_won / len(results),
        "mean_episode_length": mean_steps,
        "routing_ok": routing_ok,
        "n_unique_initial_obs": n_unique_obs,
        "episodes": results,
        "ts": time.time(),
    }

    out_path = Path("runs") / args.run_id / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    print(
        f"random_success_rate={summary['random_success_rate']:.3f}  "
        f"mean_episode_length={summary['mean_episode_length']:.1f}"
    )
    print(f"Summary written to {out_path}")

    if os.environ.get("WANDB_API_KEY"):
        import wandb

        run = wandb.init(
            project="cairn",
            name=f"smoke-{int(time.time())}",
            config={"n_episodes": args.n_episodes, "max_steps": args.max_steps,
                    "policy": "random", "split": args.split},
        )
        wandb.log({
            "random_success_rate": summary["random_success_rate"],
            "mean_episode_length": summary["mean_episode_length"],
            "routing_ok": int(routing_ok),
        })
        run.finish()


if __name__ == "__main__":
    main()
