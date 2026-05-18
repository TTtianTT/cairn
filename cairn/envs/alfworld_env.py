from __future__ import annotations

import itertools
import os
import random
from typing import Any

_ALFWORLD_DATA_ENV = "ALFWORLD_DATA"


def _data_dir_has_games(data_dir: str) -> bool:
    """Return True if data_dir contains at least one ALFWorld game file."""
    import glob

    pattern = os.path.join(data_dir, "**", "game.tw-pddl")
    try:
        return bool(next(iter(glob.iglob(pattern, recursive=True)), None))
    except Exception:
        return False


def _check_deps() -> None:
    try:
        import alfworld.agents.environment  # noqa: F401
    except ImportError as e:
        raise OSError(
            "alfworld is not installed. Install with:\n"
            "  pip install alfworld\n"
            "Then download data with:\n"
            "  alfworld-download"
        ) from e

    data_dir = os.environ.get(_ALFWORLD_DATA_ENV, "")
    if not data_dir or not os.path.isdir(data_dir) or not _data_dir_has_games(data_dir):
        raise OSError(
            f"ALFWorld game data not found in {data_dir!r}. "
            "Run `alfworld-download` to fetch the dataset."
        )


def _build_config(data_dir: str) -> dict[str, Any]:
    """Build the minimum config dict AlfredTWEnv expects."""
    train_path = os.path.join(data_dir, "json_2.1.1", "train")
    eval_id_path = os.path.join(data_dir, "json_2.1.1", "valid_seen")
    eval_ood_path = os.path.join(data_dir, "json_2.1.1", "valid_unseen")
    return {
        "dataset": {
            "data_path": train_path,
            "eval_id_data_path": eval_id_path,
            "eval_ood_data_path": eval_ood_path,
            "num_train_games": 0,   # 0 = use all
            "num_eval_games": 0,
        },
        "env": {
            "type": "AlfredTWEnv",
            "regen_graph": False,
            "domain_randomization": False,
            "task_types": [1, 2, 3, 4, 5, 6],
            "expert_type": "handcoded",
            "goal_desc_human_anns_prob": 0.0,
        },
        "general": {
            "training_method": "dqn",
        },
        "rl": {
            "training": {
                "max_nb_steps_per_episode": 50,
            }
        },
        "logic": {
            "domain": os.path.join(
                data_dir, "logic", "alfred.pddl"
            ),
            "grammar": os.path.join(
                data_dir, "logic", "alfred.twl2"
            ),
        },
    }


class AlfworldEnv:
    """Thin wrapper around ALFWorld's textworld mode.

    Interface:
        reset(task_id) -> obs_dict
        step(action) -> (obs_dict, reward, done, info)
    Reward is outcome-only: 0 at every step, 1 at done+won.
    """

    def __init__(self) -> None:
        _check_deps()
        from alfworld.agents.environment import get_environment

        data_dir = os.environ[_ALFWORLD_DATA_ENV]
        config = _build_config(data_dir)

        alfred_tw_env_cls = get_environment("AlfredTWEnv")
        tw_env = alfred_tw_env_cls(config, train_eval="train")
        self._env = tw_env.init_env(batch_size=1)
        self._game_files: list[str] = list(tw_env.game_files)
        self._done: bool = False

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str | None = None) -> dict[str, Any]:
        if task_id is not None:
            # Inject specific game file as the next item the cycling iterator yields.
            # TextworldBatchGymEnv.reset() calls next(_gamefiles_iterator) once per
            # batch member; prepending here ensures the right game loads without
            # touching private internals of SyncBatchEnv.
            self._env._gamefiles_iterator = itertools.chain(
                [task_id], self._env._gamefiles_iterator
            )
        obs, infos = self._env.reset()
        self._done = False
        return self._pack_obs(obs, infos)

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict]:
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")
        obs, scores, dones, infos = self._env.step([action])
        done = bool(dones[0])
        self._done = done
        won = bool(infos.get("won", [False])[0])
        reward = 1.0 if (done and won) else 0.0
        packed = self._pack_obs(obs, infos)
        return packed, reward, done, packed["info"]

    # ------------------------------------------------------------------
    # Task enumeration
    # ------------------------------------------------------------------

    @staticmethod
    def list_tasks() -> dict[str, list[str]]:
        """Return task id lists for train and unseen-eval splits.

        Keys:
          "train"        — all 3553 training game files
          "valid_seen"   — 140 in-distribution eval games (eval_in_distribution)
          "valid_unseen" — 134 out-of-distribution eval games (eval_out_of_distribution)
        """
        _check_deps()
        from alfworld.agents.environment import get_environment

        data_dir = os.environ[_ALFWORLD_DATA_ENV]
        config = _build_config(data_dir)

        alfred_tw_env_cls = get_environment("AlfredTWEnv")

        def _ids(split: str) -> list[str]:
            env = alfred_tw_env_cls(config, train_eval=split)
            return sorted(set(str(f) for f in env.game_files))

        return {
            "train": _ids("train"),
            "valid_seen": _ids("eval_in_distribution"),
            "valid_unseen": _ids("eval_out_of_distribution"),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pack_obs(obs: list[str], infos: dict) -> dict[str, Any]:
        text = obs[0] if obs else ""
        admissible = infos.get("admissible_commands", [[]])[0]
        return {
            "text": text,
            "admissible_actions": list(admissible),
            "task_id": (infos.get("extra.gamefile") or [""])[0],
            "info": {
                k: v[0] if isinstance(v, list) and v else v
                for k, v in infos.items()
            },
        }
