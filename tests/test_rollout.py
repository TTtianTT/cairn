"""Tests for cairn.training.rollout — no GPU, no real env."""

from __future__ import annotations

from cairn.training.rollout import (
    RolloutBatch,
    RolloutSampler,
    Trajectory,
    TrajectoryStep,
    filter_informative_batches,
)

# ---------------------------------------------------------------------------
# Stub model + env
# ---------------------------------------------------------------------------

_VALID_JSON = (
    '<json>\n{"thought": "t", "action": {"type": "interact", "content": "look"}}\n</json>'
)


class _StubModel:
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    _call_count = 0

    def generate(self, prompt, max_new_tokens=684, stop=None, **kwargs):
        return self.generate_batch([prompt], max_new_tokens, stop, **kwargs)[0]

    def generate_batch(self, prompts, max_new_tokens=684, stop=None, **kwargs):
        _StubModel._call_count += 1
        return [_VALID_JSON for _ in prompts]


def _env_factory(done_after=1):
    step_count = {"n": 0}

    class _Env:
        def reset(self, task_id=None):
            return {"text": "obs", "admissible_actions": ["look", "go north"]}

        def step(self, action):
            step_count["n"] += 1
            done = step_count["n"] >= done_after
            return (
                {"text": "next", "admissible_actions": ["look"], "task_id": "t1"},
                float(done),
                done,
                {},
            )

        def close(self):
            pass

    return lambda: _Env()


# ---------------------------------------------------------------------------
# filter_informative_batches
# ---------------------------------------------------------------------------


def test_filter_zero_variance_batch_removed(tmp_path):
    b = RolloutBatch(
        task_id="t1",
        trajectories=[
            Trajectory(task_id="t1", rollout_id=0, reward=0.0, outcome=0.0),
            Trajectory(task_id="t1", rollout_id=1, reward=0.0, outcome=0.0),
        ],
        rewards=[0.0, 0.0],
    )
    result = filter_informative_batches([b])
    assert result == []


def test_filter_keeps_mixed_rewards(tmp_path):
    b = RolloutBatch(
        task_id="t1",
        trajectories=[
            Trajectory(task_id="t1", rollout_id=0, reward=1.0, outcome=1.0),
            Trajectory(task_id="t1", rollout_id=1, reward=0.0, outcome=0.0),
        ],
        rewards=[1.0, 0.0],
    )
    result = filter_informative_batches([b])
    assert len(result) == 1


def test_filter_multiple_batches(tmp_path):
    uniform = RolloutBatch("t1", [], rewards=[1.0, 1.0])
    mixed = RolloutBatch("t2", [], rewards=[1.0, 0.0])
    result = filter_informative_batches([uniform, mixed])
    assert len(result) == 1
    assert result[0].task_id == "t2"


# ---------------------------------------------------------------------------
# RolloutSampler
# ---------------------------------------------------------------------------


def test_rollout_batch_has_k_trajectories(tmp_path):
    model = _StubModel()
    sampler = RolloutSampler(
        model,
        str(tmp_path / "skills"),
        k=3,
        budget=4096,
        rewrite_trigger=3400,
        max_steps=2,
    )
    batch = sampler.sample_task("task_001", _env_factory(done_after=1))
    assert isinstance(batch, RolloutBatch)
    assert len(batch.trajectories) == 3
    assert len(batch.rewards) == 3


def test_trajectory_steps_recorded(tmp_path):
    model = _StubModel()
    sampler = RolloutSampler(
        model,
        str(tmp_path / "skills"),
        k=2,
        budget=4096,
        rewrite_trigger=3400,
        max_steps=3,
    )
    batch = sampler.sample_task("task_002", _env_factory(done_after=3))
    for traj in batch.trajectories:
        assert len(traj.steps) > 0
        step = traj.steps[0]
        assert isinstance(step, TrajectoryStep)
        assert step.prompt
        assert step.completion


def test_shaped_reward_parse_failure_penalty(tmp_path):
    """Parse failures should reduce shaped reward below raw outcome."""

    class _BadModel(_StubModel):
        def generate_batch(self, prompts, max_new_tokens=684, stop=None, **kwargs):
            return ["not valid json" for _ in prompts]

    model = _BadModel()
    sampler = RolloutSampler(
        model,
        str(tmp_path / "skills"),
        k=1,
        budget=4096,
        rewrite_trigger=3400,
        max_steps=2,
        parse_failure_penalty=0.1,
    )
    batch = sampler.sample_task("task_003", _env_factory(done_after=2))
    traj = batch.trajectories[0]
    # Parse failures → shaped reward < raw outcome
    assert traj.reward < traj.outcome


def test_shaped_reward_no_penalty_on_success(tmp_path):
    """Clean success (no parse failures, no memory excess) → reward ≈ 1."""
    model = _StubModel()
    sampler = RolloutSampler(
        model,
        str(tmp_path / "skills"),
        k=1,
        budget=4096,
        rewrite_trigger=3400,
        max_steps=2,
        parse_failure_penalty=0.0,
        memory_excess_penalty=0.0,
    )
    batch = sampler.sample_task("task_004", _env_factory(done_after=1))
    traj = batch.trajectories[0]
    assert traj.reward >= 0.9  # should be close to 1.0


def test_sample_batch_returns_one_per_task(tmp_path):
    model = _StubModel()
    sampler = RolloutSampler(
        model,
        str(tmp_path / "skills"),
        k=2,
        budget=4096,
        rewrite_trigger=3400,
        max_steps=1,
    )
    batches = sampler.sample_batch(
        ["t1", "t2", "t3"],
        _env_factory(done_after=1),
    )
    assert len(batches) == 3
    for b, tid in zip(batches, ["t1", "t2", "t3"]):
        assert b.task_id == tid
