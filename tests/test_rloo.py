"""Tests for cairn.training.rloo — no GPU required (CPU tensors)."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from cairn.training.rloo import (
    RLOOMetrics,
    RLOOTrainer,
    compute_rloo_advantages,
    compute_step_loss,
    linear_kl_schedule,
)
from cairn.training.rollout import RolloutBatch, Trajectory, TrajectoryStep

# ---------------------------------------------------------------------------
# Advantage tests
# ---------------------------------------------------------------------------


def test_rloo_advantages_basic():
    rewards = [1.0, 0.0, 0.0]
    advs = compute_rloo_advantages(rewards)
    # A_0 = 1 - mean(0, 0) = 1.0
    assert abs(advs[0] - 1.0) < 1e-6
    # A_1 = 0 - mean(1, 0) = -0.5
    assert abs(advs[1] - (-0.5)) < 1e-6
    assert abs(advs[2] - (-0.5)) < 1e-6


def test_rloo_advantages_all_same():
    rewards = [1.0, 1.0, 1.0]
    advs = compute_rloo_advantages(rewards)
    assert all(abs(a) < 1e-6 for a in advs)


def test_rloo_advantages_k1():
    advs = compute_rloo_advantages([0.5])
    assert advs == [0.0]


def test_rloo_advantages_k2():
    rewards = [1.0, 0.0]
    advs = compute_rloo_advantages(rewards)
    # A_0 = 1 - 0 = 1.0,  A_1 = 0 - 1 = -1.0
    assert abs(advs[0] - 1.0) < 1e-6
    assert abs(advs[1] - (-1.0)) < 1e-6


# ---------------------------------------------------------------------------
# KL schedule
# ---------------------------------------------------------------------------


def test_linear_kl_schedule_endpoints():
    assert linear_kl_schedule(0, total_steps=100, beta_start=0.02, beta_end=0.005) == 0.02
    beta_end = linear_kl_schedule(100, total_steps=100, beta_start=0.02, beta_end=0.005)
    assert abs(beta_end - 0.005) < 1e-7


def test_linear_kl_schedule_monotone():
    betas = [linear_kl_schedule(s, total_steps=100) for s in range(0, 101, 10)]
    assert all(betas[i] >= betas[i + 1] for i in range(len(betas) - 1))


# ---------------------------------------------------------------------------
# Minimal stub model for compute_step_loss
# ---------------------------------------------------------------------------


class _TinyLM(nn.Module):
    """1-layer LM with vocab=32 and hidden=8 — CPU-only stub."""

    VOCAB = 32
    HIDDEN = 8

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(self.VOCAB, self.HIDDEN)
        self.lm_head = nn.Linear(self.HIDDEN, self.VOCAB, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        h = self.embed(input_ids)
        logits = self.lm_head(h)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class _TinyTokenizer:
    """Deterministic tokenizer: each char → its ASCII code mod VOCAB."""

    VOCAB = _TinyLM.VOCAB

    def __call__(self, text: str, return_tensors=None, add_special_tokens=True):
        ids = [ord(c) % self.VOCAB for c in text]
        if add_special_tokens:
            ids = [1] + ids  # fake BOS

        class _Enc:
            pass

        enc = _Enc()
        enc.input_ids = torch.tensor([ids])
        return enc


# ---------------------------------------------------------------------------
# compute_step_loss
# ---------------------------------------------------------------------------


def test_compute_step_loss_returns_tensor():
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()

    loss, kl = compute_step_loss(policy, ref, tok, "hello ", "world", 1.0, 0.02)
    assert isinstance(loss, torch.Tensor)
    assert loss.requires_grad
    assert isinstance(kl, float)


def test_compute_step_loss_zero_advantage_near_zero_pg():
    """With A=0, policy gradient contribution is zero; only KL remains."""
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()

    loss, kl = compute_step_loss(policy, ref, tok, "abc ", "def", 0.0, 0.0)
    # A=0, kl_beta=0 → loss should be near zero
    assert abs(loss.item()) < 1e-4


def test_compute_step_loss_fresh_model_zero_kl():
    """Identical policy and ref → KL ≈ 0."""
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()

    _, kl = compute_step_loss(policy, ref, tok, "prompt ", "completion", 1.0, 0.02)
    # Fresh identical weights → KL should be 0 (log_π = log_π_ref)
    assert abs(kl) < 1e-5


def test_compute_step_loss_gradient_exists():
    """Backward should populate gradients on policy parameters."""
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()

    loss, _ = compute_step_loss(policy, ref, tok, "a ", "bc", 1.0, 0.02)
    loss.backward()
    has_grad = any(p.grad is not None for p in policy.parameters())
    assert has_grad


# ---------------------------------------------------------------------------
# RLOOTrainer
# ---------------------------------------------------------------------------


def _make_batch(k: int = 3, n_steps: int = 2, rewards: list[float] | None = None) -> RolloutBatch:
    if rewards is None:
        rewards = [1.0 if i == 0 else 0.0 for i in range(k)]
    trajs = []
    for i in range(k):
        steps = [
            TrajectoryStep(prompt=f"p{i}{s} ", completion=f"c{i}{s}", window_id=0, step_idx=s)
            for s in range(n_steps)
        ]
        trajs.append(Trajectory(
            task_id="task", rollout_id=i,
            steps=steps, outcome=rewards[i], reward=rewards[i],
        ))
    return RolloutBatch(task_id="task", trajectories=trajs, rewards=rewards)


def test_trainer_train_step_returns_metrics():
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=1e-3)

    trainer = RLOOTrainer(policy, ref, tok, opt)
    batch = _make_batch(k=2, n_steps=1, rewards=[1.0, 0.0])
    metrics = trainer.train_step([batch])

    assert isinstance(metrics, RLOOMetrics)
    assert metrics.n_steps_trained > 0


def test_trainer_sync_ref_copies_weights():
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=1.0)

    # Modify policy weights
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.ones_like(p))

    trainer = RLOOTrainer(policy, ref, tok, opt)
    trainer.sync_ref()

    # Ref should now match policy
    for p_ref, p_pol in zip(ref.parameters(), policy.parameters()):
        assert torch.allclose(p_ref, p_pol)


def test_trainer_all_same_reward_no_grad_step():
    """All-same rewards → all advantages 0 → no gradient update."""
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=1e-3)

    before = [p.data.clone() for p in policy.parameters()]
    trainer = RLOOTrainer(policy, ref, tok, opt)
    batch = _make_batch(k=2, n_steps=2, rewards=[0.5, 0.5])
    metrics = trainer.train_step([batch])

    assert metrics.n_steps_trained == 0
    # Weights should be unchanged
    for p, b in zip(policy.parameters(), before):
        assert torch.allclose(p.data, b)


def test_trainer_global_step_increments():
    policy = _TinyLM()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = _TinyTokenizer()
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=1e-4)

    trainer = RLOOTrainer(policy, ref, tok, opt)
    assert trainer._global_step == 0
    trainer.train_step([_make_batch()])
    assert trainer._global_step == 1
    trainer.train_step([_make_batch()])
    assert trainer._global_step == 2
