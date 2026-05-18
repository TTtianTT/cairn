"""RLOO (Reinforce Leave-One-Out) policy gradient loss for CAIRN.

For each task with K rollouts:
  A_i = r_i - mean(r_{j≠i})     # leave-one-out baseline

Per trajectory step the loss is:
  L_step = -A_i * mean_t( log π(y_t | context_t) )
         + kl_beta * mean_t( log π(y_t) - log π_ref(y_t) )

The total loss is the mean over all (traj, step) pairs in the batch with
non-zero advantage (zero-advantage pairs are skipped for efficiency).

Each (prompt, completion) pair is forwarded independently because each step
has a different context — gradients are accumulated across steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812

if TYPE_CHECKING:
    from cairn.training.rollout import RolloutBatch


# ---------------------------------------------------------------------------
# Advantage computation
# ---------------------------------------------------------------------------


def compute_rloo_advantages(rewards: list[float]) -> list[float]:
    """Leave-one-out baseline: A_i = r_i - mean(r_{j≠i}).

    For K=1 there is no baseline; all advantages are 0.
    """
    k = len(rewards)
    if k <= 1:
        return [0.0] * k
    total = sum(rewards)
    return [r - (total - r) / (k - 1) for r in rewards]


# ---------------------------------------------------------------------------
# Per-step loss
# ---------------------------------------------------------------------------


def compute_step_loss(
    policy: Any,
    ref_model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
    advantage: float,
    kl_beta: float,
    *,
    max_seq_len: int = 4096,
) -> tuple[torch.Tensor, float]:
    """Compute RLOO loss for one (prompt, completion) step.

    Returns ``(loss_tensor, kl_scalar)`` where ``loss_tensor`` has a gradient
    graph attached (ready for ``.backward()``).

    The computation graph is NOT retained after ``.backward()``.  Call this
    inside a gradient-accumulation loop and call ``optimizer.step()`` once at
    the end.
    """
    device = next(policy.parameters()).device

    # Tokenize prompt and completion separately to avoid BOS duplication
    prompt_ids: torch.Tensor = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=True
    ).input_ids[0]
    comp_ids: torch.Tensor = tokenizer(
        completion, return_tensors="pt", add_special_tokens=False
    ).input_ids[0]

    # Enforce length budget
    max_comp = max_seq_len - len(prompt_ids)
    if max_comp <= 0 or len(comp_ids) == 0:
        # Prompt itself exceeds budget; contribute nothing
        dummy = torch.tensor(0.0, requires_grad=True, device=device)
        return dummy, 0.0

    comp_ids = comp_ids[:max_comp]
    comp_len = len(comp_ids)

    input_ids = torch.cat([prompt_ids, comp_ids]).unsqueeze(0).to(device)  # [1, T]
    prompt_len = len(prompt_ids)

    # Policy forward (gradients flow through this)
    logits: torch.Tensor = policy(input_ids=input_ids).logits[0]  # [T, vocab]

    # Ref model forward (no gradient)
    with torch.no_grad():
        ref_logits: torch.Tensor = ref_model(input_ids=input_ids).logits[0]

    # Logits that predict the completion tokens:
    # logits[prompt_len-1 .. prompt_len+comp_len-2] → comp_ids[0..comp_len-1]
    start = prompt_len - 1
    end = prompt_len + comp_len - 1
    policy_comp = logits[start:end]       # [comp_len, vocab]
    ref_comp = ref_logits[start:end]      # [comp_len, vocab]

    comp_ids_dev = comp_ids.to(device)

    log_probs = F.log_softmax(policy_comp, dim=-1)
    ref_log_probs = F.log_softmax(ref_comp, dim=-1)

    # Gather token-level log-probs: [comp_len]
    token_lp = log_probs.gather(1, comp_ids_dev.unsqueeze(1)).squeeze(1)
    ref_token_lp = ref_log_probs.gather(1, comp_ids_dev.unsqueeze(1)).squeeze(1)

    # Policy gradient: -A * mean(log π)
    pg_loss = -advantage * token_lp.mean()

    # KL: mean( log π - log π_ref )  — gradient flows through log π only
    kl = (token_lp - ref_token_lp.detach()).mean()
    kl_scalar = kl.item()

    loss = pg_loss + kl_beta * kl
    return loss, kl_scalar


# ---------------------------------------------------------------------------
# KL beta schedule
# ---------------------------------------------------------------------------


def linear_kl_schedule(
    step: int,
    *,
    total_steps: int = 1000,
    beta_start: float = 0.02,
    beta_end: float = 0.005,
) -> float:
    """Linearly decay KL coefficient from beta_start to beta_end."""
    t = min(step, total_steps) / total_steps
    return beta_start - (beta_start - beta_end) * t


# ---------------------------------------------------------------------------
# RLOOTrainer
# ---------------------------------------------------------------------------


@dataclass
class RLOOMetrics:
    loss: float = 0.0
    pg_loss: float = 0.0
    kl: float = 0.0
    kl_beta: float = 0.0
    n_steps_trained: int = 0
    n_steps_skipped: int = 0
    mean_advantage: float = 0.0
    mean_outcome: float = 0.0
    extra: dict = field(default_factory=dict)


class RLOOTrainer:
    """Wraps policy + optimizer and drives one RLOO training step.

    Usage::

        trainer = RLOOTrainer(policy, ref_model, tokenizer, optimizer, scheduler)
        metrics = trainer.train_step(rollout_batches)
        if step % 200 == 0:
            trainer.sync_ref()
    """

    def __init__(
        self,
        policy: Any,
        ref_model: Any,
        tokenizer: Any,
        optimizer: Any,
        scheduler: Any | None = None,
        *,
        kl_beta_fn: Any = None,       # callable(step) -> float; defaults to linear_kl_schedule
        grad_clip: float = 1.0,
        max_seq_len: int = 4096,
    ) -> None:
        self.policy = policy
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.scheduler = scheduler
        self._kl_beta_fn = kl_beta_fn or linear_kl_schedule
        self._grad_clip = grad_clip
        self._max_seq_len = max_seq_len
        self._global_step = 0

    def train_step(self, batches: list[RolloutBatch]) -> RLOOMetrics:
        """Forward + backward over all rollouts in *batches*, then step optimizer."""
        kl_beta = self._kl_beta_fn(self._global_step)

        # Build (trajectory, advantage) pairs
        weighted_trajs: list[tuple[Any, float]] = []  # (Trajectory, advantage)
        outcome_sum = 0.0
        n_trajs_total = 0
        for batch in batches:
            advs = compute_rloo_advantages(batch.rewards)
            for traj, adv in zip(batch.trajectories, advs):
                n_trajs_total += 1
                outcome_sum += traj.outcome
                if abs(adv) >= 1e-8:
                    weighted_trajs.append((traj, adv))

        # Count non-skipped steps for normalization
        n_total_steps = sum(len(t.steps) for t, _ in weighted_trajs)
        n_skipped = sum(len(t.steps) for t in _all_trajs(batches)) - n_total_steps

        if n_total_steps == 0:
            self._global_step += 1
            return RLOOMetrics(
                kl_beta=kl_beta,
                n_steps_skipped=n_skipped,
                mean_outcome=outcome_sum / max(n_trajs_total, 1),
            )

        self.optimizer.zero_grad()
        self.policy.train()

        total_loss = 0.0
        total_kl = 0.0
        total_adv = 0.0
        n_trained = 0

        for traj, adv in weighted_trajs:
            for step in traj.steps:
                loss, kl_val = compute_step_loss(
                    self.policy,
                    self.ref_model,
                    self.tokenizer,
                    step.prompt,
                    step.completion,
                    adv,
                    kl_beta,
                    max_seq_len=self._max_seq_len,
                )
                # Normalise by total step count so gradient scale is stable
                (loss / n_total_steps).backward()
                total_loss += loss.item()
                total_kl += kl_val
                total_adv += adv
                n_trained += 1

        # Gradient clip + optimizer
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.policy.parameters() if p.requires_grad],
            self._grad_clip,
        )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self._global_step += 1

        return RLOOMetrics(
            loss=total_loss / n_trained,
            kl=total_kl / n_trained,
            kl_beta=kl_beta,
            n_steps_trained=n_trained,
            n_steps_skipped=n_skipped,
            mean_advantage=total_adv / n_trained,
            mean_outcome=outcome_sum / max(n_trajs_total, 1),
        )

    def sync_ref(self) -> None:
        """Copy current policy weights into the frozen ref model (π_ref ← π)."""
        self.ref_model.eval()
        for p_ref, p_pol in zip(self.ref_model.parameters(), self.policy.parameters()):
            p_ref.data.copy_(p_pol.data.detach())


def _all_trajs(batches: list[RolloutBatch]) -> list[Any]:
    return [t for b in batches for t in b.trajectories]
