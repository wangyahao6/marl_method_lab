"""CLEAR-style Value Cloning (masked legal-action Q-MSE) for continual value-based MARL.

Adapts the value-cloning penalty of CLEAR (Rolnick et al., NeurIPS 2019) to
value-decomposition networks (VDN / QMIX, recurrent or population-invariant
attention) on the shared episodic preference memory:

    L_VC(h) = (1 / |A_legal(h)|) * sum_{a in A_legal(h)} (Q_theta(h, a) - Q_ref(h, a))^2

Reference Q-values stay frozen at the values stored when each task's memory pool
was collected (no validation-gated reference refresh).  Cross-task reduction uses
the same equal-weight average over active historical tasks as PEAR.
"""
from math import isfinite

import torch as th

from learners.action_set_preference import ActionSetPreference, batch_episodes, decision_masks, unroll

METHOD = "value_cloning"
DEFAULTS = dict(weight=1.0)


def validate_settings(values):
    """Validate and fill defaults for the ``value_cloning`` protocol block."""
    if not isinstance(values, dict):
        raise ValueError(f"{METHOD} settings must be a JSON object")
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{METHOD} has unsupported keys: {sorted(unknown)}")
    options = {**DEFAULTS, **values}
    weight = options["weight"]
    if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
        raise ValueError(f"{METHOD}.weight must be finite and nonnegative")
    return options


def value_cloning_loss(current_q, reference_q, legal, decisions):
    """Masked MSE between current and frozen reference Q-values on legal actions.

    Each valid decision step (alive agent with at least one legal action)
    contributes the mean squared error across its legal actions, and the task
    loss averages equally over valid decision steps in the sampled batch.
    Illegal actions are excluded via ``th.where`` so non-finite values on
    masked entries cannot leak into the loss or gradients.
    """
    legal = legal.bool()
    decisions = decisions.bool()
    legal_counts = legal.sum(dim=-1)
    valid = decisions & (legal_counts > 0)
    active_actions = legal & valid.unsqueeze(-1)

    ref_detached = reference_q.detach()
    zeros = th.zeros_like(current_q)
    diff = th.where(active_actions, current_q - ref_detached, zeros)
    state_loss = diff.square().sum(dim=-1) / legal_counts.clamp_min(1)
    state_loss = th.where(valid, state_loss, th.zeros_like(state_loss))

    valid_count = valid.sum()
    loss = state_loss.sum() / valid_count.clamp_min(1)

    with th.no_grad():
        diff_detached = diff.detach()
        action_count = active_actions.sum()
        action_denom = action_count.clamp_min(1)
        q_mse = diff_detached.square().sum() / action_denom
        q_rmse = q_mse.sqrt()
        q_mae = diff_detached.abs().sum() / action_denom
        q_shift = diff_detached.sum() / action_denom
        nonzero = (valid & (state_loss.detach() > 0)).sum()

        if legal.size(-1) >= 2:
            multi_action = decisions & (legal_counts >= 2)
            masked_ref = ref_detached.masked_fill(~legal, -th.inf)
            best_two = masked_ref.topk(2, dim=-1).indices
            first, second = ref_detached.gather(-1, best_two).unbind(dim=-1)
            unique_top1 = multi_action & (first > second)
            greedy = current_q.detach().masked_fill(~legal, -th.inf).argmax(dim=-1)
            flips = (unique_top1 & (greedy != best_two[..., 0])).sum()
            top1_states = unique_top1.sum()
        else:
            flips = valid_count.new_zeros(())
            top1_states = valid_count.new_zeros(())

        summary = th.stack((
            loss.detach(),
            valid_count.to(loss.dtype),
            decisions.sum().to(loss.dtype),
            nonzero.to(loss.dtype),
            flips.to(loss.dtype),
            top1_states.to(loss.dtype),
            action_count.to(loss.dtype),
            q_mse,
            q_mae,
            q_shift,
            q_rmse,
        ))
    return loss, valid_count, summary


def value_cloning_statistics(summary):
    (loss, valid, decisions, nonzero, flips, top1_states,
     legal_actions, q_mse, q_mae, q_shift, q_rmse) = summary
    return dict(
        loss=loss if valid else None,
        valid_states=int(valid),
        decision_states=int(decisions),
        coverage=valid / decisions if decisions else None,
        nonzero_loss_states=int(nonzero),
        top1_flips=int(flips),
        top1_states=int(top1_states),
        top1_flip_rate=flips / top1_states if top1_states else None,
        legal_actions=int(legal_actions),
        q_mse=q_mse if legal_actions else None,
        q_rmse=q_rmse if legal_actions else None,
        q_mae=q_mae if legal_actions else None,
        q_mean_signed_shift=q_shift if legal_actions else None,
    )


class ValueCloningPreference(ActionSetPreference):
    """Episodic value-cloning regularizer compatible with VDN, QMIX and PIA."""

    statistics = staticmethod(value_cloning_statistics)

    def task_loss(self, mac, pool, episodes):
        batch, _ = batch_episodes(
            episodes, self.scheme, self.groups, mac.args.device, pool=pool,
            include_good=False, include_old_q=True,
        )
        legal, decisions = decision_masks(batch)
        current_q = unroll(mac, batch, batch.max_seq_length - 1)
        return value_cloning_loss(current_q, batch["old_q_values"][:, :-1], legal, decisions)
