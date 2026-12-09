"""Q-output sensitivity importance used by Online EWC and MAS.

This is a port of MEAL's ``make_q_importance_fn`` for the VDN Q-network
(``references/meal/upstream/experiments/algos/vdn.py``).  It is *not* a policy
Fisher estimate: for every stored timestep the squared Q vector is summed over
all agents and actions, differentiated with respect to the agent parameters,
and the squared gradient is accumulated.  Illegal actions are not masked to
large negative values here; only timesteps that are not part of a real
transition (``filled``) are skipped.

Adaptation for this repository: MEAL applies the estimator to fresh rollouts of
the current task policy.  Here the samples are complete episodes captured by
the FT TD buffer at the end of the task, because the buffer is the exact data
source already produced by the current policy.  The VDN agent is recurrent, so
the GRU is unrolled from the episode start and each timestep's gradient is
taken through the full history (BPTT) instead of treating observations as
independent samples.
"""
import torch as th

from .episodes import batch_from_episodes


def q_output_sensitivity(learner, episodes, scheme, groups, *, device,
                         episodes_limit=5, steps_limit=101, stride=5,
                         normalize=False):
    """Return ``{parameter_name: sensitivity_tensor}``.

    Matches MEAL's estimator semantics: accumulate squared gradients of
    ``0.5 * sum(q**2) / n_agents`` at timesteps ``t % stride == 0`` and divide
    by ``episodes_limit * steps_limit`` (the nominal sample count; with
    ``stride > 1`` the accumulated magnitude therefore includes the stride
    factor, exactly as in MEAL).  ``normalize`` divides by the mean absolute
    value over all parameters (MEAL ``normalize_importance``).
    """
    episodes = list(episodes)[:int(episodes_limit)]
    if not episodes:
        return {}
    batch = batch_from_episodes(episodes, scheme, groups, device)
    parameters = [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
                  if parameter.requires_grad]
    values = [parameter for _, parameter in parameters]
    names = [name for name, _ in parameters]

    limit = min(batch.max_seq_length, int(steps_limit) + 1)
    filled = batch["filled"][:, :limit].float()
    mac = learner.mac
    previous_hidden = mac.hidden_states
    accumulated = {name: th.zeros_like(parameter) for name, parameter in parameters}
    q_values = []
    try:
        mac.init_hidden(batch.batch_size)
        q_values = [mac.forward(batch, t=t) for t in range(limit)]
        for t in range(limit):
            if t % int(stride):
                continue
            valid = filled[:, t].squeeze(-1)
            if float(valid.sum().item()) == 0:
                continue
            q = q_values[t]
            # MEAL divides by the number of agents; valid timesteps select rows.
            per_episode = 0.5 * (q * q).sum(dim=(1, 2)) / q.shape[1]
            loss = (per_episode * valid).sum() / valid.sum().clamp_min(1.0)
            gradients = th.autograd.grad(loss, values, retain_graph=True, allow_unused=True)
            for name, gradient in zip(names, gradients):
                if gradient is not None:
                    accumulated[name] += gradient.detach() ** 2
    finally:
        mac.hidden_states = previous_hidden
        del q_values

    denominator = float(len(episodes)) * float(max(int(steps_limit), 1))
    importance = {name: value / denominator for name, value in accumulated.items()}
    if normalize:
        total = sum(float(value.abs().sum().item()) for value in importance.values())
        count = sum(value.numel() for value in importance.values())
        mean_abs = total / (count + 1e-8)
        importance = {name: value / (mean_abs + 1e-8) for name, value in importance.items()}
    return importance