"""Q-output sensitivity importance used by Online EWC and MAS.

This is a port of MEAL's ``make_q_importance_fn`` for the VDN Q-network
(``references/meal/upstream/experiments/algos/vdn.py``).  It is *not* a policy
Fisher estimate.

Per-episode, per-timestep accumulation
--------------------------------------
MEAL runs a scan over episodes and, inside each episode, a scan over timesteps;
for every ``(episode, timestep)`` it differentiates the squared Q vector and
adds the **squared** gradient to the importance accumulator.  Gradients from
different episodes/timesteps are never averaged before squaring.  This module
follows the same order:

``F += (grad_{(episode, t)} loss_{(episode, t)})**2`` for
``loss = 0.5 * sum(q**2) / n_agents`` and ``t % stride == 0``.

The forward pass is still batched over episodes (the GRU rows are independent),
but gradient computation is per episode and per timestep, so opposite gradient
directions from different episodes cannot cancel before the square.

Bootstrap row
-------------
The training runner marks the final bootstrap state as ``filled``.  The
reconstructed batch from :mod:`episodes` clears that flag and exposes the real
decision length; only decision transitions ``t in [0, T)`` participate in the
importance estimate, so the bootstrap state is never counted as a decision
timestep.  ``steps_limit`` (default 101) caps these decision indices at
``0 .. steps_limit - 1``, matching MEAL's ``max_steps`` horizon.

Normalization
-------------
The denominator is the actual number of decision timesteps that entered the
accumulation scheme for the sampled episodes:
``sum_b min(T_b, steps_limit)`` (only the available episodes are counted when
fewer than ``episodes_limit`` exist).  The stride only filters the numerator
(``t % stride == 0``) exactly like MEAL, so a larger stride reduces the
magnitude of the estimate while the denominator remains the full decision-step
count.  ``normalize=True`` then divides by the mean absolute importance over all
parameters (MEAL ``normalize_importance``).
"""
import torch as th

from .episodes import batch_from_episodes, packet_decision_length


def q_output_sensitivity(learner, episodes, scheme, groups, *, device,
                         episodes_limit=5, steps_limit=101, stride=5,
                         normalize=False):
    """Return ``{parameter_name: sensitivity_tensor}``.

    Implements the per-episode/per-timestep squared-gradient estimator
    described in the module docstring.  Each episode's GRU is unrolled from its
    own first timestep (full BPTT), and each ``(episode, t)`` gradient is
    squared before being added to the accumulator.
    """
    episodes = list(episodes)[:int(episodes_limit)]
    if not episodes:
        return {}
    batch = batch_from_episodes(episodes, scheme, groups, device)
    parameters = [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
                  if parameter.requires_grad]
    if not parameters:
        return {}
    values = [parameter for _, parameter in parameters]
    names = [name for name, _ in parameters]

    decision_lengths = [min(packet_decision_length(episode), int(steps_limit))
                        for episode in episodes]
    forward_steps = max(decision_lengths) if decision_lengths else 0
    if forward_steps <= 0:
        return {name: th.zeros_like(parameter) for name, parameter in parameters}

    mac = learner.mac
    previous_hidden = mac.hidden_states
    accumulated = {name: th.zeros_like(parameter) for name, parameter in parameters}
    q_values = []
    try:
        mac.init_hidden(batch.batch_size)
        q_values = [mac.forward(batch, t=t) for t in range(forward_steps)]
        for index, decision_steps in enumerate(decision_lengths):
            for t in range(decision_steps):
                if t % int(stride):
                    continue
                q = q_values[t][index]  # [n_agents, n_actions]
                # MEAL divides the squared Q vector by the number of agents.
                loss = 0.5 * (q * q).sum() / q.shape[0]
                gradients = th.autograd.grad(loss, values, retain_graph=True,
                                             allow_unused=True)
                for name, gradient in zip(names, gradients):
                    if gradient is not None:
                        accumulated[name] += gradient.detach() ** 2
    finally:
        mac.hidden_states = previous_hidden
        del q_values

    denominator = float(sum(decision_lengths))
    if denominator <= 0:
        denominator = 1.0
    importance = {name: value / denominator for name, value in accumulated.items()}
    if normalize:
        total = sum(float(value.abs().sum().item()) for value in importance.values())
        count = sum(value.numel() for value in importance.values())
        mean_abs = total / (count + 1e-8)
        importance = {name: value / (mean_abs + 1e-8) for name, value in importance.items()}
    return importance