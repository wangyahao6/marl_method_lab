"""Standard full-network A-GEM for the shared recurrent VDN agent.

Reference: MEAL ``references/meal/upstream/experiments/continual/agem.py``
(``agem_project``) and the VDN memory call site in
``references/meal/upstream/experiments/algos/vdn.py``.

Differences from MEAL and from the repository's existing Local GEM
(``drivers/continual/a2_local_gem.py``), all intentional:

* This is full-parameter A-GEM.  MEAL clears the task-specific ``q_head`` from
  the memory gradient; the shared single-head VDN here has no task-specific
  head, so every shared trainable parameter is constrained.
* The memory stores complete episodes, not independent transitions.  The
  reference TD gradient is computed by unrolling the GRU over the full episode
  with the same ``filled``/``terminated`` masks as training.
* The memory is used only for the reference gradient; it is never mixed into
  the ordinary TD training batch (that would make it experience replay).
* Projection happens on ``parameter.grad`` immediately after backward and
  before the existing RMSprop/Adam step and the existing global grad-norm clip.
"""
import torch as th

from a2_local_gem import td_loss

from .base import ContinualMethod
from .episodes import batch_from_episodes, pack_buffer_episodes


def agem_project(current, reference):
    """Return (projected gradients, stats) for the standard A-GEM projection.

    ``g <- g - (g . g_ref / ||g_ref||^2) * g_ref`` only when ``g . g_ref < 0``.
    """
    dot = sum(float((g * r).sum().item()) for g, r in zip(current, reference))
    reference_squared = sum(float((r * r).sum().item()) for r in reference)
    current_norm = sum(float((g * g).sum().item()) for g in current) ** 0.5
    reference_norm = reference_squared ** 0.5
    stats = dict(agem_dot=dot, agem_reference_grad_norm=reference_norm,
                 agem_grad_norm_before=current_norm, agem_conflict=float(dot < 0.0))
    if dot < 0.0:
        if reference_squared <= 1e-24:
            projected = [g.clone() for g in current]
            scale = 0.0
        else:
            scale = dot / reference_squared
            projected = [g - scale * r for g, r in zip(current, reference)]
        stats["agem_projected"] = 1.0
    else:
        projected = list(current)
        scale = 0.0
        stats["agem_projected"] = 0.0
    stats["agem_projection_scale"] = float(scale)
    stats["agem_grad_norm_after"] = sum(float((g * g).sum().item())
                                        for g in projected) ** 0.5
    return projected, stats


class AGEM(ContinualMethod):
    name = "agem"

    def __init__(self, config, args, *, scheme=None, groups=None, seed=0):
        super().__init__(config, args, scheme=scheme, groups=groups, seed=seed)
        self.capacity = int(config["memory_episodes_per_task"])
        self.sample_per_task = int(config["sample_episodes_per_task"])
        self.memory = {}
        self.updates = 0
        self.conflicts = 0
        self.projections = 0
        self.tasks_seen = 0
        self.memory_rng = self._rng(11)
        self.last_task_summary = {}

    # -- memory ------------------------------------------------------------
    def on_task_start(self, learner, task, phase):
        return dict(method=self.name, task=task, phase=phase,
                    memory_capacity_per_task=self.capacity,
                    memory_episodes_by_task={key: len(value) for key, value in self.memory.items()},
                    memory_total_episodes=sum(len(value) for value in self.memory.values()))

    def on_task_end(self, learner, task, phase, buffer, *, rng=None):
        rng = rng if rng is not None else self._rng(phase + 101)
        episodes = pack_buffer_episodes(buffer, self.capacity, rng)
        if not episodes:
            raise ValueError("A-GEM found no complete episodes to store for the finished task")
        previous = self.memory.get(task, [])
        combined = (previous + episodes)[-self.capacity:]
        self.memory[task] = combined
        self.tasks_seen = len(self.memory)
        self.last_task_summary = dict(
            method=self.name, task=task, phase=phase,
            memory_capacity_per_task=self.capacity,
            sample_episodes_per_task=self.sample_per_task,
            memory_episodes_by_task={key: len(value) for key, value in self.memory.items()},
            memory_total_episodes=sum(len(value) for value in self.memory.values()),
            stored_this_task=len(episodes), replaced_this_task=max(0, len(previous) + len(episodes)
                                                                  - self.capacity))
        return dict(self.last_task_summary)

    def _sample(self):
        sampled, counts = [], {}
        for task, episodes in self.memory.items():
            if not episodes:
                continue
            count = min(self.sample_per_task, len(episodes))
            indices = self.memory_rng.choice(len(episodes), size=count, replace=False)
            sampled.extend(episodes[int(index)] for index in indices)
            counts[task] = count
        return sampled, counts

    def reference_gradient(self, learner):
        sampled, counts = self._sample()
        if not sampled:
            return None, counts, 0
        batch = batch_from_episodes(sampled, self.scheme, self.groups, self.device)
        parameters = [parameter for _, parameter in self.agent_parameters(learner)]
        previous_online = learner.mac.hidden_states
        previous_target = learner.target_mac.hidden_states
        try:
            loss = td_loss(learner.mac, learner.target_mac, batch, learner.args)
            gradients = th.autograd.grad(loss, parameters, allow_unused=True)
        finally:
            learner.mac.hidden_states = previous_online
            learner.target_mac.hidden_states = previous_target
        reference = [gradient.detach() if gradient is not None
                     else th.zeros_like(parameter)
                     for gradient, parameter in zip(gradients, parameters)]
        return reference, counts, len(sampled)

    # -- training hook -----------------------------------------------------
    def after_backward(self, learner):
        parameters = [parameter for _, parameter in self.agent_parameters(learner)]
        current = [parameter.grad.detach() if parameter.grad is not None
                   else th.zeros_like(parameter) for parameter in parameters]
        reference, counts, sampled = self.reference_gradient(learner)
        self.updates += 1
        if reference is None:
            return dict(agem_updates=self.updates, agem_memory_tasks=0,
                        agem_memory_episodes=0, agem_sampled_episodes=0)
        projected, stats = agem_project(current, reference)
        for parameter, gradient in zip(parameters, projected):
            parameter.grad = gradient
        self.conflicts += int(stats["agem_conflict"] > 0)
        self.projections += int(stats["agem_projected"] > 0)
        stats.update(dict(agem_updates=self.updates,
                          agem_conflicts=self.conflicts,
                          agem_projections=self.projections,
                          agem_memory_tasks=len(counts),
                          agem_sampled_episodes=sampled,
                          agem_sampled_by_task=dict(counts),
                          agem_memory_episodes=sum(len(value) for value in self.memory.values()),
                          agem_conflict_rate=self.conflicts / self.updates,
                          agem_projection_rate=self.projections / self.updates))
        return stats

    # -- persistence -------------------------------------------------------
    def state_dict(self):
        # Packed episodes already live on CPU; torch.save keeps their tensors.
        # The sampling RNG is part of the method state: without it a resumed
        # branch would draw a different memory-sample sequence.
        return dict(name=self.name, version=1, config=dict(self.config),
                    memory={task: list(episodes) for task, episodes in self.memory.items()},
                    tasks_seen=self.tasks_seen,
                    memory_rng_state=self.memory_rng.bit_generator.state,
                    counters=dict(updates=self.updates, conflicts=self.conflicts,
                                  projections=self.projections))

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("name") != self.name:
            raise ValueError("checkpoint does not contain an A-GEM continual state")
        if state.get("version") != 1:
            raise ValueError("unsupported A-GEM continual state version")
        if state.get("config") != self.config:
            raise ValueError("A-GEM state was produced with different settings; "
                             "the run must keep the same continual_method protocol")
        self.memory = {task: [dict(episode) for episode in episodes]
                       for task, episodes in state.get("memory", {}).items()}
        counters = state.get("counters", {})
        self.updates = int(counters.get("updates", 0))
        self.conflicts = int(counters.get("conflicts", 0))
        self.projections = int(counters.get("projections", 0))
        self.tasks_seen = int(state.get("tasks_seen", len(self.memory)))
        rng_state = state.get("memory_rng_state")
        if rng_state is not None:
            self.memory_rng.bit_generator.state = rng_state