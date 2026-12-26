"""Full-network A-GEM for VDN and QMIX, including trainable mixer parameters.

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
* The reference gradient is aggregated per historical task: each task gets its
  own sampled episode group, its own ``EpisodeBatch`` and its own masked TD
  loss/gradient, and the task gradients are summed with equal weight.  Merging
  tasks into one batch would weight longer tasks more heavily because the TD
  loss is normalised by valid transitions.
* Projection happens on ``parameter.grad`` immediately after backward and
  before the existing RMSprop/Adam step and the existing global grad-norm clip.

Statistics windows
------------------
``total_updates`` counts every TD update.  ``reference_updates`` only counts
updates for which a historical reference gradient was computed (memory not
empty), and ``valid_reference_updates`` further restricts that to finite
reference gradients with a non-zero direction.  Conflict/projection rates use
``valid_reference_updates`` as their denominator and are ``None`` when it is
zero, so early task updates without memory can never dilute them.  Checkpoints
before the counter rewrite (state version 1) are migrated explicitly: their
legacy counters are preserved but the new statistics window starts after the
loaded update, so unrecoverable denominators are never invented.  Version 2
states are required to carry the sampling RNG; version-1 states that predate
the RNG field load with an explicit ``rng_continuity=False`` marker instead of
silently pretending the sampling sequence can be reproduced.
"""
import logging
import torch as th

from a2_local_gem import td_loss_terms

from .base import ContinualMethod
from .episodes import batch_from_episodes, pack_buffer_episodes

logger = logging.getLogger(__name__)
STATE_VERSION = 2


def _as_float64(vectors, label):
    if not isinstance(vectors, (list, tuple)) or not vectors:
        raise ValueError(f"A-GEM gradient projection needs a non-empty {label} list")
    converted = []
    for index, vector in enumerate(vectors):
        if not th.is_tensor(vector):
            raise ValueError(f"A-GEM {label}[{index}] is not a tensor")
        if vector.numel() == 0:
            raise ValueError(f"A-GEM {label}[{index}] is empty")
        converted.append(vector.detach().to(dtype=th.float64))
    return converted


def _check_structure(current, reference):
    if not isinstance(current, (list, tuple)) or not isinstance(reference, (list, tuple)):
        raise ValueError("A-GEM current and reference gradients must be lists of tensors")
    if len(current) != len(reference):
        raise ValueError(f"A-GEM current/reference parameter counts differ: "
                         f"{len(current)} vs {len(reference)}")
    if not current:
        raise ValueError("A-GEM gradient projection received no parameters")
    for index, (current_gradient, reference_gradient) in enumerate(zip(current, reference)):
        if not th.is_tensor(current_gradient) or not th.is_tensor(reference_gradient):
            raise ValueError(f"A-GEM gradient {index} is not a tensor")
        if current_gradient.shape != reference_gradient.shape:
            raise ValueError(f"A-GEM gradient {index} shape mismatch: "
                             f"{tuple(current_gradient.shape)} vs "
                             f"{tuple(reference_gradient.shape)}")
        if current_gradient.device != reference_gradient.device:
            raise ValueError(f"A-GEM gradient {index} device mismatch")


def _finite(vector_list):
    return all(bool(th.isfinite(vector).all().item()) for vector in vector_list)


def agem_project(current, reference):
    """Return (projected gradients, stats) for the standard A-GEM projection.

    ``g <- g - (g . g_ref / ||g_ref||^2) * g_ref`` only when ``g . g_ref < 0``.

    All inner products and the projection coefficient are computed in float64.
    Non-finite inputs are rejected explicitly instead of being skipped; an
    exactly-zero reference direction is reported (no projection is possible);
    extremely small non-zero directions are projected in float64.  A small
    constraint violation after casting back to the training dtype triggers one
    float64 correction pass and then a safe fallback to the unprojected
    gradient, reported through ``agem_fallback``.  ``projections`` are only
    counted when a projection was actually applied and satisfies
    ``dot(projected, reference) >= -tol``.
    """
    _check_structure(current, reference)
    original_dtype = current[0].dtype
    original_device = current[0].device
    current64 = _as_float64(current, "current")
    reference64 = _as_float64(reference, "reference")
    if not _finite(current64) or not _finite(reference64):
        raise ValueError("A-GEM gradient projection received non-finite gradients")

    dot = sum(float((g * r).sum().item()) for g, r in zip(current64, reference64))
    reference_squared = sum(float((r * r).sum().item()) for r in reference64)
    current_norm = sum(float((g * g).sum().item()) for g in current64) ** 0.5
    reference_norm = reference_squared ** 0.5
    stats = dict(agem_dot=dot,
                 agem_reference_grad_norm=reference_norm,
                 agem_grad_norm_before=current_norm,
                 agem_conflict=float(dot < 0.0),
                 agem_projected=0.0,
                 agem_fallback=0.0,
                 agem_zero_reference=float(reference_squared == 0.0),
                 agem_projection_scale=0.0,
                 agem_projection_residual=dot)
    tolerance = 1e-6 * (current_norm * reference_norm + 1.0)

    if dot >= 0.0:
        projected = [gradient.clone() for gradient in current]
        stats["agem_grad_norm_after"] = current_norm
        return projected, stats

    if reference_squared == 0.0:
        # A conflict exists but there is no direction to project onto.  The
        # update cannot be repaired numerically, so keep the current gradient
        # and report the degenerate reference instead of pretending to project.
        projected = [gradient.clone() for gradient in current]
        stats["agem_grad_norm_after"] = current_norm
        return projected, stats

    def cast(vector_list):
        return [vector.to(dtype=original_dtype, device=original_device)
                for vector in vector_list]

    scale = dot / reference_squared  # negative
    projected = cast([g - scale * r for g, r in zip(current64, reference64)])
    residual = sum(float((projected64.double() * r).sum().item())
                   for projected64, r in zip(projected, reference64))
    if residual < -tolerance:
        # One correction pass in float64 using the already-cast values.
        corrected = cast([projected64.double() - (residual / reference_squared) * r
                          for projected64, r in zip(projected, reference64)])
        corrected_residual = sum(float((value.double() * r).sum().item())
                                 for value, r in zip(corrected, reference64))
        if corrected_residual >= -tolerance:
            projected, residual = corrected, corrected_residual
    if residual < -tolerance or not _finite(projected):
        # Safe fallback: leave the current TD gradient untouched (no projection
        # is counted), but record that the numerical repair failed.
        stats["agem_fallback"] = 1.0
        stats["agem_grad_norm_after"] = current_norm
        stats["agem_projection_residual"] = dot
        return [gradient.clone() for gradient in current], stats

    stats["agem_projected"] = 1.0
    stats["agem_projection_scale"] = float(scale)
    stats["agem_projection_residual"] = residual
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
        self.task_layouts = {}
        self.memory_rng = self._rng(11)
        self.last_task_summary = {}
        self.phase = None
        self.task = None
        # Statistics are windowed so checkpoints migrated from version 1 do
        # not fabricate a denominator for unrecoverable history.
        self.total_updates = 0
        self.reference_updates = 0
        self.valid_reference_updates = 0
        self.zero_reference_updates = 0
        self.conflicts = 0
        self.projections = 0
        self.fallbacks = 0
        self.stats_window_started_after_update = 0
        self.migrated_legacy_counters = None
        self.tasks_seen = 0
        # Provenance of the history-sampling RNG.  A fresh run and any state
        # that carries memory_rng_state can reproduce the sample sequence; a
        # legacy v1 state without the field is loaded explicitly with
        # continuity=False rather than silently continuing from a fresh RNG.
        self.rng_continuity = True
        self.rng_note = None

    # -- memory ------------------------------------------------------------
    def on_task_start(self, learner, task, phase):
        self.phase, self.task = phase, task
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
        """Sample an equal number of episodes from every non-empty memory task.

        Returns ``(sampled_by_task, counts)`` where ``sampled_by_task`` maps
        each task to its own list of complete episodes.  Keeping the task
        grouping is required for task-level equal-weight gradient aggregation;
        a flat list would lose which task each episode belongs to.  A task with
        fewer stored episodes than ``sample_episodes_per_task`` is sampled with
        replacement so a young task is not under-weighted relative to older
        tasks.
        """
        sampled_by_task, counts = {}, {}
        for task, episodes in self.memory.items():
            if task == self.task or not episodes:
                continue
            replace = len(episodes) < self.sample_per_task
            indices = self.memory_rng.choice(len(episodes), size=self.sample_per_task,
                                             replace=replace)
            sampled_by_task[task] = [episodes[int(index)] for index in indices]
            counts[task] = self.sample_per_task
        return sampled_by_task, counts

    @staticmethod
    def agent_parameters(learner):
        params = ContinualMethod.agent_parameters(learner)
        if getattr(learner, "mixer", None) is not None:
            params.extend(("mixer." + k, p) for k, p in learner.mixer.named_parameters() if p.requires_grad)
        return params

    def reference_gradient(self, learner):
        """Return the equal-weight sum of per-task historical TD gradients.

        Each historical task is evaluated on its own ``EpisodeBatch`` with the
        same online/target parameters, the same full-episode GRU BPTT and the
        same TD objective as QLearner.  A task's gradient is computed from that
        task's own mean TD loss, so tasks with longer episodes do not dominate
        merely because they contain more transitions.  The final reference is
        the unweighted sum of the task gradients; A-GEM projection is invariant
        to a common positive scale, while the relative task weights are kept
        exactly equal as in MEAL VDN.
        """
        sampled_by_task, counts = self._sample()
        sampled = sum(len(episodes) for episodes in sampled_by_task.values())
        if not sampled:
            return None, counts, 0
        parameters = [parameter for _, parameter in self.agent_parameters(learner)]
        rosters = [(mac, mac._hidden_agents) for mac in (learner.mac, learner.target_mac)
                   if hasattr(mac, "_hidden_agents")]
        previous_online = learner.mac.hidden_states
        previous_target = learner.target_mac.hidden_states
        reference = None
        try:
            for task, episodes in sampled_by_task.items():
                scheme, groups = self.task_layouts.get(task, (self.scheme, self.groups))
                batch = batch_from_episodes(episodes, scheme, groups, self.device)
                mixers = None
                if getattr(learner.args, "mixer", None) in ("qmix", "qmix_attn", "qmix_macpro_attn"):
                    mixers = learner.mixer, learner.target_mixer
                error, count = td_loss_terms(learner.mac, learner.target_mac, batch, learner.args, mixers=mixers)
                loss = error / count
                gradients = th.autograd.grad(loss, parameters, allow_unused=True)
                task_gradient = [gradient.detach() if gradient is not None
                                 else th.zeros_like(parameter)
                                 for gradient, parameter in zip(gradients, parameters)]
                if reference is None:
                    reference = task_gradient
                else:
                    reference = [total + gradient
                                 for total, gradient in zip(reference, task_gradient)]
        finally:
            for mac, n in rosters:
                mac._hidden_agents = n
            learner.mac.hidden_states = previous_online
            learner.target_mac.hidden_states = previous_target
        return reference, counts, sampled

    # -- statistics --------------------------------------------------------
    def _base_stats(self, counts, sampled):
        window_updates = self.total_updates - self.stats_window_started_after_update
        valid = self.valid_reference_updates
        return dict(
            agem_total_updates=self.total_updates,
            agem_reference_updates=self.reference_updates,
            agem_valid_reference_updates=self.valid_reference_updates,
            agem_zero_reference_updates=self.zero_reference_updates,
            agem_conflicts=self.conflicts,
            agem_projections=self.projections,
            agem_fallbacks=self.fallbacks,
            agem_memory_tasks=len(counts),
            agem_sampled_episodes=sampled,
            agem_sampled_by_task=dict(counts),
            agem_memory_episodes=sum(len(value) for value in self.memory.values()),
            agem_conflict_rate=(self.conflicts / valid if valid else None),
            agem_projection_rate=(self.projections / valid if valid else None),
            agem_reference_available_rate=(
                self.reference_updates / window_updates if window_updates > 0 else None),
            agem_stats_window_started_after_update=self.stats_window_started_after_update,
            agem_phase=self.phase if self.phase is not None else None,
            agem_task=self.task if self.task is not None else None,
            agem_rng_continuity=1.0 if self.rng_continuity else 0.0,
            agem_rng_note=self.rng_note)

    # -- training hook -----------------------------------------------------
    def after_backward(self, learner):
        parameters = [parameter for _, parameter in self.agent_parameters(learner)]
        current = [parameter.grad.detach() if parameter.grad is not None
                   else th.zeros_like(parameter) for parameter in parameters]
        self.total_updates += 1
        reference, counts, sampled = self.reference_gradient(learner)
        if reference is None:
            return self._base_stats(counts, sampled)
        self.reference_updates += 1
        projected, stats = agem_project(current, reference)
        if stats["agem_zero_reference"]:
            self.zero_reference_updates += 1
        else:
            # zero or non-finite reference directions are never counted as a
            # usable constraint denominator; non-finite input raises inside
            # agem_project, so only exact zero reaches this branch.
            self.valid_reference_updates += 1
            if stats["agem_conflict"]:
                self.conflicts += 1
            if stats["agem_projected"]:
                for parameter, gradient in zip(parameters, projected):
                    parameter.grad = gradient
                self.projections += 1
            elif stats["agem_fallback"]:
                self.fallbacks += 1
        result = dict(stats)
        result.update(self._base_stats(counts, sampled))
        return result

    # -- persistence -------------------------------------------------------
    def _validate_memory(self):
        for task, episodes in self.memory.items():
            if not isinstance(task, str) or not isinstance(episodes, list):
                raise ValueError("A-GEM memory must map task names to episode lists")
            for episode in episodes:
                if not isinstance(episode, dict) or "length" not in episode:
                    raise ValueError("A-GEM memory episode is missing its decision length")
                data = episode.get("data")
                if not isinstance(data, dict) or "filled" not in data:
                    raise ValueError("A-GEM memory episode is missing filled data")
                if len(data["filled"]) != int(episode["length"]) + 1:
                    raise ValueError("A-GEM memory episode has inconsistent length and state rows")

    def state_dict(self):
        # Packed episodes already live on CPU; torch.save keeps their tensors.
        # The sampling RNG and statistics window are part of the method state:
        # without them a resumed branch would draw a different sequence or
        # report rates over the wrong denominator.
        return dict(name=self.name, version=STATE_VERSION, config=dict(self.config),
                    memory={task: list(episodes) for task, episodes in self.memory.items()},
                    tasks_seen=self.tasks_seen,
                    memory_rng_state=self.memory_rng.bit_generator.state,
                    rng_continuity=self.rng_continuity,
                    rng_note=self.rng_note,
                    counters=dict(total_updates=self.total_updates,
                                  reference_updates=self.reference_updates,
                                  valid_reference_updates=self.valid_reference_updates,
                                  zero_reference_updates=self.zero_reference_updates,
                                  conflicts=self.conflicts,
                                  projections=self.projections,
                                  fallbacks=self.fallbacks,
                                  stats_window_started_after_update=(
                                      self.stats_window_started_after_update)),
                    migrated_legacy_counters=self.migrated_legacy_counters)

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("name") != self.name:
            raise ValueError("checkpoint does not contain an A-GEM continual state")
        version = state.get("version")
        if version not in (1, STATE_VERSION):
            raise ValueError(f"unsupported A-GEM continual state version: {version!r}")
        if state.get("config") != self.config:
            raise ValueError("A-GEM state was produced with different settings; "
                             "the run must keep the same continual_method protocol")
        self.memory = {task: [dict(episode) for episode in episodes]
                       for task, episodes in state.get("memory", {}).items()}
        self._validate_memory()
        self.tasks_seen = int(state.get("tasks_seen", len(self.memory)))
        counters = state.get("counters", {})
        if version == 1:
            legacy = dict(updates=int(counters.get("updates", 0)),
                          conflicts=int(counters.get("conflicts", 0)),
                          projections=int(counters.get("projections", 0)))
            # Old checkpoints recorded no reference denominator, so the new
            # statistics window starts after the recovered update count; the
            # legacy counters stay recorded but are never used as a denominator.
            self.total_updates = legacy["updates"]
            self.reference_updates = 0
            self.valid_reference_updates = 0
            self.zero_reference_updates = 0
            self.conflicts = 0
            self.projections = 0
            self.fallbacks = 0
            self.stats_window_started_after_update = legacy["updates"]
            self.migrated_legacy_counters = legacy
        else:
            self.total_updates = int(counters.get("total_updates", 0))
            self.reference_updates = int(counters.get("reference_updates", 0))
            self.valid_reference_updates = int(counters.get("valid_reference_updates", 0))
            self.zero_reference_updates = int(counters.get("zero_reference_updates", 0))
            self.conflicts = int(counters.get("conflicts", 0))
            self.projections = int(counters.get("projections", 0))
            self.fallbacks = int(counters.get("fallbacks", 0))
            self.stats_window_started_after_update = int(
                counters.get("stats_window_started_after_update", 0))
            self.migrated_legacy_counters = state.get("migrated_legacy_counters")
        rng_state = state.get("memory_rng_state")
        if version == STATE_VERSION and rng_state is None:
            raise ValueError("A-GEM v2 checkpoint is missing memory_rng_state; "
                             "history sampling sequence cannot be restored")
        if rng_state is not None:
            self.memory_rng.bit_generator.state = rng_state
            if version == 1:
                self.rng_continuity = True
                self.rng_note = ("legacy A-GEM v1 state included memory_rng_state; "
                                 "history sampling sequence restored")
            else:
                self.rng_continuity = bool(state.get("rng_continuity", True))
                self.rng_note = state.get("rng_note")
        else:
            # Only reachable for a v1 state that predates the RNG field.  Keep
            # compatibility (memory/counters still load), but record explicitly
            # that the exact history sampling sequence cannot be guaranteed.
            self.rng_continuity = False
            self.rng_note = ("legacy A-GEM v1 state has no memory_rng_state; "
                             "history sampling sequence continuity cannot be guaranteed")
            logger.warning("A-GEM legacy checkpoint has no memory_rng_state: %s", self.rng_note)