"""Opt-in full shared-prefix artifacts, independent branch copies and provenance."""
import hashlib
import json

import torch as th

from action_set_protocol import (CPR_SIMPLE_METHODS, matching_fixed_reference_protocol, matching_pair_reference,
                                 matching_shared_protocol, training_protocol)
from .checkpoints import parameter_hash
from .records import write
from .runtime import rng_state

from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.cpr import initialize_pool
from drivers.continual.memory.cpr_simple import initialize_pool as initialize_simple_pool


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def reference_input_hash(pool):
    digest = hashlib.sha256()
    for ep in pool['episodes']:
        for key in ('obs', 'actions_onehot', 'avail_actions', 'filled', 'terminated', 'old_q_values'):
            digest.update(key.encode())
            digest.update(ep['data'][key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def copy_prefix_memory(parent, out, method, history=None, *, initial_win_rate=None):
    """Every branch owns its copy of the identical A inputs; only metadata differs."""
    pool = History.load(PreferenceHistory.phase_path(parent, 0) / 'success.th')
    source_hash = reference_input_hash(pool)
    pool['reference_checkpoint'] = str(parent / pool['reference_checkpoint'])
    if initial_win_rate is not None:
        initialize_simple_pool(pool, initial_win_rate)
    elif method == 'tkpr_cpr':
        initialize_pool(pool)
    elif method == 'tkpr_refresh':
        pool['reference_checkpoint_role'] = 'original_collection_only'
        for ep in pool['episodes']:
            ep['reference_phase'] = pool['phase']
            ep['reference_checkpoint'] = pool['reference_checkpoint']
    History.save(PreferenceHistory.phase_path(out, 0) / 'success.th', pool)
    if history is not None:
        history[0] = pool
    return dict(parent_memory_input_hash=source_hash, branch_memory_input_hash=reference_input_hash(pool))


def full_state_extra(learner, replay_path):
    def hidden(mac):
        return mac.hidden_states.detach().cpu().clone() if mac.hidden_states is not None else None
    return dict(full_state_version=1, replay_snapshot=replay_path,
                agent=learner.mac.agent.state_dict(), mixer=learner.mixer.state_dict(),
                target_mixer=learner.target_mixer.state_dict(), optimizer=learner.optimiser.state_dict(),
                online_hidden=hidden(learner.mac), target_hidden=hidden(learner.target_mac))


def save_preference_state(out, learner, runner, protocol, seed, role, parent, *,
                          episode, updates, checkpoint, preference, continual):
    """Save model continuation data and hashes in the existing on-disk format."""
    full_shared = protocol.get("full_shared_prefix", False)
    mac = learner.mac
    replay_file = "prefix_replay.th" if role == "shared-prefix" else "final_replay.th"
    save_replay = role == "shared-prefix" or protocol.get("save_final_replay", False)
    extra = full_state_extra(learner, replay_file if save_replay else None) if full_shared else {}
    if continual is not None:
        extra["continual_state"] = continual.state_dict()
    th.save(dict(
        fork_role=role, protocol=protocol, seed=seed, t_env=runner.t_env, episode=episode, updates=updates,
        target_agent=learner.target_mac.agent.state_dict(),
        last_target_update_episode=learner.last_target_update_episode,
        learner_log_t=learner.log_stats_t, runner_log_t=runner.log_train_stats_t,
        train_returns=runner.train_returns, train_stats=runner.train_stats,
        epsilon=mac.action_selector.epsilon, exploration_start=mac.action_selector.exploration_start,
        environment_distributions=runner.env.distribution_state(), rng=rng_state(),
        preference_rng=preference.rng.bit_generator.state if preference is not None else None,
        model_hash=parameter_hash(learner),
        **extra,
    ), out / "return_state.th")
    if full_shared:
        files = [out / "return_state.th",
                 out / checkpoint / "agent.th",
                 PreferenceHistory.phase_path(out, 0) / "success.th"]
        if save_replay:
            files.append(out / replay_file)
        manifest_name = "prefix_state_manifest.json" if role == "shared-prefix" else "final_state_manifest.json"
        write(out / manifest_name, dict(
            prefix_id=parent.name if parent else out.name, run_id=out.name,
            seed=seed, checkpoint=checkpoint,
            checkpoint_sha256=file_sha256(files[1]),
            files={str(path.relative_to(out)): file_sha256(path) for path in files}))


def load_preference_state(parent, out, protocol, seed, role, *, managed_parent, replay_on_switch,
                          fixed_reference, pair_ablation):
    """Read a compatible prefix before restoring runner, task and memory state."""
    full_shared = protocol.get("full_shared_prefix", False)
    prefix_buffer, full_restore = None, {}
    state = th.load(parent / "return_state.th", map_location="cpu")
    if full_shared:
        if state.get("full_state_version") != 1:
            raise ValueError("full shared branch requires a prefix with replay and complete state")
        prefix_buffer = th.load(parent / state["replay_snapshot"], map_location="cpu")
        prefix_checkpoint = json.loads((parent / "retention.json").read_text())["stages"][0]["checkpoint"]
        full_restore = dict(prefix_id=parent.name, branch_id=out.name, seed=seed,
                            prefix_checkpoint_sha256=file_sha256(parent / prefix_checkpoint / "agent.th"),
                            restored_replay_episodes=prefix_buffer.episodes_in_buffer,
                            restored_replay_index=prefix_buffer.buffer_index,
                            replay_on_switch=replay_on_switch)
    prefix_role = "shared-prefix" if role == "shared-branch" else "prefix"
    # Older direct launches used per-task exploration when the field was absent.
    parent_protocol = {"epsilon_on_switch": "per_task", **state["protocol"]}
    if fixed_reference:
        prefix_role = "pair-reference"
        same_protocol = matching_fixed_reference_protocol(parent_protocol, protocol)
    elif pair_ablation:
        prefix_role = "pair-reference"
        same_protocol = matching_pair_reference(parent_protocol, protocol)
    elif managed_parent:
        # The launcher verified the producer's manifest and all artifact hashes.
        from common.prefix_registry import MANIFEST
        manifest = json.loads((parent / MANIFEST).read_text())
        same_protocol = manifest["fingerprint"] == managed_parent
    elif role != "shared-branch" and protocol["method"] in CPR_SIMPLE_METHODS:
        same_protocol = ({k: v for k, v in parent_protocol.items() if k != "reference_validation"}
                         == {k: v for k, v in protocol.items() if k != "reference_validation"})
    else:
        same_protocol = (matching_shared_protocol(parent_protocol, protocol)
                         if role == "shared-branch"
                         else training_protocol(parent_protocol) == training_protocol(protocol))
    if state.get("fork_role", "prefix") != prefix_role or not same_protocol or state["seed"] != seed:
        raise ValueError("preference branch must match its prefix role, protocol and seed")
    return state, parent_protocol, prefix_buffer, full_restore
