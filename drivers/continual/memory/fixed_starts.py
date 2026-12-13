"""IGAPR-PI. Keep the most recent successful demonstration per fixed start."""
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch


def portable(value):
    """Keep the pool readable by tensor-only torch.load (including NumPy positions)."""
    import numpy as np
    if isinstance(value, np.ndarray):
        return dict(array_dtype=value.dtype.str, data=value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [portable(v) for v in value]
    return value


def restore(value):
    if isinstance(value, dict):
        if value.keys() == {"array_dtype", "data"}:
            import numpy as np
            return np.array(value["data"], dtype=value["array_dtype"])
        return {k: restore(v) for k, v in value.items()}
    if isinstance(value, list):
        return [restore(v) for v in value]
    return value


def signature(env):
    """Hash observable initial conditions, not transient SC2 unit tags."""
    import numpy as np
    raw = env.wrapped.env
    units = [[u.unit_type, u.pos.x, u.pos.y, u.health, u.shield, u.energy]
             for side in (raw.agents, raw.enemies) for _, u in sorted(side.items())]
    initial = [units, np.asarray(env.get_obs()).tolist(), np.asarray(env.get_state()).tolist(),
               np.asarray(env.get_avail_actions()).tolist()]
    digest = hashlib.sha256(json.dumps(initial, allow_nan=False).encode()).hexdigest()
    return digest, int(raw._obs.observation.game_loop)


@contextmanager
def fixed_map(env):
    """Only the isolated memory runner uses the pre-spawn SC2 snapshot."""
    from s2clientprotocol import sc2api_pb2 as pb
    raw = env.wrapped.env
    launch = raw._launch

    def save():
        launch()
        raw._controller._client.send(quick_save=pb.RequestQuickSave())

    def restore():
        raw._controller._client.send(quick_load=pb.RequestQuickLoad())

    with patch.object(raw, '_launch', save), patch.object(raw, '_restart', restore):
        yield


def play(runner, start):
    """Replay saved arrays through ExactProtoss.reset, preserving its bookkeeping."""
    env = runner.env
    wrapper = env.wrapped
    reset = env.reset
    observed = {}

    def capture():
        if start is None:
            result = reset()
        else:
            def inject():
                return wrapper.env.reset(restore(start['config']))
            with patch.object(wrapper, 'reset', inject):
                result = reset()
        digest, clock = signature(env)
        observed.update(digest=digest, clock=clock,
                        config=portable(wrapper.env.episode_config))
        return result

    with patch.object(env, 'reset', capture):
        batch = runner.run(test_mode=True)
    return observed, batch, bool(runner.last_episode_info.get('battle_won', False))


def update_candidate(start, observed, phase, won, successes, make_record):
    """Never attribute a mismatched replay to the requested start."""
    key = start['digest']
    if observed['digest'] != key or observed['clock'] != start['clock']:
        event = 'mismatch'
    elif won:
        event = 'replace' if key in successes else 'add'
        successes[key] = make_record()
    else:
        event = 'retain' if key in successes else 'loss'
    start['history'].append(dict(phase=phase, won=won, event=event,
                                 digest=observed['digest'], clock=observed['clock']))
    return event


def update_pool(pool, phase, seeds, target, attempts, open_runner, record):
    """Select distinct starts only at task entry. Replay every slot thereafter."""
    initial = phase == pool['phase']
    starts = pool['starts']
    successes = {ep['start_id']: ep for ep in pool['episodes']}
    seen = {s['digest'] for s in starts}
    stats = Counter()
    for block, seed in enumerate(seeds):
        pending = [s for s in starts if s['seed'] == seed]
        if not initial and not pending:
            continue
        quota = (target * (block + 1) + len(seeds) - 1) // len(seeds)
        if initial and len(starts) >= quota:
            continue
        q_steps = []
        with open_runner(seed, q_steps) as runner, fixed_map(runner.env):
            for index in range(attempts if initial else len(pending)):
                if initial and len(starts) >= quota:
                    break
                q_steps.clear()
                start = None if initial else pending[index]
                observed, batch, won = play(runner, start)
                stats['rollouts'] += 1
                if initial:
                    if observed['digest'] in seen:
                        stats['duplicates'] += 1
                        continue
                    start = dict(observed, seed=seed, index=index, history=[])
                    seen.add(start['digest'])
                    starts.append(start)
                event = update_candidate(start, observed, phase, won, successes,
                                         lambda: record(runner, batch, start, q_steps))
                stats[event] += 1
    pool['episodes'] = [successes[s['digest']] for s in starts if s['digest'] in successes]
    return dict(task=pool['task'], phase=phase, candidates=len(starts),
                shortfall=target-len(starts), stored_wins=len(successes), **stats)
