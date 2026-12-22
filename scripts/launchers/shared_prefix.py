"""Select or produce a verified first-stage run inside the admitted launcher."""
import copy
import os
from pathlib import Path

from .common import ROOT
from common.prefix_registry import MANIFEST, PrefixRegistry, artifact, inventory, read_json, verify
from common.prefix_spec import fingerprint, first_stage, implementation, runtime_identity


def mode(request, protocol):
    if request.suite == 'vdn_action_set' and request.preference_role in ('shared-prefix', 'shared-branch'):
        if not any(protocol.get(key) for key in ('pair_ablation_experiment', 'fixed_reference_history', 'own_policy_history')):
            return 'action-preference', request.preference_role == 'shared-prefix'
    if request.suite == 'ts3' and request.ts3_role in ('prefix', 'branch'):
        if request.ts3_role == 'prefix' and request.ts3_group != 'N':
            return None
        if (protocol.get('branch_start_phase', 1) == 1 and not protocol.get('chi_release_trial')
                and not protocol.get('chi_release_search')):
            return 'ts3', request.ts3_role == 'prefix'
    return None


def producer_protocol(kind, protocol):
    producer = copy.deepcopy(protocol)
    if kind == 'action-preference':
        from action_set_protocol import TOPK_DEFAULTS, validate

        # A fixed raw old-Q collector. With shared-prefix the existing TD loop
        # never receives a preference loss; this choice only controls memory.
        producer['topk_preference'] = dict(TOPK_DEFAULTS)
        for key in ('positive_gap', 'positive_top_k', 'positive_selector'):
            producer.get('tkpr_cpr_simple_truncated_softplus', {}).pop(key, None)
        producer['replay_on_switch'] = 'ft'
        producer['gradient_monitor_interval'] = 0
        producer.pop('rank_position_diagnostics', None)
        producer.pop('reference_validation', None)
        producer.pop('value_cloning', None)
        for key in ('batch_episodes_per_task', 'refresh_success_episodes'):
            producer['action_set'].pop(key, None)
        return validate(producer, producer['algorithm'], 'topk_preference')
    if producer.get('intervention') == 'single_ff_softprotect' and producer.get('chi_comparison'):
        producer['intervention'] = 'vdn_chi'
    if producer.get('intervention') != 'vdn_chi':
        producer.pop('trhr', None)  # TS3 TRHR is activated on the branch.
    return producer


def producer_plan(kind, plan, protocol, output, env):
    result = copy.deepcopy(plan)
    request, command = result['request'], result['command']
    request['run_id'] = output.name
    request['parent'] = None
    env = dict(env, MARL_RUN_DIR=str(output), MARL_PROTOCOL=str(output / 'protocol.json'),
               MARL_MANAGED_PREFIX='1')
    if kind == 'action-preference':
        request.update(method='topk_preference', preference_role='shared-prefix', capture_timing=False,
                       replay_on_switch='ft')
        steps = protocol['stages'][0]['steps']
        command[2:] = ['--seed', str(request['seed']), '--preference-role', 'shared-prefix']
        result['details']['preference_role'] = 'shared-prefix'
    else:
        request.update(ts3_role='prefix', ts3_group='N',
                       method='softprotect_chi' if protocol.get('intervention') == 'vdn_chi' else 'baseline')
        steps = protocol['thresholds'][0]
        command[2:] = ['--role', 'prefix', '--seed', str(request['seed']), '--group', 'N']
        result['details']['group'] = 'N'
    result['details'].update(protocol=protocol, parent=None, steps=steps)
    result['output'] = str(output)
    return result, env


def legacy_parent(parent, requested, protocol):
    """Validate historic explicit parents without blessing them for automatic reuse."""
    kind = requested['type']
    previous = read_json(artifact(parent, 'protocol.json'))
    config = read_json(artifact(parent, 'config.json'))
    actual = first_stage(ROOT, kind, previous, config['seed'], config.get('use_cuda'), config)
    # SMACv2 writes derived fields into the historical environment snapshot.
    if kind == 'action-preference' and protocol.get('id') == 'ts1_alt_set_1m_p025':
        cap = actual['environment']['capability_config']
        expected = requested['environment']['capability_config']
        for key in ('team_gen', 'start_positions'):
            derived = dict(env_key=key, n_units=cap['n_units'], n_enemies=cap['n_enemies'])
            for field, value in derived.items():
                if field not in expected[key] and cap[key].get(field) == value:
                    cap[key].pop(field)
    # Preserve explicit legacy Action Preference forks under the driver's narrower
    # protocol compatibility rules. Their old FWT references cannot be rebuilt.
    if kind == 'action-preference':
        from action_set_protocol import matching_shared_protocol

        if not matching_shared_protocol({'epsilon_on_switch': 'per_task', **previous}, protocol):
            raise ValueError('Legacy Action Preference parent requires its compatible original protocol')
    else:
        # A legacy selection override may be intentional. The branch still checks its
        # own selection/probe requirements and uses the original replay schema checks.
        override = protocol.get('prefix_selection_override')
        if override:
            read_json(ROOT / override)
            for key in ('selection', 'top_k', 'threshold_beta', 'state_weighted'):
                if key in requested['memory']:
                    actual['memory'][key] = requested['memory'][key]
    keys = ('type', 'state_format', 'algorithm', 'seed', 'task', 'roster', 'steps', 'boundary',
            'environment', 'replay', 'memory')
    for key in keys:
        if actual[key] != requested[key]:
            raise ValueError(f'Incompatible legacy prefix {key}: {actual[key]!r} vs {requested[key]!r}')
    # Exact model and TD settings used by the restore path. Legacy configs may
    # have additional diagnostic fields or omit default-valued settings.
    for key in ('env', 'use_cuda', 'agent', 'mac', 'learner', 'mixer', 'rnn_hidden_dim',
                'obs_last_action', 'obs_agent_id', 'optimizer', 'buffer_size', 'batch_size',
                'lr', 'optim_alpha', 'optim_eps', 'gamma', 'double_q', 'grad_norm_clip',
                'target_update_interval', 'epsilon_start', 'epsilon_finish',
                'epsilon_anneal_time', 'epsilon_on_switch'):
        before, after = (stage['training'].get(key) for stage in (actual, requested))
        if before != after:
            raise ValueError(f'Incompatible legacy prefix {key}: {before!r} vs {after!r}')
    inventory(parent, actual, legacy=True)
    if kind == 'ts3' and protocol.get('intervention') == 'a2_local_gem':
        if len(list(parent.glob('detections/A_*/screen_input.th'))) != 1:
            raise ValueError('A TS3 GEM branch needs one saved A-phase screening input')
    if kind == 'ts3' and protocol.get('chi_prefix_probe'):
        probe = ROOT / protocol['chi_prefix_probe']
        if not probe.is_file() or not probe.stat().st_size:
            raise ValueError(f'Missing explicit CHI probe: {probe}')
    return parent


def configure_parent(plan, env, parent, spec, *, registered):
    result = copy.deepcopy(plan)
    command = result['command']
    if '--parent' in command:
        command[command.index('--parent') + 1] = str(parent)
    else:
        command += ['--parent', str(parent)]
    result['request']['parent'] = str(parent)
    result['details']['parent'] = str(parent)
    result['prefix'] = dict(path=str(parent), run_id=parent.name, registered=registered)
    if registered:
        result['prefix']['fingerprint'] = fingerprint(spec)
        env = dict(env, MARL_PREFIX_FINGERPRINT=fingerprint(spec))
    return result, env


def execute(request, plan, env, out, launch):
    protocol = plan['details']['protocol']
    kind, prefix_only = mode(request, protocol)
    producer = producer_protocol(kind, protocol)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Existing run directory: {out}')
    import torch

    use_cuda = kind == 'ts3' or torch.cuda.is_available()
    spec = first_stage(ROOT, kind, producer, request.seed, use_cuda)
    spec['implementation'] = implementation(ROOT, spec, env['SC2PATH'])
    spec['runtime'] = runtime_identity(env, use_cuda)
    if request.parent:
        parent = Path(request.parent).resolve()
        registered = (parent / MANIFEST).exists()
        if registered:
            try:
                verify(parent, spec)
            except ValueError:
                legacy_parent(parent, spec, protocol)
                registered = False
        else:
            legacy_parent(parent, spec, protocol)
        plan, env = configure_parent(plan, env, parent, spec, registered=registered)
        return launch(plan, env, out)

    # Resolve the runtime directory (possibly a shared link), not the current worktree.
    path = Path(os.environ.get('MARL_PREFIX_REGISTRY', ROOT / 'runtime/prefix_registry.json'))
    registry = PrefixRegistry(path, ROOT / 'runs')
    with registry.claim(spec):
        parent = registry.find(spec)
        if parent is None:
            output = out if prefix_only else out.parent / (out.name + '.stage0')
            # A previously failed producer is immutable. A new request needs a new run ID.
            prefix_plan, prefix_env = producer_plan(kind, plan, producer, output, env)
            code = launch(prefix_plan, prefix_env, output)
            if code:
                return code
            effective = read_json(output / 'config.json')
            actual = first_stage(ROOT, kind, producer, request.seed, use_cuda, effective)
            if actual != {key: value for key, value in spec.items() if key not in ('implementation', 'runtime')}:
                different = [key for key, value in actual.items() if value != spec[key]]
                raise ValueError(f'Effective prefix configuration changed: {different}; not registered')
            captured = read_json(output / 'launch.json')['source_sha256']
            if any(captured.get(name) != digest for name, digest in spec['implementation']['files'].items()):
                raise ValueError('Prefix source changed between lookup and launch; not registered')
            parent = registry.register(output, spec)
        elif prefix_only:
            # Keep existing scheduler dependencies and --parent paths valid without
            # creating a second claimed training run or copying mutable artifacts.
            out.parent.mkdir(parents=True, exist_ok=True)
            out.symlink_to(parent, target_is_directory=True)
        if prefix_only:
            print(f'First-stage prefix: {parent}', flush=True)
            return 0
    plan, env = configure_parent(plan, env, parent, spec, registered=True)
    return launch(plan, env, out)
