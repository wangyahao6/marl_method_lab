"""Resolved inputs for action-preference first-stage continuation formats."""
import copy
import hashlib
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

import yaml

from .exploration import epsilon_on_switch

_SRC = str(Path(__file__).resolve().parents[3] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from utils.algorithm_presets import canonical_preset, load_algorithm_preset

SPEC_VERSION = 1
BASE_YAMLS = ('src/config/default.yaml',
              'vendor/smacv2/smacv2/examples/configs/sc2_gen_protoss.yaml')
MEMORY_KEYS = ('success_episodes', 'seed_offsets', 'attempts_per_seed')

BASE_CODE = (
    'drivers/continual/train.py', 'drivers/continual/environment.py',
    'drivers/continual/hetero_environment.py', 'drivers/continual/common/runtime.py',
    'drivers/continual/common/exploration.py', 'drivers/continual/common/checkpoints.py',
    'drivers/continual/common/prefix_spec.py', 'scripts/run.py', 'scripts/launchers/common.py',
    'scripts/launchers/shared_prefix.py',
    'drivers/continual/common/metrics.py', 'drivers/continual/common/records.py', 'src/utils/logging.py',
    'src/runners/episode_runner.py', 'src/runners/__init__.py', 'src/envs/__init__.py',
    'src/controllers/basic_controller.py', 'src/controllers/__init__.py',
    'src/modules/agents/__init__.py', 'src/modules/layers/act_layer.py',
    'src/components/action_selectors.py', 'src/components/epsilon_schedules.py',
    'src/components/episode_buffer.py', 'src/components/transforms.py',
    'src/components/optimizer_checkpoint.py', 'src/components/task_replay.py',
    'src/learners/__init__.py', 'src/learners/q_learner.py', 'src/utils/algorithm_presets.py',
)
AP_CODE = ('drivers/continual/action_set_rollouts.py', 'drivers/continual/action_set_evaluation.py',
           'drivers/continual/common/evaluation.py', 'drivers/continual/memory/action_set.py',
           'drivers/continual/memory/collection.py', 'drivers/continual/memory/cpr_simple.py',
           'drivers/continual/common/pear.py', 'drivers/continual/common/value_cloning.py',
           'src/learners/pear.py', 'src/learners/value_cloning.py',
           'drivers/continual/memory/fixed_starts.py', 'drivers/continual/action_set_train.py', 'drivers/continual/action_set_protocol.py',
           'drivers/continual/common/preference_prefix.py', 'scripts/launchers/vdn_action_set.py',
           'drivers/continual/continual_methods/__init__.py',
           'drivers/continual/continual_methods/config.py',
           'drivers/continual/continual_methods/base.py',
           'drivers/continual/continual_methods/episodes.py',
           'drivers/continual/continual_methods/importance.py',
           'drivers/continual/continual_methods/reg_base.py',
           'drivers/continual/continual_methods/online_ewc.py',
           'drivers/continual/continual_methods/mas.py',
           'drivers/continual/continual_methods/agem.py',
           'drivers/continual/continual_methods/routing.py',
           'drivers/continual/continual_methods/gac.py', 'src/learners/gac.py',
           'drivers/continual/continual_methods/macpro_modules.py',
           'drivers/continual/continual_methods/macpro.py')
MEMORY_CODE = ('drivers/continual/memory/__init__.py', 'drivers/continual/memory/episodes.py')
TRANSIENT = {'local_results_path', 'unique_token', 't_max', 'name', 'device', 'method',
             'algorithm', 'role', 'preference_role', 'parent', 'group', 'protocol_id',
             'tasks', 'thresholds', 'screening', 'n_agents', 'n_actions', 'state_shape',
             'rank_position_diagnostics', 'capture_timing', 'preference_weight',
             'full_shared_prefix', 'action_set', 'gradient_monitor_interval', 'top_k',
             'chi_threshold', 'chi_protect_output', 'chi_probe_episodes', 'gem_score_threshold', 'phase_boundary',
             'intervention', 'trace_stages'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(spec):
    return hashlib.sha256(canonical(spec).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def merge(base, overrides):
    for key, value in overrides.items():
        base[key] = merge(base.get(key, {}), value) if isinstance(value, dict) else value
    return base


def baseline_config(root, algorithm):
    cfg = {}
    for path in BASE_YAMLS:
        merge(cfg, yaml.safe_load((root / path).read_text()))
    return merge(cfg, load_algorithm_preset(root, algorithm))


def first_stage(root, kind, protocol, seed, use_cuda, effective=None):
    """Project the producer's actual config, including the saved memory contract."""
    if kind != 'action-preference':
        raise ValueError(f'Retired prefix driver: {kind}')
    algorithm = protocol['algorithm']
    if kind == 'action-preference':
        cfg = baseline_config(root, algorithm)
        cfg.update(env='action_set_protoss', seed=seed, use_cuda=use_cuda,
                   optimizer=protocol.get('optimizer', 'rmsprop'), epsilon_on_switch=epsilon_on_switch(protocol))
        if protocol.get('continual_method') is not None:
            cfg['continual_method'] = protocol['continual_method']
        stage = protocol['stages'][0]
        task, steps = stage['task'], stage['steps']
        roster = protocol['tasks'][task]
        replay = 'episode'  # shared-prefix always runs ordinary replay
        memory = {key: protocol['action_set'][key] for key in MEMORY_KEYS}
        selection = protocol['action_set'].get('episode_selection', 'win_only')
        if selection == 'td_top_return':
            memory['episode_selection'] = selection
            memory['td_return_window'] = protocol['action_set'].get('td_return_window')
            memory['format'] = 'td-top-return-old-q'
        else:
            if selection != 'win_only':
                memory['episode_selection'] = selection
            memory['format'] = 'raw-winning-old-q-and-failed-trajectories'
        fmt = 'full-v1' if protocol.get('full_shared_prefix') else 'checkpoint-v1'
        evaluation = protocol['evaluation']
        boundary = 'whole_episode'
    cfg['env_args']['game_version'] = protocol.get('sc2_game_version', '4.10')
    if effective is not None:
        cfg = copy.deepcopy(effective)
    env = copy.deepcopy(cfg['env_args'])
    env.pop('rosters', None)
    env.pop('seed', None)
    # Normalize the derived SMACv2 distribution fields in saved and proposed configs.
    capability = env.get('capability_config', {})
    for key, distribution in capability.items():
        if isinstance(distribution, dict):
            distribution.setdefault('env_key', key)
            for count in ('n_units', 'n_enemies'):
                if count in capability:
                    distribution.setdefault(count, capability[count])
    from action_set_protocol import PREFERENCE_RANK_METHODS
    excluded = TRANSIENT | {'env_args', 'replay_on_switch', 'er_history_episodes_per_task', 'seed', *PREFERENCE_RANK_METHODS}
    training = {k: v for k, v in cfg.items() if k not in excluded}
    training.setdefault('optimizer', 'rmsprop')
    return dict(version=SPEC_VERSION, type=kind, state_format=fmt, algorithm=algorithm,
                seed=seed, task=task, roster=roster, steps=steps, boundary=boundary,
                environment=env, training=training, replay=replay, memory=memory,
                evaluation=evaluation)


def implementation(root, spec, sc2path):
    cfg = spec['training']
    mixer_file = "qmix" if cfg["mixer"] == "qmix_attn" else cfg["mixer"]
    paths = {*BASE_CODE, *MEMORY_CODE, 'src/modules/agents/single_ff_rnn_agent.py',
             f"src/modules/mixers/{mixer_file}.py",
             *AP_CODE}
    # TRHR is imported by the shared agent and the learner; A2Trace remains available for shared diagnostics.
    paths.update(('src/modules/layers/trhr.py', 'src/utils/a2_trace.py'))
    vendor = root / 'vendor/smacv2/smacv2'
    paths.update(p.relative_to(root).as_posix() for p in (vendor / 'env/starcraft2').rglob('*.py'))
    paths.update(('vendor/smacv2/smacv2/env/multiagentenv.py', 'vendor/smacv2/smacv2/env/__init__.py'))
    hashes = {name: file_hash(root / name) for name in sorted(paths)}
    map_name = spec['environment']['map_name']
    # PySC2's SMACMap registry resolves files under Maps/SMAC_Maps, often a link.
    map_path = Path(sc2path) / 'Maps' / 'SMAC_Maps' / f'{map_name}.SC2Map'
    return dict(files=hashes, installed_map_sha256=file_hash(map_path) if map_path.is_file() else None)


def runtime_identity(env, use_cuda):
    import torch
    import numpy

    packages = {}
    for name in ('pysc2', 's2clientprotocol', 'protobuf', 'absl-py'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    device = None
    if use_cuda and torch.cuda.is_available():
        device = dict(name=torch.cuda.get_device_name(0),
                      capability=list(torch.cuda.get_device_capability(0)),
                      cudnn=torch.backends.cudnn.version(),
                      cudnn_benchmark=torch.backends.cudnn.benchmark,
                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=numpy.__version__, packages=packages, cuda_build=torch.version.cuda,
                device=device, dtype=str(torch.get_default_dtype()), platform=platform.system(),
                machine=platform.machine(), deterministic=torch.are_deterministic_algorithms_enabled(),
                threads=1, runtime_flags={key: env.get(key) for key in
                ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')})
