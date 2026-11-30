"""Local, durable index for verified first-stage products."""
import json
import os
import pickle
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from .prefix_spec import file_hash, fingerprint

REGISTRY_VERSION = 1
MANIFEST_VERSION = 1
# Bump when the deep artifact checks change. This is not part of the fingerprint.
ARTIFACT_VALIDATION_VERSION = 1
MANIFEST = 'prefix_registry_manifest.json'
ROOT = Path(__file__).resolve().parents[3]

CONTINUATION_KEYS = {'target_agent', 't_env', 'episode', 'updates',
                     'last_target_update_episode', 'epsilon', 'rng',
                     'environment_distributions', 'model_hash'}
NETWORK_KEYS = {'agent', 'mixer', 'target_mixer', 'optimizer'}
CHECKPOINT_KEYS = {
    'prefix_state.th': CONTINUATION_KEYS | NETWORK_KEYS | {'buffer', 'log_stats_t'},
    'return_state.th': CONTINUATION_KEYS | {'fork_role', 'protocol', 'seed', 'learner_log_t',
                                           'runner_log_t', 'train_returns', 'train_stats',
                                           'exploration_start', 'preference_rng'},
    'targets.th': {'target_agent', 'target_mixer', 't_env', 'episode', 'updates'},
    'opt.th': {'state', 'param_groups'},
    'success.th': {'task', 'phase', 'episodes', 'reference_checkpoint', 'layout'},
    'failure.th': {'task', 'phase', 'episodes'},
    'screen_input.th': {'batch', 'agent', 'args'},
    'phase0.th': {'batch', 'weights'},
}


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def lock(path):
    """Lock lifetime is tied to the process; a crashed owner leaves no live lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (11, 13, 36):
                        raise
                    time.sleep(.2)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def artifact(parent, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe prefix artifact path: {name}')
    path = parent / relative
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        raise ValueError(f'Prefix artifact escapes its run directory: {name}') from None
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Missing or empty prefix artifact: {path}')
    return path


def validate_checkpoint_archive(path, *, legacy, full_state=False):
    """Check archive bytes and CPU loading for trusted local Prefix artifacts."""
    with path.open('rb') as stream:
        magic = stream.read(4)
    if not (legacy and magic.startswith(b'\x80')):
        try:
            with ZipFile(path) as archive:
                bad_member = archive.testzip()
                if bad_member is not None:
                    raise ValueError(f'PyTorch prefix archive CRC mismatch: {path} ({bad_member})')
        except (BadZipFile, EOFError, ZlibError) as exc:
            raise ValueError(f'Incomplete PyTorch prefix archive: {path}') from exc

    import torch
    # Checkpoints contain EpisodeBuffer and SMACv2 distribution classes. Make
    # their normal module names available without importing a training driver.
    for directory in (ROOT / 'src', ROOT / 'vendor/smacv2'):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    try:
        # Explicit pickle_module keeps the continuation format readable with
        # both older PyTorch and versions that default to weights-only loading.
        value = torch.load(path, map_location='cpu', pickle_module=pickle)
    except (pickle.UnpicklingError, EOFError, RuntimeError, OSError, ImportError,
            AttributeError, ValueError, TypeError, IndexError, KeyError, OverflowError) as exc:
        raise ValueError(f'Cannot load PyTorch prefix artifact on CPU: {path}: {exc}') from exc

    name = path.name
    if name in ('prefix_replay.th', 'prefix_state.th'):
        from components.episode_buffer import ReplayBuffer
        replay = value.get('buffer') if name == 'prefix_state.th' and isinstance(value, dict) else value
        if not isinstance(replay, ReplayBuffer):
            raise ValueError(f'Invalid prefix replay buffer: {path}')
        if name == 'prefix_replay.th':
            return
    required = CHECKPOINT_KEYS.get(name, set())
    if name == 'return_state.th' and full_state:
        required = required | NETWORK_KEYS | {'full_state_version', 'replay_snapshot',
                                              'online_hidden', 'target_hidden'}
    if not isinstance(value, dict) or not required.issubset(value):
        raise ValueError(f'Invalid prefix checkpoint fields: {path}')
    if name == 'return_state.th' and full_state and (
            value['full_state_version'] != 1 or value['replay_snapshot'] != 'prefix_replay.th'):
        raise ValueError(f'Invalid full prefix state format: {path}')
    if name in ('agent.th', 'prefix_initial_agent.th', 'mixer.th') and (
            (not value and name != 'mixer.th') or not all(torch.is_tensor(v) for v in value.values())):
        raise ValueError(f'Invalid prefix network state: {path}')
    if name in ('success.th', 'failure.th') and not isinstance(value['episodes'], (list, tuple)):
        raise ValueError(f'Invalid prefix episode collection: {path}')


def validate_checkpoints(files, spec, *, legacy=False):
    for name, path in files.items():
        if name.endswith('.th'):
            validate_checkpoint_archive(path, legacy=legacy, full_state=spec['state_format'] == 'full-v1')


def inventory(parent, spec, *, legacy=False):
    """Derive required files from the format, not from the registry's assertions."""
    kind = spec['type']
    config = read_json(artifact(parent, 'config.json'))
    status = read_json(artifact(parent, 'status.json'))
    launcher = read_json(artifact(parent, 'launcher_status.json'))
    role = 'shared-prefix' if kind == 'action-preference' else 'prefix'
    if (status.get('status') != 'completed' or status.get('phase') != 0
            or launcher.get('state') != 'exited' or launcher.get('exit_code') != 0
            or config.get('seed') != spec['seed']
            or config.get('preference_role', config.get('role')) != role
            or type(status.get('t_env')) is not int or status['t_env'] < spec['steps']
            or type(config.get('algorithm')) is not str or config['algorithm'] != spec['algorithm']):
        raise ValueError(f'Not a completed matching first-stage {kind} prefix: {parent}')
    files = {'status.json', 'launcher_status.json', 'launch.json', 'config.json',
             'protocol.json', 'env_info.json', 'evaluations.jsonl'}
    if not legacy:
        files.add('prefix_initial_agent.th')
    if kind == 'action-preference':
        report = read_json(artifact(parent, 'retention.json'))
        stages = report['stages']
        if (len(stages) != 1 or stages[0]['phase'] != 0 or stages[0]['task'] != spec['task']
                or stages[0]['t_env'] != status['t_env']):
            raise ValueError('Action Preference prefix must contain exactly the matching first stage')
        checkpoint = stages[0]['checkpoint']
        files.update({'retention.json', 'return_state.th', 'action_set_memory/phase0000/success.th',
                      'action_set_memory/phase0000/failure.th', 'action_set_memory/phase0000/summary.json'})
        if spec['state_format'] == 'full-v1':
            state_manifest = read_json(artifact(parent, 'prefix_state_manifest.json'))
            files.update(('prefix_replay.th', 'prefix_state_manifest.json'))
            expected = {'return_state.th', 'prefix_replay.th', f'{checkpoint}/agent.th',
                        'action_set_memory/phase0000/success.th'}
            if (not expected.issubset(state_manifest['files']) or state_manifest['seed'] != spec['seed']
                    or state_manifest['checkpoint'] != checkpoint):
                raise ValueError('Incomplete full Action Preference state manifest')
            if legacy:
                for name, digest in state_manifest['files'].items():
                    if file_hash(artifact(parent, name)) != digest:
                        raise ValueError(f'Full Action Preference state hash mismatch: {name}')
    else:
        checkpoint = f"models/phase0_{spec['task']}_{status['t_env']}"
        files.update(('prefix_state.th', f'{checkpoint}/targets.th'))
        if spec['memory']['format'] == 'chi-probe':
            files.add('chi_probes/phase0.th')
        if spec['memory']['format'] != 'chi-probe' or spec['memory']['chi_comparison']:
            files.add('selection.json')
            if not legacy:
                files.add(f"detections/{spec['task']}_{status['t_env']}/screen_input.th")
    files.update(f'{checkpoint}/{name}' for name in ('agent.th', 'mixer.th', 'opt.th'))
    paths = {name: artifact(parent, name) for name in sorted(files)}
    if legacy:
        validate_checkpoints(paths, spec, legacy=True)
    return paths


def verify(parent, expected):
    parent = Path(parent).resolve()
    manifest_path = artifact(parent, MANIFEST)
    manifest = read_json(manifest_path)
    if (manifest['manifest_version'] != MANIFEST_VERSION or manifest['status'] != 'completed'
            or manifest['fingerprint'] != fingerprint(expected)
            or fingerprint(manifest['first_stage']) != manifest['fingerprint']
            or manifest['run_id'] != parent.name or manifest['run_path'] != str(parent)
            or manifest['type'] != expected['type'] or manifest['seed'] != expected['seed']
            or manifest['state_format'] != expected['state_format']):
        raise ValueError(f'Incompatible or invalid registered prefix: {parent}')
    validation_version = manifest.get('artifact_validation_version', 0)
    if type(validation_version) is not int or not 0 <= validation_version <= ARTIFACT_VALIDATION_VERSION:
        raise ValueError(f'Unsupported prefix artifact validation version: {parent}')
    files = inventory(parent, expected)
    if set(files) != set(manifest['files']):
        raise ValueError(f'Incomplete prefix manifest: {parent}')
    for name, path in files.items():
        entry = manifest['files'][name]
        if entry['size'] != path.stat().st_size or entry['sha256'] != file_hash(path):
            raise ValueError(f'Prefix artifact checksum mismatch: {path}')
    if validation_version < ARTIFACT_VALIDATION_VERSION:
        validate_checkpoints(files, expected)
        manifest['artifact_validation_version'] = ARTIFACT_VALIDATION_VERSION
        atomic_json(manifest_path, manifest)
    return parent


class PrefixRegistry:
    def __init__(self, registry_path, runs):
        self.path = Path(registry_path).resolve()
        self.runs = Path(runs)
        self.locks = self.path.parent / (self.path.name + '.locks')

    def claim(self, spec):
        return lock(self.locks / (fingerprint(spec) + '.lock'))

    def _read(self):
        try:
            data = read_json(self.path)
        except FileNotFoundError:
            return {}
        if data['version'] != REGISTRY_VERSION:
            raise ValueError(f'Unsupported prefix registry version: {self.path}')
        return data['prefixes']

    def _record(self, spec, parent):
        with lock(self.locks / 'registry.lock'):
            records = self._read()
            records[fingerprint(spec)] = str(parent)
            atomic_json(self.path, dict(version=REGISTRY_VERSION, prefixes=records))

    def find(self, spec):
        """Also recover a completed manifest left before an interrupted index write."""
        indexed = self._read().get(fingerprint(spec))
        candidates = [Path(indexed)] if indexed else []
        candidates.extend(
            manifest.parent for pattern in ('*/', '*/*/')
            for manifest in sorted(self.runs.glob(pattern + MANIFEST))
            if not manifest.parent.is_symlink())
        seen = set()
        for parent in candidates:
            parent = parent.resolve()
            if parent in seen:
                continue
            seen.add(parent)
            try:
                verify(parent, spec)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            if str(parent) != indexed:
                self._record(spec, parent)
            return parent
        return None

    def register(self, parent, spec):
        parent = Path(parent).resolve()
        files = inventory(parent, spec)
        entries = {name: dict(size=path.stat().st_size, sha256=file_hash(path))
                   for name, path in files.items()}
        if 'prefix_state_manifest.json' in files:
            saved = read_json(files['prefix_state_manifest.json'])['files']
            if any(name not in entries or entries[name]['sha256'] != digest
                   for name, digest in saved.items()):
                raise ValueError(f'Full Action Preference state hashes differ: {parent}')
        validate_checkpoints(files, spec)
        manifest = dict(manifest_version=MANIFEST_VERSION, fingerprint=fingerprint(spec),
                        artifact_validation_version=ARTIFACT_VALIDATION_VERSION,
                        type=spec['type'], state_format=spec['state_format'], seed=spec['seed'],
                        run_id=parent.name, run_path=str(parent), status='completed', first_stage=spec,
                        files=entries)
        atomic_json(parent / MANIFEST, manifest)
        self._record(spec, parent)
        return parent
