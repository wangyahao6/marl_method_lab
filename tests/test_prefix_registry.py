"""Focused registry and identity checks. No environment is started."""
import copy
import importlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import struct
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'drivers/continual'), str(ROOT / 'scripts'), str(ROOT / 'src')]
from action_set_protocol import validate
from common.prefix_registry import (
    ARTIFACT_VALIDATION_VERSION, MANIFEST, PrefixRegistry, validate_checkpoint_archive, verify,
)
from common.prefix_spec import baseline_config, fingerprint, first_stage, implementation
from components.episode_buffer import ReplayBuffer
from launchers import shared_prefix


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.th':
        network = {'weight': torch.ones(1)}
        optimizer = dict(state={}, param_groups=[])
        continuation = dict(target_agent=network, t_env=20, episode=1, updates=1,
                            last_target_update_episode=0, epsilon=.5, rng={},
                            environment_distributions={}, model_hash='fixture')
        payloads = {
            'return_state.th': dict(continuation, fork_role='shared-prefix', protocol={}, seed=7,
                                   learner_log_t=0, runner_log_t=0, train_returns=[], train_stats={},
                                   exploration_start=0, preference_rng=None),
            'prefix_state.th': dict(continuation, agent=network, mixer={}, target_mixer={},
                                   optimizer=optimizer, buffer=ReplayBuffer({}, {}, 1, 1), log_stats_t=0),
            'targets.th': dict(target_agent=network, target_mixer={}, t_env=20, episode=1, updates=1),
            'opt.th': optimizer,
            'success.th': dict(task='S', phase=0, episodes=[], reference_checkpoint='agent.th', layout={}),
            'failure.th': dict(task='S', phase=0, episodes=[]),
            'screen_input.th': dict(batch=ReplayBuffer({}, {}, 1, 1), agent=network, args={}),
            'mixer.th': {},
        }
        torch.save(payloads.get(path.name, network), path)
    else:
        path.write_text(json.dumps(data))


def action_protocol(method='topk_preference'):
    path = ROOT / 'configs/continual/action_preference/examples/vdn_action_set_example.json'
    return validate(json.loads(path.read_text()), 'vdn_1ff', method)


def ts3_protocol():
    path = ROOT / 'configs/continual/neuron_protection/softprotect/ts3_agent_3535.json'
    return json.loads(path.read_text())


def create_prefix(out, spec, *, terminal='completed'):
    checkpoint = 'models/phase0000_20'
    fields = ['launch.json', 'config.json', 'protocol.json', 'env_info.json', 'evaluations.jsonl',
              'return_state.th', 'prefix_initial_agent.th', 'action_set_memory/phase0000/success.th',
              'action_set_memory/phase0000/failure.th', 'action_set_memory/phase0000/summary.json',
              *(f'{checkpoint}/{name}' for name in ('agent.th', 'mixer.th', 'opt.th'))]
    for field in fields:
        write(out / field, {})
    write(out / 'config.json', dict(algorithm=spec['algorithm'], seed=spec['seed'],
                                    preference_role='shared-prefix'))
    write(out / 'status.json', dict(status=terminal, phase=0, t_env=spec['steps']))
    write(out / 'launcher_status.json', dict(state='exited', exit_code=0))
    write(out / 'retention.json', dict(stages=[dict(phase=0, task=spec['task'], t_env=spec['steps'],
                                                 checkpoint=checkpoint)]))


class PrefixIdentityTests(unittest.TestCase):
    def test_action_preference_uses_collection_and_stage_zero_not_branch_options(self):
        original = action_protocol()
        source = shared_prefix.producer_protocol('action-preference', original)
        expected = first_stage(ROOT, 'action-preference', source, 7, False)
        variant = copy.deepcopy(original)
        variant['method'] = 'tkpr_cpr'
        variant['tkpr_cpr'] = {'k': 1, 'min_gap': .2}
        variant['stages'][1:] = list(reversed(variant['stages'][1:]))
        variant['stages'][1]['steps'] += 123
        variant['action_set']['batch_episodes'] += 1
        self.assertEqual(expected, first_stage(ROOT, 'action-preference',
                         shared_prefix.producer_protocol('action-preference', variant), 7, False))
        for key, change in (
            ('memory', lambda p: p['action_set'].update(attempts_per_seed=17)),
            ('steps', lambda p: p['stages'][0].update(steps=500)),
            ('state_format', lambda p: p.update(full_shared_prefix=True)),
            ('training', lambda p: p.update(optimizer='adam')),
            ('training', lambda p: p.update(algorithm='vdn_1ff_128')),
            ('environment', lambda p: p.update(sc2_game_version='different')),
            ('roster', lambda p: p['tasks'][p['stages'][0]['task']].update(ally=[2, 1, 2])),
        ):
            changed = copy.deepcopy(source)
            change(changed)
            actual = first_stage(ROOT, 'action-preference', changed, 7, False)
            self.assertNotEqual(actual[key], expected[key])
            self.assertNotEqual(fingerprint(actual), fingerprint(expected))
        self.assertNotEqual(fingerprint(first_stage(ROOT, 'action-preference', source, 8, False)),
                            fingerprint(expected))

    def test_ts3_later_tasks_reuse_but_screening_and_replay_are_distinct(self):
        original = ts3_protocol()
        expected = first_stage(ROOT, 'ts3', original, 3535, True)
        changed = copy.deepcopy(original)
        changed['order'][1:] = list(reversed(changed['order'][1:]))
        changed['thresholds'][1] += 1
        self.assertEqual(first_stage(ROOT, 'ts3', changed, 3535, True), expected)
        changed['screen_episodes'] += 1
        self.assertNotEqual(first_stage(ROOT, 'ts3', changed, 3535, True), expected)
        self.assertNotEqual(first_stage(ROOT, 'ts3', dict(original, replay_on_switch='ft'), 3535, True),
                            expected)
        self.assertEqual(shared_prefix.producer_protocol('ts3', dict(original, trhr={'target': .5})), original)
        request = SimpleNamespace(suite='ts3', ts3_role='prefix', ts3_group='A2_union')
        self.assertIsNone(shared_prefix.mode(request, original))

    def test_audited_source_hashes_exclude_documents(self):
        spec = first_stage(ROOT, 'action-preference', action_protocol(), 7, False)
        source = implementation(ROOT, spec, '/missing/sc2')
        self.assertIn('drivers/continual/action_set_train.py', source['files'])
        self.assertIn('src/modules/agents/single_ff_rnn_agent.py', source['files'])
        self.assertTrue(all(not path.startswith('docs/') for path in source['files']))

    def test_ts3_factorial_fingerprint_matches_driver_config(self):
        from test_action_set_preference import driver
        from hetero_environment import TEAMS

        path = ROOT / 'configs/continual/neuron_protection/trhr/ts3_vdn_1ff_128_trhr_factorial.json'
        protocol = shared_prefix.producer_protocol('ts3', json.loads(path.read_text()))
        with patch.object(driver.base, 'PROTOCOL', protocol), patch.dict(TEAMS):
            ts3 = importlib.import_module('ts3_train')
        self.addCleanup(sys.modules.pop, 'ts3_train', None)

        class ConfigWritten(Exception):
            pass

        runner = Mock(t_env=0)
        runner.get_env_info.return_value = dict(n_agents=5, n_actions=16, state_shape=20)
        fingerprints = []
        for overrides, weighted in (({}, True), ({'state_weighted_screening': False}, False)):
            producer = dict(protocol, **overrides)
            argv = ['ts3_train.py', '--role', 'prefix', '--seed', '3535', '--group', 'N']
            with self.subTest(weighted=weighted), tempfile.TemporaryDirectory() as out, \
                    patch.dict(os.environ, {'MARL_RUN_DIR': out}), patch.object(sys, 'argv', argv), \
                    patch.object(ts3, 'P', producer), patch.object(ts3.base, 'EpisodeRunner', return_value=runner), \
                    patch.object(ts3, 'episode_spec', side_effect=ConfigWritten):
                with self.assertRaises(ConfigWritten):
                    ts3.main()
                config = json.loads((Path(out) / 'config.json').read_text())
                expected = first_stage(ROOT, 'ts3', producer, 3535, True)
                self.assertIs(config['state_weighted_screening'], weighted)
                self.assertIs(expected['training']['state_weighted_screening'], weighted)
                self.assertEqual(first_stage(ROOT, 'ts3', producer, 3535, True, config), expected)
                fingerprints.append(fingerprint(expected))
        self.assertEqual(len(set(fingerprints)), 2)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / 'runs'
        self.registry = PrefixRegistry(self.root / 'runtime/prefix_registry.json', self.runs)
        self.spec = first_stage(ROOT, 'action-preference', action_protocol(), 7, False)

    def test_registration_validates_and_repeat_lookup_only_checks_hashes(self):
        parent = self.runs / 'source'
        create_prefix(parent, self.spec)
        with patch.object(torch, 'load', wraps=torch.load) as load:
            self.registry.register(parent, self.spec)
        manifest = json.loads((parent / MANIFEST).read_text())
        self.assertEqual(manifest['artifact_validation_version'], ARTIFACT_VALIDATION_VERSION)
        self.assertEqual(load.call_count, sum(name.endswith('.th') for name in manifest['files']))
        with patch.object(torch, 'load', side_effect=AssertionError('unexpected deserialization')), patch(
            'common.prefix_registry.ZipFile', side_effect=AssertionError('unexpected ZIP validation')
        ):
            for _ in range(2):
                self.assertEqual(self.registry.find(self.spec), parent.resolve())
            artifact = parent / 'return_state.th'
            original = artifact.read_bytes()
            artifact.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            self.assertEqual(artifact.stat().st_size, manifest['files']['return_state.th']['size'])
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify(parent, self.spec)
            self.assertIsNone(self.registry.find(self.spec))

    def test_old_manifest_is_upgraded_only_after_deep_validation(self):
        parent = self.runs / 'old'
        create_prefix(parent, self.spec)
        self.registry.register(parent, self.spec)
        path = parent / MANIFEST
        manifest = json.loads(path.read_text())
        manifest.pop('artifact_validation_version')
        write(path, manifest)

        with patch.object(torch, 'load', side_effect=RuntimeError('unreadable checkpoint')):
            self.assertIsNone(self.registry.find(self.spec))
        self.assertEqual(json.loads(path.read_text()), manifest)

        with patch.object(torch, 'load', wraps=torch.load) as load:
            self.assertEqual(self.registry.find(self.spec), parent.resolve())
        self.assertEqual(load.call_count, sum(name.endswith('.th') for name in manifest['files']))
        self.assertEqual(json.loads(path.read_text()),
                         dict(manifest, artifact_validation_version=ARTIFACT_VALIDATION_VERSION))
        with patch.object(torch, 'load', side_effect=AssertionError('unexpected deserialization')), patch(
            'common.prefix_registry.ZipFile', side_effect=AssertionError('unexpected ZIP validation')
        ):
            self.assertEqual(self.registry.find(self.spec), parent.resolve())

    def test_registry_recovers_manifest_and_rejects_changed_missing_or_failed_files(self):
        parent = self.runs / 'source'
        create_prefix(parent, self.spec)
        with self.registry.claim(self.spec):
            self.registry.register(parent, self.spec)
        self.assertEqual(verify(parent, self.spec), parent.resolve())
        self.assertEqual(self.registry.find(self.spec), parent.resolve())
        self.registry.path.unlink()
        self.assertEqual(self.registry.find(self.spec), parent.resolve())
        self.assertTrue(self.registry.path.exists())
        self.assertIsNone(self.registry.find(dict(self.spec, seed=8)))
        with ZipFile(parent / 'return_state.th', 'a') as archive:
            archive.writestr('fixture/data/0', b'changed')
        self.assertIsNone(self.registry.find(self.spec))
        (parent / 'return_state.th').write_text('truncated')
        self.assertIsNone(self.registry.find(self.spec))
        (parent / 'return_state.th').unlink()
        self.assertIsNone(self.registry.find(self.spec))
        failed = self.runs / 'failed'
        create_prefix(failed, self.spec, terminal='failed')
        with self.assertRaises(ValueError):
            self.registry.register(failed, self.spec)
        self.assertFalse((failed / MANIFEST).exists())

    def test_concurrent_launches_train_once_and_reuse_original_run_path(self):
        protocol = action_protocol()
        scope = dict(suite='vdn_action_set', preference_role='shared-branch', seed=7, parent=None)
        entered, release = Event(), Event()
        calls = []

        def launch(plan, env, output):
            if plan['request']['preference_role'] == 'shared-prefix':
                calls.append(output)
                create_prefix(output, self.spec)
                producer = plan['details']['protocol']
                cfg = baseline_config(ROOT, producer['algorithm'])
                cfg.update(env='action_set_protoss', seed=7, use_cuda=False, epsilon_on_switch='per_task')
                cfg['env_args'].update(game_version='4.10', rosters=producer['tasks'], seed=7)
                write(output / 'config.json', dict(cfg, algorithm=producer['algorithm'],
                                                   preference_role='shared-prefix'))
                write(output / 'launch.json', dict(source_sha256={}))
                entered.set()
                if not release.wait(10):
                    raise TimeoutError('test producer did not receive release')
            else:
                write(output / 'resolved.json', plan['prefix'])
            return 0

        def run(name):
            request = SimpleNamespace(**scope, run_id=name)
            plan = dict(request=vars(request), command=['python', 'driver'],
                        details={'protocol': protocol}, output=str(self.runs / name))
            return shared_prefix.execute(request, plan, {'SC2PATH': '/missing'}, self.runs / name, launch)

        with patch.object(shared_prefix, 'implementation', return_value={'files': {}}), patch.object(
            shared_prefix, 'runtime_identity', return_value={}
        ), patch.dict(os.environ, {'MARL_PREFIX_REGISTRY': str(self.registry.path)}), patch(
            'torch.cuda.is_available', return_value=False
        ), ThreadPoolExecutor(2) as executor:
            first = executor.submit(run, 'first')
            try:
                self.assertTrue(entered.wait(10))
                second = executor.submit(run, 'second')
            finally:
                release.set()
            self.assertEqual(first.result(timeout=10), 0)
            self.assertEqual(second.result(timeout=10), 0)
        self.assertEqual(calls, [self.runs / 'first.stage0'])
        for branch in ('first', 'second'):
            result = json.loads((self.runs / branch / 'resolved.json').read_text())
            self.assertEqual(result['path'], str(calls[0].resolve()))
            self.assertTrue(result['registered'])

    def test_corrupt_or_unrestorable_pytorch_files_are_not_registered(self):
        parent = self.runs / 'broken'
        create_prefix(parent, self.spec)
        checkpoint = parent / 'models/phase0000_20/agent.th'
        good = checkpoint.read_bytes()
        with ZipFile(checkpoint) as archive:
            tensor = next(member for member in archive.infolist() if member.filename.endswith('/data/0'))
        # Change a tensor byte without touching the ZIP directory or its CRC.
        payload = bytearray(good)
        name_size, extra_size = struct.unpack_from('<HH', payload, tensor.header_offset + 26)
        payload[tensor.header_offset + 30 + name_size + extra_size] ^= 1
        checkpoint.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, 'CRC mismatch'):
            self.registry.register(parent, self.spec)
        # Structurally valid ZIP, but the serialized object is unreadable.
        with ZipFile(BytesIO(good)) as source, ZipFile(checkpoint, 'w') as target:
            for name in source.namelist():
                target.writestr(name, b'broken pickle' if name.endswith('/data.pkl') else source.read(name))
        with self.assertRaisesRegex(ValueError, 'Cannot load PyTorch'):
            self.registry.register(parent, self.spec)
        torch.save({}, parent / 'return_state.th')
        checkpoint.write_bytes(good)
        with self.assertRaisesRegex(ValueError, 'Invalid prefix checkpoint fields'):
            self.registry.register(parent, self.spec)
        self.assertFalse((parent / MANIFEST).exists())
        self.assertFalse(self.registry.path.exists())
        self.assertIsNone(self.registry.find(self.spec))

    def test_explicit_legacy_pickle_is_loaded_and_checked(self):
        path = self.root / 'agent.th'
        torch.save({'weight': torch.ones(1)}, path, _use_new_zipfile_serialization=False)
        validate_checkpoint_archive(path, legacy=True)
        path.write_bytes(path.read_bytes()[:12])
        with self.assertRaisesRegex(ValueError, 'Cannot load PyTorch'):
            validate_checkpoint_archive(path, legacy=True)

    def test_ts3_requires_its_continuation_and_screening_artifacts(self):
        spec = first_stage(ROOT, 'ts3', ts3_protocol(), 3535, True)
        parent = self.runs / 'ts3'
        for name in ('launch.json', 'protocol.json', 'env_info.json', 'evaluations.jsonl',
                     'selection.json', 'prefix_initial_agent.th'):
            write(parent / name, {})
        write(parent / 'config.json', dict(algorithm=spec['algorithm'], seed=spec['seed'], role='prefix'))
        write(parent / 'launcher_status.json', dict(state='exited', exit_code=0))
        write(parent / 'status.json', dict(status='completed', phase=0, t_env=spec['steps']))
        checkpoint = parent / 'models' / f"phase0_{spec['task']}_{spec['steps']}"
        for name in ('agent.th', 'mixer.th', 'opt.th', 'targets.th'):
            write(checkpoint / name, {})
        screen = parent / 'detections' / f"{spec['task']}_{spec['steps']}" / 'screen_input.th'
        write(screen, {})
        write(parent / 'return_state.th', {})
        with self.assertRaisesRegex(ValueError, 'prefix_state.th'):
            self.registry.register(parent, spec)
        write(parent / 'prefix_state.th', {})
        screen.unlink()
        with self.assertRaisesRegex(ValueError, 'screen_input.th'):
            self.registry.register(parent, spec)
        write(screen, {})
        self.registry.register(parent, spec)
        self.assertEqual(self.registry.find(spec), parent.resolve())
        self.assertIsNone(self.registry.find(self.spec))


if __name__ == '__main__':
    unittest.main()
