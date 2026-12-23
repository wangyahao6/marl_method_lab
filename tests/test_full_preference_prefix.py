"""Full A-prefix round trip and independent ER/K1/CPR/Refresh branch ownership."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch as th

from test_action_set_preference import driver, ScriptedProtoss, PROTOCOL_PATH, jsonlines
from drivers.continual.common.preference_prefix import file_sha256, reference_input_hash
from drivers.continual.memory import History
from test_tkpr_cpr import pool as cpr_pool, MAC, SCHEME, GROUPS
from drivers.continual.memory.cpr import update_pool
from drivers.continual.action_set_protocol import CPR_DEFAULTS


class ForkableScriptedProtoss(ScriptedProtoss):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wrapped.env_key_to_distribution_map = {
            'team_gen': SimpleNamespace(rosters=kwargs['rosters'])}

    def distribution_state(self):
        return {'episodes': self.episodes}

    def restore_distribution(self, state):
        self.episodes = state['episodes']


class FullPrefixTest(unittest.TestCase):
    def test_registered_prefix_restores_with_different_future_tasks_and_recomputes_fwt_inputs(self):
        raw = json.loads(PROTOCOL_PATH.read_text())
        raw.update(full_shared_prefix=True, phase_boundary='cumulative')
        for stage in raw['stages']:
            stage['steps'] = 8
        raw['evaluation'].update(seeds=[3], episodes_per_seed=1, interval=0)
        raw['action_set'].update(success_episodes=2, seed_offsets=[101, 102], attempts_per_seed=2)
        original_config = driver.config
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            driver.base.environments, {'action_set_protoss': ForkableScriptedProtoss}
        ), patch.object(driver, 'config', lambda *args: dict(original_config(*args), buffer_size=8,
                                                              batch_size=2)), patch.object(
            th.cuda, 'is_available', return_value=False
        ), patch.dict(os.environ, {'MARL_MANAGED_PREFIX': '1'}):
            parent = Path(tmp) / 'prefix'
            parent.mkdir()
            producer = driver.validate(raw, 'vdn_1ff', 'topk_preference')
            driver.train_sequence(producer, 7, parent, role='shared-prefix')
            from common.prefix_registry import PrefixRegistry
            from common.prefix_spec import fingerprint, first_stage
            from test_action_set_preference import ROOT
            (parent/'protocol.json').write_text(json.dumps(producer))
            (parent/'launch.json').write_text(json.dumps({'request': {'run_id': parent.name}}))
            (parent/'launcher_status.json').write_text(json.dumps(dict(state='exited', exit_code=0)))
            config = json.loads((parent/'config.json').read_text())
            spec = first_stage(ROOT, 'action-preference', producer, 7, False, config)
            registry = PrefixRegistry(Path(tmp)/'prefix_registry.json', Path(tmp))
            with registry.claim(spec):
                registry.register(parent, spec)
                self.assertEqual(registry.find(spec), parent.resolve())
            branch = Path(tmp) / 'branch'
            branch.mkdir()
            child = copy.deepcopy(raw)
            child['stages'][1:] = list(reversed(child['stages'][1:]))
            child['stages'][1]['steps'] += 4
            with patch.dict(os.environ, {'MARL_PREFIX_FINGERPRINT': fingerprint(spec)}):
                driver.train_sequence(driver.validate(child, 'vdn_1ff', 'tkpr_cpr'), 7, branch,
                                      role='shared-branch', parent=parent)
            rows = jsonlines(branch/'evaluations.jsonl')
            self.assertEqual([row['task'] for row in rows if row['label']=='initial_reference'],
                             [stage['task'] for stage in child['stages'][1:]])
            next_rows = [r for r in rows if r['label']=='next_unseen' and r['phase']==0]
            self.assertEqual([r['task'] for r in next_rows], [child['stages'][1]['task']])
            restore = json.loads((branch/'branch_restore.json').read_text())
            self.assertEqual(restore['parent_model_hash'], restore['model_hash'])

    def test_complete_state_and_independent_branches(self):
        raw = json.loads(PROTOCOL_PATH.read_text())
        raw.update(full_shared_prefix=True, phase_boundary='cumulative', epsilon_on_switch='per_task')
        for stage in raw['stages']:
            stage['steps'] = 16
        raw['evaluation'].update(seeds=[3, 4], episodes_per_seed=1, interval=0)
        raw['action_set'].update(batch_episodes=8, success_episodes=2,
                                 seed_offsets=[101, 102], attempts_per_seed=2,
                                 episode_selection='win_only')
        raw['topk_preference'] = dict(k=1)
        original_config, original_sample = driver.config, driver.td_sample
        marker, first_batches = [None], {}

        def tiny_config(*args):
            return dict(original_config(*args), buffer_size=8, batch_size=2)

        def sample(*args):
            batch = original_sample(*args)
            if marker[0] != 'prefix' and marker[0] not in first_batches:
                first_batches[marker[0]] = set(batch['obs'][:, 0, 0, 0].tolist())
            return batch

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            driver.base.environments, {'action_set_protoss': ForkableScriptedProtoss}
        ), patch.object(driver, 'config', tiny_config), patch.object(
            th.cuda, 'is_available', return_value=False
        ), patch.object(driver, 'td_sample', sample), np.testing.suppress_warnings() as quiet:
            quiet.filter(UserWarning)
            root = Path(tmp)
            parent = root/'prefix';parent.mkdir();marker[0] = 'prefix'
            protocol = driver.validate(raw, 'vdn_1ff', 'topk_preference')
            driver.train_sequence(protocol, 7, parent, role='shared-prefix')
            state = th.load(parent/'return_state.th', map_location='cpu')
            for key in ('agent','target_agent','optimizer','replay_snapshot','rng','preference_rng',
                        't_env','episode','updates','epsilon','exploration_start','environment_distributions'):
                self.assertIn(key, state)
            saved_replay = th.load(parent/'prefix_replay.th', map_location='cpu')
            self.assertGreater(saved_replay.episodes_in_buffer, 0)
            self.assertEqual(len(json.loads((parent/'retention.json').read_text())['stages']), 1)
            original_parent = {str(p.relative_to(parent)): file_sha256(p)
                               for p in parent.rglob('*.th')}
            prefix_pool = th.load(parent/'action_set_memory/phase0000/success.th')
            prefix_input_hash = reference_input_hash(prefix_pool)
            for method in ('baseline', 'topk_preference', 'tkpr_cpr', 'tkpr_refresh', *driver.CPR_SIMPLE_METHODS):
                branch_raw = copy.deepcopy(raw)
                branch_raw['id'] = 'different_method_id_' + method
                if method == 'baseline':
                    branch_raw['replay_on_switch'] = 'er'
                    branch_raw['save_final_replay'] = True

                if method in driver.CPR_SIMPLE_METHODS:
                    branch_raw['reference_validation'] = dict(seeds=[9], episodes_per_seed=2, comparison='ge')
                if method == 'tkpr_refresh':
                    branch_raw['action_set'].update(batch_episodes_per_task=8, refresh_success_episodes=1)
                branch = root/method;branch.mkdir();marker[0] = method
                effective = driver.validate(branch_raw, 'vdn_1ff', method)
                driver.train_sequence(effective, 7, branch, role='shared-branch', parent=parent)
                restore = json.loads((branch/'branch_restore.json').read_text())
                self.assertEqual(restore['model_hash'], restore['parent_model_hash'])
                self.assertEqual(restore['prefix_checkpoint_sha256'],
                                 json.loads((parent/'prefix_state_manifest.json').read_text())['checkpoint_sha256'])
                self.assertEqual(restore['parent_memory_input_hash'], prefix_input_hash)
                self.assertEqual(restore['branch_memory_input_hash'], prefix_input_hash)
                self.assertEqual(restore['restored_replay_episodes'], saved_replay.episodes_in_buffer)
                self.assertTrue((branch/'action_set_memory/phase0000/success.th').exists())
                if method in driver.CPR_SIMPLE_METHODS:
                    own_pool = History.load(branch/'action_set_memory/phase0000/success.th')
                    test_win_rate = json.loads((parent/'retention.json').read_text())['stages'][0]['win_rates'][prefix_pool['task']]
                    validation = jsonlines(branch/'reference_validation.jsonl')
                    restored = validation[0]
                    self.assertEqual(restored['purpose'], 'restored_reference')
                    self.assertEqual(restored['source_phase'], 0)
                    self.assertIn(str(parent), restored['checkpoint'])
                    self.assertGreater(restored['interaction_steps'], 0)
                    self.assertNotEqual(restored['win_rate'], test_win_rate)
                    self.assertEqual(own_pool['reference_win_rate'], restored['win_rate'])
                    self.assertGreaterEqual(own_pool['best_win_rate'], restored['win_rate'])
                    for before, after in zip(prefix_pool['episodes'], own_pool['episodes']):
                        th.testing.assert_close(before['data']['old_q_values'], after['original_q_values'])
                    rows = jsonlines(branch/f'{method}_q_updates.jsonl')
                    refresh = next(row for row in rows if row['pool_phase'] == 0)
                    evaluated = next(row for row in validation if row['purpose'] == 'refresh'
                                     and row['task'] == refresh['task'] and row['phase'] == refresh['phase'])
                    self.assertEqual(refresh['current_win_rate'], evaluated['win_rate'])
                    self.assertTrue(refresh['tied'])
                    self.assertTrue(refresh['gate_passed'])
                self.assertEqual((branch/'final_replay.th').exists(), method == 'baseline')
                files = json.loads((branch/'final_state_manifest.json').read_text())['files']
                self.assertEqual('final_replay.th' in files, method == 'baseline')
                final_state = th.load(branch/'return_state.th', map_location='cpu')
                self.assertIn('target_agent', final_state)
                self.assertIn('optimizer', final_state)
                self.assertEqual(final_state['replay_snapshot'], 'final_replay.th' if method == 'baseline' else None)
                self.assertFalse(any(r['phase']==0 for r in jsonlines(branch/'evaluations.jsonl')))
                if method == 'baseline':
                    replay = th.load(branch/'final_replay.th', map_location='cpu')
                    self.assertEqual(replay.mode, 'er')
                    self.assertEqual(first_batches[method], {1., 2.})
                else:
                    self.assertEqual(first_batches[method], {2.})
                for relative, digest in original_parent.items():
                    self.assertEqual(file_sha256(parent/relative), digest)
                self.assertEqual(json.loads((branch/'status.json').read_text())['status'], 'completed')

    def test_confidence_diagnostics_do_not_change_selection(self):
        memory, mac = cpr_pool(), MAC()
        result = update_pool(mac, memory, SCHEME, GROUPS, CPR_DEFAULTS, 1, .8, .8, 'phase1')
        self.assertEqual(result['updated_states'], 10)
        for key in ('old_reference_confidence', 'new_reference_confidence'):
            stats = result[key]
            self.assertEqual(stats['n'], 10)
            self.assertLessEqual(stats['p10'], stats['median'])
            self.assertLessEqual(stats['median'], stats['p90'])
        failed = update_pool(mac, memory, SCHEME, GROUPS, CPR_DEFAULTS, 2, .2, .8, 'phase2')
        self.assertIsNone(failed['new_reference_confidence'])
        self.assertEqual(failed['old_reference_confidence']['n'], 10)


if __name__ == '__main__':
    unittest.main()
