"""Pure protocol and memory checks. No game, learner, or training process."""
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "drivers/continual"
spec = spec_from_file_location("fixed_starts", DRIVER / "memory/fixed_starts.py")
pi = module_from_spec(spec)
spec.loader.exec_module(pi)


class FixedStartTests(unittest.TestCase):
    def test_protocol(self):
        with patch.object(sys, "path", [str(DRIVER), *sys.path]):
            from action_set_protocol import validate, validate_fork
        method = "tkpr_cpr_simple_truncated_softplus"
        root = ROOT / "configs/continual/action_preference/ts5"
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            from launchers.common import load_action_protocol
        settings, _ = load_action_protocol("configs/continual/components/ts5_pi.json")
        p = validate(settings, "vdn_1ff", method)
        self.assertEqual(p, validate(p, "vdn_1ff", method))
        validate_fork(p, None, None)
        self.assertEqual(p["igapr_fixed_starts"], 256)
        self.assertEqual(p["action_set"]["batch_episodes_per_task"], 8)
        self.assertNotIn("success_episodes", p["action_set"])
        old = json.loads((root / "cpr_simple_truncated_softplus/m05_shared_prefix.json").read_text())
        baseline = validate(old, "vdn_1ff", method)
        self.assertEqual(p[method], baseline[method])
        self.assertEqual(baseline["action_set"]["success_episodes"], 100)

    def update(self, pool, phase, target, results):
        def play(runner, start):
            digest, won = next(results)
            return dict(digest=digest, config={}, clock=2), None, won

        def record(runner, batch, start, q):
            return dict(start_id=start['digest'], trajectory=phase, old_q_values=phase)

        with patch.object(pi, "fixed_map", lambda env: nullcontext()), patch.object(pi, "play", play):
            return pi.update_pool(pool, phase, [1, 2, 3, 4], target, 125,
                                  lambda seed, q: nullcontext(SimpleNamespace(env=None)), record)

    def test_first_wins_replacement_retention_and_mismatch(self):
        pool = dict(phase=0, task='A', starts=[], episodes=[])
        summary = self.update(pool, 0, 4, iter(zip("aabcd", [True, False, True, False, False])))
        self.assertEqual(summary['duplicates'], 1)
        result = self.update(pool, 1, 4, iter(zip("abcd", [True, False, True, False])))
        for event in ['replace', 'retain', 'add', 'loss']:
            self.assertEqual(result[event], 1)
        self.assertEqual([(r['start_id'], r['trajectory'], r['old_q_values'])
                          for r in pool['episodes']], [('a', 1, 1), ('b', 0, 0), ('c', 1, 1)])
        old = list(pool['episodes'])
        result = self.update(pool, 2, 4, iter(zip("xbcx", [True, False, False, True])))
        self.assertEqual(result['mismatch'], 2)
        self.assertEqual(pool['episodes'], old)
        self.assertTrue(all(len(s['history']) == 3 for s in pool['starts']))

    def test_config_reinjection_and_initial_fingerprint(self):
        import numpy as np
        positions = np.array([[3, 4]], dtype=np.float32)
        raw = SimpleNamespace(agents={}, enemies={}, _obs=SimpleNamespace(
            observation=SimpleNamespace(game_loop=13)))

        def install(config):
            raw.episode_config = config

        raw.reset = install
        wrapper = SimpleNamespace(env=raw, reset=lambda: install(dict(positions=positions)))
        env = SimpleNamespace(wrapped=wrapper, reset=lambda: wrapper.reset(),
                              get_obs=lambda: raw.episode_config["positions"],
                              get_state=lambda: [1.0], get_avail_actions=lambda: [[1, 0]])

        def run(test_mode):
            env.reset()
            raw.episode_config["positions"][:] = 0  # mutate only after the initial snapshot

        runner = SimpleNamespace(env=env, run=run, last_episode_info={"battle_won": True})
        start, _, _ = pi.play(runner, None)
        replay, _, won = pi.play(runner, json.loads(json.dumps(start)))
        self.assertTrue(won)
        self.assertEqual(start, replay)
        restored = pi.restore(start["config"])["positions"]
        self.assertEqual(restored.dtype, np.float32)
        self.assertEqual(restored.tolist(), [[3, 4]])

    def test_full_success_no_legacy_cap(self):
        pool = dict(phase=1, task='B', starts=[], episodes=[])
        for phase in [1, 2]:
            summary = self.update(pool, phase, 256, ((str(i), True) for i in range(256)))
            self.assertEqual(summary['stored_wins'], 256)
            self.assertEqual(summary['rollouts'], 256)
        self.assertEqual(summary['replace'], 256)


if __name__ == "__main__":
    unittest.main()
