"""Driver invariants independent of the game and environment adapters."""
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "drivers/continual"), str(ROOT / "src")]
from common.evaluation import greedy_inference, isolated_rollouts, seed_blocks
from common.runtime import enter_stage, stage_bounds


class SequenceHelpersTest(unittest.TestCase):
    def test_stage_overshoot_and_transition(self):
        stages = [dict(steps=100), dict(steps=50)]
        self.assertEqual(stage_bounds(stages, 1, 107), (100, 150, 157))
        self.assertEqual(stage_bounds(stages, 1, 107, cumulative=True), (100, 150, 150))
        preference = SimpleNamespace()
        with tempfile.TemporaryDirectory() as tmp:
            enter_stage(Path(tmp), preference, 1, "B", 107, 150, replay_mode="ft")
            row = json.loads((Path(tmp) / "transitions.jsonl").read_text())
        self.assertEqual((preference.phase, preference.task), (1, "B"))
        self.assertEqual(row, dict(phase=1, task="B", start=107, target=150, replay_mode="ft"))

    def test_seed_budget(self):
        block = dict(seeds=[3, 4, 5], episodes_per_seed=2)
        self.assertEqual(list(seed_blocks(block)), [(3, 2), (4, 2), (5, 2)])
        self.assertEqual(list(seed_blocks(block, 7)), [(3, 3), (4, 2), (5, 2)])
        self.assertEqual(list(seed_blocks(block, 1)), [(3, 1)])

    def test_rollout_failure_restores_rng_and_removes_hook(self):
        def draws():
            return random.random(), np.random.rand(), th.rand(1).item()

        with isolated_rollouts():
            with isolated_rollouts():
                expected = draws()
            agent = th.nn.Identity()
            values = []
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with isolated_rollouts(), greedy_inference(agent, values):
                    draws()
                    agent((th.ones(1), None))
                    raise RuntimeError("stop")
            self.assertEqual(draws(), expected)
            agent((th.zeros(1), None))
            self.assertEqual(len(values), 1)
            self.assertEqual(values[0].item(), 1)
