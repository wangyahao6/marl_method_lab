import unittest
from types import SimpleNamespace

import numpy as np
import torch as th

from components.episode_buffer import ReplayBuffer
from learners.gac import GreedyActionConsolidation, aligned_reference


class Controller:
    args = SimpleNamespace(device="cpu")
    hidden_states = None

    def __init__(self, values):
        self.values = th.tensor(values, requires_grad=True)

    def init_hidden(self, batch_size):
        self.hidden_states = th.zeros(batch_size, 1, 1)

    def forward(self, batch, t):
        self.hidden_states = self.hidden_states + batch["obs"][:, t]
        return self.values + self.hidden_states


class GACTest(unittest.TestCase):
    def test_reference_uses_shared_argmax_and_smaller_raw_gap(self):
        online = th.tensor([[3., 1., 100.], [2., 3., 100.], [1., 1., 100.]])
        target = th.tensor([[2., 1., 100.], [4., 2., 100.], [1., 1., 100.]])
        legal = th.tensor([[True, True, False]] * 3)
        actions, gaps, aligned = aligned_reference(online, target, legal)
        self.assertEqual(actions.tolist(), [0, 1, 0])
        self.assertEqual(gaps.tolist(), [1., 1., 0.])
        self.assertEqual(aligned.tolist(), [True, False, True])

    def test_recurrent_replay_excludes_bootstrap_and_retains_records_on_rejection(self):
        scheme = {
            "obs": dict(vshape=(1,), group="agents"),
            "avail_actions": dict(vshape=(3,), group="agents", dtype=th.int),
            "actions_onehot": dict(vshape=(3,), group="agents"),
            "terminated": dict(vshape=(1,), dtype=th.uint8),
        }
        groups = {"agents": 1}
        replay = ReplayBuffer(scheme, groups, 1, 4)
        replay.episodes_in_buffer = 1
        replay["filled"][0, :3] = 1
        replay["obs"][0, :3] = 1
        replay["avail_actions"][0, :3, 0] = th.tensor([1, 0, 1])
        memory = GreedyActionConsolidation(
            dict(weight=1., rho=.5, capacity=2, batch_size=64),
            np.random.default_rng(5), replay.scheme, groups, lambda row: None,
        )
        online = Controller([3., 100., 1.])
        target = Controller([2., 100., 1.])
        result = memory.consolidate(online, target, replay, 0, "A")
        self.assertEqual((result["candidates"], result["aligned"]), (2, 2))
        old_records = list(memory.slots)
        reversed_target = Controller([1., 100., 2.])
        memory.consolidate(online, reversed_target, replay, 1, "B")
        self.assertTrue(all(a is b for a, b in zip(memory.slots, old_records)))
        self.assertEqual(memory.candidates_seen, 4)

        current = Controller([1., 100., 1.25])
        loss = memory(current)
        self.assertAlmostEqual(loss.item(), .75)
        loss.backward()
        th.testing.assert_close(current.values.grad, th.tensor([-1., 0., 1.]))
        self.assertIsNone(current.hidden_states)


if __name__ == '__main__':
    unittest.main()
