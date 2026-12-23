"""Single-FF contracts for the shared VDN and QMIX agent."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import yaml
from torch import nn

from modules.agents import REGISTRY
from utils.algorithm_presets import load_algorithm_preset
from modules.agents.single_ff_rnn_agent import SingleFFRNNAgent

CONFIG = Path(__file__).resolve().parents[1] / 'src/config'


class StandardAgentTest(unittest.TestCase):
    def test_all_standard_presets_use_one_64_wide_agent(self):
        self.assertNotIn('rnn', REGISTRY)
        self.assertFalse((CONFIG / 'algs/vdn_1ff_128.yaml').exists())
        defaults = yaml.safe_load((CONFIG / 'default.yaml').read_text())
        for path in sorted((CONFIG / 'algs').glob('*.yaml')):
            if not path.stem.startswith(('vdn', 'qmix')):
                continue
            with self.subTest(preset=path.stem):
                cfg = {**defaults, **yaml.safe_load(path.read_text())}
                self.assertEqual(cfg['agent'], 'single_ff_rnn')
                self.assertIs(REGISTRY[cfg['agent']], SingleFFRNNAgent)
                self.assertEqual(cfg['rnn_hidden_dim'], 64)

    def test_canonical_presets_and_legacy_aliases(self):
        root = CONFIG.parents[1]
        for old, new in (("vdn_1ff", "vdn"), ("qmix_1ff", "qmix_h32")):
            legacy = load_algorithm_preset(root, old)
            current = load_algorithm_preset(root, new)
            self.assertEqual(legacy.pop("name"), old)
            self.assertEqual(current.pop("name"), new)
            self.assertEqual(legacy, current)
            self.assertFalse((CONFIG / "algs" / f"{old}.yaml").exists())
        self.assertEqual(load_algorithm_preset(root, "qmix_h32")["mixing_embed_dim"], 32)
        std = load_algorithm_preset(root, "qmix")
        pop = load_algorithm_preset(root, "qmix_population")
        self.assertEqual(pop["mixer"], "qmix_population")
        self.assertEqual({k:v for k,v in std.items() if k not in ("mixer", "name")},
                         {k:v for k,v in pop.items() if k not in ("mixer", "name")})

    def test_agent_forward_and_strict_checkpoint_round_trip(self):
        args = SimpleNamespace(rnn_hidden_dim=64, n_actions=7)
        model = SingleFFRNNAgent(11, args)
        self.assertEqual([type(layer) for layer in model.net], [nn.Linear, nn.ReLU])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        x, h = torch.randn(3, 11), model.init_hidden().expand(3, -1)
        q, next_h = model(x, h)
        expected = model.rnn(torch.relu(model.net[0](x)), h)
        torch.testing.assert_close(next_h, expected)
        torch.testing.assert_close(q, model.fc2(expected))
        other = SingleFFRNNAgent(11, args)
        other.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(other(x, h), (q, next_h))

    def test_incompatible_checkpoint_is_not_silently_truncated(self):
        args = SimpleNamespace(rnn_hidden_dim=64, n_actions=7)
        model = SingleFFRNNAgent(11, args)
        state = model.state_dict()
        for key, tensor in [('net.3.weight', torch.zeros(64, 64)), ('net.2.weight', torch.ones(64))]:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                model.load_state_dict({**state, key: tensor})
