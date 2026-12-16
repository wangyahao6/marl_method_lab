"""Permutation-invariant state hypernetworks for monotonic QMIX."""
import torch
from torch import nn
from torch.nn import functional as F


class PopulationQMixer(nn.Module):
    def __init__(self, args):
        super().__init__()
        h, d = args.hypernet_embed, args.mixing_embed_dim
        self.enemy = nn.Sequential(nn.Linear(7, h), nn.ReLU())
        self.ally = nn.Sequential(nn.Linear(8 + 7 + h, h), nn.ReLU())
        self.w1 = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, d))
        self.b1 = nn.Linear(2 * h, d)
        self.w2 = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, d))
        self.v = nn.Sequential(nn.Linear(2 * h, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, agent_qs, states):
        # State is [n x 8 allies, e x 7 enemies, n x (6+e) last actions].
        n = agent_qs.size(-1)
        e = (states.size(-1) - 14 * n) // (7 + n)
        a, b, last = states.flatten(0, 1).split([8*n, 7*e, n*(6+e)], -1)
        a, b, last = a.reshape(-1, n, 8), b.reshape(-1, e, 7), last.reshape(-1, n, 6+e)
        foes = self.enemy(b) * (b[..., :1] > 0)
        attacks = last[..., 6:]
        compact = torch.cat((last[..., :6], attacks.sum(-1, keepdim=True)), -1)
        allies = self.ally(torch.cat((a, compact, attacks.bmm(foes)), -1))
        context = torch.cat(((allies * (a[..., :1] > 0)).sum(1), foes.sum(1)), -1)
        # Both mixing weights are nonnegative functions of state alone.
        weights = self.w1(torch.cat((allies, context[:, None].expand(-1, n, -1)), -1)).abs()
        hidden = F.elu(agent_qs.reshape(-1, 1, n).bmm(weights).squeeze(1) + self.b1(context))
        total = (hidden * self.w2(context).abs()).sum(-1, keepdim=True) + self.v(context)
        return total.reshape(*agent_qs.shape[:2], 1)
