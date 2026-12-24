"""Adapted from lilh76/MACPro 950b7a25 (Apache-2.0), qmix_macpro_attn
and sc2_decomposer. Use native sequence states and infer the current roster.
"""
import torch
from torch import nn
from torch.nn import functional as F


class QMixerMACPro(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.ally_width = args.macpro_ally_width
        self.enemy_width = self.ally_width - 1
        self.lbf = getattr(args, "env", None) == "lbf_macpro"
        self.last_action = not self.lbf and getattr(args, "env_args", {}).get("state_last_action", True)
        d, k, h = args.entity_embed_dim, args.attn_embed_dim, args.mixing_embed_dim
        self.ally_encoder = nn.Linear(self.ally_width + (7 if self.last_action else 0), d)
        self.enemy_encoder = nn.Linear(self.enemy_width, d)
        self.query = nn.Linear(d, k)
        self.key = nn.Linear(d, k)
        self.hyper_w_1 = nn.Linear(d, h)
        self.hyper_w_final = nn.Linear(d, h)
        self.hyper_b_1 = nn.Linear(d, h)
        self.V = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))

    def decompose_state(self, states, n):
        if self.lbf:
            # Share the team score across both player tokens; food is a separate token.
            food, players, score = states.split([3, 3 * n, 1], dim=-1)
            players = players.unflatten(-1, (n, 3))
            allies = torch.cat((players, score.unsqueeze(-2).expand_as(players[..., :1])), -1)
            return allies.movedim(2, 0).contiguous(), food.unsqueeze(0)
        # Native last actions have 6 + e columns even for a padded policy.
        fixed = n * (self.ally_width + (6 if self.last_action else 0))
        e = (states.size(-1) - fixed) // (self.enemy_width + (n if self.last_action else 0))
        a, b, actions = states.split(
            [n * self.ally_width, e * self.enemy_width, n * (6 + e) if self.last_action else 0], -1)
        allies = a.unflatten(-1, (n, self.ally_width)).movedim(2, 0).contiguous()
        enemies = b.unflatten(-1, (e, self.enemy_width)).movedim(2, 0).contiguous()
        if self.last_action:
            last = actions.unflatten(-1, (n, 6 + e)).movedim(2, 0).contiguous()
            allies = torch.cat((allies, last[..., :6], last[..., 6:].sum(-1, keepdim=True)), -1)
        return allies, enemies

    def forward(self, agent_qs, states):
        batch, time, n = agent_qs.shape
        allies, enemies = self.decompose_state(states, n)
        entities = torch.cat((self.ally_encoder(allies), self.enemy_encoder(enemies)), 0)
        q = self.query(entities).permute(1, 2, 0, 3).flatten(0, 1)
        k = self.key(entities).permute(1, 2, 3, 0).flatten(0, 1)
        values = entities.permute(1, 2, 3, 0).flatten(0, 1)
        scores = q.bmm(k).softmax(dim=1)
        context = values.bmm(scores).mean(-1).reshape(batch, time, 1, -1)
        x = context.repeat(1, 1, n, 1)
        w1 = self.hyper_w_1(x).abs().flatten(0, 1)
        b1 = self.hyper_b_1(x).mean(2).reshape(batch * time, 1, -1)
        hidden = F.elu(agent_qs.reshape(-1, 1, n).bmm(w1) + b1)
        w2 = self.hyper_w_final(x).abs().mean(2).reshape(batch * time, -1, 1)
        v = self.V(x).mean(2).reshape(-1, 1, 1)
        return (hidden.bmm(w2) + v).reshape(batch, time, 1)
