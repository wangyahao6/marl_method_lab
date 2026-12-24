"""MACPro AttnAgent (lilh76/MACPro 950b7a25, Apache-2.0).
Adapted for BasicMAC batches, native SMAC observations and variable rosters.
See ../mixers/MACPro-LICENSE. Parameter names follow the upstream single head.
"""
from collections import OrderedDict

import torch
from torch import nn


def mlp(inputs, width, outputs, named=False):
    layers = [nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width),
              nn.ReLU(), nn.Linear(width, outputs)]
    if named:
        names = ("fc1", "relu1", "fc2", "relu2", "fc3")
        return nn.Sequential(OrderedDict(zip(names, layers)))
    return nn.Sequential(*layers)


class FeatureLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.width = args.pin_entity_width
        self.own_width = args.pin_own_width
        self.lbf = getattr(args, "env", None) == "lbf_macpro"
        own = self.own_width + 4 + (args.n_actions if self.lbf else 7)
        target_width = self.width if self.lbf else self.width + 1
        h = args.rnn_hidden_dim
        self.query = nn.Linear(own, 8)
        self.ally_key = nn.Linear(self.width, 8)
        self.ally_value = nn.Linear(self.width, 64)
        self.enemy_key = nn.Linear(target_width, 8)
        self.enemy_value = nn.Linear(target_width, 64)
        self.own_value = nn.Linear(own, 64)
        self.fc = mlp(192, 384, 192)
        self.rnn = nn.GRUCell(192, h)
        if not self.lbf:
            self.enemy_embed = mlp(target_width, h, h)
        # One-based, most significant bit first. Supported sequences have <=13 agents.
        ids = (torch.arange(1, 16)[:, None] >> torch.arange(3, -1, -1)) & 1
        self.register_buffer("ids", ids.float(), persistent=False)

    @staticmethod
    def attend(query, keys, values):
        scores = (query.unsqueeze(1) / (8 ** 0.5)).bmm(keys.permute(1, 2, 0))
        return scores.softmax(-1).bmm(values.transpose(0, 1)).squeeze(1)

    def forward(self, inputs, hidden):
        obs, last = inputs
        if self.lbf:
            # Food, self, teammate, personal score. No targeted attack actions.
            food, own, ally, score = obs.split([3, 3, 3, 1], dim=-1)
            ids = self.ids[:2].repeat(len(obs) // 2, 1)
            own = torch.cat((own, score, ids, last), -1)
            return self.encode(own, ally.unsqueeze(0), food.unsqueeze(0), hidden)
        attacks = last[:, 6:]
        e = attacks.size(1)
        # Native layout is movement, enemies, allies, self.
        end = obs.size(1) - (self.own_width - 4)
        entities = obs[:, 4:end].reshape(len(obs), -1, self.width)
        enemies = torch.cat((entities[:, :e], attacks.unsqueeze(-1)), -1).transpose(0, 1).contiguous()
        allies = entities[:, e:].transpose(0, 1).contiguous()
        n = allies.size(0) + 1
        ids = self.ids[:n].repeat(len(obs) // n, 1)
        own = torch.cat((obs[:, :4], obs[:, end:], ids,
                         last[:, :6], attacks.sum(-1, keepdim=True)), -1)
        return self.encode(own, allies, enemies, hidden)

    def encode(self, own, allies, enemies, hidden):
        query = self.query(own)
        team = self.attend(query, self.ally_key(allies), self.ally_value(allies))
        foes = self.attend(query, self.enemy_key(enemies), self.enemy_value(enemies))
        features = self.fc(torch.cat((self.own_value(own), team, foes), -1))
        h = self.rnn(features, hidden.reshape(-1, self.rnn.hidden_size))
        return h, None if self.lbf else self.enemy_embed(enemies)


class Head(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.wo_action_layer = mlp(h, h, 6, named=True)
        self.attack_action_layer = mlp(2 * h, h, 1, named=True)

    def forward(self, h, targets):
        pairs = torch.cat((targets, h.unsqueeze(0).expand_as(targets)), -1)
        attacks = self.attack_action_layer(pairs).squeeze(-1).transpose(0, 1)
        return torch.cat((self.wo_action_layer(h), attacks), -1)


class PINAgent(nn.Module):
    def __init__(self, input_shape, args):
        super().__init__()
        self.feature_layer = FeatureLayer(args)
        h = args.rnn_hidden_dim
        self.head = mlp(h, h, args.n_actions, named=True) if self.feature_layer.lbf else Head(h)

    def init_hidden(self):
        return self.feature_layer.rnn.weight_ih.new_zeros(1, self.feature_layer.rnn.hidden_size)

    def forward(self, inputs, hidden_state):
        h, targets = self.feature_layer(inputs, hidden_state)
        return (self.head(h) if self.feature_layer.lbf else self.head(h, targets)), h
