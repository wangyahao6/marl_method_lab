"""Decentralized recurrent Q function. No parameter depends on roster size."""
import torch
from torch import nn


class EntityAttention(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(features, width), nn.ReLU())
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, query, rows):
        # Health is zero for dead and unobserved entities. Out-of-range but
        # visible enemies still inform the policy, even if attack is illegal.
        valid = rows[..., 4:5] > 0
        tokens = self.embed(rows) * valid
        score = (self.key(tokens) * query[:, None]).sum(-1, keepdim=True)
        score = score / query.size(-1) ** 0.5
        weights = score.masked_fill(~valid, torch.finfo(score.dtype).min).softmax(1)
        return (weights * self.value(tokens)).sum(1), tokens


class PopulationAttention(nn.Module):
    def __init__(self, input_shape, args):
        super().__init__()
        h = args.rnn_hidden_dim
        self.own_width = getattr(args, "pia_own_width", 9)
        self.own = nn.Linear(self.own_width + 7, h)
        self.allies = EntityAttention(9, h)
        self.enemies = EntityAttention(10, h)
        self.rnn = nn.GRUCell(3 * h, h)
        self.basic = nn.Linear(h, 6)
        self.attack = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))

    def init_hidden(self):
        return self.own.weight.new_zeros(1, self.rnn.hidden_size)

    def forward(self, inputs, hidden_state):
        obs, last = inputs
        e = last.size(-1) - 6
        own = obs[:, :self.own_width]
        entities = obs[:, self.own_width:].reshape(obs.size(0), -1, 9)
        allies, enemies = entities[:, :-e], entities[:, -e:]
        attacks = last[:, 6:]
        compact = torch.cat((last[:, :6], attacks.sum(-1, keepdim=True)), -1)
        query = torch.relu(self.own(torch.cat((own, compact), -1)))
        team, _ = self.allies(query, allies)
        opponents, targets = self.enemies(query, torch.cat((enemies, attacks.unsqueeze(-1)), -1))
        hidden = self.rnn(torch.cat((query, team, opponents), -1),
                          hidden_state.reshape(-1, self.rnn.hidden_size))
        pairs = torch.cat((hidden[:, None].expand_as(targets), targets), -1)
        return torch.cat((self.basic(hidden), self.attack(pairs).squeeze(-1)), -1), hidden
