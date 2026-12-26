"""Unified, configurable QMIX mixing networks.

Provides three monotonic mixing-network variants under a shared interface:

1. ``QMixer`` (``mixer="qmix"``):
   Standard fixed-scale two-layer hypernetwork QMIX.
2. ``AttentionQMixer`` (``mixer="qmix_attn"``):
   Entity-attention variable-scale QMIX that encodes per-agent observations
   with multi-head self-attention and generates per-agent monotonic mixing
   weights without any fixed maximum agent slot count.
3. QMixerMACPro uses native SMAC state attention (qmix_macpro_attn).
"""
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from modules.layers.act_layer import ActivateLayer
from .qmix_macpro_attn import QMixerMACPro


def _hypernet(in_dim, out_dim, layers, embed_dim):
    if layers == 1:
        return nn.Linear(in_dim, out_dim)
    if layers == 2:
        return nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, out_dim),
        )
    raise ValueError(f"hypernet_layers must be 1 or 2, got {layers}")


def _state_value_head(in_dim, embed_dim):
    return nn.Sequential(
        nn.Linear(in_dim, embed_dim),
        nn.ReLU(),
        nn.Linear(embed_dim, 1),
    )


def _normalize_agent_mask(agent_mask, bs_t, n_agents, device, dtype):
    if agent_mask is None:
        return None
    mask = agent_mask.to(device=device, dtype=dtype).reshape(bs_t, n_agents)
    return mask


class QMixer(nn.Module):
    def __init__(self, args):
        super(QMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.state_dim = int(np.prod(args.state_shape))

        self.embed_dim = args.mixing_embed_dim

        if getattr(args, "hypernet_layers", 1) == 1:
            self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
            self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        elif getattr(args, "hypernet_layers", 1) == 2:
            hypernet_embed = self.args.hypernet_embed
            self.hyper_w_1 = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
                                           nn.ReLU(inplace=True),
                                           nn.Linear(hypernet_embed, self.embed_dim * self.n_agents))
            self.hyper_w_final = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
                                           nn.ReLU(inplace=True),
                                           ActivateLayer(hypernet_embed,'W'),
                                           nn.Linear(hypernet_embed, self.embed_dim))
        elif getattr(args, "hypernet_layers", 1) > 2:
            raise Exception("Sorry >2 hypernet layers is not implemented!")
        else:
            raise Exception("Error setting number of hypernet layers.")

        # State dependent bias for hidden layer
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # V(s) instead of a bias for the last layers
        self.V = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                               nn.ReLU(inplace=True),
                               ActivateLayer(self.embed_dim,'V'),
                               nn.Linear(self.embed_dim, 1))

    def forward(self, agent_qs, states):
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.view(-1, 1, self.n_agents)
        # First layer
        w1 = th.abs(self.hyper_w_1(states))
        b1 = self.hyper_b_1(states)
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        b1 = b1.view(-1, 1, self.embed_dim)
        hidden = F.elu(th.bmm(agent_qs, w1) + b1)
        # Second layer
        w_final = th.abs(self.hyper_w_final(states))
        w_final = w_final.view(-1, self.embed_dim, 1)
        # State-dependent bias
        v = self.V(states).view(-1, 1, 1)
        # Compute final output
        y = th.bmm(hidden, w_final) + v
        # Reshape and return
        q_tot = y.view(bs, -1, 1)
        return q_tot


class AttentionQMixer(nn.Module):
    """Entity-attention variable-scale QMIX independent of maximum agent count."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        raw_entity_dim = getattr(args, "qmix_entity_dim", None)
        if raw_entity_dim is None:
            raw_entity_dim = getattr(args, "obs_shape", None)
        if raw_entity_dim is None:
            raise ValueError("AttentionQMixer requires args.obs_shape or args.qmix_entity_dim")
        self.entity_dim = int(np.prod(raw_entity_dim))
        self.embed_dim = int(getattr(args, "mixing_embed_dim", 32))
        self.attn_embed_dim = int(getattr(args, "attn_embed_dim", 64))
        self.attn_heads = int(getattr(args, "attn_heads", 4))
        if self.attn_embed_dim % self.attn_heads != 0:
            raise ValueError(
                f"attn_embed_dim ({self.attn_embed_dim}) must be divisible by "
                f"attn_heads ({self.attn_heads})"
            )
        self.hypernet_layers = int(getattr(args, "hypernet_layers", 2))
        self.hypernet_embed = int(getattr(args, "hypernet_embed", 64))

        self.entity_encoder = nn.Sequential(
            nn.Linear(self.entity_dim, self.attn_embed_dim),
            nn.ReLU(),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=self.attn_embed_dim,
            num_heads=self.attn_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(self.attn_embed_dim)

        # Shared across agents: maps each contextualized entity embedding to its
        # non-negative mixing weights without any fixed max_agents slot table.
        self.hyper_w_1 = _hypernet(
            self.attn_embed_dim, self.embed_dim,
            self.hypernet_layers, self.hypernet_embed,
        )
        self.hyper_b_1 = nn.Linear(self.attn_embed_dim, self.embed_dim)
        self.hyper_w_final = _hypernet(
            self.attn_embed_dim, self.embed_dim,
            self.hypernet_layers, self.hypernet_embed,
        )
        self.V = _state_value_head(self.attn_embed_dim, self.embed_dim)

    def _entity_tokens(self, obs, states, bs_t, n_agents):
        if obs is not None:
            if obs.shape[-1] != self.entity_dim:
                raise ValueError(
                    f"AttentionQMixer expects entity_dim={self.entity_dim}, got {obs.shape[-1]}"
                )
            return obs.reshape(bs_t, n_agents, self.entity_dim)
        if states is not None and states.shape[-1] == self.entity_dim:
            return states.reshape(bs_t, 1, self.entity_dim).expand(bs_t, n_agents, self.entity_dim)
        raise ValueError(
            "AttentionQMixer requires per-agent obs (or states matching entity_dim)"
        )

    def forward(self, agent_qs, states=None, *, obs=None, agent_mask=None):
        bs = agent_qs.size(0)
        n_agents = agent_qs.shape[-1]
        flat_qs = agent_qs.reshape(-1, 1, n_agents)
        bs_t = flat_qs.size(0)

        tokens = self._entity_tokens(obs, states, bs_t, n_agents)
        encoded = self.entity_encoder(tokens)

        mask = _normalize_agent_mask(agent_mask, bs_t, n_agents, encoded.device, encoded.dtype)
        key_padding_mask = None
        if mask is not None:
            active_bool = mask > 0
            # Guard against all-masked rows where attention softmax would yield NaN.
            has_any_masked = bool((~active_bool).any().item())
            all_rows_have_active = bool(active_bool.any(dim=-1).all().item())
            if has_any_masked and all_rows_have_active:
                key_padding_mask = ~active_bool

        attn_out, _ = self.attention(
            encoded, encoded, encoded,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        h = self.norm(encoded + attn_out)

        if mask is not None:
            weight_mask = mask.unsqueeze(-1)
            denom = weight_mask.sum(dim=1).clamp_min(1.0)
            global_context = (h * weight_mask).sum(dim=1) / denom
        else:
            global_context = h.mean(dim=1)

        w1 = th.abs(self.hyper_w_1(h))  # (bs_t, n_agents, embed_dim)
        if mask is not None:
            w1 = w1 * mask.unsqueeze(-1)

        b1 = self.hyper_b_1(global_context).view(bs_t, 1, self.embed_dim)
        hidden = F.elu(th.bmm(flat_qs, w1) + b1)

        w_final = th.abs(self.hyper_w_final(global_context)).view(bs_t, self.embed_dim, 1)
        v = self.V(global_context).view(bs_t, 1, 1)

        y = th.bmm(hidden, w_final) + v
        return y.view(bs, -1, 1)


QMIX_MIXERS = {
    "qmix": QMixer,
    "qmix_attn": AttentionQMixer,
    "qmix_macpro_attn": QMixerMACPro,
}


def is_qmix_mixer(name):
    return name in QMIX_MIXERS


def build_qmix_mixer(args):
    name = getattr(args, "mixer", None)
    if name not in QMIX_MIXERS:
        raise ValueError(f"Unknown QMIX mixer variant: {name!r}")
    return QMIX_MIXERS[name](args)


def mix_q_values(mixer, agent_qs, states, *, obs=None, agent_mask=None):
    """Dispatch Q-value mixing uniformly across VDN and all QMIX variants."""
    if isinstance(mixer, AttentionQMixer):
        return mixer(agent_qs, states, obs=obs, agent_mask=agent_mask)
    return mixer(agent_qs, states)
