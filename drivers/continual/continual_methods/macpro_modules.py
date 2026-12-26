"""Core neural modules and trajectory buffer ported from upstream MACPro.

Upstream reference: https://github.com/lilh76/MACPro (commit 950b7a25).
Provides:
* ``TransformerEncoder`` (Product-of-Experts Gaussian trajectory encoder);
* ``WorldModelMLP`` (next-state / next-obs / reward reconstruction MLP);
* ``VirtualBuffer`` (balanced cross-task probing trajectory buffer with task merging);
* ``symmetric_kl`` (symmetric normal KL divergence used for CTDE distillation
  and contrastive task-context learning).

Adaptation notes relative to upstream ``qmix_macpro_rnn``:
* All submodules avoid hardcoded ``.to(args.device)`` calls inside ``__init__``
  and derive device from input tensors, so CPU/CUDA moves work cleanly.
* ``VirtualBuffer`` stores compact detached CPU episode dicts (state, obs,
  actions_onehot, reward, terminated, filled, length, n_agents) rather than live
  GPU ``EpisodeBatch`` objects, preventing memory leaks and supporting tasks
  with varying ``n_agents`` and ``state_shape`` (e.g. MACPro Marines/SZ).
"""
import copy
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
from torch.distributions import kl_divergence


def symmetric_kl(mu_lgvar_1, mu_lgvar_2, z_dim):
    """Symmetric KL divergence between two diagonal Gaussians ``[mu, logvar]``."""
    mu_1 = mu_lgvar_1[:, :z_dim]
    lgvar_1 = th.clamp(mu_lgvar_1[:, z_dim:], min=-20.0, max=20.0)
    std_1 = th.exp(0.5 * lgvar_1)
    mu_2 = mu_lgvar_2[:, :z_dim]
    lgvar_2 = th.clamp(mu_lgvar_2[:, z_dim:], min=-20.0, max=20.0)
    std_2 = th.exp(0.5 * lgvar_2)
    p_1 = D.Normal(mu_1, std_1)
    p_2 = D.Normal(mu_2, std_2)
    return (kl_divergence(p_1, p_2).mean() + kl_divergence(p_2, p_1).mean()) / 2.0


class SelfAttention(nn.Module):
    def __init__(self, emb, heads=3):
        super().__init__()
        self.emb = emb
        self.heads = heads
        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)
        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, x, mask=None):
        b, t, e = x.size()
        h = self.heads
        keys = self.tokeys(x).view(b, t, h, e).transpose(1, 2).contiguous().view(b * h, t, e)
        queries = self.toqueries(x).view(b, t, h, e).transpose(1, 2).contiguous().view(b * h, t, e)
        values = self.tovalues(x).view(b, t, h, e).transpose(1, 2).contiguous().view(b * h, t, e)

        scale = e ** 0.25
        queries = queries / scale
        keys = keys / scale
        dot = th.bmm(queries, keys.transpose(1, 2))

        if mask is not None:
            if mask.dim() == 3:
                mask_2d = mask.squeeze(-1)
            else:
                mask_2d = mask
            dot = dot.view(b, h, t, t).masked_fill(mask_2d[:, None, None, :] == 0, -1e9)
            dot = dot.view(b * h, t, t)

        dot = F.softmax(dot, dim=2)
        out = th.bmm(dot, values).view(b, h, t, e)
        out = out.transpose(1, 2).contiguous().view(b, t, h * e)
        return self.unifyheads(out)


class TransformerBlock(nn.Module):
    def __init__(self, emb, heads, ff_hidden_mult=4, dropout=0.0):
        super().__init__()
        self.attention = SelfAttention(emb=emb, heads=heads)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, ff_hidden_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_hidden_mult * emb, emb),
        )
        self.do = nn.Dropout(dropout)

    def forward(self, x_mask):
        x, mask = x_mask
        attended = self.attention(x, mask)
        x = self.norm1(attended + x)
        x = self.do(x)
        fedforward = self.ff(x)
        x = self.norm2(fedforward + x)
        x = self.do(x)
        return x, mask


class Transformer(nn.Module):
    def __init__(self, input_dim, emb, heads, depth, output_dim):
        super().__init__()
        self.num_tokens = output_dim
        self.token_embedding = nn.Linear(input_dim, emb)
        self.tblocks = nn.Sequential(*[TransformerBlock(emb=emb, heads=heads) for _ in range(depth)])
        self.toprobs = nn.Linear(emb, output_dim)

    def forward(self, x, mask=None):
        tokens = self.token_embedding(x)
        b, t, e = tokens.size()
        y, _ = self.tblocks((tokens, mask))
        y = self.toprobs(y.view(b * t, e)).view(b, t, self.num_tokens)
        return y, tokens


class TransformerEncoder(nn.Module):
    """MACPro trajectory encoder with Product-of-Experts Gaussian posterior."""

    def __init__(self, input_shape, z_dim=32, enc_heads=3, enc_depth=6):
        super().__init__()
        self.input_shape = int(input_shape)
        self.z_dim = int(z_dim)
        self.transformer = Transformer(self.input_shape, self.z_dim, int(enc_heads), int(enc_depth), self.z_dim)
        self.fc = nn.Sequential(
            nn.Linear(self.z_dim, self.z_dim),
            nn.ReLU(),
            nn.Linear(self.z_dim, self.z_dim * 2),
        )

    def forward(self, batch_trajectory, trajectory_mask=None, *, sample=True):
        outputs, _ = self.transformer(batch_trajectory, trajectory_mask)
        outputs = self.fc(outputs)

        bs = outputs.shape[0]
        device = outputs.device
        dtype = outputs.dtype
        p_mu = th.zeros((bs, 1, self.z_dim), device=device, dtype=dtype)
        p_lgvar = th.zeros((bs, 1, self.z_dim), device=device, dtype=dtype)
        mus = outputs[:, :, :self.z_dim]
        lgvars = th.clamp(outputs[:, :, self.z_dim:], min=-20.0, max=20.0)
        mu = th.cat((p_mu, mus), dim=1)
        lgvar = th.cat((p_lgvar, lgvars), dim=1)

        eps = 1e-7
        var = th.exp(lgvar) + eps
        precision = 1.0 / (var + eps)
        if trajectory_mask is not None:
            # Keep the prior slot active and mask padded timesteps out of PoE.
            step_mask = trajectory_mask
            if step_mask.dim() == 2:
                step_mask = step_mask.unsqueeze(-1)
            prior_mask = th.ones((bs, 1, 1), device=device, dtype=dtype)
            full_mask = th.cat((prior_mask, step_mask.to(dtype=dtype)), dim=1)
            precision = precision * full_mask
        poe_precision = th.sum(precision, dim=1).clamp_min(eps)
        poe_mu = th.sum(mu * precision, dim=1) / poe_precision
        poe_var = 1.0 / poe_precision
        poe_std = th.sqrt(poe_var)
        encoded_z = th.randn_like(poe_std) * poe_std + poe_mu if sample else poe_mu
        mu_lgvar = th.cat((poe_mu, th.log(poe_var.clamp_min(eps))), dim=-1)
        return encoded_z, mu_lgvar


class WorldModelMLP(nn.Module):
    """MACPro world model predicting next state delta, next obs, and reward."""

    def __init__(self, input_shape, output_shape, hidden_dim=64):
        super().__init__()
        self.input_shape = int(input_shape)
        self.output_shape = int(output_shape)
        self.hidden_dim = int(hidden_dim)
        self.fc = nn.Sequential(
            nn.Linear(self.input_shape, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_shape),
        )

    def forward(self, inputs):
        return self.fc(inputs)


def pack_probing_episode(episode_batch):
    """Extract a compact detached CPU dict from a single-episode EpisodeBatch."""
    filled = episode_batch["filled"][0].detach().cpu().to(th.float32)
    terminated = episode_batch["terminated"][0].detach().cpu().to(th.float32)
    # EpisodeRunner writes T decisions + 1 bootstrap row (filled[:, T] == 1).
    valid_rows = int(filled.sum().item())
    if valid_rows < 2:
        return None
    decision_steps = valid_rows - 1
    state = episode_batch["state"][0, :valid_rows].detach().cpu().to(th.float32).clone()
    obs = episode_batch["obs"][0, :valid_rows].detach().cpu().to(th.float32).clone()
    actions_onehot = episode_batch["actions_onehot"][0, :valid_rows].detach().cpu().to(th.float32).clone()
    reward = episode_batch["reward"][0, :valid_rows].detach().cpu().to(th.float32).clone()
    term = terminated[:valid_rows].clone()
    fill = filled[:valid_rows].clone()
    # Mask follows PyMARL convention: decision steps 0..T-1, zero after first terminal.
    step_mask = fill[:-1].clone()
    if decision_steps > 1:
        step_mask[1:] = step_mask[1:] * (1.0 - term[:-2])
    return dict(
        state=state,
        obs=obs,
        actions_onehot=actions_onehot,
        reward=reward,
        terminated=term,
        filled=fill,
        step_mask=step_mask,
        length=decision_steps,
        n_agents=int(obs.shape[1]),
        state_dim=int(state.shape[-1]),
        obs_dim=int(obs.shape[-1]),
        n_actions=int(actions_onehot.shape[-1]),
    )


def collate_probing_episodes(episodes, *, target_state_dim, target_max_agents, device, target_obs_dim=None, target_actions=None):
    """Pad variable-length/variable-roster episodes into dense tensors on ``device``."""
    bs = len(episodes)
    max_steps = max(ep["length"] for ep in episodes)
    max_rows = max_steps + 1
    obs_dim = target_obs_dim or episodes[0]["obs_dim"]
    n_actions = target_actions or episodes[0]["n_actions"]
    n_agents = max(ep["n_agents"] for ep in episodes)
    present = th.zeros((bs, n_agents), dtype=th.bool)

    state = th.zeros((bs, max_rows, target_state_dim), dtype=th.float32)
    obs = th.zeros((bs, max_rows, n_agents, obs_dim), dtype=th.float32)
    obs_padded = th.zeros((bs, max_rows, target_max_agents, obs_dim), dtype=th.float32)
    actions_padded = th.zeros((bs, max_rows, target_max_agents, n_actions), dtype=th.float32)
    reward = th.zeros((bs, max_steps, 1), dtype=th.float32)
    mask = th.zeros((bs, max_steps, 1), dtype=th.float32)

    for idx, ep in enumerate(episodes):
        rows = ep["length"] + 1
        steps = ep["length"]
        s_dim = min(ep["state_dim"], target_state_dim)
        a_cnt = ep["n_agents"]
        state[idx, :rows, :s_dim] = ep["state"][:, :s_dim]
        present[idx, :a_cnt] = True
        obs[idx, :rows, :a_cnt, :ep["obs_dim"]] = ep["obs"]
        obs_padded[idx, :rows, :a_cnt, :ep["obs_dim"]] = ep["obs"]
        actions_padded[idx, :rows, :a_cnt, :ep["n_actions"]] = ep["actions_onehot"]
        reward[idx, :steps, :] = ep["reward"][:steps]
        mask[idx, :steps, :] = ep["step_mask"][:steps]

    return dict(
        present=present.to(device),
        state=state.to(device),
        obs=obs.to(device),
        obs_padded=obs_padded.to(device),
        actions_padded=actions_padded.to(device),
        reward=reward.to(device),
        mask=mask.to(device),
        n_agents=n_agents,
    )


class VirtualBuffer:
    """MACPro hierarchical task trajectory buffer with balanced FIFO eviction."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.d = {}
        self.trajs_in_buffer = 0

    def insert_episode(self, traj, task, original_task):
        if traj is None or self.capacity <= 0:
            return
        if task not in self.d:
            self.d[task] = {task: []}
        if original_task not in self.d[task]:
            self.d[task][original_task] = []

        if self.trajs_in_buffer < self.capacity:
            self.d[task][original_task].append(traj)
            self.trajs_in_buffer += 1
        else:
            most_trajs = -1
            task_with_most = None
            for big_task, big_buffer in self.d.items():
                count = sum(len(small) for small in big_buffer.values())
                if count >= most_trajs:
                    most_trajs = count
                    task_with_most = big_task
            small_with_most = max(self.d[task_with_most].items(), key=lambda item: len(item[1]))[0]
            if self.d[task_with_most][small_with_most]:
                self.d[task_with_most][small_with_most].pop(0)
            self.d[task][original_task].append(traj)

    def can_sample(self, batch_size):
        ready = 0
        for big_buffer in self.d.values():
            count = sum(len(small) for small in big_buffer.values())
            if count >= batch_size:
                ready += 1
        return ready >= 2

    def sample(self, batch_size, rng):
        sampled = {}
        for big_task, big_buffer in self.d.items():
            all_data = []
            for small in big_buffer.values():
                all_data.extend(small)
            if len(all_data) >= batch_size:
                indices = rng.choice(len(all_data), size=batch_size, replace=False)
                sampled[big_task] = [all_data[int(i)] for i in indices]
        return sampled

    def merge_task(self, merge_task, original_task):
        if merge_task not in self.d:
            self.d[merge_task] = {merge_task: []}
        self.d[merge_task].setdefault(original_task, [])

    def n_big_buffers(self):
        return len(self.d)

    def n_small_buffers(self):
        return sum(len(big_buffer) for big_buffer in self.d.values())

    def state_dict(self):
        return dict(
            capacity=self.capacity,
            trajs_in_buffer=self.trajs_in_buffer,
            d=copy.deepcopy(self.d),
        )

    def load_state_dict(self, state):
        self.capacity = int(state["capacity"])
        self.d = copy.deepcopy(state["d"])
        self.trajs_in_buffer = sum(
            len(small) for big in self.d.values() for small in big.values()
        )
