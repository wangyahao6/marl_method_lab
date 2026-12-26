"""MACPro: Multi-agent Continual Coordination via Progressive Task Contextualization.

Adapted from https://github.com/lilh76/MACPro (commit 950b7a25) into this
repository's continual interface for standard recurrent QMIX/VDN and PIN-Min.
The auxiliary encoders use padded state and local observation vectors, not
the upstream attention branch's entity-specific probing encoders.

Core MACPro components preserved:
1. Progressive multi-head Q-output: shared feature backbone with saved linear
   or complete PIN heads (both attack scoring and non-attack actions),
   optional ``reset_head`` on switch, and periodic ``save_head_interval``.
2. Feature-layer L2 forgetting regularization: ``reg_coef * sum((p - p_prev)^2)``
   anchored at the previous completed task's feature backbone (excluding ``fc2``).
3. Task contextualization & probing: ``VirtualBuffer``, global state
   ``TransformerEncoder`` + ``WorldModelMLP`` (reconstruction + global
   contrastive KL), and local observation ``TransformerEncoder`` (CTDE symmetric
   KL distillation + individual contrastive KL), maintaining per-task latent
   centers ``task2center_z`` and radii ``task2radius``.
4. Task identification/merging on switch (``identify``) and evaluation-time head
   selection (``ctde`` decentralized probing, ``oracle`` ground-truth head, or
   ``random_head`` control).
"""
import copy

import torch as th
import torch.nn as nn
from torch.optim import Adam

from .base import ContinualMethod
from .macpro_modules import (
    TransformerEncoder,
    VirtualBuffer,
    WorldModelMLP,
    collate_probing_episodes,
    pack_probing_episode,
    symmetric_kl,
)

STATE_VERSION = 2


def _feature_parameters(agent):
    """Return trainable backbone parameters (``net`` + ``rnn``), excluding ``fc2``."""
    return [
        (name, param)
        for name, param in agent.named_parameters()
        if param.requires_grad and not name.startswith(("fc2.", "head."))
    ]


def _head(agent):
    return agent.head if hasattr(agent, "head") else agent.fc2


def _head_state(agent):
    return {k: v.detach().cpu().clone() for k, v in _head(agent).state_dict().items()}


def _load_head_state(agent, state_dict, device):
    loaded = {k: v.detach().to(device).clone() for k, v in state_dict.items()}
    _head(agent).load_state_dict(loaded)


def _reset_head(agent):
    for layer in _head(agent).modules():
        if isinstance(layer, nn.Linear):
            layer.reset_parameters()


def _forward_backbone(agent, inputs, hidden_state):
    """Run the shared feature backbone (``net`` + ``rnn``) without ``fc2``."""
    x = agent.net(inputs)
    hidden_dim = getattr(agent, "hidden_dim", None)
    if hidden_dim is None:
        hidden_dim = agent.args.rnn_hidden_dim
    h_in = hidden_state.reshape(-1, hidden_dim)
    h = agent.rnn(x, h_in)
    return h


class MultiHeadEvalAgent(nn.Module):
    """Read-only wrapper that applies per-agent task heads on top of a shared backbone."""

    def __init__(self, base_agent, head_states, pred_tasks=None, *, probe_rng=None):
        super().__init__()
        self.base_agent = base_agent
        self.pred_tasks = list(pred_tasks or ())
        self.probe_rng = probe_rng
        self.heads = {}
        for name in dict.fromkeys(self.pred_tasks):
            head = copy.deepcopy(_head(base_agent))
            head.load_state_dict(head_states[name])
            self.heads[name] = head
        self.saved_heads = nn.ModuleList(self.heads.values())

    def init_hidden(self):
        return self.base_agent.init_hidden()

    def forward(self, inputs, hidden_state):
        if not self.pred_tasks:
            return self.base_agent(inputs, hidden_state)
        if hasattr(self.base_agent, "feature_layer"):
            h, targets = self.base_agent.feature_layer(inputs, hidden_state)
            features = (h, targets)
        else:
            h = _forward_backbone(self.base_agent, inputs, hidden_state)
            features = (h,)
        if self.probe_rng is not None:
            # The upstream probe samples a head on every decision, shared by the team.
            idx = int(self.probe_rng.integers(len(self.saved_heads)))
            return self.saved_heads[idx](*features), h
        if len(self.heads) == 1:
            return next(iter(self.heads.values()))(*features), h
        # BasicMAC flattens [batch, agents] in row-major order.
        outputs = {key: head(*features).reshape(h.size(0) // len(self.pred_tasks), len(self.pred_tasks), -1)
                   for key, head in self.heads.items()}
        q = th.stack([outputs[key][:, i] for i, key in enumerate(self.pred_tasks)], dim=1)
        return q.flatten(0, 1), h


class MACProMethod(ContinualMethod):
    """MACPro with shared recurrent features and task-specific action heads."""

    name = "macpro"

    def __init__(self, config, args, *, scheme=None, groups=None, seed=0,
                 state_dim=None, obs_dim=None, n_actions=None, max_agents=None):
        super().__init__(config, args, scheme=scheme, groups=groups, seed=seed)
        self.args = args
        self.z_dim = int(self.config["z_dim"])
        self.reg = bool(self.config["reg"])
        self.reg_coef = float(self.config["reg_coef"])
        self.reset_head_flag = bool(self.config["reset_head"])
        self.probe_nepisode = int(self.config["probe_nepisode"])
        self.probing_buffer_size = int(self.config["probing_buffer_size"])
        self.probing_batch_size = int(self.config["probing_batch_size"])
        self.enc_heads = int(self.config["enc_heads"])
        self.enc_depth = int(self.config["enc_depth"])
        self.rec_coef = float(self.config["rec_coef"])
        self.contrastive_coef_global = float(self.config["contrastive_coef_global"])
        self.contrastive_coef_individual = float(self.config["contrastive_coef_individual"])
        self.approx_coef = float(self.config["approx_coef"])
        self.update_probing_interval = int(self.config["update_probing_interval"])
        self.save_head_interval = int(self.config["save_head_interval"])
        self.identify_on_switch = bool(self.config["identify_on_switch"])
        self.identify_episodes = int(self.config["identify_episodes"])
        self.identify_radius_scale = float(self.config["identify_radius_scale"])
        self.eval_mode = str(self.config["eval_mode"])

        # Resolve trajectory dimensions from explicit args (for variable-roster
        # MACPro suites) or from scheme (for fixed-roster TS5 suites).
        if state_dim is None and scheme is not None:
            s_shape = scheme["state"]["vshape"]
            state_dim = int(s_shape[0] if isinstance(s_shape, (tuple, list)) else s_shape)
        if obs_dim is None and scheme is not None:
            o_shape = scheme["obs"]["vshape"]
            obs_dim = int(o_shape[0] if isinstance(o_shape, (tuple, list)) else o_shape)
        if n_actions is None:
            if scheme is not None and "avail_actions" in scheme:
                a_shape = scheme["avail_actions"]["vshape"]
                n_actions = int(a_shape[0] if isinstance(a_shape, (tuple, list)) else a_shape)
            else:
                n_actions = int(getattr(args, "n_actions", 0))
        if max_agents is None:
            max_agents = int(getattr(args, "agent_id_dim", None) or getattr(args, "n_agents", 1))

        self.state_dim = int(state_dim) if state_dim else None
        self.obs_dim = int(obs_dim) if obs_dim else None
        self.n_actions = int(n_actions) if n_actions else None
        self.max_agents = int(max_agents) if max_agents else None

        # MACPro state
        self.task2head = {}
        self.task_alias = {}  # original_task -> canonical task (supports merging)
        self.prev_feature_layer = {}
        self.task2center_z = {}
        self.task2radius = {}
        self.virtual_buffer = VirtualBuffer(self.probing_buffer_size)

        self.global_encoder = None
        self.individual_encoder = None
        self.world_model = None
        self.global_optimiser = None
        self.individual_optimiser = None

        self.current_phase = None
        self.current_task = None
        self.current_original_task = None
        self.tasks_seen = 0
        self.last_update_probing_t = -self.update_probing_interval - 1
        self.last_save_head_t = -self.save_head_interval - 1
        self.probing_updates = 0
        self.last_probing_stats = {}
        self.probe_t_env = 0

        if self.state_dim and self.obs_dim and self.n_actions and self.max_agents:
            self._ensure_probing_modules(self.state_dim, self.obs_dim, self.n_actions, self.max_agents)

    def _ensure_probing_modules(self, state_dim, obs_dim, n_actions, max_agents):
        if self.global_encoder is not None:
            return
        self.state_dim = int(state_dim)
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.max_agents = int(max_agents)

        lr = float(getattr(self.args, "lr", 5e-4))
        hidden_dim = int(getattr(self.args, "rnn_hidden_dim", 64))
        wm_in = self.state_dim + (self.n_actions + self.obs_dim) * self.max_agents + self.z_dim
        wm_out = self.state_dim + self.obs_dim * self.max_agents + 1

        self.global_encoder = TransformerEncoder(
            self.state_dim, z_dim=self.z_dim, enc_heads=self.enc_heads, enc_depth=self.enc_depth
        ).to(self.device)
        self.individual_encoder = TransformerEncoder(
            self.obs_dim, z_dim=self.z_dim, enc_heads=self.enc_heads, enc_depth=self.enc_depth
        ).to(self.device)
        self.world_model = WorldModelMLP(wm_in, wm_out, hidden_dim=hidden_dim).to(self.device)

        self.global_optimiser = Adam(
            list(self.global_encoder.parameters()) + list(self.world_model.parameters()), lr=lr
        )
        self.individual_optimiser = Adam(self.individual_encoder.parameters(), lr=lr)

    # -- head management ---------------------------------------------------
    def save_head(self, learner, task):
        self.task2head[task] = _head_state(learner.mac.agent)

    def load_head(self, learner, task):
        if task not in self.task2head:
            raise KeyError(f"MACPro head for task {task!r} not found")
        _load_head_state(learner.mac.agent, self.task2head[task], self.device)
        learner.target_mac.load_state(learner.mac)

    def reset_head(self, learner):
        _reset_head(learner.mac.agent)
        learner.target_mac.load_state(learner.mac)

    def canonical_task(self, task):
        return self.task_alias.get(task, task)

    # -- task boundary hooks -----------------------------------------------
    def on_task_start(self, learner, task, phase, *, probe_runner_fn=None):
        self.identify_count = self.identify_steps = 0
        self.current_phase = int(phase)
        self.current_original_task = str(task)
        self.current_task = str(task)
        self.latest_update_stats = {}

        merged_into = None
        merge_dist = None
        if (
            self.identify_on_switch
            and self.probe_nepisode > 0
            and probe_runner_fn is not None
            and self.global_encoder is not None
            and self.task2head
            and self.task2center_z
        ):
            merged_into, merge_dist = self._identify_task(learner, task, probe_runner_fn)
            if merged_into is not None:
                self.load_head(learner, merged_into)
                self.current_task = merged_into
                self.task_alias[str(task)] = merged_into
                self.virtual_buffer.merge_task(merged_into, str(task))

        if merged_into is None:
            self.task_alias[str(task)] = str(task)

        return dict(
            method=self.name,
            phase=int(phase),
            task=str(task),
            canonical_task=self.current_task,
            identify_rollouts=self.identify_count, identify_steps=self.identify_steps,
            merged_into=merged_into,
            merge_dist=merge_dist,
            tasks_seen=self.tasks_seen,
            n_heads=len(self.task2head),
            n_big_buffers=self.virtual_buffer.n_big_buffers(),
            n_small_buffers=self.virtual_buffer.n_small_buffers(),
        )

    def on_episode_end(self, learner, episode_batch, t_env, *, task=None, phase=None):
        """Record episode into VirtualBuffer and periodically update probing encoders."""
        if self.probe_nepisode <= 0:
            return {}
        self.probe_t_env = int(t_env)
        packed = pack_probing_episode(episode_batch)
        if packed is None:
            return {}
        if self.global_encoder is None:
            self._ensure_probing_modules(
                packed["state_dim"],
                packed["obs_dim"],
                packed["n_actions"],
                max(packed["n_agents"], self.max_agents or packed["n_agents"]),
            )
        active_task = self.current_task or str(task)
        orig_task = self.current_original_task or str(task)
        self.virtual_buffer.insert_episode(packed, active_task, orig_task)

        stats = {}
        if t_env - self.last_update_probing_t >= self.update_probing_interval:
            if active_task not in self.task2head or t_env - self.last_save_head_t >= self.save_head_interval:
                self.save_head(learner, active_task)
                self.last_save_head_t = int(t_env)
            if self.virtual_buffer.can_sample(self.probing_batch_size):
                probing_batch = self.virtual_buffer.sample(self.probing_batch_size, self.rng)
                stats = self.train_probing(probing_batch)
                self.last_update_probing_t = int(t_env)
                self.probing_updates += 1
                self.last_probing_stats = dict(stats)
        return stats

    def on_task_end(self, learner, task, phase, buffer, *, rng=None):
        active_task = self.current_task or str(task)
        self.save_head(learner, active_task)
        if self.reg:
            # Upstream MACPro anchors the feature backbone to the most recently
            # completed task (replacing previous anchor dictionary).
            self.prev_feature_layer = {
                active_task: {
                    name: param.detach().clone()
                    for name, param in _feature_parameters(learner.mac.agent)
                }
            }
        # Centers come only from actual multi-task probing updates. Creating a
        # random first-task center here could merge the second task prematurely.
        if self.reset_head_flag:
            self.reset_head(learner)
        self.tasks_seen += 1
        return dict(
            method=self.name,
            phase=int(phase),
            task=str(task),
            canonical_task=active_task,
            tasks_seen=self.tasks_seen,
            n_heads=len(self.task2head),
            n_centers=len(self.task2center_z),
            probing_updates=self.probing_updates,
            n_big_buffers=self.virtual_buffer.n_big_buffers(),
            n_small_buffers=self.virtual_buffer.n_small_buffers(),
        )

    # -- training hooks ----------------------------------------------------
    def regularization_loss(self, learner):
        if not self.reg or not self.prev_feature_layer or self.reg_coef == 0.0:
            return None
        total = None
        for anchor in self.prev_feature_layer.values():
            for name, param in _feature_parameters(learner.mac.agent):
                diff = param - anchor[name].to(device=param.device, dtype=param.dtype)
                term = (diff * diff).sum()
                total = term if total is None else total + term
        if total is None:
            return None
        return total * self.reg_coef

    def diagnostics(self, learner):
        stats = dict(
            macpro_tasks_seen=self.tasks_seen,
            macpro_n_heads=len(self.task2head),
            macpro_n_centers=len(self.task2center_z),
            macpro_probing_updates=self.probing_updates,
            macpro_buffer_episodes=self.virtual_buffer.trajs_in_buffer,
        )
        if self.prev_feature_layer:
            anchor_l2 = 0.0
            with th.no_grad():
                for anchor in self.prev_feature_layer.values():
                    for name, param in _feature_parameters(learner.mac.agent):
                        diff = param - anchor[name].to(device=param.device, dtype=param.dtype)
                        anchor_l2 += float((diff * diff).sum().item())
            stats["macpro_feature_drift_l2"] = anchor_l2 ** 0.5
        if self.last_probing_stats:
            stats.update(self.last_probing_stats)
        return stats

    # -- probing encoder & world model training ----------------------------
    def train_probing(self, probing_batch_dict):
        """Train global encoder + world model and individual encoder (MACPro Algorithm 1)."""
        device = self.device
        rec_loss = th.zeros(1, device=device)
        approx_loss = th.zeros(1, device=device)

        global_mu_lgvar_dict = {}
        individual_mu_lgvar_dict = {}
        n_tasks = len(probing_batch_dict)
        if n_tasks == 0:
            return {}

        grad_norm_clip = float(getattr(self.args, "grad_norm_clip", 10.0))

        for task_name, episodes in probing_batch_dict.items():
            collated = collate_probing_episodes(
                episodes,
                target_state_dim=self.state_dim,
                target_max_agents=self.max_agents, target_obs_dim=self.obs_dim, target_actions=self.n_actions,
                device=device,
            )
            state = collated["state"]
            obs_padded = collated["obs_padded"]
            actions_padded = collated["actions_padded"]
            reward = collated["reward"]
            mask = collated["mask"]
            bs, seq_len = state.shape[0], state.shape[1] - 1

            traj_z, mu_lgvar = self.global_encoder(state[:, :-1, :], mask)
            mu = mu_lgvar[:, :self.z_dim]

            center = mu.mean(dim=0)
            radius = th.sqrt(th.sum((mu - center.unsqueeze(0)) ** 2, dim=-1) + 1e-12).mean()
            self.task2center_z[task_name] = center.detach().cpu().clone()
            self.task2radius[task_name] = float(radius.item())
            global_mu_lgvar_dict[task_name] = mu_lgvar

            if self.rec_coef > 0.0:
                obs_flat = obs_padded.reshape(bs, seq_len + 1, -1)
                act_flat = actions_padded[:, :-1, :, :].reshape(bs, seq_len, -1)
                model_target = th.cat(
                    (state[:, 1:, :] - state[:, :-1, :], obs_flat[:, 1:, :], reward), dim=-1
                )
                z4model = traj_z.unsqueeze(1).expand(bs, seq_len, self.z_dim)
                model_inputs = th.cat((state[:, :-1, :], obs_flat[:, :-1, :], act_flat, z4model), dim=-1)
                model_rec = self.world_model(model_inputs)
                rec_err = ((model_rec - model_target.detach()) ** 2).mean(dim=-1, keepdim=True)
                masked_rec = rec_err * mask
                rec_loss = rec_loss + masked_rec.sum() / mask.sum().clamp_min(1.0)

            n_agents = collated["n_agents"]
            obs_local = collated["obs"][:, :-1, :, :]
            obs_local = obs_local.permute(0, 2, 1, 3).reshape(bs * n_agents, seq_len, -1)
            mask_local = mask.unsqueeze(1).repeat(1, n_agents, 1, 1).reshape(bs * n_agents, seq_len, -1)
            mask_local = mask_local * collated["present"].reshape(-1, 1, 1)
            present = mask_local.any(dim=1).flatten()
            _, ind_mu_lgvar = self.individual_encoder(obs_local[present], mask_local[present])
            individual_mu_lgvar_dict[task_name] = ind_mu_lgvar

            global_rep = mu_lgvar.detach().unsqueeze(1).repeat(1, n_agents, 1).reshape(bs * n_agents, -1)
            approx_loss = approx_loss + symmetric_kl(global_rep[present], ind_mu_lgvar, self.z_dim)

        rec_loss = rec_loss / n_tasks
        approx_loss = approx_loss / n_tasks

        pos_loss, neg_loss = self._contrastive_losses(
            global_mu_lgvar_dict, self.contrastive_coef_global, sample_cap=self.probing_batch_size
        )
        oracle_loss = self.rec_coef * rec_loss + self.contrastive_coef_global * (pos_loss + neg_loss)

        self.global_optimiser.zero_grad()
        oracle_loss.backward()
        th.nn.utils.clip_grad_norm_(
            list(self.global_encoder.parameters()) + list(self.world_model.parameters()),
            grad_norm_clip,
        )
        self.global_optimiser.step()

        pos_loss_ind, neg_loss_ind = self._contrastive_losses(
            individual_mu_lgvar_dict, self.contrastive_coef_individual, sample_cap=self.probing_batch_size
        )
        individual_loss = self.approx_coef * approx_loss + self.contrastive_coef_individual * (
            pos_loss_ind + neg_loss_ind
        )

        self.individual_optimiser.zero_grad()
        individual_loss.backward()
        th.nn.utils.clip_grad_norm_(self.individual_encoder.parameters(), grad_norm_clip)
        self.individual_optimiser.step()

        return dict(
            macpro_rec_loss=float(rec_loss.item()),
            macpro_approx_loss=float(approx_loss.item()),
            macpro_pos_loss_global=float(pos_loss.item()),
            macpro_neg_loss_global=float(neg_loss.item()),
            macpro_pos_loss_ind=float(pos_loss_ind.item()),
            macpro_neg_loss_ind=float(neg_loss_ind.item()),
        )

    def _contrastive_losses(self, mu_lgvar_dict, coef, sample_cap):
        device = self.device
        pos_loss = th.zeros(1, device=device)
        neg_loss = th.zeros(1, device=device)
        if coef <= 0.0 or len(mu_lgvar_dict) < 2:
            return pos_loss, neg_loss

        chunks = []
        task_ids = []
        for idx, tensor in enumerate(mu_lgvar_dict.values()):
            chunks.append(tensor)
            task_ids.append(th.full((tensor.shape[0],), idx, device=device, dtype=th.long))
        all_mu_lgvar = th.cat(chunks, dim=0)
        all_task_ids = th.cat(task_ids, dim=0)

        n_total = all_mu_lgvar.shape[0]
        n_sample = min(int(sample_cap), n_total)
        if n_sample < 2:
            return pos_loss, neg_loss

        chosen = self.rng.choice(n_total, size=n_sample, replace=False)
        chosen_t = th.as_tensor(chosen, device=device, dtype=th.long)
        sampled = all_mu_lgvar[chosen_t]
        sampled_ids = all_task_ids[chosen_t]

        pos_cnt = 0
        neg_cnt = 0
        for i in range(n_sample):
            mu_i = sampled[i:i + 1]
            tid_i = int(sampled_ids[i].item())
            for j in range(i + 1, n_sample):
                mu_j = sampled[j:j + 1]
                kl = symmetric_kl(mu_i, mu_j, self.z_dim)
                if tid_i == int(sampled_ids[j].item()):
                    pos_loss = pos_loss + kl
                    pos_cnt += 1
                else:
                    neg_loss = neg_loss + 1.0 / (kl + 1e-3)
                    neg_cnt += 1
        pos_loss = pos_loss / (pos_cnt + 1e-3)
        neg_loss = neg_loss / (neg_cnt + 1e-3)
        return pos_loss, neg_loss

    # -- task identification & evaluation probing --------------------------
    def _encode_global_mu(self, episode_batch):
        packed = pack_probing_episode(episode_batch)
        if packed is None:
            return None
        collated = collate_probing_episodes(
            [packed],
            target_state_dim=self.state_dim,
            target_max_agents=self.max_agents, target_obs_dim=self.obs_dim, target_actions=self.n_actions,
            device=self.device,
        )
        with th.no_grad():
            _, mu_lgvar = self.global_encoder(collated["state"][:, :-1, :], collated["mask"], sample=False)
        return mu_lgvar[0, :self.z_dim].detach().cpu()

    def _encode_individual_mu(self, episode_batch):
        packed = pack_probing_episode(episode_batch)
        if packed is None:
            return None
        collated = collate_probing_episodes(
            [packed],
            target_state_dim=self.state_dim,
            target_max_agents=self.max_agents, target_obs_dim=self.obs_dim, target_actions=self.n_actions,
            device=self.device,
        )
        obs_local = collated["obs"][:, :-1, :, :]
        bs, seq_len, n_agents, _ = obs_local.shape
        obs_local = obs_local.permute(0, 2, 1, 3).reshape(bs * n_agents, seq_len, -1)
        mask_local = collated["mask"].unsqueeze(1).repeat(1, n_agents, 1, 1).reshape(bs * n_agents, seq_len, -1)
        with th.no_grad():
            _, ind_mu_lgvar = self.individual_encoder(obs_local, mask_local, sample=False)
        return ind_mu_lgvar[:, :self.z_dim].detach().cpu()  # [n_agents, z_dim]

    def _identify_task(self, learner, new_task, probe_runner_fn):
        """MACPro task identification: decide whether to merge into a seen task."""
        seen_dists = {}
        agent_state = {k: v.detach().cpu().clone() for k, v in learner.mac.agent.state_dict().items()}
        for seen_task, head_state in self.task2head.items():
            if seen_task not in self.task2center_z or seen_task not in self.task2radius:
                continue
            probe_state = copy.deepcopy(agent_state)
            prefix = "head." if hasattr(learner.mac.agent, "head") else "fc2."
            probe_state.update({prefix + k: v.clone() for k, v in head_state.items()})
            mus = []
            with probe_runner_fn(new_task, probe_state, seed_offset=910000) as runner:
                runner.t_env = self.probe_t_env
                with th.no_grad():
                    for _ in range(self.identify_episodes):
                        ep_batch = runner.run(test_mode=False)
                        self.identify_count += 1
                        self.identify_steps += getattr(runner, "t", 0)
                        mu = self._encode_global_mu(ep_batch)
                        if mu is not None:
                            mus.append(mu)
            if not mus:
                continue
            center = self.task2center_z[seen_task]
            stacked = th.stack(mus, dim=0)
            l2 = th.sqrt(th.sum((stacked - center.unsqueeze(0)) ** 2, dim=-1) + 1e-12).mean()
            seen_dists[seen_task] = float(l2.item())

        if not seen_dists:
            return None, None
        closest_task, smallest_dist = min(seen_dists.items(), key=lambda item: item[1])
        threshold = self.task2radius[closest_task] * self.identify_radius_scale
        if smallest_dist < threshold:
            return closest_task, smallest_dist
        return None, smallest_dist

    def select_eval_heads(self, agent_state, task, *, probe_runner_fn=None, eval_mode=None):
        """Choose per-agent head names for evaluating ``task`` under MACPro."""
        rng = copy.deepcopy(self.rng)
        mode = eval_mode or self.eval_mode
        if not self.task2head:
            return None, dict(macpro_eval_mode=mode, macpro_eval_source="active_head")

        if mode == "oracle":
            canonical = self.canonical_task(str(task))
            if canonical in self.task2head:
                return [canonical], dict(macpro_eval_mode="oracle", macpro_pred_tasks=[canonical])
            return None, dict(macpro_eval_mode="oracle", macpro_eval_source="active_head")

        if mode == "random_head":
            keys = sorted(self.task2head.keys())
            chosen = keys[int(rng.integers(0, len(keys)))]
            return [chosen], dict(macpro_eval_mode="random_head", macpro_pred_tasks=[chosen])

        # Default: CTDE decentralized probing
        if (
            self.probe_nepisode <= 0
            or probe_runner_fn is None
            or self.individual_encoder is None
            or len(self.task2center_z) <= 1
        ):
            if len(self.task2head) == 1 and self.reset_head_flag:
                canonical = next(iter(self.task2head))
                return [canonical], dict(macpro_eval_mode="ctde_single_head", macpro_pred_tasks=[canonical])
            return None, dict(macpro_eval_mode="ctde_fallback_active", macpro_eval_source="active_head")

        center_items = [
            (t_name, c_vec)
            for t_name, c_vec in self.task2center_z.items()
            if t_name in self.task2head
        ]
        if len(center_items) <= 1:
            if center_items:
                return [center_items[0][0]], dict(macpro_eval_mode="ctde_single_center")
            return None, dict(macpro_eval_mode="ctde_fallback_active")

        head_keys = sorted(self.task2head.keys())
        per_episode_preds = []
        probe_steps = 0
        with probe_runner_fn(task, agent_state, seed_offset=920000) as runner:
            runner.mac.agent = MultiHeadEvalAgent(runner.mac.agent, self.task2head, head_keys, probe_rng=rng)
            with th.no_grad():
                for _ in range(self.probe_nepisode):
                    # Upstream uses the global training clock for probe exploration.
                    runner.t_env = self.probe_t_env
                    ep_batch = runner.run(test_mode=False)
                    probe_steps += getattr(runner, "t", 0)
                    ind_mu = self._encode_individual_mu(ep_batch)
                    if ind_mu is None:
                        continue
                    agent_choices = []
                    for agent_idx in range(ind_mu.shape[0]):
                        mu_a = ind_mu[agent_idx]
                        best_task = None
                        best_dist = float("inf")
                        for t_name, c_vec in center_items:
                            dist = float(th.sum((mu_a - c_vec) ** 2).item())
                            if dist < best_dist:
                                best_dist = dist
                                best_task = t_name
                        agent_choices.append((best_task, best_dist))
                    per_episode_preds.append(agent_choices)

        if not per_episode_preds:
            return None, dict(macpro_eval_mode="ctde_no_probe", macpro_probe_steps=probe_steps,
                              macpro_probe_episodes=self.probe_nepisode)

        n_agents = len(per_episode_preds[0])
        pred_tasks = []
        for agent_idx in range(n_agents):
            best_task, _ = min(
                (ep_preds[agent_idx] for ep_preds in per_episode_preds),
                key=lambda item: item[1],
            )
            pred_tasks.append(best_task)

        canonical = self.canonical_task(str(task))
        acc = sum(1 for p in pred_tasks if p == canonical) / max(1, len(pred_tasks))
        return pred_tasks, dict(
            macpro_probe_steps=probe_steps, macpro_probe_episodes=self.probe_nepisode, macpro_eval_mode="ctde",
            macpro_pred_tasks=pred_tasks,
            macpro_probe_accuracy=acc,
        )

    def wrap_eval_mac(self, mac, pred_tasks):
        """Attach per-agent task heads onto ``mac.agent`` without mutating training state."""
        if not pred_tasks:
            return mac
        mac.agent = MultiHeadEvalAgent(mac.agent, self.task2head, pred_tasks)
        return mac

    # -- persistence -------------------------------------------------------
    def state_dict(self):
        return dict(
            version=STATE_VERSION,
            method=self.name,
            config=dict(self.config),
            dims=dict(
                state_dim=self.state_dim,
                obs_dim=self.obs_dim,
                n_actions=self.n_actions,
                max_agents=self.max_agents,
            ),
            task2head={
                task: {k: v.detach().cpu().clone() for k, v in h.items()}
                for task, h in self.task2head.items()
            },
            task_alias=dict(self.task_alias),
            prev_feature_layer={
                task: self._state_tensors(params)
                for task, params in self.prev_feature_layer.items()
            },
            task2center_z={
                task: vec.detach().cpu().clone()
                for task, vec in self.task2center_z.items()
            },
            task2radius={task: float(r) for task, r in self.task2radius.items()},
            virtual_buffer=self.virtual_buffer.state_dict(),
            global_encoder=(
                self.global_encoder.state_dict() if self.global_encoder is not None else None
            ),
            individual_encoder=(
                self.individual_encoder.state_dict() if self.individual_encoder is not None else None
            ),
            world_model=(
                self.world_model.state_dict() if self.world_model is not None else None
            ),
            global_optimiser=(
                self.global_optimiser.state_dict() if self.global_optimiser is not None else None
            ),
            individual_optimiser=(
                self.individual_optimiser.state_dict() if self.individual_optimiser is not None else None
            ),
            tasks_seen=self.tasks_seen,
            last_update_probing_t=self.last_update_probing_t,
            last_save_head_t=self.last_save_head_t,
            probing_updates=self.probing_updates,
            probe_t_env=self.probe_t_env, rng_state=self.rng.bit_generator.state,
        )

    def load_state_dict(self, state):
        if state.get("method") != self.name:
            raise ValueError(f"expected continual state for {self.name!r}, got {state.get('method')!r}")
        dims = state.get("dims") or {}
        if dims.get("state_dim") and dims.get("obs_dim") and dims.get("n_actions") and dims.get("max_agents"):
            self._ensure_probing_modules(
                dims["state_dim"], dims["obs_dim"], dims["n_actions"], dims["max_agents"]
            )
        self.task2head = {
            task: {k: v.detach().cpu().clone() for k, v in h.items()}
            for task, h in (state.get("task2head") or {}).items()
        }
        self.task_alias = dict(state.get("task_alias") or {})
        self.prev_feature_layer = {
            task: self._restore_tensors(params)
            for task, params in (state.get("prev_feature_layer") or {}).items()
        }
        self.task2center_z = {
            task: vec.detach().cpu().clone()
            for task, vec in (state.get("task2center_z") or {}).items()
        }
        self.task2radius = {task: float(r) for task, r in (state.get("task2radius") or {}).items()}
        if state.get("virtual_buffer") is not None:
            self.virtual_buffer.load_state_dict(state["virtual_buffer"])
        if self.global_encoder is not None and state.get("global_encoder") is not None:
            self.global_encoder.load_state_dict(state["global_encoder"])
        if self.individual_encoder is not None and state.get("individual_encoder") is not None:
            self.individual_encoder.load_state_dict(state["individual_encoder"])
        if self.world_model is not None and state.get("world_model") is not None:
            self.world_model.load_state_dict(state["world_model"])
        if self.global_optimiser is not None and state.get("global_optimiser") is not None:
            self.global_optimiser.load_state_dict(state["global_optimiser"])
        if self.individual_optimiser is not None and state.get("individual_optimiser") is not None:
            self.individual_optimiser.load_state_dict(state["individual_optimiser"])
        self.probe_t_env = int(state.get("probe_t_env", 0))
        self.tasks_seen = int(state.get("tasks_seen", 0))
        self.last_update_probing_t = int(state.get("last_update_probing_t", -self.update_probing_interval - 1))
        self.last_save_head_t = int(state.get("last_save_head_t", -self.save_head_interval - 1))
        self.probing_updates = int(state.get("probing_updates", 0))
        if state.get("rng_state") is not None:
            self.rng.bit_generator.state = state["rng_state"]
