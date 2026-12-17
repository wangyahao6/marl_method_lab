from components.optimizer_checkpoint import load_optimizer_state
import copy
from contextlib import nullcontext
from math import isfinite
import os

import torch
from components.episode_buffer import EpisodeBatch
from modules.mixers.vdn import VDNMixer
from modules.mixers.qmix import build_qmix_mixer, is_qmix_mixer, mix_q_values
import torch as th
import numpy
from torch.optim import RMSprop, Adam
from modules.layers.act_layer import ActivateLayer
from modules.layers.trhr import TRHRReLU, capture_activity
from utils.a2_trace import A2Trace
from torch.nn import Linear
from torch.nn import GRU

def _agent_gradient_vector(loss, parameters):
    if loss is None or not loss.requires_grad or not parameters:
        return None
    try:
        gradients = th.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    except RuntimeError:
        return None
    if all(grad is None for grad in gradients):
        return None
    return th.cat([grad.detach().reshape(-1).to(th.float64) if grad is not None
                   else param.new_zeros(param.numel(), dtype=th.float64)
                   for param, grad in zip(parameters, gradients)])


def agent_gradient_metrics(agent, td_loss, weighted_pref_loss):
    parameters = tuple(param for param in agent.parameters() if param.requires_grad)
    td = _agent_gradient_vector(td_loss, parameters)
    pref = _agent_gradient_vector(weighted_pref_loss, parameters)

    def norm(vector):
        value = vector.norm().item() if vector is not None else None
        return value if value is not None and isfinite(value) else None

    td_norm, pref_norm = norm(td), norm(pref)
    ratio = cosine = None
    if td_norm and pref_norm is not None:
        ratio = pref_norm / td_norm
        if not isfinite(ratio):
            ratio = None
        if pref_norm:
            value = th.dot(td / td_norm, pref / pref_norm).item()
            if isfinite(value):
                cosine = max(-1.0, min(1.0, value))
    return dict(td_grad_norm_agent=td_norm, preference_grad_norm_agent=pref_norm,
                preference_grad_nonzero_agent=(pref_norm > 0 if pref_norm is not None else None),
                preference_td_grad_ratio=ratio, td_preference_grad_cosine=cosine)


class QLearner:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.mac = mac
        self.logger = logger
        self.trhr = next((layer for layer in mac.agent.modules() if isinstance(layer, TRHRReLU)), None)

        self.params = list(mac.parameters())
        self.device = th.device('cuda' if args.use_cuda else 'cpu')
        self.last_target_update_episode = 0

        self.mixer = None
        if args.mixer is not None:
            if args.mixer == "vdn":
                self.mixer = VDNMixer()
            elif is_qmix_mixer(args.mixer):
                self.mixer = build_qmix_mixer(args)
            else:
                raise ValueError("Mixer {} not recognised.".format(args.mixer))
            self.params += list(self.mixer.parameters())

            self.target_mixer = copy.deepcopy(self.mixer)

        self.neu_data = {}
        self.neu_avg = {}
        self.mask = {}

        # The number of agents can change between continual tasks; the hook reads
        # the count of the batch currently being trained instead of a fixed value.
        self.active_agents = args.n_agents
        for (name, module) in self.mac.agent.named_modules():  # time need to be added
            if isinstance(module, ActivateLayer):
                self.mask[module.name] = th.ones_like(module.weight, device=args.device,dtype=th.int)
                self.neu_data[module.name] = th.zeros_like(module.weight, device=args.device)
                def hook(module, fea_in, fea_out):
                    n_agents = getattr(self.mac, "current_agents", self.active_agents)
                    if fea_out.shape[0] % n_agents:
                        raise ValueError("activation batch is not divisible by the agent count")
                    fea_out = fea_out.reshape(-1, n_agents, fea_out.shape[1]) # t(batch*agent, dim)  avg of each time
                    mean_act = th.mean(fea_out, dim=0)
                    if self.neu_data[module.name].shape != mean_act.shape:
                        self.neu_data[module.name] = mean_act
                    else:
                        self.neu_data[module.name] = self.neu_data[module.name] + mean_act
                    return None
                module.register_forward_hook(hook=hook)

        for (name, module) in self.mixer.named_modules():
            if isinstance(module, ActivateLayer):
                self.mask[module.name] = th.ones_like(module.weight, device=args.device, dtype=th.int)
                self.neu_data[module.name] = th.zeros_like(module.weight, device=args.device)
                def hook(module, fea_in, fea_out):
                    self.neu_data[module.name] = self.neu_data[module.name] + th.mean(fea_out, dim=0) # 1(batch, dim)
                    return None
                module.register_forward_hook(hook=hook)

        para = sum([numpy.prod(list(p.size())) for p in self.mixer.parameters()])
        print(para * 4 / 1000 / 1000)

        if getattr(args, "optimizer", "rmsprop") == "adam":
            self.optimiser = Adam(self.params, lr=args.lr)
        else:
            self.optimiser = RMSprop(params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps)

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        self.log_stats_t = -self.args.learner_log_interval - 1
        # Optional independent continual-learning baseline.  The driver attaches
        # the method object before training; None keeps the original FT/ER and
        # action-preference behaviour untouched.
        self.continual_method = None
        self.continual_last_stats = None
        self.a2_trace = None
        if getattr(args, "a2_trace", False) and not getattr(args, "evaluate", False):
            window = args.trhr["window_updates"] if self.trhr is not None else 100
            single_ff = args.agent == "single_ff_rnn"
            self.a2_trace = A2Trace(mac.agent, self.trhr, args.local_results_path, window,
                                    single_ff=single_ff, stages=getattr(args, "trace_stages", 0))

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int, check=False, preference=None,
              *, gradient_monitor=None, replay_td_terms=None):
        if preference is not None and not check:
            preference.begin_update()
        # Get the relevant quantities
        n_agents = batch["obs"].shape[2]
        self.active_agents = n_agents
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        for key in self.neu_data.keys():
            self.neu_data[key] = th.zeros_like(self.neu_data[key], device=self.args.device)

        # Calculate estimated Q-Values
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        observed_layer = self.a2_trace.layer if self.a2_trace is not None else self.trhr
        capture = capture_activity(observed_layer) if observed_layer is not None and not check else nullcontext()
        with capture as trhr_signs:
            for t in range(batch.max_seq_length):
                agent_outs = self.mac.forward(batch, t=t)
                mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)  # Remove the last dim

        # Calculate the Q-Values necessary for the target
        target_mac_out = []
        self.target_mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            target_agent_outs = self.target_mac.forward(batch, t=t)
            target_mac_out.append(target_agent_outs)

        # We don't need the first timesteps Q-Value estimate for calculating targets
        target_mac_out = th.stack(target_mac_out[1:], dim=1)  # Concat across time

        # Mask out unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]

        # Mix
        if self.mixer is not None:
            chosen_action_qvals = mix_q_values(
                self.mixer, chosen_action_qvals, batch["state"][:, :-1], obs=batch["obs"][:, :-1]
            )
            target_max_qvals = mix_q_values(
                self.target_mixer, target_max_qvals, batch["state"][:, 1:], obs=batch["obs"][:, 1:]
            )

        # Calculate 1-step Q-Learning targets
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals

        # Td-error
        td_error = (chosen_action_qvals - targets.detach())

        transition_mask = mask
        mask = mask.expand_as(td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask

        # Normal L2 loss, take mean over actual data
        error_sum, transition_count = (masked_td_error ** 2).sum(), mask.sum()
        if replay_td_terms is not None:
            replay_error, replay_count = replay_td_terms
            error_sum = error_sum + replay_error
            transition_count = transition_count + replay_count
        loss = error_sum / transition_count

        if check:
            self.find(t_env)
            self.optimiser.zero_grad()
            return

        td_loss = loss
        pref_loss = preference(self.mac) if preference is not None else None
        weighted_pref_loss = None
        if pref_loss is not None:
            weighted_pref_loss = preference.settings["weight"] * pref_loss
            loss = td_loss + weighted_pref_loss
        continual = getattr(self, "continual_method", None)
        continual_loss = None
        if continual is not None:
            continual_loss = continual.regularization_loss(self)
            if continual_loss is not None:
                loss = loss + continual_loss
        if gradient_monitor is not None:
            gradient_metrics = agent_gradient_metrics(self.mac.agent, td_loss, weighted_pref_loss)

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        continual_stats = {}
        if continual is not None:
            continual_stats = continual.after_backward(self) or {}
            if continual_loss is not None:
                continual_stats["cl_regularization_loss"] = float(continual_loss.detach().item())
                td_value = float(td_loss.detach().item())
                continual_stats["cl_td_loss"] = td_value
                if td_value > 0.0:
                    continual_stats["cl_reg_td_loss_ratio"] = float(
                        continual_loss.detach().item()) / td_value
            continual_stats.update(continual.diagnostics(self))
            continual.latest_update_stats = dict(continual_stats)
            self.continual_last_stats = dict(continual_stats)
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        snapshot = self.a2_trace.before_step() if self.a2_trace is not None else None
        self.optimiser.step()
        if gradient_monitor is not None:
            gradient_monitor(gradient_metrics)
        if preference is not None:
            preference.record(td_loss, loss, pref_loss, t_env)
        if self.trhr is not None:
            self.trhr.observe(trhr_signs, transition_mask, batch, self.logger, t_env)
        if self.a2_trace is not None:
            self.a2_trace.observe(trhr_signs, transition_mask, batch, snapshot, t_env)

        if (episode_num - self.last_target_update_episode) / self.args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss", loss.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm, t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat("td_error_abs", (masked_td_error.abs().sum().item()/mask_elems), t_env)
            self.logger.log_stat("q_taken_mean", (chosen_action_qvals * mask).sum().item()/(mask_elems * n_agents), t_env)
            self.logger.log_stat("target_mean", (targets * mask).sum().item()/(mask_elems * n_agents), t_env)
            for name, value in (self.continual_last_stats or {}).items():
                if isinstance(value, (int, float)) and isfinite(float(value)):
                    self.logger.log_stat(name, float(value), t_env)
            self.log_stats_t = t_env

    def find(self, t_env):
        tau = 0.1
        beta = 3
        if hasattr(self.args, 'tau'):
            tau = self.args.tau
        if hasattr(self.args, 'beta'):
            beta = self.args.beta
        for name, item in self.neu_data.items():
            if len(item.shape) == 2:
                item = item.sum(dim=0) # agent,dim / dim
            avg = item.mean()
            self.neu_avg[name] = avg
            self.mask[name][item <= tau * avg] = 0
            self.mask[name][item > tau * avg] = 1
            self.mask[name][item > beta * avg] = 2
            # self.spilt[name][self.mask[name]==0] = 1      # dead is not overload

            value = item.tolist()
            value = [round(num, 2) for num in value]

            count_01 = th.count_nonzero(item <= tau * avg).item()

            print("dead_neural_%s" % (name), count_01, item.shape[0], t_env)
            print("neural_value_%s" % (name), value)
            # self.logger.log_stat("dead_neural_%s%d" % (name, number), (count / sum), t_env)

    def recycle(self):
        layers = list(self.mixer.named_modules()) + list(self.mac.agent.named_modules())
        exc = 0
        for i in range(len(layers) - 2):
            act_layer = layers[i + 2][1]

            if isinstance(act_layer, ActivateLayer):
                input_name, input_layer = layers[i]
                output_name, output_layer = layers[i + 3]
                layer_mask = self.mask[act_layer.name]
                weight = input_layer.weight.data.T.clone()
                bias = input_layer.bias.data.clone()

                input_layer.reset_parameters()
                # avg_weight = (th.matmul(weight, layer_mask)/th.count_nonzero(layer_mask)).reshape(-1, 1)
                # avg_bias = (th.matmul(bias, layer_mask) / th.count_nonzero(layer_mask))
                # # avg_weight = th.mean(weight, dim=1).reshape(-1, 1)
                # # avg_bias = th.mean(bias)

                input_layer.weight.data = th.where(layer_mask != exc, weight, input_layer.weight.data.T).T
                input_layer.bias.data = th.where(layer_mask != exc, bias, input_layer.bias.data)

                if isinstance(output_layer, Linear):
                    output_weight = output_layer.weight.data.T
                    output_weight[layer_mask == exc] = 0
                    # output_weight[layer_mask == 2] = 0
                    output_layer.weight.data = output_weight.T

                layers[i] = (input_name, input_layer)
                layers[i + 3] = (output_name, output_layer)

    def reborn(self):
        layers = list(self.mixer.named_modules())

        for i in range(len(layers) - 2):
            act_layer = layers[i + 2][1]

            if isinstance(act_layer, ActivateLayer):

                input_name, input_layer = layers[i]
                output_name, output_layer = layers[i + 3]

                layer_mask = self.mask[act_layer.name]
                weight = input_layer.weight.data.T.clone()
                bias = input_layer.bias.data.clone()

                input_layer.reset_parameters()
                input_layer.weight.data = th.where(layer_mask != 0, weight, input_layer.weight.data.T).T
                input_layer.bias.data = th.where(layer_mask != 0, bias, input_layer.bias.data)

                weight = input_layer.weight.data.T.clone()
                bias = input_layer.bias.data.clone()

                dorm = th.where((layer_mask == 0))[0]
                dorm = dorm[th.randperm(dorm.size(0))]
                dec = th.rand(dorm.size(0), device=self.args.device) * 0.5 + 0.3
                over = th.where((layer_mask == 2))[0]
                over = over[th.randperm(over.shape[0])]
                #
                over_set = [[] for i in range(over.shape[0])]
                for dorm_i in range(dorm.shape[0]):
                    over_can = [over_i for over_i in range(over.shape[0]) if len(over_set[over_i]) < 5]
                    if len(over_can) == 0:
                        continue
                    over_select = th.randperm(len(over_can))[0].item()
                    # if over_select == len(over_can):
                    #     continue
                    over_set[over_can[over_select]].append(dorm_i)
                #
                for over_i in range(over.shape[0]):
                    for dorm_i in over_set[over_i]:
                        weight[:, dorm[dorm_i]] = weight[:, over[over_i]] * dec[dorm_i]
                        bias[dorm[dorm_i]] = bias[over[over_i]] * dec[dorm_i]

                input_layer.weight.data = weight.T
                input_layer.bias.data = bias

                # input_layer.reset_parameters()
                if isinstance(output_layer, Linear):
                    output_weight = output_layer.weight.data.T
                    output_weight[layer_mask == 0] = 0
                    for over_i in range(over.shape[0]):
                        emb = output_weight.shape[1]
                        div = th.softmax(th.randn(len(over_set[over_i]) + 1, emb, device=self.args.device), dim=0)
                        for k, dorm_i in enumerate(over_set[over_i]):
                            output_weight[dorm[dorm_i]] = output_weight[over[over_i]] * div[k] / dec[dorm_i]

                        output_weight[over[over_i]] = output_weight[over[over_i]] * div[len(over_set[over_i])]

                    output_layer.weight.data = output_weight.T

                layers[i] = (input_name, input_layer)
                layers[i + 3] = (output_name, output_layer)

    def reset(self):
        layers = list(self.mixer.named_modules()) + list(self.mac.agent.named_modules())
        for i in range(len(layers)):
            mlp_name, mlp_layer = layers[i]
            if isinstance(mlp_layer, Linear):
                if i == len(layers)-1:
                    mlp_layer.reset_parameters()
                    continue

                next_layer = layers[i+1][1]
                if not isinstance(next_layer, ActivateLayer) and not isinstance(next_layer, GRU):
                    mlp_layer.reset_parameters()

    def _update_targets(self):
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()
        if self.mixer is not None:
            self.mixer.cuda(self.args.device)
            self.target_mixer.cuda(self.args.device)

    def save_models(self, path):
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))
        continual = getattr(self, "continual_method", None)
        if continual is not None:
            th.save(continual.state_dict(), "{}/continual_method.th".format(path))

    def load_models(self, path, *, require_continual=True):
        self.mac.load_models(path)
        # Not quite right but I don't want to save target networks
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage))
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        state = th.load("{}/opt.th".format(path), map_location="cpu")
        load_optimizer_state(self.optimiser, state, self.mac.agent)
        continual = getattr(self, "continual_method", None)
        if continual is not None:
            saved = "{}/continual_method.th".format(path)
            if os.path.isfile(saved):
                continual.load_state_dict(th.load(saved, map_location="cpu"))
            elif require_continual:
                raise FileNotFoundError(
                    "checkpoint has no continual method state but the run selects "
                    f"{continual.name}; refusing to restore only the network parameters")
