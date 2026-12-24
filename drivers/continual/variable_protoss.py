"""One SMACv2 ExactProtoss instance per real roster, sharing the sequence learner."""
import numpy as np

from hetero_environment import ExactProtoss
from smac_sequence_padding import PaddingSpec


class VariableProtoss(ExactProtoss):
    def __init__(self, task, sizes, architecture, **kwargs):
        super().__init__(**kwargs)
        self.set_task(task)
        self.architecture = architecture
        raw = self.wrapped.env
        self.n, self.e = raw.n_agents, raw.n_enemies
        self.spec = PaddingSpec(move_dim=raw.get_obs_move_feats_size(),
                                enemy_features=raw.get_obs_enemy_feats_size()[1],
                                ally_features=raw.get_obs_ally_feats_size()[1],
                                own_dim=raw.get_obs_own_feats_size(),
                                max_agents=sizes["max_agents"], max_enemies=sizes["max_enemies"])

    def get_obs(self):
        obs = self.wrapped.get_obs()
        if self.architecture == "pin":
            return obs
        if self.architecture == "padding":
            return [self.spec.pad_obs(row, agent_id=i, n_agents=self.n, n_enemies=self.e,
                                      enemy_rows=self.e, ally_rows=self.n-1, map_name=self.task)
                    for i, row in enumerate(obs)]
        # SMACv2 already encodes both sides as S,Z,C. Keep own absolute x,y.
        x = np.asarray(obs, dtype=np.float32)
        split = 4 + self.e * 9
        return np.concatenate((x[:, :4], x[:, -7:], x[:, split:-7], x[:, 4:split]), axis=1)

    def get_avail_actions(self):
        actions = self.wrapped.get_avail_actions()
        if self.architecture != "padding":
            return actions
        return self.spec.pad_avail_actions(actions, n_agents=self.n, n_actions=6+self.e)

    def get_obs_size(self):
        return self.wrapped.get_obs_size() if self.architecture != "padding" else self.spec.obs_dim

    def get_total_actions(self):
        return 6+self.e if self.architecture != "padding" else self.spec.n_actions

    def get_env_info(self):
        info = dict(n_agents=self.n, n_actions=self.get_total_actions(), obs_shape=self.get_obs_size(),
                    state_shape=self.wrapped.get_state_size(), episode_limit=self.episode_limit)
        blocks = dict(own=11, entity_width=9, order=["own", "allies", "enemies"]) if self.architecture != "padding" else self.spec.blocks()
        if self.architecture == "pin":
            blocks = dict(entity_width=9, order=["move", "enemies", "allies", "own"])
        layout = dict(info, map_name=self.task, n_enemies=self.e, attack_offset=6,
                      n_actions_task=6+self.e, architecture=self.architecture,
                      obs_blocks=blocks, unit_order=["stalker", "zealot", "colossus"])
        return dict(info, action_layout=layout)

    def last_episode_info(self):
        return dict(self.last_info)
