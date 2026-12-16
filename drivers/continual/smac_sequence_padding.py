"""Fixed-width observation/action padding for the SMACSequence task groups.

Pure layout arithmetic (no StarCraft II import) so it can be tested offline and
so the environment wrapper and its checks share one implementation.
"""
import numpy as np

import smac_sequence_maps


class PaddingSpec:
    """Fixed-width observation/action view shared by every task of a group."""

    def __init__(self, *, move_dim, enemy_features, ally_features, own_dim,
                 max_agents, max_enemies):
        self.move_dim = int(move_dim)
        self.enemy_features = int(enemy_features)
        self.ally_features = int(ally_features)
        self.own_dim = int(own_dim)
        self.max_agents = int(max_agents)
        self.max_enemies = int(max_enemies)
        self.obs_dim = (self.move_dim + self.max_enemies * self.enemy_features
                        + self.max_agents * self.ally_features + self.own_dim
                        + self.max_enemies + self.max_agents)
        self.n_actions = smac_sequence_maps.N_ACTIONS_NO_ATTACK + self.max_enemies

    def blocks(self):
        return dict(move=self.move_dim, enemy_features=self.enemy_features,
                    ally_features=self.ally_features, own=self.own_dim,
                    enemy_mask=self.max_enemies, ally_mask=self.max_agents)

    def check_task(self, *, map_name, move_dim, enemy_features, ally_features, own_dim,
                   enemy_rows, ally_rows, n_agents, n_enemies):
        """Every task in one group must keep the same per-entity feature width."""
        if (move_dim, enemy_features, ally_features, own_dim) != (
                self.move_dim, self.enemy_features, self.ally_features, self.own_dim):
            raise ValueError(
                f"{map_name}: observation blocks {(move_dim, enemy_features, ally_features, own_dim)} "
                f"differ from the group's {(self.move_dim, self.enemy_features, self.ally_features, self.own_dim)}")
        if enemy_rows != n_enemies:
            raise ValueError(f"{map_name}: enemy feature rows {enemy_rows} != {n_enemies}")
        if ally_rows != n_agents - 1:
            raise ValueError(f"{map_name}: ally feature rows {ally_rows} != {n_agents - 1}")
        if n_agents > self.max_agents or n_enemies > self.max_enemies:
            raise ValueError(f"{map_name}: roster {n_agents}v{n_enemies} exceeds the group width")

    def raw_dim(self, *, enemy_rows, ally_rows):
        return (self.move_dim + enemy_rows * self.enemy_features
                + ally_rows * self.ally_features + self.own_dim)

    def pad_obs(self, raw_obs, *, agent_id, n_agents, n_enemies, enemy_rows, ally_rows,
                map_name=""):
        raw_obs = np.asarray(raw_obs, dtype=np.float32)
        expected = self.raw_dim(enemy_rows=enemy_rows, ally_rows=ally_rows)
        if raw_obs.shape != (expected,):
            raise ValueError(f"{map_name}: expected raw observation {expected}, got {raw_obs.shape}")
        out = np.zeros(self.obs_dim, dtype=np.float32)
        raw_enemy = self.move_dim
        raw_ally = raw_enemy + enemy_rows * self.enemy_features
        raw_own = raw_ally + ally_rows * self.ally_features
        # Movement features are independent of the roster and keep their place.
        out[:self.move_dim] = raw_obs[:raw_enemy]
        enemy_start = self.move_dim
        out[enemy_start:enemy_start + enemy_rows * self.enemy_features] = raw_obs[raw_enemy:raw_ally]
        ally_start = enemy_start + self.max_enemies * self.enemy_features
        # Raw ally rows are compact (self excluded) in ascending agent-id order;
        # place each row at its own agent-id slot so the meaning of a slot is
        # stable across tasks. The observer's slot and padded slots stay zero.
        owners = [index for index in range(n_agents) if index != agent_id]
        for row, owner in enumerate(owners):
            out[ally_start + owner * self.ally_features:
                ally_start + (owner + 1) * self.ally_features] = \
                raw_obs[raw_ally + row * self.ally_features:
                        raw_ally + (row + 1) * self.ally_features]
        own_start = ally_start + self.max_agents * self.ally_features
        out[own_start:own_start + self.own_dim] = raw_obs[raw_own:raw_own + self.own_dim]
        enemy_mask = own_start + self.own_dim
        out[enemy_mask:enemy_mask + n_enemies] = 1.0
        ally_mask = enemy_mask + self.max_enemies
        out[ally_mask:ally_mask + n_agents] = 1.0
        return out

    def pad_avail_actions(self, raw, *, n_agents, n_actions, map_name=""):
        if n_actions > self.n_actions:
            raise ValueError(f"{map_name}: task action width {n_actions} exceeds the group width {self.n_actions}")
        if len(raw) != n_agents:
            raise ValueError(f"{map_name}: expected {n_agents} action rows, got {len(raw)}")
        actions = np.zeros((n_agents, self.n_actions), dtype=np.int32)
        for agent_id, row in enumerate(raw):
            if len(row) != n_actions:
                raise ValueError(f"{map_name}: avail_actions width {len(row)} != {n_actions}")
            actions[agent_id, :n_actions] = np.asarray(row, dtype=np.int32)
        return actions
