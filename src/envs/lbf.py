"""Fixed-task Level-Based Foraging adapted from COMAD's MIT-licensed LBF."""

from collections import Counter
from enum import IntEnum

import numpy as np

from .multiagentenv import MultiAgentEnv


class Action(IntEnum):
    NOOP = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5


MOVE = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.WEST: (0, -1),
    Action.EAST: (0, 1),
}
FOOD_POSITIONS = {
    "bottom": (4, 2),
    "bottomleft": (4, 0),
    "bottomright": (4, 4),
    "right": (2, 4),
    "topright": (0, 4),
}
SPAWN_CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))


class LBF(MultiAgentEnv):
    """Two agents with full-map sight, one cooperative food, and vector observations."""

    field_size = (5, 5)
    n_agents = 2
    max_food = 1
    max_player_level = 3
    sight = 5
    force_coop = True
    episode_limit = 50

    def __init__(self, task="bottom", seed=None):
        self.set_task(task)
        self.seed(seed)

    def set_task(self, task):
        # The change takes effect at the next reset.
        self.food_position = FOOD_POSITIONS[task]

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)

    level_stop = max_player_level + 1

    def reset(self):
        cells = self.rng.choice(len(SPAWN_CELLS), size=self.n_agents, replace=False)
        self.positions = [SPAWN_CELLS[cell] for cell in cells]
        self.levels = self.rng.integers(1, self.level_stop, size=self.n_agents).tolist()
        self.food = self.food_position
        self.food_level = sum(self.levels)
        self.steps = 0
        self.agent_rewards = (0.0, 0.0)
        return self.get_obs(), self.get_state()

    def _adjacent_to_food(self, position):
        if self.food is None:
            return False
        row, col = position
        return abs(row - self.food[0]) + abs(col - self.food[1]) == 1

    def _legal_actions(self, agent_id):
        row, col = self.positions[agent_id]
        avail = [1] * len(Action)
        for action, (dr, dc) in MOVE.items():
            dest = (row + dr, col + dc)
            avail[action] = int(
                0 <= dest[0] < self.field_size[0] and 0 <= dest[1] < self.field_size[1]
                and dest != self.food
            )
        avail[Action.LOAD] = int(self._adjacent_to_food((row, col)))
        return avail

    def get_avail_agent_actions(self, agent_id):
        return self._legal_actions(agent_id)

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(agent_id) for agent_id in range(self.n_agents)]

    def step(self, actions):
        if len(actions) != self.n_agents:
            raise ValueError("LBF requires one action per agent")
        chosen = [Action(int(action)) for action in actions]
        chosen = [
            action if mask[action] else Action.NOOP
            for action, mask in zip(chosen, map(self._legal_actions, range(self.n_agents)))
        ]
        destinations = []
        for (row, col), action in zip(self.positions, chosen):
            dr, dc = MOVE.get(action, (0, 0))
            destinations.append((row + dr, col + dc))
        # Resolve simultaneously. Swaps are legal, while any shared destination blocks its claimants.
        arrivals = Counter(destinations)
        self.positions = [
            dest if arrivals[dest] == 1 else origin
            for origin, dest in zip(self.positions, destinations)
        ]

        loaders = self._loaders(chosen)
        load_level = sum(self.levels[i] for i in loaders)
        success = self.food is not None and load_level >= self.food_level
        if success:
            # Original normalized reward: (level * food_level) / (load_level * total_spawned).
            self.agent_rewards = tuple(level / load_level for level in self.levels)
            self.food = None
        else:
            self.agent_rewards = (0.0, 0.0)

        self.steps += 1
        timeout = self.steps >= self.episode_limit and not success
        # Match upstream MACPro/Gymma: timeouts terminate without bootstrapping
        # so failed sparse-reward episodes anchor Q_tot to 0 instead of inverting reward.
        return sum(self.agent_rewards), success or timeout, {
            "success": success,
            "timeout": timeout,
        }

    def _loaders(self, chosen):
        return [i for i, action in enumerate(chosen) if action == Action.LOAD]

    def _features(self, agent_order):
        food = (-1, -1, 0) if self.food is None else (*self.food, self.food_level)
        players = [(*self.positions[i], self.levels[i]) for i in agent_order]
        return np.asarray([food, *players], dtype=np.float32).reshape(-1)

    def get_obs_agent(self, agent_id):
        return self._features((agent_id, 1 - agent_id))

    def get_obs(self):
        return [self.get_obs_agent(i) for i in range(self.n_agents)]

    def get_state(self):
        return self._features(range(self.n_agents))

    def get_obs_size(self):
        return 3 * (self.max_food + self.n_agents)

    def get_state_size(self):
        return self.get_obs_size()

    def get_total_actions(self):
        return len(Action)

    def close(self):
        pass


class MACProLBF(LBF):
    """MACPro 950b7a25 gymma LBF: invalid moves wait, adjacent agents load automatically."""

    episode_limit = 25
    level_stop = 3  # exclusive

    def get_total_actions(self):
        return 5

    def get_avail_agent_actions(self, agent_id):
        return [1] * self.get_total_actions()

    def _legal_actions(self, agent_id):
        return super()._legal_actions(agent_id)[:5]

    def _loaders(self, chosen):
        return [i for i, pos in enumerate(self.positions) if self._adjacent_to_food(pos)]

    def get_obs_agent(self, agent_id):
        return np.append(super().get_obs_agent(agent_id), np.float32(self.agent_rewards[agent_id]))

    def get_state(self):
        state = super().get_state()
        if self.food is None:
            state[:3] = 0
        return np.append(state, np.float32(sum(self.agent_rewards)))

    def get_obs_size(self):
        return super().get_obs_size() + 1
