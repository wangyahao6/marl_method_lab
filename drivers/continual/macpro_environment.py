"""Traditional SMAC maps with fixed-width observations and actions.

The MACPro Marines/SZ sequences switch between maps whose ally/enemy counts,
local observation width and action count all change. This interface keeps one
real ``StarCraft2Env`` per task (``map_name`` lookup, no ExactProtoss
simulation) and exposes a fixed-width view inside one experiment group:

* observations keep the raw block order ``[move][enemy][ally][own]``; enemy and
  ally entity blocks are padded to the group maximum per entity, so no block
  can shift. Ally rows are placed at their global agent-id slot, the observing
  agent's own slot stays zero and padded slots stay zero. Two validity masks
  (enemy slots, ally slots) are appended after the raw feature blocks.
* actions keep the SMAC layout ``[0 no-op, 1 stop, 2-5 move, 6+e attack]`` and
  are padded to ``6 + max_enemies``. Positions with no target in the current
  map stay zero in ``avail_actions`` and are never legal.
* ``episode_limit`` comes from the MACPro table (see ``macpro_maps``), which
  differs from the vendored SMACv2 values for two maps.

The raw environment blocks are read from the env itself
(``get_obs_move_feats_size`` / ``get_obs_enemy_feats_size`` /
``get_obs_ally_feats_size`` / ``get_obs_own_feats_size``), not hard-coded, so
any race/unit-type combination is handled from the real layout.
"""
import macpro_maps
import sc2_runtime
from macpro_padding import PaddingSpec
from smacv2.env.starcraft2.starcraft2 import StarCraft2Env

CONTROL_KEYS = ("map_name", "seed", "max_agents", "max_enemies", "episode_limit")


def _check_map_file(map_name, sc2path=None):
    """pysc2 reads traditional SMAC maps from the resolved SC2 Maps/SMAC_Maps.

    The path comes from ``sc2_runtime``, the same resolver used by the install
    and check scripts, and no environment is created when the file is absent.
    """
    candidate = sc2_runtime.map_path(map_name, sc2path)
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"{map_name}.SC2Map is not installed at {candidate}; "
        "run python scripts/install_macpro_maps.py --apply on this host "
        f"(SC2PATH={sc2_runtime.resolve_sc2path(sc2path)})")


class TraditionalMACProEnv(StarCraft2Env):
    def _kill_all_units(self):
        # Static map triggers can spawn the next roster on the very next
        # observation. Advance once as in traditional SMAC, then let the
        # normal reset path observe and initialize the newly spawned units.
        units = [unit.tag for unit in (*self.agents.values(), *self.enemies.values())
                 if unit.health > 0]
        self._kill_units(units)
        self._controller.step(2)

    def _init_ally_unit_types(self, min_unit_type):
        super()._init_ally_unit_types(min_unit_type)
        if self.map_type == "marines":
            # Static maps spawn the Marine registered at min_unit_type.
            self.marine_id = min_unit_type
            self.ally_unit_map["marine"] = min_unit_type

    def get_unit_type_id(self, unit, ally):
        if ally and self.map_type == "stalkers_and_zealots":
            # Static ally maps use custom IDs. Enemy slots retain SMAC's
            # standard Zealot (73), Stalker (74) encoding.
            return {self.stalker_id: 0, self.zealot_id: 1}[unit.unit_type]
        return super().get_unit_type_id(unit, ally)


class MACProSMAC:
    """One traditional SMAC map, padded to its group's maximum roster width."""

    def __init__(self, **kwargs):
        unknown = set(kwargs) - set(macpro_maps.SMAC_ENV_ARGS) - set(CONTROL_KEYS)
        if unknown:
            raise ValueError(f"unknown MACPro environment arguments: {sorted(unknown)}")
        self.map_name = kwargs["map_name"]
        _check_map_file(self.map_name)
        info = macpro_maps.map_info(self.map_name)
        max_agents = int(kwargs.pop("max_agents"))
        max_enemies = int(kwargs.pop("max_enemies"))
        self.episode_limit = int(kwargs.pop("episode_limit", info["limit"]))
        kwargs.pop("map_name")
        settings = dict(macpro_maps.SMAC_ENV_ARGS)
        settings.update(kwargs)
        settings["map_name"] = self.map_name
        settings["capability_config"] = {}
        settings["obs_last_action"] = False
        settings["obs_timestep_number"] = False
        self.env = TraditionalMACProEnv(**settings)
        # MACPro limits are applied on top of the vendored map parameters.
        self.env.episode_limit = self.episode_limit
        self.last_info = {}
        self._validate_roster(info)
        self._read_blocks()
        self.spec = PaddingSpec(move_dim=self.move_dim, enemy_features=self.nf_en,
                                ally_features=self.nf_al, own_dim=self.own_dim,
                                max_agents=max_agents, max_enemies=max_enemies)
        self.spec.check_task(map_name=self.map_name, move_dim=self.move_dim,
                             enemy_features=self.nf_en, ally_features=self.nf_al,
                             own_dim=self.own_dim, enemy_rows=self.enemy_rows,
                             ally_rows=self.ally_rows, n_agents=self.env.n_agents,
                             n_enemies=self.env.n_enemies)
        self.max_agents = max_agents
        self.max_enemies = max_enemies
        self.obs_dim = self.spec.obs_dim
        self.n_actions = macpro_maps.N_ACTIONS_NO_ATTACK + self.env.n_enemies
        self.max_actions = self.spec.n_actions

    # -- construction checks ------------------------------------------------
    def _validate_roster(self, info):
        raw = self.env
        if raw.n_agents != info["n_agents"] or raw.n_enemies != info["n_enemies"]:
            raise ValueError(
                f"{self.map_name}: registry expects {info['n_agents']}v{info['n_enemies']} "
                f"but the environment launched {raw.n_agents}v{raw.n_enemies}")
        if raw.n_actions_no_attack != macpro_maps.N_ACTIONS_NO_ATTACK:
            raise ValueError(f"{self.map_name}: unexpected non-attack action count {raw.n_actions_no_attack}")
        if raw.n_actions != macpro_maps.N_ACTIONS_NO_ATTACK + raw.n_enemies:
            raise ValueError(f"{self.map_name}: action count {raw.n_actions} does not match the SMAC layout")
        if raw.obs_last_action or raw.obs_timestep_number:
            raise ValueError("MACPro maps require obs_last_action=False and obs_timestep_number=False")
        if raw.replace_teammates or raw.stochastic_attack or raw.stochastic_health:
            raise ValueError("MACPro maps require an empty capability_config (no generated teams or capability noise)")

    def _read_blocks(self):
        raw = self.env
        self.move_dim = int(raw.get_obs_move_feats_size())
        enemy_rows, self.nf_en = raw.get_obs_enemy_feats_size()
        ally_rows, self.nf_al = raw.get_obs_ally_feats_size()
        self.own_dim = int(raw.get_obs_own_feats_size())
        self.enemy_rows = int(enemy_rows)
        self.ally_rows = int(ally_rows)
        raw_obs_dim = int(raw.get_obs_size())
        covered = (self.move_dim + self.enemy_rows * self.nf_en
                   + self.ally_rows * self.nf_al + self.own_dim)
        if covered != raw_obs_dim:
            raise ValueError(f"{self.map_name}: observation blocks ({covered}) do not cover "
                             f"the raw observation ({raw_obs_dim})")

    # -- fixed-width views ---------------------------------------------------
    def _pad_obs(self, raw_obs, agent_id):
        return self.spec.pad_obs(raw_obs, agent_id=agent_id, n_agents=self.env.n_agents,
                                 n_enemies=self.env.n_enemies, enemy_rows=self.enemy_rows,
                                 ally_rows=self.ally_rows, map_name=self.map_name)

    def get_obs(self):
        return [self._pad_obs(obs, agent_id)
                for agent_id, obs in enumerate(self.env.get_obs())]

    def get_avail_actions(self):
        return self.spec.pad_avail_actions(self.env.get_avail_actions(),
                                           n_agents=self.env.n_agents,
                                           n_actions=self.n_actions, map_name=self.map_name)

    # -- environment API -----------------------------------------------------
    def reset(self):
        self.last_info = {}
        return self.env.reset()

    def step(self, actions):
        if len(actions) != self.env.n_agents:
            raise ValueError(f"{self.map_name}: expected {self.env.n_agents} actions, got {len(actions)}")
        task_actions = [int(action) for action in actions]
        invalid = [action for action in task_actions if action < 0 or action >= self.n_actions]
        if invalid:
            raise ValueError(
                f"{self.map_name}: agent action outside [0, {self.n_actions}): {invalid}; "
                "padded target actions must stay masked")
        reward, done, info = self.env.step(task_actions)
        self.last_info = info
        return reward, done, info

    def get_state(self):
        return self.env.get_state()

    def get_state_size(self):
        return self.env.get_state_size()

    def get_obs_size(self):
        return self.obs_dim

    def get_total_actions(self):
        return self.max_actions

    def get_env_info(self):
        return dict(n_agents=self.env.n_agents,
                    n_actions=self.max_actions,
                    obs_shape=self.obs_dim,
                    state_shape=self.env.get_state_size(),
                    episode_limit=self.episode_limit,
                    episode_limit_source=macpro_maps.map_info(self.map_name)["limit_source"],
                    map_file=str(sc2_runtime.map_path(self.map_name)),
                    action_layout=self.layout())

    def layout(self):
        return dict(map_name=self.map_name,
                    n_agents=self.env.n_agents, n_enemies=self.env.n_enemies,
                    max_agents=self.max_agents, max_enemies=self.max_enemies,
                    n_actions_task=self.n_actions, n_actions=self.max_actions,
                    attack_offset=macpro_maps.N_ACTIONS_NO_ATTACK,
                    obs_shape=self.obs_dim, raw_obs_shape=int(self.env.get_obs_size()),
                    obs_blocks=dict(self.spec.blocks(), **{
                        "enemy_rows": self.enemy_rows, "ally_rows": self.ally_rows}),
                    state_shape=self.env.get_state_size(),
                    episode_limit=self.episode_limit,
                    episode_limit_source=macpro_maps.map_info(self.map_name)["limit_source"],
                    map_file=str(sc2_runtime.map_path(self.map_name)),
                    map_type=self.env.map_type, unit_type_bits=self.env.unit_type_bits,
                    a_race=self.env._agent_race, b_race=self.env._bot_race)

    def last_episode_info(self):
        return dict(self.last_info)

    def set_task(self, map_name):
        """Compatibility shim: each instance is already bound to one map."""
        if map_name != self.map_name:
            raise ValueError(f"environment for {self.map_name} cannot switch to {map_name}")

    def save_replay(self):
        return self.env.save_replay()

    def get_stats(self):
        return self.env.get_stats()

    def close(self):
        return self.env.close()