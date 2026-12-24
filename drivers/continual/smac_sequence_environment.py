"""Original SMAC with padded or entity observations and legal action masks."""
import smac_entities
import smac_sequence_maps
import sc2_runtime
from smac_sequence_padding import PaddingSpec
from smac.env import StarCraft2Env
from smac.env.starcraft2.maps import smac_maps


def register_extra_maps():
    # Registration is process-local. Keep every built-in SMAC definition intact.
    for name, info in smac_sequence_maps.MAP_INFO.items():
        if name in smac_maps.map_param_registry or info["limit_source"] != "local_extension":
            continue
        smac_maps.map_param_registry[name] = {k: v for k, v in info.items() if k != "limit_source"}
        setattr(smac_maps, name, type(name, (smac_maps.SMACMap,), {"filename": name}))


register_extra_maps()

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
        "run python scripts/install_smac_sequence_maps.py --apply on this host "
        f"(SC2PATH={sc2_runtime.resolve_sc2path(sc2path)})")


class SequenceSMAC:
    """One SMAC map with real rosters and an optional fixed-width interface."""

    def __init__(self, **kwargs):
        self.architecture = kwargs.pop("architecture", "padding")
        self.pia = self.architecture == "pia"
        self.entity_state = kwargs.pop("entity_state", False)
        unknown = set(kwargs) - set(smac_sequence_maps.SMAC_ENV_ARGS) - set(CONTROL_KEYS)
        if unknown:
            raise ValueError(f"unknown SMACSequence environment arguments: {sorted(unknown)}")
        self.map_name = kwargs["map_name"]
        _check_map_file(self.map_name)
        info = smac_sequence_maps.map_info(self.map_name)
        max_agents = int(kwargs.pop("max_agents"))
        max_enemies = int(kwargs.pop("max_enemies"))
        kwargs.pop("episode_limit", None)
        kwargs.pop("map_name")
        settings = dict(smac_sequence_maps.SMAC_ENV_ARGS)
        settings.update(kwargs)
        settings["map_name"] = self.map_name
        settings["obs_last_action"] = False
        settings["obs_timestep_number"] = False
        self.env = StarCraft2Env(**settings)
        self.episode_limit = self.env.episode_limit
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
        self.n_actions = smac_sequence_maps.N_ACTIONS_NO_ATTACK + self.env.n_enemies
        self.max_actions = self.spec.n_actions
        if self.pia:
            self.obs_dim = 9 * (self.env.n_agents + self.env.n_enemies)
            self.max_actions = self.n_actions

        if self.architecture == "pin":
            self.obs_dim = self.env.get_obs_size()
            self.max_actions = self.n_actions

    # -- construction checks ------------------------------------------------
    def _validate_roster(self, info):
        raw = self.env
        if raw.n_agents != info["n_agents"] or raw.n_enemies != info["n_enemies"]:
            raise ValueError(
                f"{self.map_name}: registry expects {info['n_agents']}v{info['n_enemies']} "
                f"but the environment launched {raw.n_agents}v{raw.n_enemies}")
        if raw.n_actions_no_attack != smac_sequence_maps.N_ACTIONS_NO_ATTACK:
            raise ValueError(f"{self.map_name}: unexpected non-attack action count {raw.n_actions_no_attack}")
        if raw.n_actions != smac_sequence_maps.N_ACTIONS_NO_ATTACK + raw.n_enemies:
            raise ValueError(f"{self.map_name}: action count {raw.n_actions} does not match the SMAC layout")
        if raw.obs_last_action or raw.obs_timestep_number:
            raise ValueError("SMACSequence maps require obs_last_action=False and obs_timestep_number=False")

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
        if self.architecture == "pin":
            return self.env.get_obs()
        if self.pia:
            return smac_entities.observations(self.env.get_obs(), self.env.n_agents,
                                              self.env.n_enemies, self.env.unit_type_bits != 0)
        return [self._pad_obs(obs, agent_id)
                for agent_id, obs in enumerate(self.env.get_obs())]

    def get_avail_actions(self):
        if self.architecture in ("pia", "pin"):
            return self.env.get_avail_actions()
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
        if self.entity_state:
            return smac_entities.global_state(self.env.get_state_dict())
        return self.env.get_state()

    def get_state_size(self):
        if self.entity_state:
            n, e = self.env.n_agents, self.env.n_enemies
            return 8*n + 7*e + n*(6+e)
        return self.env.get_state_size()

    def get_obs_size(self):
        return self.obs_dim

    def get_total_actions(self):
        return self.max_actions

    def get_env_info(self):
        return dict(n_agents=self.env.n_agents,
                    n_actions=self.max_actions,
                    obs_shape=self.obs_dim,
                    state_shape=self.get_state_size(),
                    episode_limit=self.episode_limit,
                    episode_limit_source=smac_sequence_maps.map_info(self.map_name)["limit_source"],
                    map_file=str(sc2_runtime.map_path(self.map_name)),
                    action_layout=self.layout())

    def layout(self):
        blocks = (dict(entity_width=9, order=["own", "allies", "enemies"])
                  if self.pia else self.spec.blocks())
        if self.architecture == "pin":
            blocks = dict(entity_width=self.nf_en, order=["move", "enemies", "allies", "own"])
        return dict(map_name=self.map_name, architecture=self.architecture,
                    n_agents=self.env.n_agents, n_enemies=self.env.n_enemies,
                    max_agents=self.max_agents, max_enemies=self.max_enemies,
                    n_actions_task=self.n_actions, n_actions=self.max_actions,
                    attack_offset=smac_sequence_maps.N_ACTIONS_NO_ATTACK,
                    obs_shape=self.obs_dim, raw_obs_shape=int(self.env.get_obs_size()),
                    obs_blocks=dict(blocks, **{
                        "enemy_rows": self.enemy_rows, "ally_rows": self.ally_rows}),
                    state_shape=self.get_state_size(),
                    episode_limit=self.episode_limit,
                    episode_limit_source=smac_sequence_maps.map_info(self.map_name)["limit_source"],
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
