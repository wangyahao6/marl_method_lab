"""MACPro traditional-SMAC task metadata, episode limits and environment defaults.

The Marines/SZ sequences are borrowed task *designs* from
https://github.com/lilh76/MACPro (``main``, ``src/config/tasks/{marines,sz}.yaml``
and ``src/envs/smac/smac/env/starcraft2/maps/smac_maps.py``). This project does
not reproduce MACPro: it runs its own VDN64/IGPR method on those task switches.

Policy for environment parameters (2026-12-09):

* Existing project configurations win. For maps already registered in the
  vendored SMACv2 registry, the registered ``limit`` is used, so the task stays
  consistent with the rest of this repository (``8m_vs_9m`` = 120, ``3s5z`` =
  150, not MACPro's 70/100).
* The four maps that only MACPro ships (``13m``, ``4m``, ``2s1z_vs_3z``,
  ``2s2z_vs_4s``) take the MACPro registry limit, which is a plausible
  episode cap for the stock map.
* ``difficulty``, ``step_mul``, observation and reward settings come from the
  project's own ``src/config/envs/sc2.yaml``; the SMACv2-only switches are set
  to the original-SMAC behaviour (sight 9 / shoot 6, no capability noise, no
  generated teams). ``game_version`` stays 4.10, the version of the existing
  SC2 runtime; matching MACPro byte-for-byte is not a goal.
* The same table feeds VDN-FT and VDN-IGAPR, so both methods see identical
  maps, rosters and episode limits.

Map files are the repository's own copies; binary equality with MACPro is not
required.
"""

# ``limit`` is the episode limit consumed by ``StarCraft2Env.step``.
# ``limit_source`` records why that number was chosen.
MAP_INFO = {
    "5m_vs_6m": {"n_agents": 5, "n_enemies": 6, "limit": 70,
                 "limit_source": "vendored_smacv2", "a_race": "T", "b_race": "T",
                 "unit_type_bits": 0, "map_type": "marines"},
    "13m": {"n_agents": 13, "n_enemies": 13, "limit": 150,
            "limit_source": "macpro_registry", "a_race": "T", "b_race": "T",
            "unit_type_bits": 0, "map_type": "marines"},
    "4m": {"n_agents": 4, "n_enemies": 4, "limit": 70,
           "limit_source": "macpro_registry", "a_race": "T", "b_race": "T",
           "unit_type_bits": 0, "map_type": "marines"},
    "8m_vs_9m": {"n_agents": 8, "n_enemies": 9, "limit": 120,
                 "limit_source": "vendored_smacv2", "a_race": "T", "b_race": "T",
                 "unit_type_bits": 0, "map_type": "marines"},
    "2s1z_vs_3z": {"n_agents": 3, "n_enemies": 3, "limit": 100,
                   "limit_source": "macpro_registry", "a_race": "P", "b_race": "P",
                   "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "2s3z": {"n_agents": 5, "n_enemies": 5, "limit": 120,
             "limit_source": "vendored_smacv2", "a_race": "P", "b_race": "P",
             "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "3s5z": {"n_agents": 8, "n_enemies": 8, "limit": 150,
             "limit_source": "vendored_smacv2", "a_race": "P", "b_race": "P",
             "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "2s2z_vs_4s": {"n_agents": 4, "n_enemies": 4, "limit": 100,
                   "limit_source": "macpro_registry", "a_race": "P", "b_race": "P",
                   "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
}

# Expected unit composition, read off the map names (SMAC naming: ``s`` stalker,
# ``z`` zealot, ``m`` marine). ``macpro_env_check.py`` verifies the composition
# that the installed map file actually spawns and fails on a mismatch.
COMPOSITION = {
    "5m_vs_6m": {"ally": {"marine": 5}, "enemy": {"marine": 6}},
    "13m": {"ally": {"marine": 13}, "enemy": {"marine": 13}},
    "4m": {"ally": {"marine": 4}, "enemy": {"marine": 4}},
    "8m_vs_9m": {"ally": {"marine": 8}, "enemy": {"marine": 9}},
    "2s1z_vs_3z": {"ally": {"stalker": 2, "zealot": 1}, "enemy": {"zealot": 3}},
    "2s3z": {"ally": {"stalker": 2, "zealot": 3}, "enemy": {"stalker": 2, "zealot": 3}},
    "3s5z": {"ally": {"stalker": 3, "zealot": 5}, "enemy": {"stalker": 3, "zealot": 5}},
    "2s2z_vs_4s": {"ally": {"stalker": 2, "zealot": 2}, "enemy": {"stalker": 4}},
}
COMPOSITION_SOURCE = "map-name convention (SMAC naming); verified at runtime by scripts/macpro_env_check.py"

# ``train_tasks`` of the two MACPro task configurations, in file order.
SEQUENCES = {
    "marines": ("5m_vs_6m", "13m", "4m", "8m_vs_9m"),
    "sz": ("2s1z_vs_3z", "2s3z", "3s5z", "2s2z_vs_4s"),
}

# Project ``src/config/envs/sc2.yaml`` values plus the explicit value of the
# SMACv2 flags the original SMAC code does not expose. ``capability_config`` is
# empty: these are static maps, not generated teams.
SMAC_ENV_ARGS = {
    "step_mul": 8,
    "move_amount": 2,
    "difficulty": "7",
    "game_version": "4.10",
    "continuing_episode": False,
    "obs_all_health": True,
    "obs_own_health": True,
    "obs_last_action": False,
    "obs_pathing_grid": False,
    "obs_terrain_height": False,
    "obs_instead_of_state": False,
    "obs_timestep_number": False,
    "state_last_action": True,
    "state_timestep_number": False,
    "reward_sparse": False,
    "reward_only_positive": True,
    "reward_death_value": 10,
    "reward_win": 200,
    "reward_defeat": 0,
    "reward_negative_scale": 0.5,
    "reward_scale": True,
    "reward_scale_rate": 20,
    "heuristic_ai": False,
    "heuristic_rest": False,
    "debug": False,
    # Original SMAC behaviour: sight 9 / shoot 6, attack availability masked by
    # shoot range, no per-unit ranges and no cone of fire.
    "conic_fov": False,
    "use_unit_ranges": False,
    "min_attack_range": 2,
    "obs_own_pos": False,
    "prob_obs_enemy": 1.0,
    "action_mask": True,
    "replay_dir": "",
    "replay_prefix": "",
    # Static maps: no generated teams or capability noise.
    "capability_config": {},
}

# The keys the project's own SMAC env config already defines; a test checks
# SMAC_ENV_ARGS stays equal to src/config/envs/sc2.yaml on these.
PROJECT_SC2_KEYS = ("continuing_episode", "difficulty", "move_amount", "obs_all_health",
                    "obs_instead_of_state", "obs_last_action", "obs_own_health",
                    "obs_pathing_grid", "obs_terrain_height", "obs_timestep_number",
                    "reward_death_value", "reward_defeat", "reward_negative_scale",
                    "reward_only_positive", "reward_scale", "reward_scale_rate",
                    "reward_sparse", "reward_win", "state_last_action",
                    "state_timestep_number", "step_mul", "seed", "heuristic_ai",
                    "heuristic_rest", "debug", "replay_dir", "replay_prefix")

# Traditional SMAC action layout: 0 no-op, 1 stop, 2-5 move, 6+ enemy index.
N_ACTIONS_NO_ATTACK = 6


def map_info(name):
    try:
        return dict(MAP_INFO[name])
    except KeyError:
        raise ValueError(f"unknown MACPro map {name!r}; expected one of {sorted(MAP_INFO)}") from None


def composition(name):
    try:
        return {side: dict(units) for side, units in COMPOSITION[name].items()}
    except KeyError:
        raise ValueError(f"no expected composition for {name!r}") from None


def sequence(name):
    try:
        return SEQUENCES[name]
    except KeyError:
        raise ValueError(f"unknown MACPro task sequence {name!r}; expected one of {sorted(SEQUENCES)}") from None


def all_tasks():
    """Every task used by the two sequences, in declaration order, without repeats."""
    return list(dict.fromkeys(task for tasks in SEQUENCES.values() for task in tasks))


def parameter_row(task):
    """One row of the final environment-parameter table (for docs, logs and checks)."""
    info = map_info(task)
    return dict(task=task, n_agents=info["n_agents"], n_enemies=info["n_enemies"],
                episode_limit=info["limit"], limit_source=info["limit_source"],
                a_race=info["a_race"], b_race=info["b_race"],
                unit_type_bits=info["unit_type_bits"], map_type=info["map_type"],
                composition=composition(task), composition_source=COMPOSITION_SOURCE,
                game_version=SMAC_ENV_ARGS["game_version"],
                difficulty=SMAC_ENV_ARGS["difficulty"], step_mul=SMAC_ENV_ARGS["step_mul"])


def parameter_table(tasks=None):
    return [parameter_row(task) for task in (tasks if tasks is not None else all_tasks())]


def group_sizes(tasks):
    """Fixed group widths: the largest roster of the sequence, and its actions.

    Inside one experiment group the Agent input and output width stay fixed at
    these values; each task keeps its own real agent count.
    """
    infos = [map_info(task) for task in tasks]
    max_agents = max(info["n_agents"] for info in infos)
    max_enemies = max(info["n_enemies"] for info in infos)
    return dict(max_agents=max_agents, max_enemies=max_enemies,
                n_actions=N_ACTIONS_NO_ATTACK + max_enemies)


def check_group(tasks):
    """Validate that a task group can share one Agent input/output width."""
    if not tasks:
        raise ValueError("a MACPro experiment group needs at least one task")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"duplicate tasks in MACPro group: {tasks}")
    infos = [map_info(task) for task in tasks]
    signatures = {(info["a_race"], info["b_race"], info["unit_type_bits"], info["map_type"])
                  for info in infos}
    if len(signatures) != 1:
        raise ValueError(f"MACPro group mixes race/unit-type layouts: {sorted(signatures)}")
    sizes = group_sizes(tasks)
    for task, info in zip(tasks, infos):
        if info["n_agents"] > sizes["max_agents"] or info["n_enemies"] > sizes["max_enemies"]:
            raise ValueError(f"task {task} exceeds its group width")
    return sizes