"""Official MACPro traditional-SMAC task metadata and environment defaults.

Sources (read from the MACPro ``main`` release, not inferred):
  * https://github.com/lilh76/MACPro/src/config/tasks/marines.yaml
  * https://github.com/lilh76/MACPro/src/config/tasks/sz.yaml
  * https://github.com/lilh76/MACPro/src/envs/smac/smac/env/starcraft2/maps/smac_maps.py
  * https://github.com/lilh76/MACPro/src/config/envs/sc2.yaml

The vendored SMACv2 registry already ships ``5m_vs_6m``, ``8m_vs_9m``,
``2s3z`` and ``3s5z`` but keeps SMACv2 episode limits for two of them
(8m_vs_9m=120, 3s5z=150), and it has no entries for ``13m``, ``4m``,
``2s1z_vs_3z`` or ``2s2z_vs_4s``. The MACPro experiments must use the MACPro
value of every field, so the authoritative numbers live here; the environment
interface applies this table on top of the vendored env without rewriting
existing registry entries (old static-SMAC commands keep their behaviour).
"""

# Per-map values exactly as registered by MACPro. ``limit`` is the episode
# limit consumed by ``StarCraft2Env.step``.
MAP_INFO = {
    "5m_vs_6m": dict(n_agents=5, n_enemies=6, limit=70, a_race="T", b_race="T",
                     unit_type_bits=0, map_type="marines"),
    "13m": dict(n_agents=13, n_enemies=13, limit=150, a_race="T", b_race="T",
                unit_type_bits=0, map_type="marines"),
    "4m": dict(n_agents=4, n_enemies=4, limit=70, a_race="T", b_race="T",
               unit_type_bits=0, map_type="marines"),
    "8m_vs_9m": dict(n_agents=8, n_enemies=9, limit=70, a_race="T", b_race="T",
                     unit_type_bits=0, map_type="marines"),
    "2s1z_vs_3z": dict(n_agents=3, n_enemies=3, limit=100, a_race="P", b_race="P",
                       unit_type_bits=2, map_type="stalkers_and_zealots"),
    "2s3z": dict(n_agents=5, n_enemies=5, limit=120, a_race="P", b_race="P",
                 unit_type_bits=2, map_type="stalkers_and_zealots"),
    "3s5z": dict(n_agents=8, n_enemies=8, limit=100, a_race="P", b_race="P",
                 unit_type_bits=2, map_type="stalkers_and_zealots"),
    "2s2z_vs_4s": dict(n_agents=4, n_enemies=4, limit=100, a_race="P", b_race="P",
                       unit_type_bits=2, map_type="stalkers_and_zealots"),
}

# ``train_tasks`` of the two MACPro task configurations, in file order.
SEQUENCES = {
    "marines": ("5m_vs_6m", "13m", "4m", "8m_vs_9m"),
    "sz": ("2s1z_vs_3z", "2s3z", "3s5z", "2s2z_vs_4s"),
}

# MACPro ``src/config/envs/sc2.yaml`` plus the explicit value of the SMACv2
# flags that the original SMAC code does not expose. ``capability_config`` is
# deliberately empty: these are static maps, not generated teams.
SMAC_ENV_ARGS = dict(
    step_mul=8,
    move_amount=2,
    difficulty="7",
    game_version="4.10",
    continuing_episode=False,
    obs_all_health=True,
    obs_own_health=True,
    obs_last_action=False,
    obs_pathing_grid=False,
    obs_terrain_height=False,
    obs_instead_of_state=False,
    obs_timestep_number=False,
    state_last_action=True,
    state_timestep_number=False,
    reward_sparse=False,
    reward_only_positive=True,
    reward_death_value=10,
    reward_win=200,
    reward_defeat=0,
    reward_negative_scale=0.5,
    reward_scale=True,
    reward_scale_rate=20,
    heuristic_ai=False,
    heuristic_rest=False,
    debug=False,
    # Original SMAC behaviour: sight 9 / shoot 6, attack availability masked by
    # shoot range, no per-unit ranges and no cone of fire.
    conic_fov=False,
    use_unit_ranges=False,
    min_attack_range=2,
    obs_own_pos=False,
    prob_obs_enemy=1.0,
    action_mask=True,
    replay_dir="",
    replay_prefix="",
    capability_config={},
)

# Traditional SMAC action layout: 0 no-op, 1 stop, 2-5 move, 6+ enemy index.
N_ACTIONS_NO_ATTACK = 6


def map_info(name):
    try:
        return dict(MAP_INFO[name])
    except KeyError:
        raise ValueError(f"unknown MACPro map {name!r}; expected one of {sorted(MAP_INFO)}") from None


def sequence(name):
    try:
        return SEQUENCES[name]
    except KeyError:
        raise ValueError(f"unknown MACPro task sequence {name!r}; expected one of {sorted(SEQUENCES)}") from None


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