"""Environment and variable-agent smoke checks for the MACPro suites (run on the SC2 host).

This script is read-only for the repository: it creates and closes StarCraft II
instances, reports a JSON summary, and never starts a training run.

    # Test 1/2: maps, rosters, episode limits, observation/action padding
    python scripts/macpro_env_check.py
    python scripts/macpro_env_check.py --suite marines

    # Test 3 (integration): real episodes and learner updates on two roster sizes
    python scripts/macpro_env_check.py --suite marines --smoke-updates 2

Exit code 0 means every check passed; failures are listed in ``failures``.
"""
import argparse
import copy
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/smacv2"))
sys.path.insert(0, str(ROOT / "drivers/continual"))
os.environ.setdefault("SC2PATH", str(ROOT / "runtime/SMACv2StarCraftII"))
os.environ.setdefault("MARL_PROTOCOL", str(ROOT / "configs/continual/macpro/marines.json"))

import numpy as np  # noqa: E402
import torch as th  # noqa: E402
import yaml  # noqa: E402

import macpro_maps  # noqa: E402
import macpro_protocol  # noqa: E402
from macpro_environment import MACProSMAC  # noqa: E402


def protocol_for(group):
    return macpro_protocol.validate(
        json.loads((ROOT / "configs/continual/macpro" / f"{group}.json").read_text()),
        "vdn_1ff", "baseline")


def env_args(protocol, task, seed):
    return dict(macpro_maps.SMAC_ENV_ARGS, map_name=task, seed=seed,
                max_agents=protocol["sizes"]["max_agents"],
                max_enemies=protocol["sizes"]["max_enemies"],
                episode_limit=macpro_maps.map_info(task)["limit"],
                game_version=protocol.get("sc2_game_version", "4.10"))


def check_environment(protocol, task, seed, report):
    env = MACProSMAC(**env_args(protocol, task, seed))
    try:
        info = env.get_env_info()
        layout = info["action_layout"]
        expected = macpro_maps.map_info(task)
        report["tasks"][task] = dict(info=info, layout=layout)
        assert info["n_agents"] == expected["n_agents"], "agent count"
        assert info["episode_limit"] == expected["limit"], "episode limit"
        assert layout["n_enemies"] == expected["n_enemies"], "enemy count"
        assert info["n_actions"] == protocol["sizes"]["n_actions"], "padded action width"
        env.reset()
        observations = env.get_obs()
        assert len(observations) == info["n_agents"], "observation count"
        assert all(observation.shape == (info["obs_shape"],) for observation in observations), "observation width"
        avail = env.get_avail_actions()
        assert avail.shape == (info["n_agents"], info["n_actions"]), "avail_actions shape"
        task_actions = macpro_maps.N_ACTIONS_NO_ATTACK + layout["n_enemies"]
        assert int(avail[:, task_actions:].sum()) == 0, "padded target actions are not masked"
        raw = env.env.get_avail_actions()
        for agent_id, row in enumerate(raw):
            assert np.array_equal(np.asarray(row, dtype=np.int32),
                                  avail[agent_id, :task_actions]), "raw and padded availability differ"
        # Attack index e must address the e-th enemy exactly as the environment does.
        for agent_id in range(env.env.n_agents):
            if env.env.get_unit_by_id(agent_id).health <= 0:
                continue
            for e_id, enemy in env.env.enemies.items():
                expected_legal = bool(env.env.get_can_shoot(agent_id, enemy) and enemy.health > 0)
                observed = bool(avail[agent_id, macpro_maps.N_ACTIONS_NO_ATTACK + e_id])
                assert observed == expected_legal, f"attack mask mismatch agent {agent_id} enemy {e_id}"
        rng = np.random.default_rng(seed)
        for _ in range(min(5, expected["limit"])):
            actions = [int(rng.choice(np.flatnonzero(avail[agent_id])))
                       for agent_id in range(info["n_agents"])]
            reward, done, _step_info = env.step(actions)
            assert isinstance(reward, (int, float, np.floating)), "step reward"
            if done:
                break
            avail = env.get_avail_actions()
        report.setdefault("env_checks", 0)
        report["env_checks"] += 1
    finally:
        env.close()


def compare_group(protocol, report):
    layouts = {task: report["tasks"][task]["layout"] for task in protocol["tasks"]}
    widths = {(value["obs_shape"], value["n_actions"]) for value in layouts.values()}
    assert len(widths) == 1, f"group widths differ: {widths}"
    blocks = {json.dumps(value["obs_blocks"], sort_keys=True) for value in layouts.values()}
    assert len(blocks) == 1, f"observation blocks differ: {blocks}"
    obs_shape, n_actions = widths.pop()
    report["group_width"] = dict(obs_shape=obs_shape, n_actions=n_actions)


def base_args(seed, protocol):
    values = {}
    for name in ("src/config/default.yaml", "src/config/algs/vdn_1ff.yaml"):
        values.update({key: value for key, value in yaml.safe_load((ROOT / name).read_text()).items()
                       if not isinstance(value, dict)})
    args = SimpleNamespace(**values)
    args.env, args.seed = "macpro_smac", seed
    args.use_cuda = th.cuda.is_available()
    args.device = "cuda:0" if args.use_cuda else "cpu"
    args.batch_size, args.buffer_size = 4, 16
    args.agent_id_dim = protocol["sizes"]["max_agents"]
    args.n_agents = protocol["sizes"]["max_agents"]
    args.n_actions = protocol["sizes"]["n_actions"]
    args.replay_on_switch = "ft"
    return args


def smoke_training(protocol, seed, updates):
    """Real episodes on the narrowest and widest task, then learner updates."""
    import train as base
    from common.records import write
    from common.runtime import episode_spec, td_sample
    from components.episode_buffer import ReplayBuffer

    base.environments["macpro_smac"] = MACProSMAC
    out = Path(os.environ.get("MACPRO_CHECK_DIR", ROOT / "runtime/macpro_env_check"))
    out.mkdir(parents=True, exist_ok=True)
    logger = base.Logger(logging.getLogger("macpro_env_check"))
    args = base_args(seed, protocol)
    args.local_results_path = str(out)
    tasks = list(dict.fromkeys([protocol["tasks"][0],
                                max(protocol["tasks"],
                                    key=lambda task: macpro_maps.map_info(task)["n_agents"])]))
    units = {}
    for task in tasks:
        task_args = copy.deepcopy(args)
        task_args.env_args = env_args(protocol, task, seed)
        runner = base.EpisodeRunner(task_args, logger)
        info = runner.get_env_info()
        layout = info.pop("action_layout")
        scheme, groups, preprocess = episode_spec(info)
        units[task] = dict(args=task_args, runner=runner, info=info, layout=layout,
                           scheme=scheme, groups=groups, preprocess=preprocess)
    first = units[tasks[0]]
    augmented = ReplayBuffer(first["scheme"], first["groups"], 1, 2,
                             preprocess=first["preprocess"]).scheme
    mac = base.controllers[args.mac](augmented, first["groups"], args)
    for unit in units.values():
        unit["runner"].setup(unit["scheme"], unit["groups"], unit["preprocess"], mac)
    learner = base.learners[args.learner](mac, augmented, logger, args)
    for network in (mac.agent, learner.target_mac.agent):
        for module in network.modules():
            module._forward_hooks.clear()
    if args.use_cuda:
        learner.cuda()
    report = {"episodes": {}, "updates": 0, "hidden_agents": []}
    buffers, t_env = {}, 0
    try:
        for task, unit in units.items():
            buffer = ReplayBuffer(unit["scheme"], unit["groups"], args.buffer_size,
                                  unit["info"]["episode_limit"] + 1,
                                  preprocess=unit["preprocess"], device="cpu")
            runner = unit["runner"]
            runner.t_env = t_env
            while buffer.episodes_in_buffer < args.batch_size:
                with th.no_grad():
                    batch = runner.run(test_mode=False)
                buffer.insert_episode_batch(batch)
                t_env = runner.t_env
            buffers[task] = buffer
            report["episodes"][task] = dict(episodes=buffer.episodes_in_buffer,
                                            n_agents=unit["info"]["n_agents"])
        for step in range(max(1, updates)):
            task = tasks[step % len(tasks)]
            sample = td_sample(buffers[task], args.batch_size, args.device)
            learner.train(sample, t_env, step)
            report["updates"] += 1
            report["hidden_agents"].append(int(mac.current_agents))
            del sample
        report["finite_model"] = all(bool(th.isfinite(value).all())
                                     for value in mac.agent.state_dict().values()
                                     if value.dtype.is_floating_point)
    finally:
        for unit in units.values():
            unit["runner"].close_env()
    write(out / "smoke.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", choices=sorted(macpro_maps.SEQUENCES),
                        help="task group to check (repeatable; default both)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--smoke-updates", type=int, default=0,
                        help="run this many real learner updates on the two extreme rosters")
    arguments = parser.parse_args()
    groups = arguments.suite or sorted(macpro_maps.SEQUENCES)
    results, failed = {}, False
    for group in groups:
        protocol = protocol_for(group)
        report = {"group": group, "tasks": {}, "failures": []}
        for task in protocol["tasks"]:
            try:
                check_environment(protocol, task, arguments.seed, report)
            except AssertionError as error:
                report["failures"].append(dict(task=task, error=str(error)))
        if not report["failures"]:
            try:
                compare_group(protocol, report)
            except AssertionError as error:
                report["failures"].append(dict(task="group", error=str(error)))
        if arguments.smoke_updates and not report["failures"]:
            try:
                report["smoke"] = smoke_training(protocol, arguments.seed, arguments.smoke_updates)
            except Exception as error:  # report, do not hide the failing stage
                report["failures"].append(dict(task="smoke", error=repr(error)))
        results[group] = report
        failed = failed or bool(report["failures"])
    print(json.dumps(results, indent=2, default=str))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()