"""Short real StarCraft II + IGAPR smoke test for the SMACSequence suites.

Runs on the SC2 host and exercises the *real* environment and training path
(there is no fake environment here) for the two task switches the SMACSequence design
needs:

    marines: 5m_vs_6m (5 agents) -> 13m (13 agents)
    sz:      2s1z_vs_3z (3 agents) -> 3s5z (8 agents)

Checks performed
1. both task switches load, reset and step on the real maps;
2. an on-policy episode batch is stored per task and each task keeps its own
   replay buffer; switching back reuses that task's buffer;
3. a historical task pool is written and read back (task, layout, old Q);
4. IGAPR samples that history and computes a historical preference loss;
5. one learner update contains the IGAPR loss and changes parameters;
6. per-task agent counts are the map rosters (5/13 and 3/8).

This is not a training run: it plays a handful of episodes and performs a few
learner updates. It needs the four SMACSequence map files installed (see
scripts/install_smac_sequence_maps.py) and prints the resolved SC2PATH.

    python scripts/smac_sequence_smoke.py
    python scripts/smac_sequence_smoke.py --suite marines --episodes 2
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

# ``drivers/continual/train.py`` reads MARL_PROTOCOL at import time; the smoke
# builds its own protocol objects, so a valid file only satisfies that import.
os.environ.setdefault("MARL_PROTOCOL", str(ROOT / "configs/continual/smac_sequence/marines.json"))

import numpy as np  # noqa: E402
import torch as th  # noqa: E402

import smac_sequence_maps  # noqa: E402
import smac_sequence_protocol  # noqa: E402
import smac_sequence_train  # noqa: E402
import sc2_runtime  # noqa: E402
import train as base  # noqa: E402
from components.task_replay import start_replay_task  # noqa: E402
from common.runtime import td_sample  # noqa: E402
from drivers.continual.memory import History, PreferenceHistory  # noqa: E402
from drivers.continual.memory.episodes import pack_episode  # noqa: E402
from learners.ranking_preference import RankingPreference  # noqa: E402
from smac_sequence_environment import SequenceSMAC  # noqa: E402

# The switch pairs required by the SMACSequence task design: narrow -> wide roster.
SWITCHES = {
    "marines": ("5m_vs_6m", "13m"),
    "sz": ("2s1z_vs_3z", "3s5z"),
}


def smoke_protocol(group, seed):
    """The group's real protocol restricted to the two switch tasks."""
    protocol = smac_sequence_protocol.validate(
        json.loads((ROOT / "configs/continual/smac_sequence" / f"{group}.json").read_text()),
        "vdn_1ff", "topk_preference")
    tasks = list(SWITCHES[group])
    stages = [dict(task=task, steps=protocol["stages"][0]["steps"]) for task in tasks]
    sizes = smac_sequence_maps.check_group(tasks)
    return dict(protocol, group=group, tasks=tasks, stages=stages, sizes=sizes, seed=seed)


def smoke_args(protocol, seed, out):
    """Small real-environment settings: few episodes, CPU learner."""
    args = smac_sequence_train.apply_protocol_args(
        SimpleNamespace(**smac_sequence_train.config(protocol, seed, out)), protocol)
    args.batch_size = 2
    args.buffer_size = 8
    args.use_cuda = False
    args.device = "cpu"
    return args


class Smoke:
    def __init__(self, group, seed, episodes, history_attempts, out_dir):
        self.group = group
        self.seed = seed
        self.episodes = episodes
        self.history_attempts = history_attempts
        self.out_dir = Path(out_dir)
        self.report = dict(group=group, checks={}, failures=[])

    def run(self):
        protocol = smoke_protocol(self.group, self.seed)
        n1, n2 = SWITCHES[self.group]
        expected = {n1: smac_sequence_maps.map_info(n1)["n_agents"],
                    n2: smac_sequence_maps.map_info(n2)["n_agents"]}
        output = self.out_dir / self.group
        output.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        runtime = smac_sequence_train.runtime_report(protocol)
        self.report.update(sc2path=runtime["sc2path"], maps_dir=runtime["maps_dir"],
                           parameters=runtime["parameters"], output=str(output))
        if runtime["missing"]:
            raise RuntimeError(f"missing map files: {runtime['missing']}; run "
                               "python scripts/install_smac_sequence_maps.py --apply")
        logger = base.Logger(logging.getLogger(f"smac_sequence_smoke_{self.group}"))
        args = smoke_args(protocol, self.seed, output)
        base.environments["smac_sequence"] = SequenceSMAC
        units, mac, learner = smac_sequence_train.setup_training(args, protocol, logger)
        try:
            counts = {task: unit["info"]["n_agents"] for task, unit in units.items()}
            self.check("rosters", counts == expected, dict(expected=expected, observed=counts))
            self.check_switch(protocol, args, units, mac, learner, output)
        finally:
            for unit in units.values():
                unit["runner"].close_env()
        return self.report

    def check(self, name, condition, detail):
        self.report["checks"][name] = dict(ok=bool(condition), **detail)
        if not condition:
            self.report["failures"].append(dict(check=name, detail=detail))

    def collect_history(self, protocol, args, unit, mac):
        """Real rollouts of the first task, stored with the Q values of that task."""
        task = unit["layout"]["map_name"]
        runner = unit["runner"]
        runner.t_env = 0
        q_steps = []

        def capture_q(_agent, _inputs, output):
            q, _hidden = output
            q_steps.append(q.detach().to(dtype=th.float32))

        hook = mac.agent.register_forward_hook(capture_q)
        episodes, outcomes = [], []
        buffer = smac_sequence_train.make_task_buffer(args, unit)
        try:
            for index in range(self.history_attempts):
                q_steps.clear()
                batch = runner.run(test_mode=True)
                episode = pack_episode(batch, runner.t, seed=self.seed + index, index=index,
                                       won=bool(runner.last_episode_info.get("battle_won", False)),
                                       smoke_only=True)
                old_q = th.stack(q_steps)
                if old_q.shape != episode["data"]["avail_actions"].shape:
                    raise AssertionError(
                        f"collected Q shape {tuple(old_q.shape)} != avail_actions "
                        f"{tuple(episode['data']['avail_actions'].shape)}")
                episode["data"]["old_q_values"] = old_q
                episodes.append(episode)
                outcomes.append(bool(episode.get("won")))
                buffer.insert_episode_batch(batch)
        finally:
            hook.remove()
        pool = dict(task=task, phase=0, layout=unit["layout"],
                    reference_checkpoint="smoke", episodes=episodes, smoke_only=True)
        return pool, buffer, outcomes

    def check_switch(self, protocol, args, units, mac, learner, output):
        first, second = protocol["tasks"]
        unit1, unit2 = units[first], units[second]
        # 1) history collection on the first task (real episodes + real Q values).
        pool, buffer1, outcomes = self.collect_history(protocol, args, unit1, mac)
        self.check("history_collected",
                   bool(pool["episodes"]) and all(ep["data"]["old_q_values"].shape
                                                  == ep["data"]["avail_actions"].shape
                                                  for ep in pool["episodes"]),
                   dict(task=first, episodes=len(pool["episodes"]), outcomes=outcomes))
        # 2) write/read round trip through the same history layout the driver uses.
        path = PreferenceHistory.phase_path(output, 0)
        History.save(path / "success.th", pool)
        loaded = History.load(path / "success.th")
        self.check("history_read",
                   loaded["task"] == first
                   and loaded["layout"]["n_agents"] == unit1["info"]["n_agents"]
                   and len(loaded["episodes"]) == len(pool["episodes"])
                   and all(ep["data"]["old_q_values"].shape == ep["data"]["avail_actions"].shape
                           for ep in loaded["episodes"]),
                   dict(task=loaded["task"], n_agents=loaded["layout"]["n_agents"],
                        episodes=len(loaded["episodes"]), path=str(path / "success.th")))
        # 3) second task: its own scheme/runner/buffer; the first buffer is untouched.
        runner2 = unit2["runner"]
        runner2.t_env = unit1["runner"].t_env
        buffer2 = smac_sequence_train.make_task_buffer(args, unit2)
        replay_state = start_replay_task(buffer2, second)
        episodes_before = buffer1.episodes_in_buffer
        trained = 0
        while buffer2.episodes_in_buffer < args.batch_size:
            with th.no_grad():
                batch = runner2.run(test_mode=True)
            buffer2.insert_episode_batch(batch)
            trained += 1
        self.check("buffer_switch",
                   buffer2.episodes_in_buffer == args.batch_size
                   and buffer1.episodes_in_buffer == episodes_before
                   and unit2["info"]["n_agents"] == smac_sequence_maps.map_info(second)["n_agents"],
                   dict(second=second, second_episodes=buffer2.episodes_in_buffer,
                        first_episodes=buffer1.episodes_in_buffer,
                        first_n_agents=unit1["info"]["n_agents"],
                        second_n_agents=unit2["info"]["n_agents"],
                        first_buffer_scheme=unit1["scheme"]["obs"]["vshape"],
                        replayed=trained, replay_state=replay_state))
        # 4) IGAPR: sample and score the first task's history while training the second.
        rows = []
        settings = dict(protocol["topk_preference"],
                        batch_episodes=protocol["action_set"]["batch_episodes"])
        preferences = RankingPreference("topk_preference", settings,
                                        np.random.default_rng(self.seed),
                                        unit2["augmented"], unit2["groups"], rows.append)
        preferences.phase, preferences.task = 1, second
        preferences.history[0] = loaded
        loss, count, _summary = preferences.task_loss(mac, loaded, loaded["episodes"][:1])
        self.check("igapr_history_loss",
                   bool(th.isfinite(loss)) and int(count) > 0,
                   dict(task=first, loss=float(loss.detach()), valid_states=int(count)))
        # 5) one real learner update carrying both TD and IGAPR loss.
        sample = td_sample(buffer2, args.batch_size, args.device)
        before = {name: value.detach().clone()
                  for name, value in mac.agent.state_dict().items()
                  if value.dtype.is_floating_point}
        learner.train(sample, runner2.t_env, 0, preference=preferences)
        changed = sum(int(not th.equal(value, before[name]))
                      for name, value in mac.agent.state_dict().items()
                      if name in before)
        finite = all(bool(th.isfinite(value).all())
                     for value in mac.agent.state_dict().values()
                     if value.dtype.is_floating_point)
        row = rows[-1] if rows else {}
        history = (row.get("historical_tasks") or [{}])[0]
        self.check("igapr_gradient_update",
                   bool(rows) and changed > 0 and finite
                   and row.get("preference_loss") is not None
                   and history.get("task") == first
                   and row.get("historical_episode_count", 0) > 0
                   and row.get("valid_pairs", 0) > 0,
                   dict(updates=len(rows), changed_parameters=changed, finite=finite,
                        preference_loss=row.get("preference_loss"),
                        historical_episode_count=row.get("historical_episode_count"),
                        valid_pairs=row.get("valid_pairs"),
                        historical_tasks=row.get("historical_tasks")))
        # 6) switch back: the first task's buffer is still the one it used.
        runner1 = unit1["runner"]
        with th.no_grad():
            runner1.run(test_mode=True)
        first_sample = td_sample(buffer1, min(args.batch_size, buffer1.episodes_in_buffer),
                                 args.device)
        self.check("buffer_restore_on_return",
                   first_sample.batch_size > 0
                   and first_sample["obs"].shape[2] == unit1["info"]["n_agents"]
                   and buffer2.episodes_in_buffer == args.batch_size,
                   dict(first=first, first_batch_agents=first_sample["obs"].shape[2],
                        first_episodes=buffer1.episodes_in_buffer,
                        second_episodes=buffer2.episodes_in_buffer))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", action="append", choices=sorted(SWITCHES),
                        help="task group to smoke (repeatable; default both)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=3,
                        help="episodes recorded for the first task's history")
    parser.add_argument("--history-attempts", type=int, default=None,
                        help="history rollouts (default: --episodes)")
    parser.add_argument("--out", type=Path, default=ROOT / "runtime/smac_sequence_smoke")
    arguments = parser.parse_args()
    groups = arguments.suite or sorted(SWITCHES)
    history_attempts = arguments.history_attempts or arguments.episodes
    runtime = sc2_runtime.runtime_report(names=smac_sequence_maps.all_tasks())
    print(f"[smac_sequence] SC2PATH:   {runtime['sc2path']}")
    print(f"[smac_sequence] SMAC maps: {runtime['maps_dir']}")
    if runtime["missing"]:
        raise SystemExit(f"missing map files: {runtime['missing']}; run "
                         "python scripts/install_smac_sequence_maps.py --apply")
    results, failed = {}, False
    for group in groups:
        smoke = Smoke(group, arguments.seed, arguments.episodes, history_attempts, arguments.out)
        try:
            results[group] = smoke.run()
        except Exception as error:
            results[group] = dict(group=group, failures=[dict(check="setup", detail=repr(error))])
        failed = failed or bool(results[group]["failures"])
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "smoke.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()