"""SMACv2 task evaluation, action-set probes and independent final evaluation."""
import json
import traceback
from types import SimpleNamespace

import torch as th
from continual_methods import routing
from action_set_rollouts import greedy_runner
from common.evaluation import isolated_rollouts, rollout_summary, seed_blocks
from common.metrics import Metrics
from common.pear import task_block
from common.runtime import episode_spec
from common.records import write
from drivers.continual.memory.action_set import reference_record
from drivers.continual.memory.episodes import pack_episode


def evaluation_settings(protocol, task, focus):
    settings = protocol["evaluation"]
    if focus and settings.get("focus_seeds") is not None:
        settings = dict(settings, seeds=settings["focus_seeds"], episodes_per_seed=settings["focus_episodes_per_seed"])
    return task_block(protocol, task, settings)


def evaluate_task(args, spec, expected_layout, reference, task, evaluation, episodes=None,
                  probe_records=None, probe_limit=0, log_probe_error=None, continual=None):
    def probe(name, state, seed_offset):
        return greedy_runner(args, spec, expected_layout, state, name, (args.seed + seed_offset) % (2 ** 31))

    heads, meta = routing.route(continual, reference, task, probe)
    results = []
    with isolated_rollouts():
        for seed, count in seed_blocks(evaluation, episodes):
            with greedy_runner(args, spec, expected_layout, reference, task, seed) as runner:
                if heads:
                    continual.wrap_eval_mac(runner.mac, heads)
                for index in range(count):
                    batch = runner.run(test_mode=True)
                    won = bool(runner.last_episode_info.get("battle_won", False))
                    results.append(dict(seed=seed, index=index, length=runner.t, won=won))
                    if probe_records is not None and index < probe_limit:
                        try:
                            episode = pack_episode(batch, runner.t, seed=seed, index=index, won=won)
                            probe_records.append(reference_record(runner, batch, episode,
                                                                   store_old_q=args.method in ("aspr_preference",
                                                                                              "aspr_3g_preference", "aspr_3g_adjacent_preference",
                                                                                              "aspr_4g_preference")))
                        except Exception:
                            log_probe_error(traceback.format_exc())
    return dict(rollout_summary(task, results), **meta)


def evaluate_final(run, output, episodes, protocol):
    status = json.loads((run / "status.json").read_text())
    if status["status"] != "completed":
        raise ValueError("final evaluation requires a completed action-set sequence")
    args = SimpleNamespace(**json.loads((run / "config.json").read_text()))
    info = json.loads((run / "env_info.json").read_text())
    spec = episode_spec(info)
    final = json.loads((run / "retention.json").read_text())["stages"][-1]
    reference = th.load(run / final["checkpoint"] / "agent.th", map_location="cpu")

    def final_block(task):
        if "final_evaluation" in protocol:
            return task_block(protocol, task, protocol["final_evaluation"])
        return evaluation_settings(protocol, task, focus=True)

    continual = routing.restore(protocol, args, run / final["checkpoint"])
    rows = [evaluate_task(args, spec, info["action_layout"],
                          reference, task, final_block(task), episodes, continual=continual)
            for task in final["win_rates"]]
    write(output / "results.json", dict(checkpoint=final["checkpoint"], t_env=final["t_env"], tasks=rows))
    metrics = Metrics(output, protocol["algorithm"], protocol["method"], args.seed, run_id=run.name)
    for row in rows:
        metrics.evaluation(dict(row, phase=final["phase"], t_env=final["t_env"], label="independent_final"))
