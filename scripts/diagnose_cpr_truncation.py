"""Compare three CPR-Simple gradients on the same saved episodes and agent."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "drivers/continual")]

from common.runtime import episode_spec
from components.episode_buffer import ReplayBuffer
from controllers.basic_controller import BasicMAC
from learners.action_set_preference import batch_episodes, decision_masks, unroll
from learners.ranking_preference import (
    topk_pair_gap_values,
    topk_preference,
    topk_preference_hinge,
    topk_preference_truncated_softplus,
)


LOSSES = {
    "TKPR-CPR-Simple": topk_preference,
    "Hinge-0.5": topk_preference_hinge,
    "Truncated Softplus-0.5": topk_preference_truncated_softplus,
}
FIELDS = (
    "seed", "run_id", "phase", "task", "pool_phase", "pool_path", "episode_count",
    "reference_timing", "reference_phase", "reference_source", "current_agent",
    "method", "valid_pairs", "valid_states", "margin_reached_pairs",
    "margin_reached_rate", "pair_violations", "pair_violation_rate",
    "mean_signed_gap", "loss", "preference_grad_norm_agent",
)


def read_json(path):
    return json.loads(path.read_text())


def load_checkpoint(mac, path):
    mac.agent.load_state_dict(th.load(path, map_location="cpu"))


def agent_path(run, stage):
    return run / stage["checkpoint"] / "agent.th"


def success_path(run, phase):
    return run / "action_set_memory" / f"phase{phase:04d}" / "success.th"


def make_mac(run):
    config = read_json(run / "config.json")
    scheme, groups, preprocess = episode_spec(read_json(run / "env_info.json"))
    scheme = ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme
    args = SimpleNamespace(**dict(config, device="cpu", use_cuda=False))
    mac = BasicMAC(scheme, groups, args)
    mac.agent.eval()
    return mac, scheme, groups


def cohort(run, phase, scheme, groups):
    path = success_path(run, phase)
    pool = th.load(path, map_location="cpu")
    episodes = pool["episodes"][:8]
    if not episodes:
        return None
    batch, _ = batch_episodes(episodes, scheme, groups, "cpu", include_good=False, include_old_q=True)
    return path, pool, episodes, batch


def reference_for(mac, sample, phase, checkpoint):
    _, pool, episodes, batch = sample
    if phase == pool.get("reference_q_phase", pool["phase"]):
        return batch["old_q_values"][:, :-1], "persisted_active_reference_q"
    if phase == pool["phase"]:
        original = [episode["original_q_values"] for episode in episodes]
        return th.nn.utils.rnn.pad_sequence(original, batch_first=True)[:, :-1], "persisted_original_q"
    load_checkpoint(mac, checkpoint)
    with th.no_grad():
        return unroll(mac, batch, batch.max_seq_length - 1), "checkpoint_reconstruction"


def compare(mac, sample, settings, current_path, reference_q, identity):
    pool_path, pool, episodes, batch = sample
    load_checkpoint(mac, current_path)
    current_q = unroll(mac, batch, batch.max_seq_length - 1)
    legal, decisions = decision_masks(batch)
    gaps, _, states = topk_pair_gap_values(current_q, reference_q, legal, decisions, settings)
    count = gaps.numel()
    reached = int((gaps >= settings["margin"]).sum())
    violations = int((gaps <= 0).sum())
    row = dict(identity, task=pool["task"], pool_phase=pool["phase"], pool_path=str(pool_path),
               episode_count=len(episodes), current_agent=str(current_path), valid_pairs=count,
               valid_states=states.numel(), margin_reached_pairs=reached, pair_violations=violations,
               margin_reached_rate=reached / count if count else None,
               pair_violation_rate=violations / count if count else None,
               mean_signed_gap=float(gaps.mean()) if count else None)
    parameters = tuple(param for param in mac.agent.parameters() if param.requires_grad)
    for index, (name, penalty) in enumerate(LOSSES.items()):
        loss, _, _ = penalty(current_q, reference_q, legal, decisions, settings)
        gradients = th.autograd.grad(loss, parameters, retain_graph=index < len(LOSSES) - 1, allow_unused=True)
        norm = sum(float(grad.square().sum()) for grad in gradients if grad is not None) ** 0.5
        yield dict(row, method=name, loss=float(loss.detach()), preference_grad_norm_agent=norm)


def analyze_seed(seed, prefix, task, settings, method, rows, missing, compare_batch=compare):
    run = Path(task["run_dir"])
    mac, scheme, groups = make_mac(prefix)
    initial_stage = read_json(prefix / "retention.json")["stages"][0]
    initial_path = agent_path(prefix, initial_stage)
    initial = cohort(prefix, 0, scheme, groups)
    if initial is None:
        missing.append(dict(seed=seed, source=str(success_path(prefix, 0)), reason="empty_success_pool"))
    else:
        identity = dict(seed=seed, run_id=prefix.name, phase=0, reference_phase=0,
                        reference_timing="shared_A_start", reference_source="persisted_shared_A_q")
        rows.extend(compare_batch(mac, initial, settings, initial_path, initial[-1]["old_q_values"][:, :-1], identity))

    retention_path = run / "retention.json"
    if not retention_path.exists():
        missing.append(dict(seed=seed, source=str(retention_path), reason="no_stage_checkpoints_recorded"))
        return
    stages = {stage["phase"]: stage for stage in read_json(retention_path)["stages"]}
    event_path = run / f"{method}_q_updates.jsonl"
    accepted = []
    if event_path.exists():
        with event_path.open() as stream:
            accepted = [event for event in map(json.loads, stream) if event["gate_passed"]]
    else:
        missing.append(dict(seed=seed, source=str(event_path), reason="no_reference_refresh_log"))

    for pool_phase in sorted(stages)[:-1]:
        try:
            sample = cohort(run, pool_phase, scheme, groups)
        except FileNotFoundError as error:
            missing.append(dict(seed=seed, source=error.filename, reason="missing_pool"))
            continue
        if sample is None:
            missing.append(dict(seed=seed, source=str(success_path(run, pool_phase)), reason="empty_success_pool"))
            continue
        boundaries = {event["phase"] for event in accepted if event["pool_phase"] == pool_phase}
        ref_phase = pool_phase
        for phase in sorted(stages):
            if phase <= pool_phase:
                continue
            timings = [("stage_end_using_training_reference", ref_phase)]
            if phase in boundaries:
                ref_phase = phase
                timings.append(("stage_end_after_refresh", ref_phase))
            for timing, ref in timings:
                try:
                    checkpoint = agent_path(run, stages[ref])
                    target, source = reference_for(mac, sample, ref, checkpoint)
                    identity = dict(seed=seed, run_id=run.name, phase=phase, reference_phase=ref,
                                    reference_timing=timing, reference_source=source)
                    rows.extend(compare_batch(mac, sample, settings, agent_path(run, stages[phase]), target, identity))
                except FileNotFoundError as error:
                    missing.append(dict(seed=seed, phase=phase, source=error.filename, reason="missing_agent"))


def diagnose(plan_path):
    th.set_num_threads(1)
    plan = read_json(plan_path)
    rows, missing = [], []
    for task in plan["tasks"]:
        if task["type"] != "training":
            continue
        seed = task["metadata"]["seed"]
        argv = task["argv"]
        config_path = Path(task["cwd"]) / argv[argv.index("--protocol") + 1]
        settings = read_json(config_path)[plan["method"]]
        prefix = Path(plan["prefix_runs"][str(seed)])
        try:
            analyze_seed(seed, prefix, task, settings, plan["method"], rows, missing)
        except FileNotFoundError as error:
            missing.append(dict(seed=seed, source=error.filename, reason="missing_shared_A_input"))
    with (plan_path.parent / "pair_gradient_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(device="cpu", rows=len(rows), missing=missing,
                    sampling="First eight saved success episodes per pool, reused across comparisons.",
                    context="Each comparison shares the exact agent, trajectories, reference Q and masks.",
                    scale="Original native K1 reference-normalized gap and pair mask.",
                    gradient="Unclipped preference gradient L2 norm on online agent parameters for one history task.",
                    timing="Stage-end replays use the training reference and additionally the just-refreshed reference when available.",
                    precision="CPU replay uses the same model, with possible floating point differences near the cutoff.")
    (plan_path.parent / "pair_gradient_diagnostics_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(rows)} gradient rows and {len(missing)} missing-input notes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    diagnose(parser.parse_args().plan.resolve())
