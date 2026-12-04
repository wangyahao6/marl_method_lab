"""Calibrate and audit TS5 truncation rules with common reconstructed history batches."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean

import torch as th

from diagnose_cpr_truncation import analyze_seed, decision_masks, load_checkpoint, read_json, unroll
from learners.ranking_preference import topk_pair_gap_values, truncation_margin
from summarize_ts5_cpr_1m import Export


FIXED = "Truncated Softplus-0.5"
CAPPED = "Unified target"
DYNAMIC = "Dynamic margin"
EXACT = "Exact Reference-Gap Margin"
BASE = dict(k=1, weight=1., min_gap=0.5, q_scale_floor=0.1, temperature=1., margin=0.5)
LINEAR = dict(BASE, margin_mode="linear", margin_cap=0.75)
EXACT_SETTINGS = dict(BASE, margin_mode="exact_reference_gap")
BASELINE = Path("/home/wyh/marl_method_lab/results/ts5_cpr_truncated_softplus_20261202/plan.json")
TRAINING_REFERENCE = "stage_end_using_training_reference"


@th.no_grad()
def pair_batch(mac, sample, settings, checkpoint, reference, identity):
    _, pool, _, batch = sample
    load_checkpoint(mac, checkpoint)
    current = unroll(mac, batch, batch.max_seq_length - 1)
    legal, decisions = decision_masks(batch)
    gaps, reference_gaps, _ = topk_pair_gap_values(current, reference, legal, decisions, settings)
    return gaps, reference_gaps, dict(identity, task=pool["task"])


def batches(plan, compare_batch, missing):
    rows = []
    for task in plan["tasks"]:
        if task["type"] != "training":
            continue
        seed = task["metadata"]["seed"]
        prefix = Path(plan["prefix_runs"][str(seed)])
        try:
            def compare_for_run(mac, sample, settings, checkpoint, reference, identity):
                identity = dict(identity, branch_id=task["id"], trained_rule=task["metadata"]["method"])
                yield from compare_batch(mac, sample, settings, checkpoint, reference, identity)

            analyze_seed(seed, prefix, task, BASE, plan["method"], rows, missing, compare_for_run)
        except FileNotFoundError as error:
            missing.append(dict(seed=seed, source=error.filename, reason="missing_input"))
    return rows


def calibration_batch(mac, sample, settings, checkpoint, reference, identity):
    if identity["reference_timing"] != TRAINING_REFERENCE:
        return
    gaps, ref, ident = pair_batch(mac, sample, settings, checkpoint, reference, identity)
    if not gaps.numel():
        return
    yield ident, gaps, ref


def calibrate(out):
    missing = []
    rows = batches(read_json(BASELINE), calibration_batch, missing)
    candidates = th.arange(500, 751) / 1000
    per_seed = defaultdict(list)
    details = []
    for ident, gaps, ref in rows:
        possible = gaps[gaps < ref].sort().values
        capped_rates = th.searchsorted(possible, candidates, right=False).double() / gaps.numel()
        dynamic_rate = float((gaps < truncation_margin(ref, LINEAR)).float().mean())
        per_seed[ident["seed"]].append((capped_rates, dynamic_rate))
        details.append((ident, capped_rates, dynamic_rate, gaps.numel()))
    fixed_default = 0.625
    matched = set(per_seed) == {2222, 3535}
    index = int(round(fixed_default * 1000)) - 500
    if matched:
        rates = th.stack([th.stack([row[0] for row in batch]).mean(0)
                          for batch in per_seed.values()]).mean(0)
        target = mean(mean(row[1] for row in batch) for batch in per_seed.values())
        distance = (rates - target).abs().tolist()
        index = min(range(len(distance)), key=lambda i: (distance[i], abs(i - 125), i))
    chosen = (500 + index) / 1000
    ex = Export(BASELINE, out)
    ex.json("margin_calibration.json", dict(
        target=chosen, matched=matched, source=str(BASELINE), training_reference_batches=len(rows),
        method="Match active-pair fraction, equal weight per seed and then per historical batch.",
        by_seed={seed: dict(batches=len(batch), dynamic_active=mean(row[1] for row in batch),
                            unified_active=mean(float(row[0][index]) for row in batch))
                 for seed, batch in sorted(per_seed.items())}, missing=missing,
    ))
    ex.csv("margin_calibration_batches.csv", [
        dict(ident, valid_pairs=count, dynamic_active=dynamic, unified_active=float(rates[index]))
        for ident, rates, dynamic, count in details], ("seed", "run_id", "phase", "task"))
    print(f"Unified target {chosen:.3f}, matched={matched}, calibration batches={len(rows)}")


def audit_batch(mac, sample, settings, checkpoint, reference, identity, *, rules):
    if EXACT in rules:
        settings = EXACT_SETTINGS
    gaps, ref, ident = pair_batch(mac, sample, settings, checkpoint, reference, identity)
    fixed_active = gaps < BASE["margin"]
    dynamic_active = gaps < truncation_margin(ref, LINEAR)
    for label, rule in rules.items():
        active = gaps < truncation_margin(ref, rule)
        for band, selected in (
            ("[0.5,0.75)", ref < 0.75),
            ("[0.75,1.0)", (ref >= 0.75) & (ref < 1.0)),
            ("[1.0,+inf)", ref >= 1.0),
        ):
            count = int(selected.sum())
            if count:
                yield dict(ident, cutoff_rule=label, reference_gap_band=band, valid_pairs=count,
                           active_pairs=int((active & selected).sum()),
                           newly_active_vs_fixed=int((active & ~fixed_active & selected).sum()),
                           newly_active_vs_dynamic=int((active & ~dynamic_active & selected).sum()),
                           newly_active_correct_vs_fixed=int((active & ~fixed_active & selected & (gaps > 0)).sum()),
                           active_correct_pairs=int((active & selected & (gaps > 0)).sum()),
                           flipped_pairs=int(((gaps <= 0) & selected).sum()))


def audit(plan_path):
    plan = read_json(plan_path)
    rules = {FIXED: BASE, DYNAMIC: LINEAR}
    if "unified_target" in plan:
        rules[CAPPED] = dict(BASE, margin=plan["unified_target"], margin_mode="capped")
    if EXACT in plan["report_methods"]:
        rules[EXACT] = EXACT_SETTINGS
    missing = []
    rows = batches(plan, partial(audit_batch, rules=rules), missing)
    ex = Export(plan_path, plan_path.parent)
    ex.csv("margin_audit.csv", rows, ("seed", "run_id", "phase", "task", "cutoff_rule", "reference_gap_band"))
    ex.json("margin_audit_manifest.json", dict(
        rows=len(rows), missing=missing, sample="First eight archived episodes per historical task.",
        context="Rules compared on the same checkpoint, history and legal decisions within each batch.",
        exact_arithmetic=EXACT in rules,
    ))
    print(f"Audited {len(rows)} rule-by-gap records")


if __name__ == "__main__":
    th.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "audit"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    (calibrate if args.mode == "calibrate" else audit)(args.path.resolve())
