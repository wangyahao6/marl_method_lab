"""Summarize paired environmental returns with episode-cluster bootstrap."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BINS = ("[0, 0.25)", "[0.25, 0.5)", "[0.5, 1)", "[1, 1.5)", "[1.5, +inf)")
BOOT = 10000
BOOT_SEED = 307191
METRICS = ("delta_g", "positive_fraction", "win_a", "win_b", "win_diff_pp")


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, columns, lineterminator='\n')
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def output_rows(out):
    manifest = load(out / "manifest.json")
    rows = []
    errors = []
    audited = {}
    for key, source in manifest["sources"].items():
        for block in source["blocks"]:
            name = f"{key}-{block['seed']}"
            directory = out / name
            try:
                audit = load(directory / "baseline_audit.json")
                selection = load(directory / "selection.json")
                attempted = [json.loads(line) for line in (directory / "pairs.jsonl").read_text().splitlines()]
            except (OSError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
                continue
            audited[name] = dict(baseline=audit, eligible=selection["eligible"])
            identity = lambda s: (s["episode"], s["step"], s["agent"])
            if Counter(map(identity, attempted)) != Counter(map(identity, selection["sites"])):
                errors.append(f"{name}: selection and attempted IDs differ")
            rows.extend(attempted)
    return rows, errors, audited


def discounted(rewards, gamma):
    return math.fsum(gamma ** k * r for k, r in enumerate(rewards))


def flatten(row):
    point = {key: value for key, value in row.items()
             if key not in ("rewards_a", "rewards_b", "joint_a", "joint_b", "audit_b")}
    for key in ("joint_a", "joint_b"):
        if key in row:
            point[key] = json.dumps(row[key])
    audit = row["audit_b"]
    point.update(checked_frames_b=audit["frames"], checked_transitions_b=audit["transitions"],
                 **{f"max_abs_error_{k}": v for k, v in audit["max_abs_error"].items()})
    if row["status"] == "verified":
        ga, gb = (discounted(row[f"rewards_{arm}"], row["gamma"]) for arm in ("a", "b"))
        point.update(g_a=ga, g_b=gb, delta_g=ga - gb, remaining_steps_a=len(row["rewards_a"]),
                     remaining_steps_b=len(row["rewards_b"]), win_a=int(row["win_a"]),
                     win_b=int(row["win_b"]))
    return point


def cluster_means(rows, rng):
    clusters = defaultdict(lambda: np.zeros((len(BINS), len(METRICS) + 1)))
    for row in rows:
        a, b, delta = row["win_a"], row["win_b"], row["delta_g"]
        clusters[row["source_episode_id"]][row["bin"]] += (delta, delta > 0, a, b, 100 * (a - b), 1)
    values = np.stack(list(clusters.values()))
    actual = values.sum(axis=0)
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=BOOT)
    replica = np.einsum("re,ebm->rbm", weights, values)
    return divide(actual), divide(replica), values


def divide(values):
    numerator = values[..., :-1]
    count = values[..., -1:]
    return np.divide(numerator, count, out=np.full_like(numerator, np.nan), where=count > 0)


def interval(draws):
    good = draws[np.isfinite(draws)]
    return tuple(np.quantile(good, (.025, .975))) if len(good) else (None, None)


def summarize(rows):
    source_groups = defaultdict(list)
    for row in rows:
        source_groups[row["task"], row["train_seed"]].append(row)
    rng = np.random.default_rng(BOOT_SEED)
    source_stats = {key: cluster_means(group, rng) for key, group in sorted(source_groups.items())}
    scopes = [("all", "all", list(source_stats))]
    for task in sorted({key[0] for key in source_stats}):
        keys = [key for key in source_stats if key[0] == task]
        scopes.append((task, "all", keys))
        scopes.extend((task, str(key[1]), [key]) for key in keys)
    groups, contrasts = [], []
    for task, seed, keys in scopes:
        sources = [source_stats[key] for key in keys]
        mean = np.mean([source[0] for source in sources], axis=0)
        draws = np.mean([source[1] for source in sources], axis=0)
        n = sum(source[2][:, :, -1].sum(axis=0) for source in sources)
        n_ep = sum((source[2][:, :, -1] > 0).sum(axis=0) for source in sources)
        for bucket, label in enumerate(BINS):
            row = dict(task=task, train_seed=seed, bin=bucket, gap_interval=label,
                       pairs=int(n[bucket]), episodes=int(n_ep[bucket]),
                       bootstrap_defined=int(np.isfinite(draws[:, bucket, 0]).sum()))
            for k, metric in enumerate(METRICS):
                row[metric] = float(mean[bucket, k]) if np.isfinite(mean[bucket, k]) else None
                if len(sources) == 1 and n_ep[bucket] < 2:
                    low, high = None, None
                else:
                    low, high = interval(draws[:, bucket, k])
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = low, high
            groups.append(row)
        for low, high in [(0, 4), *[(i, i + 1) for i in range(4)]]:
            delta = mean[high, 0] - mean[low, 0]
            ci_low, ci_high = interval(draws[:, high, 0] - draws[:, low, 0])
            positive_delta = 100 * (mean[high, 1] - mean[low, 1])
            positive_low, positive_high = interval(100 * (draws[:, high, 1] - draws[:, low, 1]))
            contrasts.append(dict(task=task, train_seed=seed, lower_bin=low, upper_bin=high,
                                  difference=float(delta) if np.isfinite(delta) else None,
                                  ci_low=ci_low, ci_high=ci_high,
                                  positive_fraction_difference_pp=(
                                      float(positive_delta) if np.isfinite(positive_delta) else None),
                                  positive_fraction_ci_low_pp=positive_low,
                                  positive_fraction_ci_high_pp=positive_high))
    return groups, contrasts


def plot(groups, path):
    tasks = [task for task in ("all", "stalker", "zealot", "colossus")
             if any(row["task"] == task for row in groups)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), layout="constrained")
    for ax, task in zip(axes.flat, tasks):
        rows = [row for row in groups if row["task"] == task and row["train_seed"] == "all"]
        x = np.arange(5)
        mean = np.array([row["delta_g"] for row in rows], dtype=float)
        lower = np.array([row["delta_g_ci_low"] for row in rows], dtype=float)
        upper = np.array([row["delta_g_ci_high"] for row in rows], dtype=float)
        ax.axhline(0, color=".65", linewidth=1)
        ax.vlines(x, lower, upper, color="#175b87", linewidth=1.5)
        ax.plot(x, mean, "o-", color="#175b87", linewidth=1.5)
        ax.set_xticks(x, BINS, fontsize=8)
        ax.set_title("All tasks (equal weight)" if task == "all" else task.capitalize(), loc="left")
        ax.set_ylabel("Mean discounted return difference")
        ax.spines[["right", "top"]].set_visible(False)
    for ax in list(axes.flat)[len(tasks):]:
        ax.set_visible(False)
    fig.supxlabel("Normalized old-policy Top-1 vs. Top-2 Q gap")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(out, public=None, *, analysis_only=False):
    manifest = load(out / "manifest.json")
    if not analysis_only and manifest["source_sha256"]["summarize.py"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Summary code changed since submission")
    new, errors, audits = output_rows(out)
    for row in new:
        row["sample_stage"] = "expansion" if manifest["previous"] else "pilot"
    rows = new
    if manifest["previous"]:
        previous, prior_errors, _ = output_rows(Path(manifest["previous"]))
        for row in previous:
            row["sample_stage"] = "pilot"
        rows = previous + new
        errors.extend(prior_errors)
    ids = [(r["source_episode_id"], r["step"], r["agent"]) for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("Duplicate sampled decisions")
    points = [flatten(row) for row in rows]
    verified = [row for row in points if row["status"] == "verified"]
    per_group = Counter((r["task"], r["train_seed"], r["bin"]) for r in new if r["status"] == "verified")
    target = manifest["pairs_per_task_seed_bin"]
    shortfalls, missing = {}, {}
    for source_key, source in manifest["sources"].items():
        block_count = len(source["blocks"])
        minimum, remainder = divmod(target, block_count)
        for bucket in range(len(BINS)):
            task, seed = source["task"], source["train_seed"]
            group = f"{task}/{seed}/{bucket}"
            feasible = 0
            for i, block in enumerate(source["blocks"]):
                audited = audits.get(f"{source_key}-{block['seed']}")
                quota = minimum + ((i + bucket) % block_count < remainder)
                # Missing audit data must remain visible as a missing evaluation.
                feasible += min(quota, audited["eligible"][bucket]) if audited else quota
            if feasible < target:
                shortfalls[group] = target - feasible
            actual = per_group[task, seed, bucket]
            if actual != feasible:
                missing[group] = feasible - actual
    public = public or out / "public"
    public.mkdir(exist_ok=False)
    write_csv(public / "pairs.csv", points)
    if verified:
        groups, contrasts = summarize(verified)
        write_csv(public / "group_statistics.csv", groups)
        write_csv(public / "gap_contrasts.csv", contrasts)
        plot(groups, public / "gap_return.png")
        winners = [row for row in verified if row["win_a"]]
        if winners:
            successful_groups, successful_contrasts = summarize(winners)
            write_csv(public / "successful_history_statistics.csv", successful_groups)
            write_csv(public / "successful_history_contrasts.csv", successful_contrasts)
    complete = len(verified) == len(rows) and not errors and not missing
    report = dict(complete=complete, attempted=len(rows), verified=len(verified),
                  newly_attempted=len(new), candidate_shortfalls=shortfalls,
                  missing=missing, errors=errors,
                  bootstrap_replicates=BOOT, bootstrap_seed=BOOT_SEED, block_audits=audits,
                  summary_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (public / "completion.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "block_audits"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--analyze-to", type=Path,
                        help="Recompute statistics from existing raw pairs into a separate directory")
    args = parser.parse_args()
    main(args.out.resolve(), args.analyze_to, analysis_only=args.analyze_to is not None)
