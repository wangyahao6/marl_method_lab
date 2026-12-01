"""Aggregate the matched TS5-1M weight ablation after its scheduled runs finish."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
LABELS = {
    "k1": "TKPR-K1", "power05": "TKPR-K1-W-Power-0.5",
    "linear": "TKPR-K1-W", "power2": "TKPR-K1-W-Power-2",
    "lambda067": "TKPR-K1-Lambda-0.67",
}
METHODS = tuple(LABELS.values())
ARCHIVED = {"k1": "control", "linear": "linear"}
TASKS = tuple("ABCDE")
GAPS = ("[0,0.25)", "[0.25,0.5)", "[0.5,1)", "[1,1.5)", "[1.5,+∞)")
WEIGHTS = ("[0,0.5)", "[0.5,1)", "[1,1.5)", "[1.5,2)", "[2,4)", "[4,+∞)")
GRAD = ("td_grad_norm_agent", "preference_grad_norm_agent",
        "preference_td_grad_ratio", "td_preference_grad_cosine")
END = ("acc_pct", "bwt_pp", "fwt_pp", "learning_auc_pct", *(f"{task}_win_pct" for task in TASKS))
SOURCE = "ts5_tkpr_cpr_1m_20261124"


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def csv_out(out, name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def gradient_samples(run, identity):
    source = run / "experiment_metrics.jsonl"
    with source.open() as stream:
        for line in stream:
            if '"gradient_monitor"' not in line:
                continue
            r = json.loads(line)
            if r["metric"] in GRAD and r["context"].get("event") == "gradient_monitor":
                yield dict(identity, phase=r["phase"], training_task=r["task"], t_env=r["t_env"],
                           update=r["context"]["learner_update"], metric=r["metric"], value=r["value"])


def aggregate_weights(rows):
    weight, gaps = defaultdict(Counter), defaultdict(Counter)
    for identity, stats in rows:
        key = tuple(identity.items())
        w = stats["state_weights"]
        a = weight[key]
        a["batches"] += 1
        count = stats["valid_states"]
        a["valid_states"] += count
        a["weight_sum"] += w["sum"]
        a["zeros"] += w["zeros"]
        if count:
            a["ess_batches"] += 1
            a["ess_sum"] += w["ess_ratio"]
            a["max_weight"] = max(a["max_weight"], w["maximum"])
        for i, n in enumerate(w["histogram"]):
            a[f"weight_bin_{i}"] += n
        for i, b in enumerate(w["gap_bins"]):
            gaps[key, i].update({k: v for k, v in b.items() if v is not None})
    weights, bins = [], []
    for key, a in weight.items():
        weights.append(dict(key, batches=a["batches"], valid_states=a["valid_states"],
                            zero_weights=a["zeros"], max_weight=a["max_weight"] if a["ess_batches"] else None,
                            mean_weight=divide(a["weight_sum"], a["valid_states"]),
                            mean_batch_ess_ratio=divide(a["ess_sum"], a["ess_batches"]),
                            **{f"weight_bin_{i}": a[f"weight_bin_{i}"] for i in range(len(WEIGHTS))}))
    for (key, i), a in gaps.items():
        n = a["valid_states"]
        bins.append(dict(key, gap_bin=i, gap_interval=GAPS[i], valid_states=int(n),
                         mean_weight=divide(a["weight_sum"], n),
                         mean_unweighted_loss=divide(a["loss_sum"], n) if "loss_sum" in a else None,
                         mean_weighted_loss=divide(a["weighted_loss_sum"], n) if "weighted_loss_sum" in a else None,
                         top1_states=int(a["top1_states"]) if "top1_states" in a else None,
                         top1_flips=int(a["top1_flips"]) if "top1_flips" in a else None,
                         top1_flip_rate=divide(a["top1_flips"], a["top1_states"])))
    return weights, bins


def divide(a, b):
    return a / b if b else None


def replay_weight_statistics(run, parent, identity, gradient_steps):
    """Match the old monitored updates using logged episode IDs, without a learner state."""
    import torch as th
    from learners.action_set_preference import batch_episodes, decision_masks
    from learners.ranking_preference import (
        k1_weight_statistics, topk_preference, topk_preference_weighted,
        topk_statistics, topk_weighted_statistics,
    )
    from action_set_train import augmented_scheme
    from common.runtime import episode_spec

    config = read(run / "config.json")
    mode = config["method"]
    weighted = mode == "topk_preference_weighted"
    loss = topk_preference_weighted if weighted else topk_preference
    stat = topk_weighted_statistics if weighted else topk_statistics
    scheme0, groups, preprocess = episode_spec(read(run / "env_info.json"))
    scheme = augmented_scheme((scheme0, groups, preprocess))
    pools = {i: th.load((parent if i == 0 else run) / "action_set_memory" /
                        f"phase{i:04d}/success.th", map_location="cpu")["episodes"] for i in range(len(TASKS) - 1)}
    with th.inference_mode():
        for r in records(run / f"{mode}_updates.jsonl"):
            if (r["phase"], r["t_env"]) not in gradient_steps:
                continue
            for item in r["historical_tasks"]:
                source = item["source_phase"]
                key = dict(identity, phase=r["phase"], training_task=r["task"], source_phase=source,
                           historical_task=item["task"], diagnostic="training_weights_reconstructed")
                episodes = [pools[source][i] for i in item["episode_ids"]]
                batch, _ = batch_episodes(episodes, scheme, groups, "cpu", include_good=False,
                                          include_old_q=True)
                legal, decisions = decision_masks(batch)
                q = batch["old_q_values"][:, :-1]
                _, _, summary = loss(q, q, legal, decisions, config[mode], diagnose=True)
                w = k1_weight_statistics(summary.tolist(), stat, True)
                if w["valid_states"] != item["valid_states"] or w["valid_pairs"] != item["valid_pairs"]:
                    # Hardware-dependent threshold boundaries are reported separately.
                    yield key, None
                    continue
                for b in w["state_weights"]["gap_bins"]:
                    for field in ("loss_sum", "weighted_loss_sum", "top1_states", "top1_flips"):
                        b.pop(field)
                yield key, w


def online_weights(run, identity):
    method = read(run / "config.json")["method"]
    for r in records(run / f"{method}_updates.jsonl"):
        for item in r["historical_tasks"]:
            if "state_weights" in item:
                yield dict(identity, phase=r["phase"], training_task=r["task"],
                           source_phase=item["source_phase"], historical_task=item["task"],
                           diagnostic="training_observed"), item


def checkpoints(run, parent, identity):
    """Use the same deterministic eight-episode partition in each native stage archive."""
    import numpy as np
    import torch as th
    from action_set_train import augmented_scheme, base
    from common.runtime import episode_spec
    from learners.action_set_preference import batch_episodes, decision_masks, unroll
    from learners.ranking_preference import (k1_weight_statistics, topk_preference,
        topk_preference_weighted, topk_statistics, topk_weighted_statistics)

    cfg = read(run / "config.json")
    cfg.update(device="cpu", use_cuda=False)
    settings = dict(cfg[cfg["method"]], state_weighting=cfg.get("k1_state_weighting"),
                    gap_power=cfg.get("k1_gap_power"))
    rng = np.random.default_rng(identity["seed"])
    generator = th.Generator(device="cpu").manual_seed(cfg.get("k1_shuffle_seed", identity["seed"]))
    weighted = cfg["method"] == "topk_preference_weighted"
    options = {"generator": generator} if weighted else {}
    loss = topk_preference_weighted if weighted else topk_preference
    stat = topk_weighted_statistics if weighted else topk_statistics
    spec = episode_spec(read(run / "env_info.json"))
    scheme, groups = augmented_scheme(spec), spec[1]
    mac = base.controllers[cfg["mac"]](scheme, groups, SimpleNamespace(**cfg))
    mac.agent.eval()
    with th.inference_mode():
        for stage in read(run / "retention.json")["stages"][1:]:
            phase = stage["phase"]
            mac.agent.load_state_dict(th.load(run / stage["checkpoint"] / "agent.th", map_location="cpu"))
            for source in range(phase):
                owner = parent if source == 0 else run
                archive = th.load(owner / "action_set_memory" / f"phase{source:04d}/success.th",
                                  map_location="cpu")
                episodes = archive["episodes"]
                order = rng.permutation(len(episodes))
                for i in range(0, len(order), 8):
                    chosen = [episodes[k] for k in order[i:i + 8]]
                    batch, _ = batch_episodes(chosen, scheme, groups, "cpu", include_good=False,
                                              include_old_q=True)
                    legal, decisions = decision_masks(batch)
                    current = unroll(mac, batch, batch.max_seq_length - 1)
                    _, _, summary = loss(current, batch["old_q_values"][:, :-1], legal, decisions,
                                         settings, diagnose=True, **options)
                    yield dict(identity, phase=phase, training_task=stage["task"], source_phase=source,
                               historical_task=archive["task"], diagnostic="stage_end_archive"), (
                               k1_weight_statistics(summary.tolist(), stat, True))


def plot_mechanism(out, gradients, weights, gaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = dict(zip(METHODS, ("#525c68", "#468262", "#1b6393", "#ad5e33", "#8a4c89")))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.flat, GRAD):
        for i, method in enumerate(METHODS):
            series = [r for r in gradients if r["method"] == method and r["metric"] == metric]
            for r in series:
                x = (r["phase"] - 1) * 6 + i + (0.08 if r["seed"] == 2222 else -0.08)
                ax.scatter(x, r["median"], s=30, c=palette[method], label=method)
        ax.set_title(metric.replace("_", " "))
        ax.set_xticks([6 * i + 2 for i in range(4)], TASKS[1:])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in palette.items()]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "gradient_diagnostics.png", dpi=155)
    plt.close(fig)
    fig, panels = plt.subplots(2, 3, figsize=(12, 7.4))
    axes = panels[0]
    for j, (method, color) in enumerate(palette.items()):
        own = [r for r in weights if r["method"] == method and r["diagnostic"] != "stage_end_archive"]
        denominator = sum(r["valid_states"] for r in own)
        if not denominator:
            continue
        percentages = [100 * sum(r[f"weight_bin_{i}"] for r in own) / denominator for i in range(len(WEIGHTS))]
        axes[0].plot(WEIGHTS, percentages, "o-", label=method, color=color)
        axes[1].scatter([j] * len(own), [r["mean_batch_ess_ratio"] for r in own], s=15, color=color)
        subset = [r for r in gaps if r["method"] == method and r["diagnostic"] != "stage_end_archive"]
        values = []
        for i in range(len(GAPS)):
            selected = [r for r in subset if r["gap_bin"] == i and r["valid_states"]]
            n = sum(r["valid_states"] for r in selected)
            values.append(divide(sum(r["mean_weight"] * r["valid_states"] for r in selected), n))
        axes[2].plot(GAPS, values, "o-", color=color)
        archive = [r for r in gaps if r["method"] == method and r["diagnostic"] == "stage_end_archive"]
        for ax, metric, count in zip(panels[1],
                                     ("mean_unweighted_loss", "mean_weighted_loss", "top1_flip_rate"),
                                     ("valid_states", "valid_states", "top1_states")):
            series = []
            for i in range(len(GAPS)):
                selected = [r for r in archive if r["gap_bin"] == i and r[count]]
                series.append(divide(sum(r[metric] * r[count] for r in selected),
                                     sum(r[count] for r in selected)))
            ax.plot(GAPS, series, "o-", color=color)
    for ax, name in zip(panels[1], ("Archive unweighted loss", "Archive weighted loss",
                                     "Archive Top-1 flip rate")):
        ax.set_title(name)
    axes[0].set_ylabel("Valid states (%)")
    axes[0].set_title("Weight distribution")
    axes[1].set_title("Mean batch ESS / valid states")
    axes[1].set_xticks(range(5), ("K1", "α=0.5", "W", "α=2", "λ=0.67"))
    axes[2].set_title("Weight by action gap")
    for ax in (axes[0], axes[2], *panels[1]):
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(out / "weight_diagnostics.png", dpi=155)
    plt.close(fig)


def setup_diagnostics(base, parent):
    os.environ["MARL_PROTOCOL"] = str(parent / "protocol.json")
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "drivers/continual"), str(base / "scripts")]
    import torch as th

    th.set_num_threads(1)


def branch_diagnostics(run, parent, identity, reused):
    samples = list(gradient_samples(run, identity))
    by_metric = defaultdict(list)
    for row in samples:
        if row["value"] is not None:
            by_metric[row["phase"], row["training_task"], row["metric"]].append(row["value"])
    summaries = [dict(identity, phase=phase, training_task=task, metric=metric,
                      defined_points=len(values), mean=mean(values), median=median(values))
                 for (phase, task, metric), values in sorted(by_metric.items())]
    differences = []
    if reused:
        steps = {(r["phase"], r["t_env"]) for r in samples}
        observed = []
        for key, weight in replay_weight_statistics(run, parent, identity, steps):
            if weight is None:
                differences.append(key)
            else:
                observed.append((key, weight))
    else:
        observed = online_weights(run, identity)
    weights, gaps = aggregate_weights(observed)
    stage_weights, stage_gaps = aggregate_weights(checkpoints(run, parent, identity))
    return dict(gradients=samples, summaries=summaries, weights=weights + stage_weights,
                gaps=gaps + stage_gaps, reconstruction_differences=differences)


def prepare_controls(plan):
    base = plan.parent.parent.parent
    setup_diagnostics(base, Path(read(plan.parent / "runs.json")[0]["parent"]))
    diagnostics = {}
    source = {r["seed"]: r for r in read(plan.parent / "runs.json")}
    for seed, spec in sorted(source.items()):
        parent = Path(spec["parent"])
        for variant, field in ARCHIVED.items():
            run = Path(spec[field])
            identity = dict(run_id=run.name, method=LABELS[variant], seed=seed,
                            role="shared-branch", parent_run_id=parent.name)
            diagnostics[run.name] = branch_diagnostics(run, parent, identity, reused=variant == "k1")
    path = plan.parent / "reused_control_diagnostics.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(diagnostics, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def main(plan):
    base = plan.parent.parent.parent
    out = plan.parent / "report"
    new = read(plan.parent / "runs.json")
    out.mkdir(exist_ok=True)
    completion = {item["run_id"]: {
        "status": read(Path(item["path"]) / "status.json") if (Path(item["path"]) / "status.json").is_file() else {},
        "launcher": read(Path(item["path"]) / "launcher_status.json")
        if (Path(item["path"]) / "launcher_status.json").is_file() else {},
    } for item in new}
    (out / "terminal_status.json").write_text(json.dumps(completion, indent=2) + "\n")
    if any(r["status"].get("status") != "completed" or r["launcher"].get("exit_code") != 0
           for r in completion.values()):
        raise RuntimeError("One or more new runs lack completed training and launcher evidence")
    setup_diagnostics(base, Path(new[0]["parent"]))
    import summarize_szc_tkpr_k1_shared as shared
    from summarize_ts5_cpr_1m import auc

    shared.TASKS = TASKS

    cache = plan.parent / "reused_control_diagnostics.json"
    controls = read(cache) if cache.is_file() else {}
    shared.METHODS = METHODS
    runs, evaluations, stages, curves, gradients, summaries = [], [], [], [], [], []
    weights, gaps, reconstruction_differences = [], [], []
    out.joinpath("configs").mkdir(exist_ok=True)
    memory_hashes = {}
    for seed in (2222, 3535):
        parent = base / "runs" / f"{SOURCE}_A_seed{seed}_attempt001"
        parent_evals = list(records(parent / "evaluations.jsonl"))
        parent_id = dict(run_id=parent.name, method="Shared A", seed=seed,
                         role="shared-prefix", parent_run_id="")
        parent_s, parent_c = shared.stage_rows(parent_id, read(parent / "retention.json"),
                                               parent_evals, parent_evals)
        stages.extend(parent_s)
        curves.extend(parent_c)
        evaluations.extend(dict(parent_id, **{k:r[k] for k in (
            "phase","task","label","t_env","wins","episodes")}) for r in parent_evals)
        prefix_checkpoint = read(parent / "retention.json")["stages"][0]["checkpoint"]
        memory_hashes[parent.name] = {
            "A_memory_sha256": sha256(parent / "action_set_memory/phase0000/success.th"),
            "A_agent_sha256": sha256(parent / prefix_checkpoint / "agent.th"),
        }
        runs.append(dict(parent_id, status="completed", origin="reused", exit_code=0,
                         commit=read(parent/"launch.json")["git_commit"]))
        for variant, method in LABELS.items():
            if variant in ARCHIVED:
                run = Path(next(r[ARCHIVED[variant]] for r in new if r["seed"] == seed))
            else:
                run = Path(next(r["path"] for r in new if r["variant"] == variant and r["seed"] == seed))
            identity = dict(run_id=run.name, method=method, seed=seed,
                            role="shared-branch", parent_run_id=parent.name)
            launch = read(run / "launch.json")
            protocol = read(run / "protocol.json")
            restore = read(run / "branch_restore.json")
            if Path(restore["parent"]).name != parent.name or restore["model_hash"] != restore["parent_model_hash"]:
                raise ValueError(f"Shared-prefix provenance mismatch: {run.name}")
            from action_set_protocol import matching_shared_protocol
            if not matching_shared_protocol(read(parent / "protocol.json"), protocol):
                raise ValueError(f"Unexpected protocol change: {run.name}")
            raw_evals = list(records(run / "evaluations.jsonl"))
            retention = read(run / "retention.json")
            memory_hashes[run.name] = {
                "parent_run_id": parent.name,
                "initial_memory_hash": restore.get("parent_memory_input_hash"),
                **{f"{TASKS[i]}_memory_sha256": sha256(
                    run / "action_set_memory" / f"phase{i:04d}/success.th")
                   for i in range(1, len(TASKS) - 1)},
                **{f"{stage['task']}_agent_sha256": sha256(run / stage["checkpoint"] / "agent.th")
                   for stage in retention["stages"][1:]},
            }
            s, c = shared.stage_rows(identity, retention, parent_evals + raw_evals, raw_evals)
            for stage in s:
                stage["learning_auc_pct"], _ = auc(raw_evals, dict(stage, task=stage["training_task"]))
            if [r["phase"] for r in s] != list(range(1, len(TASKS))) or any(
                    r["learning_auc_pct"] is None for r in s):
                raise ValueError(f"Missing endpoint or AUC: {run.name}")
            stages.extend(s)
            curves.extend(c)
            evaluations.extend(dict(identity, **{k:r[k] for k in (
                "phase","task","label","t_env","wins","episodes")}) for r in raw_evals)
            record = dict(identity, status="completed", exit_code=0,
                          origin="reused" if variant in ARCHIVED else "new",
                          commit=launch["git_commit"], restore_hash=restore["model_hash"],
                          completed_global_steps=s[-1]["t_env"], trained_steps=s[-1]["t_env"]-restore["t_env"],
                          config=f"configs/{run.name}.json")
            runs.append(record)
            (out / record["config"]).write_text(json.dumps(
                dict(config=read(run/"config.json"),protocol=protocol,restore=restore),
                indent=2).replace(str(base)+"/","").replace(str(ROOT)+"/","") + "\n")
            diag = controls.get(run.name)
            if diag is None:
                diag = branch_diagnostics(run, parent, identity, reused=variant == "k1")
            gradients.extend(diag["gradients"])
            summaries.extend(diag["summaries"])
            weights.extend(diag["weights"])
            gaps.extend(diag["gaps"])
            reconstruction_differences.extend(diag["reconstruction_differences"])
    index = {(r["method"],r["seed"],r["phase"]):r for r in stages}
    paired = []
    for baseline, method in combinations(METHODS, 2):
        for seed in (2222, 3535):
            for phase in range(1, len(TASKS)):
                a, b = index[method,seed,phase], index[baseline,seed,phase]
                paired.append(dict(method=method, control_method=baseline, seed=seed, phase=phase,
                                   run_id=a["run_id"], control_run_id=b["run_id"],
                                   parent_run_id=a["parent_run_id"], **{
                                   f"delta_{k}": a[k]-b[k] if a.get(k) is not None and b.get(k) is not None else None
                                   for k in END}))
    for name, rows in (("runs",runs),("evaluations",evaluations),("stage_metrics",stages),
                       ("learning_curves",curves),("paired_metrics",paired),("gradient_samples",gradients),
                       ("gradient_diagnostics",summaries),("weight_diagnostics",weights),("gap_diagnostics",gaps)):
        csv_out(out, name, rows)
    (out/"diagnostic_audit.json").write_text(json.dumps(dict(reconstruction_mismatches=reconstruction_differences,
        weight_intervals=WEIGHTS,gap_intervals=GAPS,source_sha256=memory_hashes),ensure_ascii=False,indent=2)+"\n")
    plot_curves(out, curves)
    plot_mechanism(out, summaries, weights, gaps)
    write_report(out, index, paired)


def plot_curves(out, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), sharey=True)
    for row, seed in enumerate((2222, 3535)):
        for phase, task in enumerate(TASKS):
            ax = axes[row, phase]
            for method in ("Shared A", *METHODS):
                points = sorted((r for r in curves if r["phase"] == phase and r["seed"] == seed
                                 and r["method"] == method and r["label"] != "stage_end"),
                                key=lambda r: r["phase_steps"])
                if points:
                    ax.plot([r["phase_steps"] / 1e6 for r in points],
                            [r["win_pct"] for r in points], label=method)
            ax.set_title(f"{task} · {seed}")
            ax.set(xlim=(0, 1.01), ylim=(0, 100))
    a, b = axes[0, 1].get_legend_handles_labels()
    fig.legend(a, b, loc="upper center", ncol=5)
    fig.supxlabel("Stage environment steps (M)")
    fig.supylabel("Greedy win rate (%)")
    fig.tight_layout(rect=(.02, .03, 1, .93))
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)


def write_report(out, index, paired):
    end = len(TASKS) - 1
    lines = [
        "# TS5-1M · TKPR-K1-W 第一轮参数消融", "",
        "2222／3535 复用各自 A 前缀、等权 K1 和原线性 W。Power α=0.5、α=2 与 Lambda λ=0.67 各续训两个种子。",
        "A→E 每阶段 1M，单前馈 VDN64、RMSprop、FT、逐任务探索。后续任务各自采集成功历史。"
        "动作对筛选 min_gap=0.5，温度 1.0，q_scale_floor=0.1，k=1。有效状态至少有一个有效动作对。",
        "Power 在有效决策上归一化 g 的 α 次幂，批内平均状态权重为 1。全零间隔批次沿用等权回退。"
        "Lambda 是等权 K1，仅将全局偏好系数改为 0.67，其余组为 1.0。", "",
        "| 方法 | seed | E 末 A/B/C/D/E 胜率 % | ACC % | BWT pp | FWT pp | B–E AUC % |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for method in METHODS:
        for seed in (2222, 3535):
            row = index[method, seed, end]
            wins = " / ".join(f"{row[f'{task}_win_pct']:.2f}" for task in TASKS)
            aucs = " / ".join(f"{index[method, seed, phase]['learning_auc_pct']:.2f}"
                              for phase in range(1, len(TASKS)))
            lines.append(f"| {method} | {seed} | {wins} | {row['acc_pct']:.2f} | "
                         f"{row['bwt_pp']:.2f} | {row['fwt_pp']:.2f} | {aucs} |")
    lines.extend(["", "## 线性 W 的配对比较", "",
                  "| 对照 | E 末 ΔACC | E 末 ΔBWT | E 末 ΔFWT | B–E 平均 ΔAUC |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for method, control in ((LABELS["linear"], LABELS["power05"]),
                            (LABELS["linear"], LABELS["power2"]),
                            (LABELS["linear"], LABELS["lambda067"]),
                            (LABELS["linear"], LABELS["k1"])):
        pair = [r for r in paired if {r["method"], r["control_method"]} == {method, control}]
        sign = 1 if pair[0]["method"] == method else -1
        end_rows = [r for r in pair if r["phase"] == end]
        values = [[sign * r[key] for r in end_rows] for key in
                  ("delta_acc_pct", "delta_bwt_pp", "delta_fwt_pp")]
        values.append([mean(sign * r["delta_learning_auc_pct"] for r in pair if r["seed"] == seed)
                       for seed in (2222, 3535)])
        cells = [f"{mean(v):+.2f}（{v[0]:+.2f} / {v[1]:+.2f}）" for v in values]
        lines.append(f"| {method} − {control} | " + " | ".join(cells) + " |")
    lines.extend(["", "配对差的单位为百分点，括号内按 2222／3535 顺序列出逐种子结果。"
        "AUC 沿用 TS5-1M 的固定常规评价种子，阶段末延续最后一个常规评价值。", "",
        "权重诊断按原梯度记录间隔采样。旧 K1 权重从当次 episode ID 重算，"
        "五组在阶段末用固定八局分组测量逐档偏好损失与 Top-1 翻转率。"
        "ESS ratio 是有效状态上 (Σw)²／(nΣw²)，逐批等权。"
        "Top-1 翻转率在有效且旧 Top-1 唯一的状态上计算。梯度范数比中的偏好梯度包含全局系数 λ。", "",
        "![学习曲线](learning_curves.png)", "", "![状态权重诊断](weight_diagnostics.png)", "",
        "![梯度诊断](gradient_diagnostics.png)", "",
        "[运行清单](runs.csv) · [分阶段结果](stage_metrics.csv) · [配对指标](paired_metrics.csv) · "
        "[权重诊断](weight_diagnostics.csv) · [Gap 分档](gap_diagnostics.csv) · "
        "[梯度诊断](gradient_diagnostics.csv) · [核验](diagnostic_audit.json)", ""])
    (out / "README.md").write_text("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("--prepare-controls", action="store_true",
                        help="Compute diagnostics from the archived controls while new runs are pending")
    args = parser.parse_args()
    execute = prepare_controls if args.prepare_controls else main
    execute(args.plan.resolve())
