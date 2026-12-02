"""Export the four-method TS5 comparison from saved runs and frozen old-Q pools."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import shutil
from statistics import mean
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch as th


METHODS = {"tkpr_k1": "TKPR-K1", "aspr_pairwise": "ASPR-Pairwise",
           "aspr_pairwise_gap": "ASPR-Pairwise-Gap", "frpr": "FRPR"}
STAGES = ("S", "Z", "C", "2S3Z", "2Z3C")
PERFORMANCE = ("acc_pct", "bwt_pp", "fwt_pp", "new_task_mean_auc_pct")
KEYS = ("decision_states", "valid_states", "common_pairs", "candidate_pairs", "kept_pairs",
        "common_violations", "candidate_violations", "kept_violations")
SET_KEYS = ("good_actions", "bad_actions", "split_states")


def metrics(count):
    def fraction(num, den):
        return count[num] / count[den] if count[den] else None

    row = dict(keep_rate=fraction("kept_pairs", "candidate_pairs"),
               effective_coverage=fraction("valid_states", "decision_states"),
               kept_per_decision=fraction("kept_pairs", "decision_states"),
               kept_per_effective_state=fraction("kept_pairs", "valid_states"))
    for scope in ("common", "candidate", "kept"):
        row[scope + "_pvr"] = fraction(scope + "_violations", scope + "_pairs")
    if "good_actions" in count:
        row.update(mean_good_size=fraction("good_actions", "decision_states"),
                   mean_bad_size=fraction("bad_actions", "decision_states"),
                   split_coverage=fraction("split_states", "decision_states"))
    return row


def pair_counts(ranking, current, old, legal, decisions, group, settings):
    decisions = decisions & (legal.sum(-1) >= 2)
    normalized, _, _, _ = ranking.reference_order(old, legal, settings["q_scale_floor"])
    gap, _, common, filtered = ranking.full_rank_pairs(normalized, legal, decisions, settings)
    candidate = common
    sizes = {}
    if group == "tkpr_k1":
        top = ranking._topk_actions(old, legal, (legal.sum(-1) - 1).clamp(0, 1))
        candidate = common & (top.unsqueeze(-1) | top.unsqueeze(-2))
    elif group.startswith("aspr_"):
        good = ranking.standardized_good_mask(old, legal, settings["good_gap"], settings["q_scale_floor"])
        bad = legal & ~good
        candidate = common & (good.unsqueeze(-1) ^ good.unsqueeze(-2))
        sizes = dict(good_actions=(good.sum(-1) * decisions).sum(),
                     bad_actions=(bad.sum(-1) * decisions).sum(),
                     split_states=(decisions & good.any(-1) & bad.any(-1)).sum())
    kept = filtered & candidate
    current_gap = current.unsqueeze(-1) - current.unsqueeze(-2)
    violated = -gap.sign() * current_gap >= 0
    values = dict(decision_states=decisions.sum(), valid_states=kept.any(-1).any(-1).sum(),
                  common_pairs=common.sum(), candidate_pairs=candidate.sum(), kept_pairs=kept.sum(),
                  common_violations=(common & violated).sum(),
                  candidate_violations=(candidate & violated).sum(), kept_violations=(kept & violated).sum(),
                  **sizes)
    return Counter({key: int(value) for key, value in values.items()})


@th.no_grad()
def audit(ex, prior, run, prefix, ident, history, config, protocol, restore):
    from learners import ranking_preference as ranking

    group = ident["method"]
    args = SimpleNamespace(**config)
    args.device, args.use_cuda = "cpu", False
    scheme, groups, preprocess = prior.episode_spec(ex.read(run / "env_info.json"))
    augmented = prior.ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme
    mac = prior.REGISTRY[args.mac](augmented, groups, args)
    settings = protocol[protocol["method"]]
    pools, memory, inventories = {}, [], {}
    for phase, stage in enumerate(history["stages"]):
        path = run / "action_set_memory" / f"phase{phase:04d}" / "success.th"
        pool = th.load(path, map_location="cpu")
        origin = prefix if phase == 0 else run
        checkpoint = (origin / stage["checkpoint"] / "agent.th").resolve()
        recorded = (run / pool["reference_checkpoint"]).resolve()
        if recorded != checkpoint or pool["phase"] != phase or pool["task"] != stage["task"]:
            raise ValueError(f"Incorrect history source for phase {phase}")
        if phase == 0:
            if prior.reference_input_hash(pool) != restore["parent_memory_input_hash"] or (
                    restore["parent_memory_input_hash"] != restore["branch_memory_input_hash"]):
                raise ValueError("Shared S inputs differ")
        for source in (path, checkpoint):
            ex.sources.setdefault(str(source), dict(bytes=source.stat().st_size, sha256=prior.file_sha256(source)))
        memory.append(dict(ident, source_phase=phase, historical_task=pool["task"], origin_run_id=origin.name,
                           checkpoint=str(recorded), pool=str(path), episodes=len(pool["episodes"])))
        if phase < 4:
            pools[phase] = pool
            if group == "tkpr_k1":
                candidates = []
                for episode in pool["episodes"]:
                    batch, _ = prior.batch_episodes([episode], augmented, groups, "cpu",
                                                    include_good=False, include_old_q=True)
                    legal, decisions = prior.decision_masks(batch)
                    old = batch["old_q_values"][:, :-1]
                    candidates.append(pair_counts(ranking, old, old, legal, decisions, group,
                                                  settings)["candidate_pairs"])
                inventories[phase] = candidates

    sampled = defaultdict(Counter)
    for event in ex.lines(run / (protocol["method"] + "_updates.jsonl")):
        for row in event["historical_tasks"]:
            source = row["source_phase"]
            candidates = (sum(inventories[source][i] for i in row["episode_ids"]) if group == "tkpr_k1"
                          else row["eligible_pairs"])
            sampled[event["phase"], source, row["task"]].update(
                candidate_pairs=candidates, kept_pairs=row["valid_pairs"], decision_states=row["decision_states"],
                valid_states=row["valid_states"], updates=1, sampled_episodes=row["sampled_episodes"])
    sampled_rows = [dict(ident, phase=phase, source_phase=source, historical_task=task, **count,
                         **{key: value for key, value in metrics(count).items() if not key.endswith("_pvr")})
                    for (phase, source, task), count in sorted(sampled.items())]

    offline = []
    for stage in history["stages"][1:]:
        checkpoint = run / stage["checkpoint"] / "agent.th"
        mac.agent.load_state_dict(th.load(checkpoint, map_location="cpu"))
        for source in range(stage["phase"]):
            pool = pools[source]
            count = Counter(dict.fromkeys((*KEYS, *SET_KEYS) if group.startswith("aspr_") else KEYS, 0))
            for start in range(0, len(pool["episodes"]), 8):
                batch, _ = prior.batch_episodes(pool["episodes"][start:start + 8], augmented, groups, "cpu",
                                                include_good=False, include_old_q=True)
                legal, decisions = prior.decision_masks(batch)
                current = prior.unroll(mac, batch, batch.max_seq_length - 1)
                count.update(pair_counts(ranking, current, batch["old_q_values"][:, :-1], legal, decisions,
                                         group, settings))
            offline.append(dict(ident, phase=stage["phase"], task=stage["task"], source_phase=source,
                                historical_task=pool["task"], episodes=len(pool["episodes"]), **count,
                                **metrics(count)))
    return offline, sampled_rows, memory


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(str(value) for value in row) + " |" for row in rows)])


def plot(ex, final, stages, shared):
    short = {"tkpr_k1": "K1", "aspr_pairwise": "ASPR", "aspr_pairwise_gap": "ASPR-Gap 1.0",
             "aspr_pairwise_gap2": "ASPR-Gap 2.0",
             "frpr": "FRPR 1.0", "frpr_gap2": "FRPR 2.0"}
    labels = tuple(short[method] for method in METHODS)
    bar_labels = tuple(label.replace(" ", "\n") for label in labels)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, key, unit in zip(axes.flat, PERFORMANCE, ("ACC (%)", "BWT (pp)", "FWT (pp)", "Mean Z–E AUC (%)")):
        ax.bar(bar_labels, [mean(row[key] for row in final if row["method"] == method) for method in METHODS],
               color="#a8c8df")
        for seed, marker in ((2222, "o"), (3535, "^")):
            ax.scatter(bar_labels, [next(row[key] for row in final if row["method"] == method and row["seed"] == seed)
                                 for method in METHODS], label=str(seed), marker=marker, zorder=4)
        ax.set_ylabel(unit)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(ex.out / "performance.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for method, label in zip(METHODS, labels):
        ax.plot(STAGES, [next(r["learning_auc_pct"] for r in stages if r["method"] == method
                             and r["phase"] == phase) for phase in range(5)], marker="o", label=label)
    ax.set_ylabel("Learning AUC (%)")
    ax.legend(frameon=False, ncols=len(METHODS))
    fig.savefig(ex.out / "stage_auc.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, key, title in zip(axes.flat, ("keep_rate","effective_coverage","common_pvr","kept_pvr"),
                             ("Retained / method candidates", "Effective state coverage",
                              "Violations on all legal ordered pairs", "Violations on retained pairs")):
        ax.bar(bar_labels, [100 * shared[m].get(key, 0) if shared[m].get(key) is not None else float("nan")
                        for m in METHODS], color="#75a99d")
        ax.set_ylabel(title + " (%)")
    fig.savefig(ex.out / "shared_s_mechanism.png", dpi=180)
    plt.close(fig)


def conclude(ex, prior, plan, stages, decisions):
    perf = (*PERFORMANCE[:3], "learning_auc_pct", *(f"{task}_win_pct" for task in "ABCDE"))
    stage_means = prior.average(stages, ("method", "phase"), perf)
    final = [dict(row, new_task_mean_auc_pct=mean(s["learning_auc_pct"] for s in stages
                                                if s["run_id"] == row["run_id"] and s["phase"] > 0))
             for row in stages if row["phase"] == 4]
    final_means = {r["method"]: r for r in prior.average(final, ("method",), (*perf, *PERFORMANCE[3:]))}
    grouped = defaultdict(Counter)
    for row in decisions:
        scopes = ("own_history", "shared_S") if row["source_phase"] == 0 else ("own_history",)
        for scope in scopes:
            grouped[row["method"], row["seed"], row["phase"], scope].update(
                {key: row[key] for key in (*KEYS, *SET_KEYS) if key in row})
    seed = [dict(method=method, seed=seed, phase=phase, scope=scope, **counts, **metrics(counts))
            for (method, seed, phase, scope), counts in grouped.items()]
    mechanism = prior.average(seed, ("method", "phase", "scope"), tuple(
        dict.fromkeys(key for row in seed for key in row if key not in ("method","seed","phase","scope"))))
    shared = {r["method"]: r for r in mechanism if r["phase"] == 4 and r["scope"] == "shared_S"}
    pairs = (("frpr","tkpr_k1"), ("aspr_pairwise_gap","frpr"), ("aspr_pairwise_gap","aspr_pairwise"))
    if "frpr_gap2" in METHODS:
        pairs = (*pairs, ("frpr_gap2", "frpr"))
    if "aspr_pairwise_gap2" in METHODS:
        pairs = (*pairs, ("aspr_pairwise_gap2", "aspr_pairwise_gap"), ("aspr_pairwise_gap2", "frpr_gap2"))
    lookup = {(r["method"],r["seed"]):r for r in final}
    paired = [dict(seed=seed,method=method,reference=ref,
                   **{k: lookup[method,seed][k]-lookup[ref,seed][k] for k in PERFORMANCE})
              for method,ref in pairs for seed in (2222,3535)]
    for name, rows in (("stage_means",stage_means),("final_seed",final),
                       ("final_means",list(final_means.values())),("mechanism_seed",seed),
                       ("mechanism_means",mechanism),("paired",paired)):
        ex.csv(name + ".csv", rows, [])
    plot(ex, final, stage_means, shared)

    base = (Path.cwd() / "docs/results/comparisons/ts5-aspr-pairwise-frpr/README.md").read_text()
    headers = ("方法","ACC %","BWT pp","FWT pp","Z–E 平均 AUC %")
    perf_table = table(headers, ((METHODS[method], *(f"{final_means[method][k]:.2f}" for k in PERFORMANCE))
                                 for method in METHODS))
    def fmt(value, percentage=False):
        if value is None:
            return "—"
        return f"{value:.3%}" if percentage else f"{value:.2f}"
    count_fields = ("candidate_pairs","kept_pairs","keep_rate","effective_coverage","common_pvr",
                    "candidate_pvr","kept_pvr","kept_per_decision","mean_good_size","mean_bad_size","split_coverage")
    ratios = {"keep_rate","effective_coverage","common_pvr","candidate_pvr","kept_pvr","split_coverage"}
    mech_table = table(("方法","候选对","保留对","保留率","有效覆盖","全合法违反率","方法候选违反率",
                        "保留对违反率","对/决策","Good 大小","Bad 大小","分组覆盖"),
                       ((METHODS[m],*(fmt(shared[m].get(k), k in ratios) for k in count_fields)) for m in METHODS))
    contrasts = []
    for method,ref in pairs:
        rows = [r for r in paired if r["method"] == method and r["reference"] == ref]
        values = "，".join(f'{r["seed"]} 的 ACC {r["acc_pct"]:+.2f}、BWT {r["bwt_pp"]:+.2f}、'
                           f'FWT {r["fwt_pp"]:+.2f}、新任务 AUC {r["new_task_mean_auc_pct"]:+.2f}' for r in rows)
        contrasts.append(f"- {METHODS[method]} 相对 {METHODS[ref]} 的同种子差值（百分点）为 {values}。")
    intro = base.split("## 结果")[0]
    if "frpr_gap2" in METHODS:
        intro = intro.replace("新增六条 Z–E 分支", "新增八条 Z–E 分支")
        intro = intro.replace("| FRPR | 所有合法严格排序对 | — | 1.0 |",
                              "| FRPR | 所有合法严格排序对 | — | 1.0 |\n"
                              "| FRPR-Gap2 | 所有合法严格排序对 | — | 2.0 |")
        intro += "两条 FRPR-Gap2 是补充实验，沿用 FRPR 的配置并将 min_gap 改为 2.0。\n\n"
    if "aspr_pairwise_gap2" in METHODS:
        intro = intro.replace("新增八条 Z–E 分支", "新增十条 Z–E 分支")
        intro = intro.replace("| FRPR-Gap2 | 所有合法严格排序对 | — | 2.0 |",
                              "| FRPR-Gap2 | 所有合法严格排序对 | — | 2.0 |\n"
                              "| ASPR-Pairwise-Gap2 | Good–Bad 跨集合对 | 1.0 | 2.0 |")
        intro += "ASPR-Pairwise-Gap2 复用 1.0 的分组阈值，只将跨集合对的二次筛选提高到 2.0。\n\n"
    results = [
        f'{len(final)} 条分支及最终进程复核齐全。新增训练版本为 `{plan["commit"]}`，K1 版本为 `{plan["control_commit"]}`。',
        perf_table, "![性能](performance.png)", "![分阶段 Learning AUC](stage_auc.png)",
        "## 共享 S 历史上的最终检查点机制",
        "有效覆盖为至少保留一对的决策比例，分组覆盖为同时存在 Good 和 Bad 的比例。"
        "分母为存活且至少两个动作合法的历史决策。当前 Q 反向或打平计为违反。"
        "方法候选按各自的动作对范围取严格旧排序，统一候选则使用全合法严格旧排序。"
        "每个种子内先汇总计数和比例，再按种子等权。",
        mech_table, "![共享 S 机制](shared_s_mechanism.png)",
        "## 配对对照", "\n".join(contrasts),
        "同一共享 S 池提供固定轨迹和旧 Q。Z 起各组的轨迹及旧 Q 随策略变化。"
        "保留对违反率随各方法的筛选分母而变化。两个种子只支持描述本次配对变化。",
        "## 数据",
        "- [运行与配置](runs.csv)、[逐阶段结果](stage_metrics.csv)、[阶段均值](stage_means.csv)、"
        "[最终逐种子](final_seed.csv)、[最终均值](final_means.csv)、[同种子差值](paired.csv)。",
        "- [逐阶段检查点诊断](checkpoint_preference.csv)、[机制逐种子](mechanism_seed.csv)、"
        "[机制均值](mechanism_means.csv)、[实际采样计数](training_pairs.csv)、[历史来源](memory_provenance.csv)。",
        "- [评价计数](evaluations.csv)、[最终复核](independent_final.csv)、[调度计划](plan.json)、"
        "[原始数据指纹](source_manifest.json)。",
    ]
    (ex.out / "README.md").write_text(intro + "## 结果\n\n" + "\n\n".join(results) + "\n")


def export(plan_path, previous_exporter):
    spec = importlib.util.spec_from_file_location("prior_gap_report", previous_exporter)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    ex = prior.Export(plan_path, plan_path.parent / "report")
    plan = ex.read(plan_path)
    if any(row["method"] == "frpr_gap2" for row in plan["runs"]):
        METHODS["frpr_gap2"] = "FRPR-Gap2"
    if any(row["method"] == "aspr_pairwise_gap2" for row in plan["runs"]):
        METHODS["aspr_pairwise_gap2"] = "ASPR-Pairwise-Gap2"
    runs, stages, independent, decisions, sampled, memory, errors = [], [], [], [], [], [], []
    all_evaluations = {}
    for row in plan["runs"]:
        run, prefix = Path(row["run_dir"]), Path(row["prefix_dir"])
        ident = {key: row[key] for key in ("run_id", "prefix_id", "seed", "method", "reused")}
        try:
            launch = ex.read(run / "launch.json")
            status = ex.read(run / "status.json")
            launcher = ex.read(run / "launcher_status.json")
            restore = ex.read(run / "branch_restore.json")
            state = ex.read(prefix / "prefix_state_manifest.json")
            expected = plan["control_commit"] if row["reused"] else plan["commit"]
            if (status.get("status") != "completed" or launcher.get("exit_code") != 0
                    or launch.get("git_commit") != expected or launch.get("git_status")
                    or restore["model_hash"] != restore["parent_model_hash"]
                    or restore["prefix_checkpoint_sha256"] != state["checkpoint_sha256"]):
                raise ValueError("Unverified execution or S restore")
            protocol = ex.read(run / "protocol.json")
            config = ex.read(run / "config.json")
            sr, ev, history, branch_ev = prior.stage_metrics(ex, run, prefix, ident)
            if len(sr) != 5 or sr[-1]["t_env"] < 5000000:
                raise ValueError("Incomplete 5M training")
            final = prior.independent_evaluations(ex, run, ident, history["stages"][-1], branch_ev)
            off, samples, provenance = audit(ex, prior, run, prefix, ident, history, config, protocol, restore)
            relative = "configs/" + run.name + ".json"
            ex.json(relative, dict(config=config,protocol=protocol,launch_git_commit=expected,
                                   branch_restore=restore,prefix_state_manifest=state,status=status))
            runs.append(dict(ident,role="shared-branch",parent_run_id=prefix.name,commit=expected,config=relative,
                             algorithm=protocol["algorithm"],epsilon_on_switch=protocol["epsilon_on_switch"],
                             replay_on_switch=protocol["replay_on_switch"],cumulative_steps=sr[-1]["t_env"],
                             new_steps=sr[-1]["t_env"]-restore["t_env"],complete=True,status="completed"))
            stages.extend(sr)
            independent.extend(final)
            decisions.extend(off)
            sampled.extend(samples)
            memory.extend(provenance)
            for event in ev:
                all_evaluations[tuple(event[k] for k in ("run_id","phase","task","label","t_env"))] = event
        except Exception as error:
            errors.append(f'{run.name}: {type(error).__name__}: {error}')
    for name, rows in (("runs",runs),("stage_metrics",stages),("evaluations",list(all_evaluations.values())),
                       ("independent_final",independent),("checkpoint_preference",decisions),
                       ("training_pairs",sampled),("memory_provenance",memory)):
        ex.csv(name+".csv",rows,[])
    shutil.copyfile(plan_path,ex.out / "plan.json")
    ex.json("source_manifest.json",dict(artifact_host="rl-navigation-ubuntu",files=ex.sources))
    ready = not errors and len(runs) == len(plan["runs"])
    if ready:
        conclude(ex,prior,plan,stages,decisions)
    ex.json("execution_summary.json",dict(ready=ready,errors=errors))
    print(ex.out, len(runs), errors, flush=True)


if __name__ == "__main__":
    th.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("previous_exporter", type=Path)
    options = cli.parse_args()
    export(options.plan, options.previous_exporter)
