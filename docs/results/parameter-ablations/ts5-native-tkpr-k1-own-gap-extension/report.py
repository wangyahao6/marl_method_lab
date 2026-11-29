"""Combine the prior five-gap archive with six new branches using its artifact exporter."""
import argparse
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import shutil
from statistics import mean
import tempfile

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import torch as th


GAPS = (0, .25, .5, .75, 1, 1.25, 1.5, 2)
SEEDS = (2222, 3535)
BASE_COMMIT = '0cfbb5871df601d26b79e928b30bf959c22ef6ba'
STAGES = ('S', 'Z', 'C', '2S3Z', '2Z3C')
METRICS = ('acc_pct', 'bwt_pp', 'fwt_pp', 'new_task_mean_auc_pct')
MECHANISM = ('keep_rate', 'coverage', 'candidate_PVR', 'kept_PVR')
FILES = ('runs', 'evaluations', 'stage_metrics', 'stage_means', 'seed_summary', 'independent_final',
         'checkpoint_preference', 'checkpoint_seed', 'checkpoint_means', 'training_pair_counts',
         'training_pair_seed', 'training_pair_means', 'memory_provenance')


def read_csv(directory, key):
    with (directory / (key + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(directory, key, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / (key + '.csv')).open('w', newline='') as stream:
        out = csv.DictWriter(stream, fields, lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def plot(directory, filename, panels):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), layout='constrained')
    for ax, (label, curves) in zip(axes.flat, panels):
        for name, values in curves.items():
            xs, ys = zip(*sorted(values.items()))
            ax.plot(xs, ys, marker='o', linewidth=2.2 if name == 'Mean' else 1.1, label=name)
        ax.axvline(1, color='0.7', linewidth=0.8, linestyle='--')
        ax.set(xlabel='min_gap', ylabel=label, xticks=GAPS)
        ax.grid(alpha=0.2)
        if len(curves) > 1:
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(directory / filename, dpi=200)
    plt.close(fig)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *('| ' + ' | '.join(str(value) for value in row) + ' |' for row in rows)])


def compare(directory, data):
    final = {(int(r['seed']), float(r['min_gap'])): r for r in data['seed_summary']}
    metrics = (*METRICS, 'learning_auc_pct', *(task + '_win_pct' for task in 'ABCDE'))
    means = {gap: {key: mean(float(final[seed, gap][key]) for seed in SEEDS)
                   for key in metrics} for gap in GAPS}
    write_csv(directory, 'final_means', [dict(min_gap=gap, n_seeds=2, **means[gap]) for gap in GAPS])
    paired = []
    for gap in GAPS:
        for seed in SEEDS:
            run, default = final[seed, gap], final[seed, 1]
            paired.append(dict(seed=seed, min_gap=gap, run_id=run['run_id'], control_run_id=default['run_id'],
                               **{key: float(run[key]) - float(default[key]) for key in metrics}))
    write_csv(directory, 'paired_vs_10', paired)
    labels = ('Final ACC (%)', 'Final BWT (pp)', 'Final FWT (pp)', 'Mean Z–2Z3C learning AUC (%)')
    plot(directory, 'performance.png', [(label, {**{str(seed): {gap: float(final[seed, gap][key])
                       for gap in GAPS} for seed in SEEDS}, 'Mean': {gap: means[gap][key] for gap in GAPS}})
                                         for key, label in zip(METRICS, labels)])
    final_mechanism = {(r['scope'], float(r['min_gap'])): r for r in data['checkpoint_means']
                       if r['phase'] == '4'}
    mechanism_labels = ('Kept pairs (%)', 'Effective state coverage (%)',
                        'All candidate violations (%)', 'Kept-pair violations (%)')
    plot(directory, 'mechanism.png', [
        (label, {shown: {gap: 100 * float(final_mechanism[scope, gap][key])
                         for gap in GAPS if final_mechanism[scope, gap][key] != ''}
                 for scope, shown in (('shared_S', 'Shared S history'), ('own_history', 'Own S–2S3Z history'))})
        for key, label in zip(MECHANISM, mechanism_labels)])
    stage = {(float(r['min_gap']), int(r['phase'])): float(r['learning_auc_pct'])
             for r in data['stage_means']}
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    for phase, task in enumerate(STAGES):
        ax.plot(GAPS, [stage[gap, phase] for gap in GAPS], marker='o', label=task)
    ax.set(xlabel='min_gap', ylabel='Learning AUC (%)', xticks=GAPS)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncols=5)
    fig.savefig(directory / 'stage_learning_auc.png', dpi=200)
    plt.close(fig)
    summary = table(('min_gap', 'ACC %', 'BWT pp', 'FWT pp', 'Z–2Z3C 平均 AUC %'),
                    ((f'{gap:g}', *(f'{means[gap][key]:.2f}' for key in METRICS)) for gap in GAPS))
    shared = table(('min_gap', '保留率', '状态覆盖率', '候选对违反率', '保留对违反率'),
                   ((f'{gap:g}', *(f'{float(final_mechanism["shared_S", gap][key]):.3%}'
                                   if final_mechanism['shared_S', gap][key] else '—'
                                   for key in MECHANISM)) for gap in GAPS))
    findings = []
    for key, label in zip(METRICS, ('最终 ACC', '最终 BWT', '最终 FWT', 'Z–2Z3C 平均学习 AUC')):
        peak = max(means[gap][key] for gap in GAPS)
        best = '、'.join(f'{gap:g}' for gap in GAPS if means[gap][key] == peak)
        findings.append(f'- {label}的最高均值为 {peak:.2f}，对应 gap {best}。')
    for gap in GAPS[5:]:
        pair = [row for row in paired if row['min_gap'] == gap]
        changes = '，'.join(f'{r["seed"]} 的 ACC {r["acc_pct"]:+.2f}、BWT {r["bwt_pp"]:+.2f}、'
                            f'FWT {r["fwt_pp"]:+.2f}、新任务 AUC {r["new_task_mean_auc_pct"]:+.2f}' for r in pair)
        findings.append(f'- gap={gap:g} 相对 1.0 的同种子变化（百分点）为 {changes}。')
    lower = [gap for gap in GAPS[5:] if all(float(final[seed, gap]['acc_pct']) < float(final[seed, 1]['acc_pct'])
                                           for seed in SEEDS)]
    peaks = [gap for gap in GAPS if means[gap]['acc_pct'] == max(m['acc_pct'] for m in means.values())]
    confirmed = [gap for gap in GAPS if gap > max(peaks)
                 and all(float(final[seed, gap]['acc_pct']) < float(final[seed, max(peaks)]['acc_pct'])
                         for seed in SEEDS)]
    if confirmed:
        findings.append(f'- 平均 ACC 的最高测试点为 {max(peaks):g}。更高的 {confirmed[0]:g} 在两个种子'
                        '上都低于该点，提示这一段出现回落。')
    else:
        findings.append('- 最高平均 ACC 的测试点以上，已有点尚未呈现两个种子一致的 ACC 回落。')
    if lower:
        findings.append('- 相对 1.0，两个种子 ACC 均下降的扩展值为 ' + '、'.join(f'{x:g}' for x in lower) + '。')
    findings.append('- 两个配对训练种子和离散阈值只能定位已测点间的变化。共享 S 的候选集固定，'
                    'Z 起各组的轨迹及旧 Q 随策略变化，保留对违反率也随分母改变。')
    return summary, shared, findings


def export(plan_path, baseline_dir, previous_exporter, protocol_note):
    plan = json.loads(plan_path.read_text())
    spec = importlib.util.spec_from_file_location('previous_gap_report', previous_exporter)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    output = plan_path.parent / 'report'
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='new_gap_export_', dir=plan_path.parent) as scratch:
        fresh = Path(scratch)
        previous.export(plan_path, fresh, reuse_only=False)
        status = json.loads((fresh / 'execution_summary.json').read_text())
        final = read_csv(fresh, 'seed_summary')
        new_items = [r for r in plan['runs'] if not r['reused']]
        finished = {r['run_id'] for r in final}
        missing = [r['run_id'] for r in new_items if r['run_id'] not in finished]
        ready = not missing and len(finished) == 8
        (output / 'execution_summary.json').write_text(json.dumps(
            dict(ready=ready, missing=missing, warnings=status['warnings'], baseline_commit=BASE_COMMIT),
            ensure_ascii=False, indent=2) + '\n')
        if not ready:
            print('Incomplete terminal evidence:', missing, status['warnings'], flush=True)
            return
        data = {}
        for key in FILES:
            old = read_csv(baseline_dir, key)
            if key == 'evaluations':
                accepted = {r['run_id'] for r in new_items}
                new = [r for r in read_csv(fresh, key) if r['run_id'] in accepted]
            else:
                new = [r for r in read_csv(fresh, key) if r.get('min_gap') and float(r['min_gap']) > 1]
            data[key] = old + new
            write_csv(output, key, data[key])
        (output / 'configs').mkdir(exist_ok=True)
        for row in new_items:
            name = row['run_id'] + '.json'
            shutil.copyfile(fresh / 'configs' / name, output / 'configs' / name)
        shutil.copyfile(fresh / 'source_manifest.json', output / 'source_manifest.json')
    shutil.copyfile(plan_path, output / 'plan.json')
    shutil.copyfile(plan_path.parent / 'shared_s_threshold_audit.csv', output / 'shared_s_threshold_audit.csv')
    for run in data['runs']:
        if run.get('min_gap', '') == '' or float(run['min_gap']) <= 1:
            run['config'] = '../ts5-native-tkpr-k1-own-gap/' + run['config']
    write_csv(output, 'runs', data['runs'])
    result, shared, findings = compare(output, data)
    status = json.loads((output / 'execution_summary.json').read_text())
    note = protocol_note.read_text().split('## 运行与汇总')[0].rstrip()
    links = (
        '- [运行](runs.csv)、[逐种子阶段指标](stage_metrics.csv)、[阶段均值](stage_means.csv)、'
        '[最终均值](final_means.csv)、[相对 1.0 的配对差](paired_vs_10.csv)。\n'
        '- [逐阶段检查点诊断](checkpoint_preference.csv)、[机制逐种子汇总](checkpoint_seed.csv)、'
        '[机制均值](checkpoint_means.csv)、[真实训练采样](training_pair_counts.csv)、[采样均值](training_pair_means.csv)。\n'
        '- [评价计数](evaluations.csv)、[最终复核](independent_final.csv)、[轨迹来源](memory_provenance.csv)、'
        '[调度计划](plan.json)、[运行证据位置与指纹](source_manifest.json)。')
    report = [note, '## 八组终态', f'六条新增分支及其最终复核齐全，统一并入原五组的十条分支。'
              f' ACC 和 AUC 为百分比，BWT/FWT 为百分点。原五组数据来自前一批归档（`{BASE_COMMIT}`）。',
              result, '![最终性能](performance.png)', '![阶段学习 AUC](stage_learning_auc.png)',
              '## 历史偏好机制',
              '最终检查点评估在共享 S 上使用同一固定候选集。保留对通过各组阈值，当前 Q 翻转或打平计为违反。'
              '比例在每个种子内按对应分母汇总，再对种子等权平均。',
              shared, '![候选和保留对违反率、保留率及覆盖率](mechanism.png)',
              '## 阈值与回落', '\n'.join(findings), '## 数据', links]
    if status['warnings']:
        report.extend(['## 核验说明', '\n'.join('- ' + warning for warning in status['warnings'])])
    (output / 'README.md').write_text('\n\n'.join(report) + '\n')
    print(output, 'six new and ten existing branches exported', flush=True)


if __name__ == '__main__':
    th.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('plan', 'baseline', 'previous_exporter', 'protocol_note'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.plan, args.baseline, args.previous_exporter, args.protocol_note)
