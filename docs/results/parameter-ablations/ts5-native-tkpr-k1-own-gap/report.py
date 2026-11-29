"""Report TS5 own-policy min-gap from saved artifacts using the frozen training code."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import shutil
from statistics import mean
import sys
from types import SimpleNamespace

import torch as th

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / name) for name in ('', 'scripts', 'src', 'drivers/continual')]
from summarize_ts5_cpr_1m import Export, auc
from common.runtime import episode_spec
from common.preference_prefix import file_sha256, reference_input_hash
from components.episode_buffer import ReplayBuffer
from controllers import REGISTRY
from learners.action_set_preference import batch_episodes, decision_masks, unroll
from learners.ranking_preference import topk_preference

TASKS = dict(zip('ABCDE', ('S', 'Z', 'C', '2S3Z', '2Z3C')))
PERF = ('acc_pct', 'bwt_pp', 'fwt_pp', 'learning_auc_pct', *(task + '_win_pct' for task in TASKS))
COUNTS = ('candidate_pairs', 'kept_pairs', 'decision_states', 'effective_states',
          'candidate_violations', 'kept_violations')


def rates(c):
    def divide(numerator, denominator):
        return c.get(numerator, 0) / c[denominator] if c.get(denominator) else None
    return dict(keep_rate=divide('kept_pairs', 'candidate_pairs'),
                coverage=divide('effective_states', 'decision_states'),
                candidate_PVR=divide('candidate_violations', 'candidate_pairs')
                if 'candidate_violations' in c else None,
                kept_PVR=divide('kept_violations', 'kept_pairs'))


def pair_stats(current, old, legal, decisions, settings):
    _, _, candidates = topk_preference(current, old, legal, decisions, dict(settings, min_gap=0))
    _, _, retained = topk_preference(current, old, legal, decisions, settings)
    values = candidates[2], retained[2], retained[3], retained[1], candidates[7], retained[7]
    return Counter(dict(zip(COUNTS, map(int, values))))


def verify_event(row):
    outcomes = row['outcomes']
    if (len(outcomes) != row['episodes'] or sum(x['won'] for x in outcomes) != row['wins']
            or not math.isclose(row['wins'] / row['episodes'], row['win_rate'])):
        raise ValueError('Evaluation episode counts do not reconcile')


def stage_metrics(ex, run, prefix, ident):
    history = ex.read(run / 'retention.json')
    prefix_history = ex.read(prefix / 'retention.json')
    branch_ev = list(ex.lines(run / 'evaluations.jsonl'))
    prefix_ev = list(ex.lines(prefix / 'evaluations.jsonl'))
    evaluation = {}
    rows = []
    for owner, events in ((ident['prefix_id'], prefix_ev), (ident['run_id'], branch_ev)):
        for row in events:
            verify_event(row)
            rate = row['wins'] / row['episodes']
            evaluation[row['label'], row['phase'], row['task']] = rate
            rows.append(dict(run_id=owner, seed=ident['seed'],
                             **{k: row[k] for k in ('phase','task','label','t_env','wins','episodes','win_rate')}))
    learned, stages = {}, []
    parent_stage = prefix_history['stages'][0]
    copied_stage = dict(history['stages'][0])
    if Path(copied_stage.pop('checkpoint')).resolve() != (prefix / parent_stage['checkpoint']).resolve() or copied_stage != {
            key: value for key, value in parent_stage.items() if key != 'checkpoint'}:
        raise ValueError('Copied S retention metrics differ from the original prefix')
    for stage in history['stages']:
        phase, task = stage['phase'], stage['task']
        seen = list(TASKS)[:phase + 1]
        wins = {name: evaluation['stage_end', phase, name] for name in seen}
        learned[task] = wins[task]
        bwt = [wins[name] - learned[name] for name in seen[:-1]]
        fwt = [evaluation['next_unseen', index - 1, name] - evaluation['initial_reference', 0, name]
               for index, name in enumerate(seen) if index]
        area, points = auc(prefix_ev if phase == 0 else branch_ev, stage)
        if not points:
            raise ValueError('Missing regular learning curve')
        result = dict(acc_pct=100 * mean(wins.values()), bwt_pp=100 * mean(bwt) if bwt else None,
                      fwt_pp=100 * mean(fwt) if fwt else None, learning_auc_pct=area)
        for name, old_name in (('acc_pct','acc_percent'), ('bwt_pp','bwt_pp'), ('fwt_pp','fwt_pp')):
            actual, expected = result[name], stage[old_name]
            if actual != expected and (actual is None or expected is None or not math.isclose(actual, expected, abs_tol=1e-8)):
                raise ValueError(f'{name} differs from retention in phase {phase}')
        stages.append(dict(ident, phase=phase, task=task, t_env=stage['t_env'], start=stage['start'],
                           auc_points=points, **result, **{name+'_win_pct': 100 * value for name, value in wins.items()}))
    return stages, rows, history, branch_ev


def independent_evaluations(ex, run, ident, last_stage, branch_ev):
    matching = []
    for path in sorted((run / 'evaluation').glob('*/results.json')):
        result = ex.read(path)
        if (result['checkpoint'] == last_stage['checkpoint'] and result['t_env'] == last_stage['t_env']
                and {row['task'] for row in result['tasks']} == set(TASKS)
                and all(row['episodes'] == 128 for row in result['tasks'])
                and ex.read(path.parent / 'launcher_status.json').get('exit_code') == 0):
            matching.append((path, result))
    if not matching:
        raise ValueError('Missing successful 128-episode final recheck')
    path, result = matching[-1]
    endpoint = {r['task']: r for r in branch_ev if r['phase'] == 4 and r['label'] == 'stage_end'}
    data = []
    for row in result['tasks']:
        verify_event(row)
        original = endpoint[row['task']]['outcomes']
        source = {(r['seed'], r['index']): r['won'] for r in original}
        observed = {(r['seed'], r['index']): r['won'] for r in row['outcomes']}
        data.append(dict(ident, evaluation_id=path.parent.name, task=row['task'], wins=row['wins'],
                         episodes=row['episodes'], win_pct=100*row['win_rate'],
                         matches_stage_end_outcomes=observed == source,
                         matches_stage_end_episode_ids=observed.keys() == source.keys()))
    return data


@th.no_grad()
def mechanism(ex, run, prefix, ident, history, config, protocol, restore):
    args = SimpleNamespace(**config)
    args.device, args.use_cuda = 'cpu', False
    scheme, groups, preprocess = episode_spec(ex.read(run / 'env_info.json'))
    augmented = ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme
    mac = REGISTRY[args.mac](augmented, groups, args)
    settings = protocol['topk_preference']
    pools, inventory, memory = {}, {}, []
    for phase in range(5):
        path = run / 'action_set_memory' / f'phase{phase:04d}'
        source = prefix / 'action_set_memory' / 'phase0000' if phase == 0 else path
        summary = ex.read(source / 'summary.json')
        pool_path = path / 'success.th'
        pool = th.load(pool_path, map_location='cpu')
        checkpoint = (prefix if phase == 0 else run) / summary['reference_checkpoint']
        recorded_path = (run / pool['reference_checkpoint']).resolve()
        expected_dir = prefix if phase == 0 else run
        expected_checkpoint = expected_dir / history['stages'][phase]['checkpoint'] / 'agent.th'
        matches = recorded_path == checkpoint.resolve() == expected_checkpoint.resolve()
        if phase == 0:
            matches = matches and (reference_input_hash(pool) == restore['parent_memory_input_hash']
                                   == restore['branch_memory_input_hash'])
        if pool['phase'] != phase or pool['task'] != history['stages'][phase]['task'] or not matches:
            raise ValueError(f'History provenance failed for phase {phase}')
        for evidence in (pool_path, recorded_path):
            ex.sources.setdefault(str(evidence), dict(bytes=evidence.stat().st_size, sha256=file_sha256(evidence)))
        memory.append(dict(ident, source_phase=phase, historical_task=pool['task'],
                           origin_run_id=expected_dir.name, pool_file=str(pool_path), checkpoint=str(recorded_path),
                           checkpoint_matches=matches, stored_wins=len(pool['episodes']),
                           requested_wins=summary['requested_wins'], failed=summary['failed'],
                           shortfall=summary['shortfall']))
        if phase == 4:
            continue
        pools[phase] = pool
        counts = []
        for episodes in pool['episodes']:
            batch, _ = batch_episodes([episodes], augmented, groups, 'cpu', include_good=False, include_old_q=True)
            legal, decisions = decision_masks(batch)
            old = batch['old_q_values'][:, :-1]
            stats = pair_stats(old, old, legal, decisions, settings)
            counts.append(stats)
        inventory[phase] = counts
    sampled = defaultdict(Counter)
    for event in ex.lines(run / 'topk_preference_updates.jsonl'):
        for row in event['historical_tasks']:
            source = row['source_phase']
            group = sampled[event['phase'], source, row['task']]
            candidates = sum(inventory[source][i]['candidate_pairs'] for i in row['episode_ids'])
            retained = sum(inventory[source][i]['kept_pairs'] for i in row['episode_ids'])
            pair_count = row['valid_pairs']
            group.update(dict(candidate_pairs=candidates, kept_pairs=pair_count,
                              decision_states=row['decision_states'], effective_states=row['valid_states'],
                              kept_violations=round(pair_count * (row['pair_violation_rate'] or 0)),
                              updates=1, sampled_episodes=row['sampled_episodes'],
                              native_count_disagreements=int(retained != pair_count)))
    sampled_rows = [dict(ident, phase=phase, source_phase=source, historical_task=task, **totals,
                         **rates(totals)) for (phase, source, task), totals in sorted(sampled.items())]
    offline = []
    for stage in history['stages'][1:]:
        checkpoint = run / stage['checkpoint'] / 'agent.th'
        mac.agent.load_state_dict(th.load(checkpoint, map_location='cpu'))
        for source in range(stage['phase']):
            pool = pools[source]
            counts = Counter()
            for start in range(0, len(pool['episodes']), 8):
                episodes = pool['episodes'][start:start+8]
                batch, _ = batch_episodes(episodes, augmented, groups, 'cpu', include_good=False, include_old_q=True)
                legal, decisions = decision_masks(batch)
                current = unroll(mac, batch, batch.max_seq_length - 1)
                counts.update(pair_stats(current, batch['old_q_values'][:, :-1], legal, decisions, settings))
            offline.append(dict(ident, phase=stage['phase'], task=stage['task'], t_env=stage['t_env'],
                                source_phase=source, historical_task=pool['task'], episodes=len(pool['episodes']),
                                **counts, **rates(counts)))
    return offline, sampled_rows, memory


def average(rows, dimensions, keys):
    by = defaultdict(list)
    for row in rows:
        by[tuple(row[k] for k in dimensions)].append(row)
    result = []
    for key, items in sorted(by.items()):
        out = dict(zip(dimensions, key), n_seeds=len({item['seed'] for item in items}))
        for metric in keys:
            values = [row[metric] for row in items if row.get(metric) is not None]
            out[metric] = mean(values) if values else None
        result.append(out)
    return result


def table(rows, fields):
    lines = ['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |']
    for row in rows:
        values = [row.get(key) for key in fields]
        lines.append('| ' + ' | '.join('—' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)
                                      for v in values) + ' |')
    return '\n'.join(lines)


def summarize_mechanism(rows):
    grouped = defaultdict(Counter)
    for row in rows:
        phase = row['phase']
        for scope in ('own_history', 'shared_S') if row['source_phase'] == 0 else ('own_history',):
            key = row['min_gap'], row['seed'], row['run_id'], phase, scope
            grouped[key].update({k: row[k] for k in COUNTS if k in row})
    return [dict(min_gap=gap, seed=seed, run_id=rid, phase=phase, scope=scope, **counts, **rates(counts))
            for (gap, seed, rid, phase, scope), counts in sorted(grouped.items())]


def render(ex, manifest, runs, stage_means, final, mechanism_means, paired, warnings):
    ready = len(final) == 10
    final_means = [row for row in stage_means if row['phase'] == 4]
    shared = [row for row in mechanism_means if row['phase'] == 4 and row['scope'] == 'shared_S']
    own = [row for row in mechanism_means if row['phase'] == 4 and row['scope'] == 'own_history']
    mechanism_fields = ('min_gap','n_seeds','candidate_pairs','kept_pairs','keep_rate','coverage','candidate_PVR','kept_PVR')
    lines = [
        '# TS5-1M 原生 TKPR-K1 自采历史 min-gap 消融',
        '',
        '**状态**　' + ('十条分支及独立进程复核均已核验。' if ready else '结果待核验或仍有缺项。'),
        '',
        '序列 S → Z → C → 2S3Z → 2Z3C。每阶段名义 1M 环境步，在完整回合结束后切换。'
        '种子 2222、3535 各复用同一个 S 全状态前缀和 S 成功轨迹；从 Z 起各分支用自己的阶段末策略采集历史。'
        '原生 topk_preference(k=1)，单前馈层 VDN64、RMSprop、FT TD 回放、每任务重启 ε。'
        '权重与温度均为 1，历史决策的合法动作旧 Q 标准差下限为 0.1，每次辅助更新跨历史任务共采样 8 局。',
        '',
        '训练版本为 `' + manifest['commit'] + '`。gap=0.5 复用同版本的 11 月 24 日共享前缀 K1 两条运行，'
        '另外四个 gap 从同一前缀新跑八条。11 月 26 日的 gap=0/0.5 使用 VDN-FT 固定历史池，未纳入本表。',
        '',
        'A/B/C/D/E 分别对应 ' + ' / '.join(TASKS.values()) + '。ACC、胜率和 Learning AUC 单位为 %，'
        'BWT/FWT 单位为百分点。AUC 采用常规同种子块评价做梯形积分，末次常规评价保持至实际阶段末。'
        '独立进程复核沿用最终阶段末评价种子，最终比较取主训练评价。',
        '',
        '## 最终性能',
        '',
        table(final, ('min_gap','seed', *PERF)),
        '',
        '### 跨训练种子均值',
        '',
        table(final_means, ('min_gap','n_seeds', *PERF)),
        '',
        '## 历史偏好机制',
        '',
        '候选为原生 K1 在 min_gap=0 下的严格旧排序对，保留对采用各组实际 gap。'
        '覆盖率分母为存活、至少两项合法动作的实际历史决策。当前 Q 排序翻转或打平计为违反。'
        '检查点审计对各阶段末的策略重放当时可用的每条旧轨迹一次，同时使用候选集和保留集计算违反率。'
        '训练采样表按实际 episode 索引恢复候选数、按训练日志累积保留对和覆盖率，含重复采样。'
        '训练中间模型只记录保留对违反率，候选集违反率来自阶段端点。两种表中的比例均先在每个种子内按分母汇总，再等权平均。',
        '',
        '### 最终检查点在共享 S 历史上的均值',
        '',
        table(shared, mechanism_fields),
        '',
        '### 最终检查点在各自 S–2S3Z 历史上的均值',
        '',
        table(own, mechanism_fields),
        '',
    ]
    if ready:
        lines.extend(interpret(final, paired, shared))
    lines.extend(['## 调度记录', '',
                  '首次提交的路径别名与启动器要求不符，任务在创建训练产物前退出。'
                  '第二次提交只修正调度路径并使用独立 attempt002 ID。'
                  '两份原始计划和尝试记录均保留在 Ubuntu。',
                  '', '- [首次调度计划](initial_dispatch_plan.json)。', ''])
    if warnings:
        lines.extend(['## 待核验项', '', *('- ' + warning for warning in warnings), ''])
    lines.extend([
        '## 数据',
        '',
        '- [运行清单](runs.csv)、[阶段逐种子指标](stage_metrics.csv)、[阶段种子均值](stage_means.csv)、'
        '[相对 0.5 的同种子差值](paired_vs_05.csv)。',
        '- [评价计数](evaluations.csv)、[独立进程最终复核](independent_final.csv)。',
        '- [阶段及历史任务的检查点诊断](checkpoint_preference.csv)、[逐种子机制汇总](checkpoint_seed.csv)、'
        '[机制均值](checkpoint_means.csv)、[真实训练采样](training_pair_counts.csv)、[训练采样逐种子汇总](training_pair_seed.csv)、'
        '[训练采样阶段均值](training_pair_means.csv)、[历史采集来源](memory_provenance.csv)。',
        '- [完整任务计划](plan.json)、[实际配置快照目录](configs/)、[原始数据位置及文件指纹](source_manifest.json)。',
        '',
    ])
    (ex.out / 'README.md').write_text('\n'.join(lines), encoding='utf-8')


def interpret(final, paired, shared):
    by_gap = defaultdict(list)
    for row in paired:
        if row['min_gap'] != .5:
            by_gap[row['min_gap']].append(row)
    lines = ['## 配对观察', '']
    if shared:
        lo, hi = shared[0], shared[-1]
        lines.append(f'共享 S 面板上，gap 从 {lo["min_gap"]:g} 增至 {hi["min_gap"]:g}，'
                     f'平均保留 {lo["kept_pairs"]:.0f} → {hi["kept_pairs"]:.0f} 对，'
                     f'有效覆盖率 {lo["coverage"]:.1%} → {hi["coverage"]:.1%}。'
                     f'同一候选集的最终违反率为 {lo["candidate_PVR"]:.1%} → {hi["candidate_PVR"]:.1%}，'
                     f'筛后的违反率为 {lo["kept_PVR"]:.1%} → {hi["kept_PVR"]:.1%}。'
                     'Z 及之后各分支的成功历史和旧 Q 随训练改变，组间违反率同时反映轨迹来源和排序变化。')
        lines.append('')
    for gap, items in sorted(by_gap.items()):
        changes = '；'.join(
            f'{row["seed"]} 的 ACC {row["acc_pct"]:+.2f}、BWT {row["bwt_pp"]:+.2f}、'
            f'FWT {row["fwt_pp"]:+.2f}、Z–2Z3C 平均 AUC {row["new_task_mean_auc_pct"]:+.2f}'
            for row in items)
        lines.append(f'- gap={gap:g} 相对 0.5 的配对变化（百分点）为 {changes}。')
    scores = {}
    metrics = ('acc_pct', 'bwt_pp', 'new_task_mean_auc_pct')
    for gap in sorted({row['min_gap'] for row in final}):
        group = [row for row in final if row['min_gap'] == gap]
        scores[gap] = tuple(mean(row[key] for row in group) for key in metrics)
    frontier = []
    for gap, point in scores.items():
        if not any(all(a >= b for a, b in zip(other, point)) and any(a > b for a, b in zip(other, point))
                   for other in scores.values()):
            frontier.append(f'{gap:g}')
    lines.extend(['', '## 阈值取值', '',
                  '按两种子平均的最终 ACC、最终 BWT 和新任务学习 AUC，'
                  '观测到的 Pareto 前沿包括 ' + '、'.join(frontier) + '。'])
    for metric, label in zip(metrics, ('最终 ACC', '最终 BWT', 'Z–2Z3C 平均 AUC')):
        pos = metrics.index(metric)
        champion = max(point[pos] for point in scores.values())
        values = '、'.join(f'{gap:g}' for gap, point in scores.items() if point[pos] == champion)
        lines.append(f'- {label}的最高均值为 {champion:.2f}，对应 gap {values}。')
    lines.append('')
    lines.append('结合共享 S 的候选对违反率和上面的逐种子方向判断前沿点的取舍。'
                 '两个种子只有两次成对训练，结果支持比较已测离散阈值，连续区间仍缺少证据。')
    return lines + ['']


def export(plan_path, output, reuse_only):
    ex = Export(plan_path, output)
    manifest = ex.read(plan_path)
    shutil.copyfile(plan_path, output / 'plan.json')
    for name in ('plan.json',):
        if plan_path.name != name and (plan_path.parent / name).is_file():
            shutil.copyfile(plan_path.parent / name, output / 'initial_dispatch_plan.json')
    defaults = {item['seed']: Path(item['run_dir']) for item in manifest['runs'] if item['reused']}
    source_files = ('src/learners/ranking_preference.py', 'src/learners/q_learner.py',
                    'drivers/continual/action_set_train.py', 'drivers/continual/action_set_protocol.py')
    source_hashes = {name: file_sha256(ROOT / name) for name in source_files}
    prefix_ids = set()
    runs, stages, all_ev, independent, checkpoint, sampled, memory, warnings = [], [], {}, [], [], [], [], []
    for item in manifest['runs']:
        if reuse_only and not item['reused']:
            continue
        run, prefix = Path(item['run_dir']), Path(item['prefix_dir'])
        ident = {k: item[k] for k in ('run_id','prefix_id','seed','min_gap','reused')}
        status = ex.read(run / 'status.json')
        launch = ex.read(run / 'launch.json')
        launcher = ex.read(run / 'launcher_status.json')
        protocol = ex.read(run / 'protocol.json')
        config = ex.read(run / 'config.json')
        restore = ex.read(run / 'branch_restore.json')
        state = ex.read(prefix / 'prefix_state_manifest.json')
        relative_config = 'configs/' + run.name + '.json'
        ex.json(relative_config, dict(launch_git_commit=launch.get('git_commit'), protocol=protocol,
                                      config=config, status=status, launcher_status=launcher,
                                      branch_restore=restore, prefix_state_manifest=state,
                                      final_state_manifest=ex.read(run / 'final_state_manifest.json')))
        row = dict(ident, parent_run_id=prefix.name, commit=launch.get('git_commit'),
                   algorithm=protocol.get('algorithm'), method=protocol.get('method'),
                   epsilon_on_switch=protocol.get('epsilon_on_switch'), replay_on_switch=protocol.get('replay_on_switch'),
                   config=relative_config, complete=False, status=status.get('status', 'pending'),
                   cumulative_steps=status.get('t_env'),
                   new_steps=status['t_env']-restore['t_env'] if status.get('t_env') and restore else None)
        runs.append(row)
        if prefix.name not in prefix_ids:
            prefix_ids.add(prefix.name)
            prefix_protocol = ex.read(prefix / 'protocol.json')
            prefix_status = ex.read(prefix / 'status.json')
            prefix_launch = ex.read(prefix / 'launch.json')
            prefix_config = 'configs/' + prefix.name + '.json'
            ex.json(prefix_config, dict(launch_git_commit=prefix_launch.get('git_commit'), protocol=prefix_protocol,
                                       config=ex.read(prefix / 'config.json'), status=prefix_status,
                                       prefix_state_manifest=state))
            runs.append(dict(run_id=prefix.name, prefix_id=prefix.name, seed=item['seed'],
                             role='shared-prefix', reused=True, config=prefix_config,
                             commit=prefix_launch.get('git_commit'), algorithm=prefix_protocol.get('algorithm'),
                             method=prefix_protocol.get('method'), epsilon_on_switch=prefix_protocol.get('epsilon_on_switch'),
                             replay_on_switch=prefix_protocol.get('replay_on_switch'), status=prefix_status.get('status'),
                             cumulative_steps=prefix_status.get('t_env'), new_steps=0,
                             complete=prefix_status.get('status') == 'completed'))
        row['role'] = 'shared-branch'
        try:
            if status.get('status') != 'completed' or launcher.get('exit_code') != 0:
                raise ValueError('Training or launcher is incomplete')
            if launch.get('git_commit') != manifest['commit'] or launch.get('git_status'):
                raise ValueError('Training source does not match the pinned clean worktree')
            if protocol['method'] != 'topk_preference' or protocol['topk_preference']['k'] != 1 or protocol['topk_preference']['min_gap'] != item['min_gap']:
                raise ValueError('Native method or gap mismatch')
            target_protocol = ex.read(defaults[item['seed']] / 'protocol.json')
            target_protocol['topk_preference']['min_gap'] = item['min_gap']
            target_config = ex.read(defaults[item['seed']] / 'config.json')
            target_config['topk_preference']['min_gap'] = item['min_gap']
            target_config['local_results_path'] = config['local_results_path']
            if protocol != target_protocol or config != target_config:
                raise ValueError('Effective protocol or runtime settings differ beyond min_gap')
            if any(launch['source_sha256'][name] != sha for name, sha in source_hashes.items()):
                raise ValueError('Launch source hash differs from pinned code')
            if (restore['prefix_checkpoint_sha256'] != state['checkpoint_sha256']
                    or restore['model_hash'] != restore['parent_model_hash']):
                raise ValueError('Recorded restored model differs from the shared S prefix')
            stage_rows, evaluations, history, branch_ev = stage_metrics(ex, run, prefix, ident)
            if len(stage_rows) != 5 or stage_rows[-1]['t_env'] < 5000000:
                raise ValueError('Missing nominal 5M run end')
            final_eval = independent_evaluations(ex, run, ident, history['stages'][-1], branch_ev)
            offline_rows, actual_rows, memory_rows = mechanism(ex, run, prefix, ident, history, config, protocol, restore)
            stages.extend(stage_rows)
            for record in evaluations:
                all_ev[record['run_id'],record['phase'],record['task'],record['label'],record['t_env']] = record
            independent.extend(final_eval)
            checkpoint.extend(offline_rows)
            sampled.extend(actual_rows)
            memory.extend(memory_rows)
            row['complete'] = True
            if not actual_rows or any(record['native_count_disagreements'] for record in actual_rows):
                warnings.append(run.name + ' 训练日志保留数与离线索引核对存在差异')
        except Exception as error:
            warnings.append(f'{run.name} — {type(error).__name__}: {error}')
    stage_means = average(stages, ('min_gap','phase'), PERF)
    final = [row for row in stages if row['phase'] == 4]
    auc_by = defaultdict(list)
    for row in stages:
        if row['phase'] > 0:
            auc_by[row['run_id']].append(row['learning_auc_pct'])
    for row in final:
        row['new_task_mean_auc_pct'] = mean(auc_by[row['run_id']])
    default = {row['seed']: row for row in final if row['min_gap'] == .5}
    paired = [dict(seed=row['seed'], min_gap=row['min_gap'], run_id=row['run_id'],
                   control_run_id=default[row['seed']]['run_id'],
                   **{k: row[k] - default[row['seed']][k] for k in (*PERF, 'new_task_mean_auc_pct')})
              for row in final if row['seed'] in default]
    checkpoint_seed = summarize_mechanism(checkpoint)
    rate_keys = ('keep_rate','coverage','candidate_PVR','kept_PVR')
    checkpoint_means = average(checkpoint_seed, ('min_gap','phase','scope'), (*COUNTS, *rate_keys))
    sampled_totals = [row for row in summarize_mechanism(sampled) if row['scope'] == 'own_history']
    sampled_means = average(sampled_totals, ('min_gap','phase'), (*COUNTS,*rate_keys))
    for name, rows in (
        ('runs', runs), ('stage_metrics', stages), ('stage_means', stage_means), ('seed_summary', final),
        ('evaluations', list(all_ev.values())), ('paired_vs_05', paired), ('independent_final', independent),
        ('checkpoint_preference', checkpoint), ('checkpoint_seed', checkpoint_seed), ('checkpoint_means', checkpoint_means),
        ('training_pair_counts', sampled), ('training_pair_seed', sampled_totals), ('training_pair_means', sampled_means),
        ('memory_provenance', memory),
    ):
        ex.csv(name + '.csv', rows, [])
    ex.json('source_manifest.json', dict(artifact_host='rl-navigation-ubuntu', training_source_sha256=source_hashes, files=ex.sources,
                                        run_roots=[dict(run_dir=r['run_dir'], prefix_dir=r['prefix_dir']) for r in manifest['runs']]))
    ex.json('execution_summary.json', dict(ready=len(final) == 10, warnings=warnings))
    render(ex, manifest, runs, stage_means, final, checkpoint_means, paired, warnings)
    print(output, len(final), 'completed runs', warnings, flush=True)


if __name__ == '__main__':
    th.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--reuse-only', action='store_true')
    args = parser.parse_args()
    export(args.plan, args.plan.parent / ('reuse_audit' if args.reuse_only else 'report'), args.reuse_only)
