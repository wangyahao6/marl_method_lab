"""Offline fixed-episode selected K1 gap audit for every accepted CPR-Simple Q update."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch as th
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'drivers/continual')]
from common.runtime import episode_spec
from components.episode_buffer import ReplayBuffer
from controllers.basic_controller import BasicMAC
from learners.action_set_preference import batch_episodes,decision_masks,unroll
from learners.ranking_preference import reference_order,full_rank_pairs,_topk_actions,topk_preference


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1048576),b''):h.update(part)
    return h.hexdigest()


def episode_hash(ep):
    h=hashlib.sha256()
    for key,value in sorted(ep['data'].items()):
        if key=='old_q_values':continue
        h.update(key.encode());h.update(str((value.dtype,tuple(value.shape))).encode())
        h.update(value.contiguous().numpy().tobytes())
    h.update(str((ep.get('seed'),ep.get('index'),ep['length'])).encode())
    return h.hexdigest()


def write(out,name,rows):
    fields=list(dict.fromkeys(key for r in rows for key in r))
    with (out/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


@th.no_grad()
def native_pairs(q,legal,decisions,settings):
    normalized,scale,_,_=reference_order(q,legal,settings['q_scale_floor'])
    active=decisions & (legal.sum(-1)>=2)
    gap,_,_,eligible=full_rank_pairs(normalized,legal,active,settings)
    effective=(legal.sum(-1)-1).clamp_min(0).clamp_max(settings['k'])
    top=_topk_actions(q,legal,effective)
    anchor=top.unsqueeze(-1)|top.unsqueeze(-2)
    selected=eligible & anchor
    # Verify counts against the actual loss, including the valid-state reduction domain.
    _,count,summary=topk_preference(q,q,legal,decisions,settings)
    pair_count=int(selected.sum());state_count=int(selected.any(-1).any(-1).sum())
    if pair_count!=int(summary[2]) or state_count!=int(count):
        raise AssertionError('Native pair/state counts differ from actual topk_preference')
    near=(active[...,None,None] & legal.unsqueeze(-1) & legal.unsqueeze(-2)
          & th.ones(gap.shape[-2:],dtype=th.bool).triu(1) & anchor
          & ((gap.abs()-settings['min_gap']).abs()<=1e-5))
    return gap,selected,int(near.sum())


def distribution(values):
    values=values.double()
    if not values.numel():return dict(n=0,mean=None,median=None,p10=None,p90=None)
    q=th.quantile(values,th.tensor([.1,.5,.9],dtype=th.float64))
    return dict(n=values.numel(),mean=values.mean().item(),median=q[1].item(),p10=q[0].item(),p90=q[2].item())


def summarize(gaps,selection):
    absolute=gaps.abs().double()
    counts=selection.sum((-1,-2));valid=counts>0
    state_means=absolute.masked_fill(~selection,0).sum((-1,-2))/counts.clamp_min(1)
    result=dict(valid_pairs=int(selection.sum()),valid_states=int(valid.sum()))
    result.update({'pair_weighted_'+k:v for k,v in distribution(absolute[selection]).items()})
    result.update({'state_weighted_'+k:v for k,v in distribution(state_means[valid]).items()})
    return result


def compare_references(old,new,legal,decisions,settings):
    old_gap,old_pairs,old_near=native_pairs(old,legal,decisions,settings)
    new_gap,new_pairs,new_near=native_pairs(new,legal,decisions,settings)
    common=old_pairs & new_pairs
    old_summary=summarize(old_gap,old_pairs);new_summary=summarize(new_gap,new_pairs)
    old_common=summarize(old_gap,common);new_common=summarize(new_gap,common)
    counts=dict(common_pairs=int(common.sum()),added_pairs=int((new_pairs & ~old_pairs).sum()),
                disappeared_pairs=int((old_pairs & ~new_pairs).sum()),
                direction_flipped_common_pairs=int((common & (old_gap.sign()!=new_gap.sign())).sum()),
                old_near_threshold_pairs=old_near,new_near_threshold_pairs=new_near,
                common_valid_states=old_common['valid_states'])
    assert old_summary['valid_pairs']+counts['added_pairs']-counts['disappeared_pairs']==new_summary['valid_pairs']
    if counts['common_pairs']:
        for weighting in ('pair_weighted','state_weighted'):
            key=weighting+'_mean'
            overall=new_summary[key]-old_summary[key]
            change=new_common[key]-old_common[key]
            counts.update({weighting+'_overall_delta':overall,weighting+'_common_delta':change,
                           weighting+'_membership_component':overall-change})
    return old_summary,new_summary,old_common,new_common,counts


def analyze(output,runs_root):
    output.mkdir(parents=True,exist_ok=False)
    th.set_num_threads(1);th.manual_seed(20261201)
    sources={};audits=[];summaries=[];intersections=[];changes=[];checks=[];episode_rows=[]
    commits=set()
    def source(path):
        path=path.resolve()
        if str(path) not in sources:sources[str(path)]=dict(bytes=path.stat().st_size,sha256=sha(path))
        return path
    for seed in (2222,3535):
        run=runs_root/f'ts5_tkpr_cpr_simple_20261129_seed{seed}_attempt001'
        cfg=json.loads(source(run/'config.json').read_text());protocol=json.loads(source(run/'protocol.json').read_text())
        launch=json.loads(source(run/'launch.json').read_text());commits.add(launch['git_commit'])
        settings=cfg['tkpr_cpr_simple'];assert settings['k']==1 and settings['min_gap']==.5
        events=[json.loads(line) for line in source(run/'tkpr_cpr_simple_q_updates.jsonl').open()]
        info=json.loads(source(run/'env_info.json').read_text());scheme,groups,prep=episode_spec(info)
        scheme=ReplayBuffer(scheme,groups,1,2,preprocess=prep).scheme
        mac=BasicMAC(scheme,groups,SimpleNamespace(**dict(cfg,device='cpu',use_cuda=False)))
        per_task=defaultdict(list)
        for event in events:per_task[event['task']].append(event)
        for task,task_events in sorted(per_task.items()):
            accepted=sorted([e for e in task_events if e['gate_passed']],key=lambda e:e['phase'])
            if not accepted:continue
            creation=task_events[0]['pool_phase']
            path=source(run/f'action_set_memory/phase{creation:04d}/success.th')
            pool=th.load(path,map_location='cpu');episodes=pool['episodes']
            assert pool['task']==task and len(episodes)>0
            identities=[episode_hash(ep) for ep in episodes]
            assert len(set(identities))==len(episodes)
            assert int(pool['reference_q_phase'])==accepted[-1]['phase']
            for index,ep in enumerate(episodes):
                assert ep['original_q_values'].shape==ep['data']['old_q_values'].shape==ep['data']['avail_actions'].shape
                assert ep['reference_q_phase']==pool['reference_q_phase']
                episode_rows.append(dict(seed=seed,task=task,episode_index=index,seed_offset_episode_seed=ep.get('seed'),
                    rollout_index=ep.get('index'),length=ep['length'],environment_data_sha256=identities[index]))
            batch,_=batch_episodes(episodes,scheme,groups,'cpu',include_good=False,include_old_q=True)
            legal,decisions=decision_masks(batch)
            original=pad_sequence([ep['original_q_values'] for ep in episodes],batch_first=True)
            current=pad_sequence([ep['data']['old_q_values'] for ep in episodes],batch_first=True)
            cache={}
            def reference(phase):
                if phase==creation:
                    checkpoint=Path(pool['reference_checkpoint'])
                    if not checkpoint.is_absolute():checkpoint=run/checkpoint
                    source(checkpoint)
                    return original,'persisted_original_rollout_Q',str(checkpoint)
                accepted_event=next(e for e in accepted if e['phase']==phase)
                checkpoint=Path(accepted_event['reference_q_checkpoint'])
                if not checkpoint.is_absolute():checkpoint=run/checkpoint
                source(checkpoint)
                if phase==int(pool['reference_q_phase']):
                    return current,'persisted_current_reference_Q',str(checkpoint)
                if phase not in cache:
                    mac.agent.load_state_dict(th.load(checkpoint,map_location='cpu'));mac.agent.eval();values=[]
                    with th.no_grad():
                        for offset in range(0,len(episodes),8):
                            es=episodes[offset:offset+8]
                            chunk,_=batch_episodes(es,scheme,groups,'cpu',include_good=False,include_old_q=True)
                            predicted=unroll(mac,chunk,chunk.max_seq_length)
                            values.extend(predicted[i,:ep['data']['old_q_values'].shape[0]].clone() for i,ep in enumerate(es))
                    cache[phase]=pad_sequence(values,batch_first=True)
                return cache[phase],'checkpoint_reconstruction_not_snapshot',str(checkpoint)
            previous_phase=creation
            for event in accepted:
                phase=event['phase']
                before,before_kind,before_cp=reference(previous_phase)
                after,after_kind,after_cp=reference(phase)
                assert before.shape==after.shape==batch['old_q_values'].shape
                assert event['current_win_rate']>event['previous_best_win_rate']
                identity=dict(seed=seed,task=task,update_phase=phase,update_stage='ABCDE'[phase],pool_creation_phase=creation,
                    episodes=len(episodes),decision_states=int((decisions & (legal.sum(-1)>=2)).sum()),
                    before_reference_phase=previous_phase,after_reference_phase=phase,before_evidence=before_kind,
                    after_evidence=after_kind,both_references_directly_persisted='reconstruction' not in before_kind+after_kind,
                    before_checkpoint=str(before_cp),after_checkpoint=str(after_cp),trajectory_identity_sha256=hashlib.sha256(''.join(identities).encode()).hexdigest())
                audits.append(dict(identity,pool_path=str(path),pool_current_q_phase=pool['reference_q_phase'],
                                   intermediate_snapshots_available=False,gate_current_win_rate=event['current_win_rate'],
                                   gate_previous_best_win_rate=event['previous_best_win_rate']))
                a,b,ac,bc,count=compare_references(before[:,:-1],after[:,:-1],legal,decisions,settings)
                summaries.extend(dict(identity,reference=label,**stats) for label,stats in [('before',a),('after',b)])
                intersections.extend(dict(identity,reference=label,**stats) for label,stats in [('before',ac),('after',bc)])
                changes.append(dict(identity,old_valid_pairs=a['valid_pairs'],new_valid_pairs=b['valid_pairs'],
                                    old_valid_states=a['valid_states'],new_valid_states=b['valid_states'],**count))
                previous_phase=phase
            assert identities==[episode_hash(ep) for ep in episodes]
    specs={'src/learners/ranking_preference.py':('reference_scale','reference_order','full_rank_pairs','_topk_actions','topk_preference','_full_rank_loss'),
           'src/learners/action_set_preference.py':('batch_episodes','decision_masks','unroll'),
           'src/controllers/basic_controller.py':('BasicMAC',),
           'src/modules/agents/single_ff_rnn_agent.py':('SingleFFRNNAgent',),
           'drivers/continual/memory/cpr_simple.py':('update_pool',)}
    for commit in commits:
        for path,names in specs.items():
            old=ast.parse(subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT,text=True))
            new=ast.parse((ROOT/path).read_text());source(ROOT/path)
            for name in names:
                a=next(n for n in old.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
                b=next(n for n in new.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
                equal=ast.dump(a)==ast.dump(b);assert equal,(commit,path,name)
                checks.append(dict(training_commit=commit,path=path,symbol=name,AST_equal=equal))
    write(output,'data_audit.csv',audits);write(output,'selected_pair_gap.csv',summaries)
    write(output,'intersection_gap.csv',intersections);write(output,'pair_set_changes.csv',changes)
    write(output,'trajectory_manifest.csv',episode_rows);write(output,'code_definition_audit.csv',checks)
    for name,record in sources.items():assert sha(Path(name))==record['sha256'],name
    manifest=dict(analysis_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        training_commits=sorted(commits),analysis_seed=20261201,device='cpu',torch_version=th.__version__,
        runs_root=str(runs_root),script_sha256=sha(Path(__file__)),sources=sources,
        verification=dict(native_loss_pair_and_state_counts_match=True,input_files_unchanged=True,
                          fixed_episode_environment_data_unchanged=True,training_helper_AST_matches=True))
    (output/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    render(output,summaries,intersections,changes)
    print(json.dumps(dict(accepted_updates=len(audits),direct_before_after_events=sum(r['both_references_directly_persisted'] for r in audits),
        reconstructed_involved_events=sum(not r['both_references_directly_persisted'] for r in audits),output=str(output))))


def render(out,summaries,intersections,changes):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[f"{r['seed']}/{r['task']}@{'ABCDE'[r['update_phase']]}"+(' *' if not r['both_references_directly_persisted'] else '') for r in changes]
    x=np.arange(len(changes));fig,axs=plt.subplots(2,2,figsize=(13,7),constrained_layout=True)
    for ax,key,title in ((axs[0,0],'pair_weighted_mean','Selected native pairs: pair-weighted mean'),
                         (axs[0,1],'state_weighted_mean','Selected native pairs: state-weighted mean')):
        for kind,offset,color in [('before',-.18,'tab:blue'),('after',.18,'tab:orange')]:
            rs=[next(r for r in summaries if r['seed']==c['seed'] and r['task']==c['task'] and r['update_phase']==c['update_phase'] and r['reference']==kind) for c in changes]
            ax.bar(x+offset,[r[key] for r in rs],.36,label=kind,color=color)
        ax.set(title=title,ylabel='Absolute normalized Q-gap',xticks=x,xticklabels=labels);ax.tick_params(axis='x',rotation=40);ax.set_ylim(0,max(r[key] for r in summaries)*1.25);ax.legend()
    for kind,offset,color in [('before',-.18,'tab:blue'),('after',.18,'tab:orange')]:
        rs=[next(r for r in intersections if r['seed']==c['seed'] and r['task']==c['task'] and r['update_phase']==c['update_phase'] and r['reference']==kind) for c in changes]
        axs[1,0].bar(x+offset,[r['pair_weighted_mean'] for r in rs],.36,label=kind,color=color)
    axs[1,0].set(title='Fixed pair intersection: pair-weighted mean',ylabel='Absolute normalized Q-gap',xticks=x,xticklabels=labels);axs[1,0].tick_params(axis='x',rotation=40);axs[1,0].set_ylim(0,max(r['pair_weighted_mean'] for r in intersections)*1.25);axs[1,0].legend()
    axs[1,1].bar(x-.18,[r['added_pairs'] for r in changes],.36,label='added',color='tab:green')
    axs[1,1].bar(x+.18,[-r['disappeared_pairs'] for r in changes],.36,label='disappeared',color='tab:red')
    axs[1,1].axhline(0,color='black',lw=.5);axs[1,1].set(title='Pair membership changes',ylabel='Unordered pairs',xticks=x,xticklabels=labels);axs[1,1].tick_params(axis='x',rotation=40);axs[1,1].set_ylim(-max(r['disappeared_pairs'] for r in changes)*1.15,max(r['added_pairs'] for r in changes)*1.4);axs[1,1].legend()
    fig.suptitle('All accepted CPR-Simple updates; * includes checkpoint reconstruction',fontsize=12)
    fig.savefig(out/'selected_pair_gap.png',dpi=150);plt.close(fig)
    lines=['# CPR-Simple：更新前后实际筛选K1动作对的Q-gap','',
        'TS5-1M，训练种子2222/3535；9次历史任务门控通过的Q更新，全量使用各池保存的完整100条轨迹，不重采或截断。CPU离线分析，不导入环境、不启动训练、不更新参数。','',
        '## 数据证据','',
        '7次更新前后都可直接读取：更新前为永久保存的original_q_values，更新后为当前success.th仍保留的该次参考。3535/A的C末参考已被E末覆盖：C更新后的Q和E更新前的Q只能从C末checkpoint按完整Episode重构。这两行用*标记；不将重构当直接保存快照，也不把重构与自身重算一致当独立正确性证据。完整路径、来源阶段、输入哈希见data_audit.csv/source_manifest.json。','',
        '## 统计口径','',
        '复用reference_order（合法Q总体标准差，floor0.1）、full_rank_pairs、_topk_actions(k=1)、decision_masks；阈值abs(normalized_gap)>=0.5且非并列差0。每个状态为一个Episode/time/agent，排除padding、终止后、死亡/无有效决策及少于两个合法动作；bootstrap参与RNN重构但不参与训练Pair统计。计数与真实topk_preference返回值逐项核对，AST与实际训练版本一致。此处不是仅Top-1/Top-2的gap，而是Top-1与各合法非Top-1动作的所有筛后有效对。','',
        '动作对标识为同一轨迹/时间/agent上的无序动作端点，按上三角只计一次。集合交集也按无序端点，另记direction_flipped_common_pairs，避免把相同端点误当相同偏好方向。归一化gap取绝对值，每套Q使用其自己的原生scale，因此gap变化同时包含原始Q差与scale变化。','',
        '按Pair等权：所有筛后动作对的gap平均。按状态等权：先平均该状态所有有效Pair的gap，再平均含有效Pair的状态；无Pair状态不填零。median/P10/P90分别对Pair gap分布与状态内均值分布计算，采用float64线性分位数。交集前后使用完全相同Pair与状态分母。各自集合的均值差可能混合集合变化；pair_set_changes.csv给出交集内变化，以及总差减交集内变化的集合组成项（代数分解，非因果贡献）。不按轨迹索引推测Q来源。','',
        '| Seed/Task@更新阶段 | 前后证据 | Pair数 前→后 | Pair等权均值 前→后 | 状态等权均值 前→后 | 交集Pair等权均值 前→后 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for c,label in zip(changes,labels):
        a=next(r for r in summaries if all(r[k]==c[k] for k in ('seed','task','update_phase')) and r['reference']=='before')
        b=next(r for r in summaries if all(r[k]==c[k] for k in ('seed','task','update_phase')) and r['reference']=='after')
        ac=next(r for r in intersections if all(r[k]==c[k] for k in ('seed','task','update_phase')) and r['reference']=='before')
        bc=next(r for r in intersections if all(r[k]==c[k] for k in ('seed','task','update_phase')) and r['reference']=='after')
        lines.append(f"| {label} | {'两侧直接保存' if c['both_references_directly_persisted'] else '含checkpoint重构'} | {a['valid_pairs']}→{b['valid_pairs']} | {a['pair_weighted_mean']:.4f}→{b['pair_weighted_mean']:.4f} | {a['state_weighted_mean']:.4f}→{b['state_weighted_mean']:.4f} | {ac['pair_weighted_mean']:.4f}→{bc['pair_weighted_mean']:.4f} |")
    for key,description in [('pair_weighted_overall_delta','各自筛选集合的Pair等权均值'),('state_weighted_overall_delta','各自筛选集合的状态等权均值'),('pair_weighted_common_delta','固定交集的Pair等权均值'),('state_weighted_common_delta','固定交集的状态等权均值')]:
        pos=sum(c[key]>0 for c in changes);neg=sum(c[key]<0 for c in changes)
        direct=[c for c in changes if c['both_references_directly_persisted']]
        lines+=['',f'{description}：9次中{pos}次上升、{neg}次下降；其中7次两侧直接保存证据中{sum(c[key]>0 for c in direct)}次上升、{sum(c[key]<0 for c in direct)}次下降。']
    lines+=['','![更新前后Pair gap和集合变化](selected_pair_gap.png)','',
        '## 文件与解释边界','',
        '`selected_pair_gap.csv`：每seed/任务/更新阶段/前后参考的Pair数量、有效状态数量、两种权重的均值和分位数；`intersection_gap.csv`：交集前后相同分母统计；`pair_set_changes.csv`：新增/消失/交集/方向翻转、gap差及集合组成项；`data_audit.csv`：直接证据与重构逐行标注；`trajectory_manifest.csv`：固定完整轨迹的环境数据哈希；`code_definition_audit.csv`与`source_manifest.json`：代码版本与原始文件哈希。CSV按seed/task/update_phase排序组织，同一任务多次更新单列，不合并掩盖先后变化。','',
        '重构涉及CPU/GPU浮点差异，接近0.5阈值的Pair可能敏感；old/new_near_threshold_pairs单列统计距阈值1e-5内的原生Top-1候选Pair，不为获得趋势而改阈值。', '',
        'Gap上升不等于参考策略更正确、约束更有效或保持一定更好。也不能用E末更新解释E阶段训练。这里只有两个训练种子，9个更新事件不是9个独立训练重复；原始Q与被覆盖Q的证据强度不同。原始轨迹、Q、checkpoint和日志全部只读保留；新输出不覆盖旧分析。','',
        '复现：`python scripts/analyze_cpr_simple_selected_pair_gap.py --runs-root /home/wyh/marl_method_lab_cpr_simple/runs --output /tmp/cpr-simple-selected-gap-reexport`。输出目录必须不存在；无需SC2或GPU。','']
    (out/'analysis_report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyze(a.output.resolve(),a.runs_root.resolve())
