"""Unified Hinge/Softplus report; checkpoint diagnostics are offline and environment-free."""
import argparse,csv,json,sys,subprocess
from pathlib import Path
from statistics import mean,stdev
from types import SimpleNamespace

import numpy as np
import torch as th
from torch.nn.utils.rnn import pad_sequence
import report_k1_per_task8 as base

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'drivers/continual')]
from common.runtime import episode_spec
from components.episode_buffer import ReplayBuffer
from controllers.basic_controller import BasicMAC
from learners.action_set_preference import batch_episodes,decision_masks,unroll
from learners.ranking_preference import topk_pair_gap_values


def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(path,rows):base.write(path,rows)
def moments(values):return f'{mean(values):.2f} ± {stdev(values):.2f}' if len(values)>1 else f'{mean(values):.2f}' if values else 'N/A'


@th.no_grad()
def checkpoint_gaps(plan,out):
    th.set_num_threads(1);th.manual_seed(20261201)
    rows=[];sources={}
    def source(path):
        path=path.resolve()
        if str(path) not in sources:sources[str(path)]=dict(bytes=path.stat().st_size,sha256=base.digest(path))
        return path
    for seed in plan['seeds']:
        control=Path(plan['baseline_runs'][str(seed)])
        canonical={t:th.load(source(control/f'action_set_memory/phase{t:04d}/success.th'),map_location='cpu')['episodes'] for t in range(4)}
        cases=[('TKPR-CPR-Simple',control,'tkpr_cpr_simple',None)]
        for task in plan['tasks']:
            if task['type']=='training' and task['metadata']['seed']==seed:
                cases.append((task['metadata']['method'],Path(task['run_dir']),'tkpr_cpr_simple_hinge',task['metadata']['margin']))
        for method,run,key,margin in cases:
            if base.read(run/'status.json').get('status')!='completed':continue
            cfg=base.read(source(run/'config.json'));ret=base.read(source(run/'retention.json'))
            scheme,groups,prep=episode_spec(base.read(source(run/'env_info.json')))
            scheme=ReplayBuffer(scheme,groups,1,2,preprocess=prep).scheme
            args=SimpleNamespace(**dict(cfg,device='cpu',use_cuda=False));mac=BasicMAC(scheme,groups,args);mac.agent.eval()
            pools={t:th.load(source(run/f'action_set_memory/phase{t:04d}/success.th'),map_location='cpu') for t in range(4)}
            events=list(base.records(source(run/(key+'_q_updates.jsonl'))));cache={}
            def predict(phase,episodes):
                cache_key=(phase,id(episodes))
                if cache_key not in cache:
                    path=source(run/ret['stages'][phase]['checkpoint']/'agent.th')
                    mac.agent.load_state_dict(th.load(path,map_location='cpu'))
                    values=[]
                    for offset in range(0,len(episodes),8):
                        es=episodes[offset:offset+8];batch,_=batch_episodes(es,scheme,groups,'cpu',include_good=False,include_old_q=True)
                        q=unroll(mac,batch,batch.max_seq_length)
                        values.extend(q[i,:ep['data']['obs'].shape[0]].clone() for i,ep in enumerate(es))
                    cache[cache_key]=pad_sequence(values,batch_first=True)
                return cache[cache_key]
            for phase in range(1,5):
                for dataset in ('native_pool','common_softplus_states'):
                    all_current=[];all_reference=[];all_state_means=[]
                    for task in range(phase):
                        episodes=pools[task]['episodes'] if dataset=='native_pool' else canonical[task]
                        accepted=[e for e in events if e['task']=='ABCDE'[task] and e['phase']<phase and e['gate_passed']]
                        reference_phase=accepted[-1]['phase'] if accepted else pools[task]['collection_phase']
                        if not episodes:
                            rows.append(dict(seed=seed,method=method,phase=phase,historical_task='ABCDE'[task],dataset=dataset,
                                configured_margin=margin,valid_pairs=0,valid_states=0,missing_reason='empty_success_pool'))
                            continue
                        current=predict(phase,episodes)[:,:-1];reference=predict(reference_phase,episodes)[:,:-1]
                        batch,_=batch_episodes(episodes,scheme,groups,'cpu',include_good=False,include_old_q=True)
                        legal,decisions=decision_masks(batch)
                        values,ref_values,state_means=topk_pair_gap_values(current,reference,legal,decisions,cfg[key])
                        def summarize(v,r,s):
                            result=dict(valid_pairs=v.numel(),valid_states=s.numel(),current_gap_mean=float(v.mean()) if v.numel() else None,
                                current_gap_state_mean=float(s.mean()) if s.numel() else None,
                                current_gap_median=float(th.quantile(v,.5)) if v.numel() else None,
                                current_gap_p90=float(th.quantile(v,.9)) if v.numel() else None,
                                reference_gap_mean=float(r.mean()) if r.numel() else None)
                            for tag,m in (('025',.25),('05',.5),('1',1.)):
                                result['margin_'+tag+'_reached_rate']=float((v>=m).float().mean()) if v.numel() else None
                            return result
                        rows.append(dict(seed=seed,method=method,phase=phase,historical_task='ABCDE'[task],dataset=dataset,
                            configured_margin=margin,reference_phase=reference_phase,
                            reference_evidence='checkpoint_reconstruction_not_saved_Q_snapshot',**summarize(values,ref_values,state_means)))
                        all_current.append(values);all_reference.append(ref_values);all_state_means.append(state_means)
                    if all_current:
                        rows.append(dict(seed=seed,method=method,phase=phase,historical_task='ALL_pair_pooled',dataset=dataset,
                            configured_margin=margin,reference_phase=None,reference_evidence='checkpoint_reconstruction_not_saved_Q_snapshot',
                            **summarize(th.cat(all_current),th.cat(all_reference),th.cat(all_state_means))))
    write(out/'checkpoint_pair_gaps.csv',rows)
    (out/'checkpoint_gap_manifest.json').write_text(json.dumps(dict(device='cpu',analysis_seed=20261201,sources=sources,
        definition='Current signed gap oriented by reference order, divided by reference legal-Q population std floor0.1; native k1 filter min_gap0.5',
        reference_timing='Reference policy used DURING the stage: accepted Q refresh phases strictly earlier than evaluated stage; never the just-completed boundary refresh',
        evidence='All reference Q reconstructed from saved policy checkpoints, not claimed as stored before/after Q snapshots'),indent=2)+'\n')
    return rows


def render(plan,out,gaps):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stages=readcsv(out/'stage_metrics.csv');pairs=readcsv(out/'paired_by_phase.csv');curves=readcsv(out/'learning_curves.csv')
    methods=plan['report_methods'];colors=dict(zip(methods,('black','tab:blue','tab:orange','tab:green')))
    fig,axs=plt.subplots(1,4,figsize=(15,3.6),sharey=True,constrained_layout=True)
    for phase,ax in enumerate(axs,1):
        for method in methods:
            values=[]
            for seed in plan['seeds']:
                rs=sorted([r for r in curves if r['method']==method and int(r['seed'])==seed and int(r['phase'])==phase],key=lambda r:int(r['stage_steps']))
                if not rs:continue
                end=next(r for r in stages if r['method']==method and int(r['seed'])==seed and int(r['phase'])==phase)
                xp=[int(r['stage_steps'])/(int(end['t_env'])-int(end['start'])) for r in rs]
                x=np.linspace(0,1,101);values.append(np.interp(x,xp,[float(r['win_pct']) for r in rs]))
            if values:
                y=np.mean(values,axis=0);sd=np.std(values,axis=0,ddof=1) if len(values)>1 else np.zeros_like(y)
                ax.plot(x,y,label=method,color=colors[method]);ax.fill_between(x,y-sd,y+sd,color=colors[method],alpha=.12)
        ax.set(title='Task '+'ABCDE'[phase],xlabel='Actual phase progress',ylim=(0,100))
    axs[0].set_ylabel('Win rate (%)');axs[-1].legend(fontsize=6);fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for i,method in enumerate(methods):
        rs=[r for r in stages if r['method']==method and int(r['phase'])==4]
        if not rs:continue
        vals=[np.mean([float(r[t+'_win_pct']) for r in rs]) for t in 'ABCDE']
        sd=[np.std([float(r[t+'_win_pct']) for r in rs],ddof=1) if len(rs)>1 else 0 for t in 'ABCDE']
        axs[0].bar(np.arange(5)+(i-1.5)*.18,vals,.18,yerr=sd,label=method,color=colors[method],capsize=2)
        auc=[np.mean([float(r['learning_auc_pct']) for r in stages if r['method']==method and int(r['phase'])==p]) for p in range(1,5)]
        axs[1].plot(list('BCDE'),auc,'-o',label=method,color=colors[method])
    axs[0].set(xticks=range(5),xticklabels=list('ABCDE'),ylabel='Final win rate (%)',ylim=(0,100));axs[0].legend(fontsize=6)
    axs[1].set(title='Current-task learning AUC',ylabel='AUC (%)');fig.savefig(out/'retention_and_auc.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for method in methods:
        for j,key in enumerate(('current_gap_mean','current_gap_p90','margin_05_reached_rate')):
            ys=[]
            for phase in range(1,5):
                rs=[r for r in gaps if r['method']==method and r['phase']==phase and r['dataset']=='common_softplus_states' and r['historical_task']=='ALL_pair_pooled']
                ys.append(np.mean([r[key] for r in rs]) if rs else np.nan)
            axs[j].plot(list('BCDE'),ys,'-o',color=colors[method],label=method)
    for ax,title in zip(axs,('Signed normalized pair gap mean','Signed normalized pair gap P90','Fraction of pairs reaching 0.5')):
        ax.set(title=title,xlabel='End checkpoint / during-stage reference');ax.legend(fontsize=6)
    fig.savefig(out/'checkpoint_gap_comparison.png',dpi=150);plt.close(fig)
    lines=['# TS5-1M · CPR-Simple Softplus / Hinge Margin','',
        'Baseline复用已完成的TKPR-CPR-Simple Softplus，新增Margin0.25/0.5/1.0各seed2222/3535，合计六分支。相同A前缀、任务序列、VDN单FF64、B–E各1M、优化器、FT replay、逐任务epsilon、评价和梯度监控。原生K1 Pair筛选min_gap0.5、每历史任务8条、有效任务等权归约、严格胜率提升后重评全部历史Q的机制均不变。','',
        '唯一算法变化：Pair惩罚为ReLU((margin−signed_normalized_gap)/temperature)。signed gap按参考Q排序定向，除以参考合法Q总体std（floor0.1），不是当前Q自己的std。Hinge在达到margin后梯度归零，不是Q-gap硬上界；TD仍可能继续增大Gap。训练loss仍先对状态内Pair平均，再有效状态平均，再任务等权。','',
        '| 方法 | 完成种子 | ACC (%) | BWT (pp) | FWT (pp) |','| --- | ---: | ---: | ---: | ---: |']
    for method in methods:
        rs=[r for r in stages if r['method']==method and int(r['phase'])==4]
        lines.append('| '+method+f' | {len(rs)} | '+' | '.join(moments([float(r[k]) for r in rs]) for k in ('acc_pct','bwt_pp','fwt_pp'))+' |')
    lines+=['','| 方法 | B AUC | C AUC | D AUC | E AUC |','| --- | ---: | ---: | ---: | ---: |']
    for method in methods:lines.append('| '+method+' | '+' | '.join(moments([float(r['learning_auc_pct']) for r in stages if r['method']==method and int(r['phase'])==p]) for p in range(1,5))+' |')
    lines+=['','![训练曲线](learning_curves.png)','','![最终保持和AUC](retention_and_auc.png)','','![检查点Gap对比](checkpoint_gap_comparison.png)','',
        '## Gap及Margin统计口径','',
        '新变体逐更新原生历史池记录当前有符号归一化Gap、参考绝对归一化Gap的Pair均值/中位/P90、状态等权均值及达到自身margin的Pair比例。preference_diagnostics.csv中quantile_mean是逐更新分位数的平均，绝不是整个阶段混合Pair的真实分位数。Baseline旧在线日志未记录这些Gap项，留缺失，不伪造或重训。','',
        '统一比较使用checkpoint_pair_gaps.csv：在阶段末模型上，对阶段训练期间使用的参考策略重构Q（只采纳该阶段之前的Q更新，不使用本次边界的新参考），完全复用原生合法/有效状态/K1/min_gap筛选。逐任务及ALL_pair_pooled行给出精确Pair均值、中位/P90、状态等权均值及0.25/0.5/1.0三阈值达标率。重构数据明确标注，不当原保存Q快照。','',
        'native_pool使用每分支自身初次采集后固定的轨迹；common_softplus_states使用相同Softplus完整历史轨迹，使状态/动作掩码一致，各组参考策略仍按自身门控历史，因此Pair集合可不同。共同状态下其他组的参考Q是该策略在这些状态上的离线函数评估，并非该组当时存储的原生池Q。两口径分开，不混合。所有RNN完整Episode从零隐状态展开，无训练或环境。','',
        'ACC/BWT/FWT及各任务胜率在stage_metrics.csv，逐种子新方法减Softplus在paired_by_phase.csv。AUC沿用原实验phase_start/periodic/stage_end梯形积分除实际步数定义（原regular/focus端点块保留）；曲线只作两个种子描述。Preference Gradient Norm及Preference/TD ratio来自同次真实在线更新，沿用间隔100。不同loss数值量纲不同，不能仅凭Hinge Loss小于Softplus判断更优。','',
        '只两个种子；未增加其他消融。每分支独立模型/日志/历史池，未覆盖Baseline。最终128局评价复用focus种子，是独立进程复核，不是独立测试集。没有统计显著性或普遍最优Margin结论。完整原始产物保留实验主机。','']
    gradients=readcsv(out/'gradient_diagnostics.csv');losses=readcsv(out/'preference_update_summary.csv')
    lines+=['## 优化日志摘要', '', '| 方法 | 阶段 | Preference Loss | Preference Gradient Norm | Preference/TD Gradient Ratio |', '| --- | --- | ---: | ---: | ---: |']
    for method in methods:
        for phase in (1,2,3,4):
            lv=[float(r['mean']) for r in losses if r['method']==method and int(r['phase'])==phase and r.get('mean') not in ('',None)]
            metrics=[]
            for metric in ('preference_grad_norm_agent','preference_td_grad_ratio'):
                metrics.append(moments([float(r['mean']) for r in gradients if r['method']==method and int(r['phase'])==phase and r['metric']==metric and r.get('mean') not in ('',None)]))
            lines.append('| '+method+' | '+'ABCDE'[phase]+' | '+moments(lv)+' | '+' | '.join(metrics)+' |')
    lines+=['', '以上先对每种子的真实训练监控点或实际辅助更新求均值，再对两个训练种子等权汇总均值±样本SD；不把监控点视作独立训练种子。不同Pair惩罚的Loss值不可直接用来判优。', '']
    (out/'README.md').write_text('\n'.join(lines))


def report(plan_path,commit=False):
    plan=base.read(plan_path);out=base.report(plan_path)
    # Reuse baseline Q-event records as observations; never relaunch baseline training.
    control=[r for r in readcsv(Path(plan['baseline_dataset'])/'q_updates.csv') if r['method']==plan['control_method']]
    current=readcsv(out/'q_updates.csv');write(out/'q_updates.csv',current+control)
    losses=readcsv(out/'preference_update_summary.csv')
    from collections import defaultdict
    manifest=base.read(out/'source_manifest.json')
    for seed,path in plan['baseline_runs'].items():
        raw=Path(path)/'tkpr_cpr_simple_updates.jsonl';byphase=defaultdict(list)
        for event in base.records(raw):
            if event.get('preference_loss') is not None:byphase[event['phase']].append(event['preference_loss'])
        losses.extend(dict(seed=seed,method='TKPR-CPR-Simple',run_id=Path(path).name,phase=phase,**base.stats(values)) for phase,values in byphase.items())
        manifest['sources'][str(raw)]=dict(bytes=raw.stat().st_size,sha256=base.digest(raw))
    write(out/'preference_update_summary.csv',losses)
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    gaps=checkpoint_gaps(plan,out);render(plan,out,gaps)
    catalog=ROOT/'docs/results/catalog.json';data=base.read(catalog)
    entry=next((e for e in data['experiments'] if e['id']==out.name),None)
    if entry:
        entry['comparison']=dict(kind='CPR_Simple_pair_penalty_only',match_on=['seed','parent_run_id'],primary_control=dict(method='TKPR-CPR-Simple'),margins=[.25,.5,1.])
        entry['interpretation_limits']=['Only two training seeds; shared A prefix is reused.','Only pair penalty changes; Hinge stops preference pressure, not a hard gap cap.','Baseline online gap quantiles missing; unified gap evaluation uses saved checkpoints.','Reference Q on common states is checkpoint reconstruction, not saved native targets.']
        entry['files']['checkpoint_pair_gaps']='parameter-ablations/'+out.name+'/checkpoint_pair_gaps.csv'
        catalog.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        index=ROOT/'docs/results/README.md';s=index.read_text();prefix='parameter-ablations/'+out.name+'/README.md'
        ss=s.splitlines();ss=[('| [TS5-1M · CPR-Simple Hinge]('+prefix+') | Margin0.25/0.5/1.0 × seed2222/3535 | Softplus配对性能、学习AUC、Gap分布与梯度诊断。 |') if prefix in line else line for line in ss];index.write_text('\n'.join(ss)+'\n')
    if commit:
        paths=[str(out.relative_to(ROOT)),'docs/results/README.md','docs/results/catalog.json']
        subprocess.check_call(['git','add','--',*paths],cwd=ROOT);subprocess.check_call(['git','diff','--cached','--check'],cwd=ROOT)
        subprocess.check_call(['git','-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m','Publish CPR-Simple Hinge margin comparison','--',*paths],cwd=ROOT)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('plan',type=Path);p.add_argument('--commit',action='store_true');a=p.parse_args();report(a.plan.resolve(),a.commit)
