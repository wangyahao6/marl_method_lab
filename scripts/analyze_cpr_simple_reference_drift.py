"""Read-only, environment-free fixed-state CPR-Simple reference/drift audit."""
import argparse,ast,csv,hashlib,json,subprocess,sys
from collections import defaultdict
from pathlib import Path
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
from learners.ranking_preference import topk_preference,topk_statistics,reference_order,full_rank_pairs,_topk_actions,_full_rank_loss

METHODS=('PerTask8','CPR-Simple')
SETTINGS=dict(k=1,weight=1.,temperature=1.,min_gap=.5,q_scale_floor=.1)
METRICS=('td_grad_norm_agent','preference_grad_norm_agent','preference_td_grad_ratio','td_preference_grad_cosine')


def read(p):return json.loads(p.read_text())
def lines(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def tensor_hash(ep,original=False):
    h=hashlib.sha256()
    for k,v in sorted(ep['data'].items()):
        if k=='old_q_values':continue
        h.update(k.encode());h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.contiguous().numpy().tobytes())
    h.update(str((ep.get('seed'),ep.get('index'),ep['length'])).encode())
    return h.hexdigest()
def scalar(v):return v.item() if isinstance(v,th.Tensor) else v
def write(out,name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows({k:scalar(v) for k,v in r.items()} for r in rows)
def pairs(ref,legal,decisions,gap=.5):
    old,_,_,_=reference_order(ref,legal,.1)
    effective=(legal.sum(-1)-1).clamp_min(0).clamp_max(1)
    top=_topk_actions(ref,legal,effective)
    return full_rank_pairs(old,legal,decisions&(legal.sum(-1)>=2),dict(min_gap=gap))[3] & (top.unsqueeze(-1)|top.unsqueeze(-2))
def metrics(q,ref,legal,decisions,selection=None):
    if selection is None:loss,count,s=topk_preference(q,ref,legal,decisions,SETTINGS)
    else:loss,count,s=_full_rank_loss(q,ref,legal,decisions&(legal.sum(-1)>=2),SETTINGS,k=1,pair_selection=selection)
    v={k:scalar(x) for k,x in topk_statistics(s).items() if not isinstance(x,dict)}
    v['preference_loss']=loss.item();return v


def analyze(out):
    out.mkdir(parents=True,exist_ok=False);th.set_num_threads(1);th.manual_seed(20261130)
    audit=[];consistency=[];gaps=[];histograms=[];drift=[];online=[];gradient_summary=[];manifest={};gap_arrays=defaultdict(list)
    def source(p):
        p=p.resolve();manifest[str(p)]=dict(bytes=p.stat().st_size,sha256=sha(p));return p
    for seed in (2222,3535):
        runs={'PerTask8':Path('/home/wyh/marl_method_lab_own_policy_refresh/runs')/f'ts5_tkpr_own_policy_20261127_tkpr_k1_per_task8_seed{seed}_attempt001',
              'CPR-Simple':ROOT/'runs'/f'ts5_tkpr_cpr_simple_20261129_seed{seed}_attempt001'}
        ret={m:read(source(p/'retention.json')) for m,p in runs.items()}
        cfg={m:read(source(p/'config.json')) for m,p in runs.items()}
        events=list(lines(source(runs['CPR-Simple']/'tkpr_cpr_simple_q_updates.jsonl')))
        schemes={};groups={};macs={};checkpoints={};cache={}
        for m,p in runs.items():
            info=read(source(p/'env_info.json'));scheme,group,prep=episode_spec(info)
            schemes[m]=ReplayBuffer(scheme,group,1,2,preprocess=prep).scheme;groups[m]=group
            args=SimpleNamespace(**dict(cfg[m],device='cpu',use_cuda=False))
            macs[m]=BasicMAC(schemes[m],group,args)
            for phase in range(1,5):
                cp=p/ret[m]['stages'][phase]['checkpoint']/'agent.th';source(cp);checkpoints[m,phase]=cp
            dirs=sorted(x.name for x in (p/'models').iterdir())
            audit.append(dict(seed=seed,method=m,run=str(p),checkpoints=json.dumps(dirs),D_intermediate_checkpoints=0,
                              D_TD_replay_saved=False,pool_snapshots='only current success.th + Simple original_q_values',
                              training_commit=read(source(p/'launch.json'))['git_commit']))
        def predict(method,phase,episodes):
            key=(method,phase,tuple(tensor_hash(e) for e in episodes))
            if key not in cache:
                mac=macs[method];mac.agent.load_state_dict(th.load(checkpoints[method,phase],map_location='cpu'));mac.agent.eval()
                values=[]
                with th.no_grad():
                    for offset in range(0,len(episodes),8):
                        es=episodes[offset:offset+8];batch,_=batch_episodes(es,schemes[method],groups[method],'cpu',include_good=False,include_old_q=True)
                        q=unroll(mac,batch,batch.max_seq_length)
                        values.extend(q[i,:e['data']['old_q_values'].shape[0]].clone() for i,e in enumerate(es))
                cache[key]=pad_sequence(values,batch_first=True)
            return cache[key]
        for phase,task in enumerate('ABC'):
            pools={m:th.load(source(p/f'action_set_memory/phase{phase:04d}/success.th'),map_location='cpu') for m,p in runs.items()}
            episodes=pools['PerTask8']['episodes'];index={tensor_hash(e):e for e in pools['CPR-Simple']['episodes']}
            assert len(index)==len(episodes)==100 and set(index)=={tensor_hash(e) for e in episodes}
            simple_eps=[index[tensor_hash(e)] for e in episodes]
            assert all(th.equal(a['data']['old_q_values'],b['original_q_values']) for a,b in zip(episodes,simple_eps))
            batch,_=batch_episodes(episodes,schemes['PerTask8'],groups['PerTask8'],'cpu',include_good=False,include_old_q=True)
            legal,decisions=decision_masks(batch);decisions=decisions&(legal.sum(-1)>=2)
            original=batch['old_q_values'].clone()
            task_events=[e for e in events if e['task']==task]
            def reference(boundary):
                accepted=[e for e in task_events if e['phase']<=boundary and e['gate_passed']]
                if not accepted:return original.clone(),'original_rollout_Q',phase
                last=accepted[-1]['phase']
                if pools['CPR-Simple']['reference_q_phase']==last:
                    return pad_sequence([e['data']['old_q_values'] for e in simple_eps],batch_first=True).clone(),'persisted_last_reference_Q',last
                return predict('CPR-Simple',last,episodes).clone(),'checkpoint_reconstruction_not_snapshot',last
            before,before_source,before_phase=reference(1)
            after,after_source,after_phase=reference(2)
            c_online=predict('CPR-Simple',2,episodes)
            c_event=next((e for e in task_events if e['phase']==2),None)
            for label,ref,kind,ref_phase in [('before_C_update',before,before_source,before_phase),('after_C_update',after,after_source,after_phase)]:
                if label=='after_C_update':
                    selected=decisions.unsqueeze(-1)&legal
                    diff=(c_online[:,:-1]-ref[:,:-1]).abs()[selected]
                    _,_,old_top,old_conf=reference_order(ref[:,:-1],legal,.1)
                    new_top=c_online[:,:-1].masked_fill(~legal,-th.inf).argmax(-1,keepdim=True)
                    unique=decisions&(old_conf>0)
                    full_diff=(c_online-ref).abs()[batch['filled'].bool().unsqueeze(-1).expand_as(ref)]
                    consistency.append(dict(seed=seed,task=task,was_historical_at_C=phase<2,gate_at_C=c_event['gate_passed'] if c_event else None,
                        reference_evidence=kind,reference_source_phase=ref_phase,legal_Q_mae=diff.mean().item(),legal_Q_max_abs=diff.max().item(),
                        all_real_Q_including_bootstrap_max_abs=full_diff.max().item(),top1_agreement=((old_top==new_top).squeeze(-1)&unique).sum().item()/unique.sum().item(),
                        top1_states=int(unique.sum()),saved_reference_available=(kind!='checkpoint_reconstruction_not_snapshot'),
                        saved_at_C=(ref_phase==2 and kind!='checkpoint_reconstruction_not_snapshot'),
                        note='C pool was newly initialized, not a history refresh' if phase==2 else 'No update accepted: equality with C policy is not required' if not c_event['gate_passed'] else 'Reconstruction identity is not independent correctness evidence' if 'reconstruction' in kind else 'Stored C-reference checked against independently unrolled C model'))
                _,_,_,gap=reference_order(ref[:,:-1],legal,.1);values=gap[decisions].numpy();gap_arrays[label].append(values)
                gaps.append(dict(seed=seed,task=task,reference=label,source=kind,decision_states=int(decisions.sum()),mean=float(values.mean()),median=float(np.median(values)),p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9))))
                for threshold in (0.,.25,.5,.75,1.,1.5):
                    ps=pairs(ref[:,:-1],legal,decisions,threshold)
                    gaps.append(dict(seed=seed,task=task,reference=label,source=kind,min_gap=threshold,decision_states=int(decisions.sum()),valid_pairs=int(ps.sum()),states_with_pairs=int(ps.any(-1).any(-1).sum())))
            refs={'PerTask8':original,'CPR-Simple':after}
            common=pairs(original[:,:-1],legal,decisions)&pairs(after[:,:-1],legal,decisions)
            for m in METHODS:
                for cp_phase in range(1,5):
                    q=predict(m,cp_phase,episodes)[:,:-1]
                    for mode,ref,select in [('D_start_native_pairs',refs[m],None),('common_original_target',original,None),('intersection_native_targets',refs[m],common)]:
                        result=metrics(q,ref[:,:-1],legal,decisions,select)
                        drift.append(dict(seed=seed,method=m,task=task,checkpoint_phase=cp_phase,
                            checkpoint_t_env=ret[m]['stages'][cp_phase]['t_env'],mode=mode,reference_frozen_at='D_start',
                            trajectory_count=len(episodes),**result))
        # Actual online TD/preference gradients at the same update, not offline or cross-method matched batches.
        for m,p in runs.items():
            grouped={};stage=ret[m]['stages'][3];source(p/'experiment_metrics.jsonl')
            for r in lines(p/'experiment_metrics.jsonl'):
                if r.get('phase')!=3 or r.get('context',{}).get('event')!='gradient_monitor' or r.get('metric') not in METRICS:continue
                update=r['context']['learner_update'];key=(r['t_env'],update)
                entry=grouped.setdefault(key,dict(seed=seed,method=m,t_env=r['t_env'],learner_update=update,progress=(r['t_env']-stage['start'])/(stage['t_env']-stage['start']),source='actual_online_D_update'))
                entry[r['metric']]=r['value']
            online.extend(grouped.values())
            for bin_id in ('all',0,1,2,3):
                rs=[r for r in grouped.values() if bin_id=='all' or min(3,int(r['progress']*4))==bin_id]
                for metric in METRICS:
                    vs=[r[metric] for r in rs if r.get(metric) is not None]
                    gradient_summary.append(dict(seed=seed,method=m,progress_bin=bin_id,metric=metric,n=len(vs),mean=float(np.mean(vs)) if vs else None,std=float(np.std(vs,ddof=1)) if len(vs)>1 else None,negative_fraction=float(np.mean(np.array(vs)<0)) if vs and metric=='td_preference_grad_cosine' else None))
    # Task losses remain equal-weight means over tasks that have a valid pair, never pair-pooled losses.
    groups_rows=defaultdict(list)
    for r in drift:groups_rows[r['seed'],r['method'],r['checkpoint_phase'],r['mode']].append(r)
    for key,rs in groups_rows.items():
        seed,m,phase,mode=key;valid=[r for r in rs if r['valid_states']>0]
        row=dict(seed=seed,method=m,task='ALL_equal_task_mean',checkpoint_phase=phase,mode=mode,reference_frozen_at='D_start',
                 checkpoint_t_env=rs[0]['checkpoint_t_env'],trajectory_count=sum(r['trajectory_count'] for r in rs),
                 preference_loss=float(np.mean([r['preference_loss'] for r in valid])),
                 pair_violation_rate=float(np.mean([r['pair_violation_rate'] for r in valid])),
                 top1_flip_rate=float(np.mean([r['top1_flip_rate'] for r in rs if r['top1_flip_rate'] is not None])),
                 valid_states=sum(r['valid_states'] for r in rs),valid_pairs=sum(r['valid_pairs'] for r in rs),decision_states=sum(r['decision_states'] for r in rs))
        drift.append(row)
    maximum=max(float(v.max()) for vs in gap_arrays.values() for v in vs)
    edges=np.linspace(0,max(3.,maximum),41)
    for label,vs in gap_arrays.items():
        hist,_=np.histogram(np.concatenate(vs),edges)
        histograms.extend(dict(reference=label,left=edges[i],right=edges[i+1],states=int(n),fraction=n/int(hist.sum())) for i,n in enumerate(hist))
    deltas=[]
    for r in drift:
        if r['checkpoint_phase']!=3:continue
        previous=next(x for x in drift if x['checkpoint_phase']==2 and all(x[k]==r[k] for k in ('seed','method','task','mode')))
        row={k:r[k] for k in ('seed','method','task','mode')}
        for metric in ('preference_loss','pair_violation_rate','top1_flip_rate'):
            row[metric+'_C_end']=previous[metric]
            row[metric+'_D_end']=r[metric]
            row[metric+'_delta']=r[metric]-previous[metric]
        deltas.append(row)
    write(out,'D_drift_deltas.csv',deltas)
    write(out,'checkpoint_audit.csv',audit);write(out,'update_consistency.csv',consistency);write(out,'reference_gap_stats.csv',gaps)
    write(out,'reference_gap_histogram.csv',histograms);write(out,'preference_drift.csv',drift)
    write(out,'online_D_gradient_points.csv',online);write(out,'online_D_gradient_summary.csv',gradient_summary)
    (out/'source_manifest.json').write_text(json.dumps(dict(analysis_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        script_sha256=sha(Path(__file__)),analysis_seed=20261130,device='cpu',torch_version=th.__version__,sources=manifest),indent=2)+'\n')
    render(out,audit,consistency,gaps,drift,gradient_summary)
    print(json.dumps(dict(consistency_rows=len(consistency),drift_rows=len(drift),online_gradient_points=len(online),output=str(out))))


def render(out,audit,consistency,gaps,drift,grad):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    hist=list(csv.DictReader((out/'reference_gap_histogram.csv').open()))
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for label in ('before_C_update','after_C_update'):
        rs=[r for r in hist if r['reference']==label]
        ax.step([(float(r['left'])+float(r['right']))/2 for r in rs],[float(r['fraction']) for r in rs],where='mid',label=label)
    ax.set(xlabel='Normalized legal Top-1 minus Top-2 gap',ylabel='Decision-state fraction');ax.legend();fig.savefig(out/'q_gap_distribution.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(13,10),constrained_layout=True)
    modes=('D_start_native_pairs','common_original_target','intersection_native_targets')
    for i,mode in enumerate(modes):
        for j,metric in enumerate(('preference_loss','pair_violation_rate','top1_flip_rate')):
            ax=axs[i,j]
            for method,style in zip(METHODS,('--','-')):
                for seed,color in ((2222,'tab:blue'),(3535,'tab:orange')):
                    rs=sorted([r for r in drift if r['task']=='ALL_equal_task_mean' and r['method']==method and r['seed']==seed and r['mode']==mode and r['checkpoint_phase'] in (2,3)],key=lambda r:r['checkpoint_phase'])
                    ax.plot([r['checkpoint_t_env']/1e6 for r in rs],[r[metric] for r in rs],style+'o',color=color,label=f'{method} {seed}')
            ax.set(title=mode+'\n'+metric,xlabel='C-end to D-end (M steps); no interior checkpoint')
            if j:
                maximum=max(r[metric] for r in drift if r['task']=='ALL_equal_task_mean' and r['checkpoint_phase'] in (2,3))
                ax.set_ylim(0,maximum*1.18)
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            if i==0 and j==0:ax.legend(fontsize=7)
    fig.savefig(out/'D_drift_endpoints.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for j,metric in enumerate(('preference_td_grad_ratio','td_preference_grad_cosine')):
        for method,style in zip(METHODS,('--','-')):
            for seed,color in ((2222,'tab:blue'),(3535,'tab:orange')):
                rs=sorted([r for r in grad if r['seed']==seed and r['method']==method and r['progress_bin']!='all' and r['metric']==metric],key=lambda r:r['progress_bin'])
                axs[j].plot([.125+.25*r['progress_bin'] for r in rs],[r['mean'] for r in rs],style+'o',color=color,label=f'{method} {seed}')
        axs[j].set(xlabel='D training progress (quarter bins)',title='Actual online '+metric)
    axs[1].axhline(0,color='black',lw=.5);axs[0].legend(fontsize=7)
    fig.savefig(out/'online_D_gradients.png',dpi=150);plt.close(fig)
    lines=['# CPR-Simple：C末参考更新与D阶段偏好漂移（离线）','',
           '单TS5顺序、训练种子2222/3535。只读既有模型、成功池和日志；CPU推理，无环境、训练或参数更新。对照为自身策略采集PerTask8。A/B/C每任务全部100条轨迹，按seed/index/length及全部环境数据张量SHA匹配，确认两方法轨迹完全相同，且Simple original_q_values逐元素等于PerTask8静态old_q_values；不按池索引推测来源。','',
           '## 数据审计与边界','',
           '每方法每种子仅有B/C/D/E阶段末checkpoint。D内25%/50%/75%模型缺失，因此主图仅C末与D末两个实际端点，连接线不是中间测量。CSV还提供B/E模型在同一固定状态与D初目标上的回顾性诊断；这些不是B/E原生训练时的辅助数据或目标。','',
           '只有当前success.th，Simple保留original_q_values与Q更新日志。按真实任务门控和checkpoint可还原D初参考；当前池的reference_q_phase若恰为C，使用真实保存Q；若后来被D/E覆盖则只能重构。重构Q与同一模型再计算一致是构造恒等，不能独立证明原C末保存正确。C自身池是新建，不是历史任务刷新。','',
           '未保存这四个运行的D期TD ReplayBuffer/TD minibatch。无法在所选checkpoint重算相同TD经验梯度；不拿历史成功轨迹、其他阶段经验或随机数据冒充TD。梯度CSV只提取训练时真实同一次更新监控的Agent TD与加权偏好梯度范数、比值和余弦；跨方法TD minibatch不相同，不能据此作配对因果比较。','',
           '## 指标定义','',
           '复用batch_episodes、decision_masks、unroll与BasicMAC：每完整Episode从零RNN隐状态展开，obs_last_action和agent_id按原代码构造。合法/live/filled/terminal掩码相同。reference_order用合法参考Q的总体标准差（floor0.1）归一化；Top-1 gap是合法第一与第二动作的归一化差。阈值统计复用full_rank_pairs与原生_topk_actions(k=1)，排除并列差0，绝对归一化差>=min_gap。低Top-1/2 gap不代表没有对远端动作的有效K1约束。','',
           'Preference Loss复用topk_preference；先对每状态动作对softplus均值，再对有Pair的状态均值，最后三个历史任务等权。当前Q差按参考Q scale归一化。相等Q时loss一般不为0，不能将loss本身当作违反率。Pair Violation Rate按inverted_gap>=0计，包含当前并列；Top-1 Flip Rate沿用unique reference top-1（confidence>0）的全部决策分母，不受Pair筛选数直接限制。总体CSV的率为任务等权平均，计数为任务总和。','',
           '三种集合：D_start_native_pairs冻结每方法D初原生参考及其Pair；common_original_target两方法均使用同一原始参考、方向、scale及Pair；intersection_native_targets固定两原生集合的无序端点交集，但各方法保留自身参考方向/scale，故仍可能目标相反。Top-1 Flip分母按原定义，交集不另行筛Top-1决策；严格同目标比较看common_original_target。','',
           '## 更新一致性证据','', '| seed | task | C门控 | 证据 | 参考来源阶段 | 合法Q最大绝对差 | Top-1一致率 |', '| --- | --- | --- | --- | ---: | ---: | ---: |']
    for r in consistency:lines.append(f"| {r['seed']} | {r['task']} | {r['gate_at_C']} | {r['reference_evidence']} | {r['reference_source_phase']} | {r['legal_Q_max_abs']:.3g} | {r['top1_agreement']:.2%} |")
    lines+=['','一致率沿用原生指标的唯一参考Top-1决策（confidence>0）分母，当前动作取合法argmax。CPU复算与训练GPU存储可能有浮点差异，表中报告实测误差，不人为归零。未通过门控的A旧参考不应要求等于C当前策略。','',
            '![Q Gap分布](q_gap_distribution.png)','','![D漂移端点](D_drift_endpoints.png)','',
            '## 文件与复现','', 'checkpoint_audit.csv、update_consistency.csv、reference_gap_stats.csv（分布摘要与各min_gap的Pair/状态数）、preference_drift.csv（每任务及任务等权汇总）、online_D_gradient_points.csv/summary.csv、source_manifest.json。所有轨迹完整保留，无截断、重采或随机补数据。','',
            '复算：`python scripts/analyze_cpr_simple_reference_drift.py --output /tmp/cpr-simple-drift-reexport`（输出目录须不存在）。训练commit及输入文件SHA见manifest；分析随机种子20261130，仅用于初始化随后加载权重的对象，不是新增训练种子。','']
    lines+=['## 结果与解释', '',
            '已通过C末更新且仍可直接保存核对的两个B池，合法Q最大绝对误差为3.34e-6/3.70e-6，Top-1一致率100%；3535的A池C末值已被后续更新覆盖，只能重构，不将其零误差作为独立证据。2222的A池未通过门控，参考不等于当前Q是预期行为。', '',
            '| Seed/Task（C末接受更新） | Top-1 Gap均值 前→后 | 中位数 前→后 | min_gap0.5 Pair数 前→后 |',
            '| --- | ---: | ---: | ---: |']
    for seed,task in ((2222,'B'),(3535,'A'),(3535,'B')):
        a=next(r for r in gaps if r['seed']==seed and r['task']==task and r['reference']=='before_C_update' and 'mean' in r)
        b=next(r for r in gaps if r['seed']==seed and r['task']==task and r['reference']=='after_C_update' and 'mean' in r)
        ap=next(r for r in gaps if r['seed']==seed and r['task']==task and r['reference']=='before_C_update' and r.get('min_gap')==.5)
        bp=next(r for r in gaps if r['seed']==seed and r['task']==task and r['reference']=='after_C_update' and r.get('min_gap')==.5)
        lines.append(f"| {seed}/{task} | {a['mean']:.3f}→{b['mean']:.3f} | {a['median']:.3f}→{b['median']:.3f} | {ap['valid_pairs']}→{bp['valid_pairs']} |")
    lines+=['', '接受更新的参考Gap增大，且0.5阈值下有效Pair增多；不支持“更新使参考Gap普遍变小”的解释。3535/A采用检查点重构，数值精度与直接快照证据应区分。', '',
            '| 比较口径 | Seed | 方法 | Pair违反率 C→D | Top-1 Flip C→D | Preference Loss C→D |',
            '| --- | --- | --- | ---: | ---: | ---: |']
    for mode in ('D_start_native_pairs','common_original_target','intersection_native_targets'):
        for seed in (2222,3535):
            for method in METHODS:
                rs=sorted([r for r in drift if r['seed']==seed and r['method']==method and r['mode']==mode and r['task']=='ALL_equal_task_mean' and r['checkpoint_phase'] in (2,3)],key=lambda r:r['checkpoint_phase'])
                a,b=rs
                lines.append(f"| {mode} | {seed} | {method} | {a['pair_violation_rate']:.2%}→{b['pair_violation_rate']:.2%} | {a['top1_flip_rate']:.2%}→{b['top1_flip_rate']:.2%} | {a['preference_loss']:.4f}→{b['preference_loss']:.4f} |")
    lines+=['', '两种子上，Simple相对其D初原生目标的Flip增量更大、D末Pair违反率更高；相同无序端点交集下违反率差异仍在。使用完全相同的原始参考、方向、scale及Pair时，Simple的D末Flip和Pair违反率也均高于PerTask8，故差异不只是Pair筛选集合不同。', '',
            '但Simple在D末对自身新参考的绝对Flip率仍低于PerTask8对旧参考的Flip率，不能混用不同参考直接说“绝对漂移处处更大”。原生loss在D内两法都下降，也不能把loss下降解读成没有漂移。总体是单顺序两种子的支持性离线现象，不是更新Q导致遗忘的因果证明；且只有两个D端点，无法识别漂移发生的具体更新时刻。', '',
            '![真实训练梯度监控](online_D_gradients.png)', '',
            '| Seed | 方法 | D监控点n | TD范数均值 | 偏好范数均值 | 偏好/TD比均值 | 余弦均值 | 负余弦比例 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for seed in (2222,3535):
        for method in METHODS:
            rs={r['metric']:r for r in grad if r['seed']==seed and r['method']==method and r['progress_bin']=='all'}
            vals=[rs[k]['mean'] for k in METRICS]
            lines.append(f"| {seed} | {method} | {rs[METRICS[0]]['n']} | "+' | '.join(f'{x:.4f}' for x in vals)+f" | {rs[METRICS[-1]]['negative_fraction']:.2%} |")
    lines+=['', '现有在线日志中Simple的偏好/TD范数比更小，但负余弦比例没有增加；不支持“Simple有更强梯度方向冲突”的解释。TD范数更大而偏好范数接近是描述性现象，因参数和TD经验未跨方法匹配，不能直接归因为重评Q。所选checkpoint的TD梯度无法离线复算，见审计缺失项。', '']
    audit_lines=lines[:lines.index('## 指标定义')]
    audit_lines+=['实际检查点路径见checkpoint_audit.csv；原始文件完整SHA见source_manifest.json。四运行均无D内中间模型及D TD经验文件；不能补造相应曲线/固定TD梯度。Simple的C末更新快照仅两个B池仍以当前success.th保留；3535/A已覆盖为E末参考，原C末值不再可直接读取。C池原始Q保留，属C末新建证据；2222/A原始Q保留，属门控失败的旧目标。', '']
    (out/'data_audit.md').write_text('\n'.join(audit_lines))
    (out/'analysis_report.md').write_text('\n'.join(lines))


def verify_outputs(out):
    def rows(name):
        with (out/name).open() as f:return list(csv.DictReader(f))
    data=rows('preference_drift.csv')
    for row in data:
        if row['task']!='ALL_equal_task_mean':continue
        selected=[r for r in data if r['task']!='ALL_equal_task_mean' and all(r[k]==row[k] for k in ('seed','method','checkpoint_phase','mode'))]
        assert len(selected)==3
        assert abs(float(row['preference_loss'])-np.mean([float(r['preference_loss']) for r in selected if int(r['valid_states'])>0]))<1e-10
    for row in data:
        if row['task']=='ALL_equal_task_mean' or row['mode'] not in ('common_original_target','intersection_native_targets'):continue
        other=next(r for r in data if r['method']!=row['method'] and all(r[k]==row[k] for k in ('seed','task','checkpoint_phase','mode')))
        assert row['valid_pairs']==other['valid_pairs'] and row['valid_states']==other['valid_states']
    checks=[]
    specs={'src/learners/ranking_preference.py':('reference_scale','reference_order','full_rank_pairs','_topk_actions','pair_state_loss','_full_rank_loss','summarize','topk_preference','topk_statistics','ranking_statistics'),
           'src/learners/action_set_preference.py':('batch_episodes','decision_masks','unroll'),
           'src/controllers/basic_controller.py':('BasicMAC',),
           'src/modules/agents/single_ff_rnn_agent.py':('SingleFFRNNAgent',)}
    for commit in sorted({r['training_commit'] for r in rows('checkpoint_audit.csv')}):
        for path,names in specs.items():
            old=ast.parse(subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT,text=True));current=ast.parse((ROOT/path).read_text())
            for name in names:
                a=next(n for n in old.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
                b=next(n for n in current.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
                equal=ast.dump(a)==ast.dump(b)
                checks.append(dict(training_commit=commit,path=path,symbol=name,AST_equal=equal))
                assert equal,(commit,path,name)
    write(out,'code_definition_audit.csv',checks)
    p=out/'source_manifest.json';manifest=read(p)
    assert all(Path(n).stat().st_size==v['bytes'] for n,v in manifest['sources'].items())
    manifest['script_sha256']=sha(Path(__file__))
    manifest['verification']=dict(equal_task_loss_reduction=True,common_pair_counts_equal=True,training_helper_AST_matches=True)
    p.write_text(json.dumps(manifest,indent=2)+'\n')
    marker='## 补充分母与代码核验'
    for name in ('analysis_report.md','data_audit.md'):
        p=out/name;text=p.read_text().split(marker)[0].rstrip()
        text+='\n\n'+marker+'\n\n已核对两训练commit与当前分析所用损失/Pair构造/掩码/RNN展开/MAC/Agent定义的AST完全一致（code_definition_audit.csv）。固定原始集合及交集下，两方法的有效Pair/状态数逐任务一致；总体loss核验为有效任务等权平均，未按Pair数合并归约。更新一致率与漂移Flip沿用原生“唯一参考Top-1”决策分母；Q更新日志自身的变化率使用全部>=2合法动作决策，不直接与Flip相减。梯度范数比为各真实更新ratio的平均，不是平均范数之比。Gap直方图按A/B/C全部决策状态加权（C是新建池，前后相同）；各接受更新任务的分布单独列在CSV和表格。\n'
        p.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.output.resolve());verify_outputs(a.output.resolve())
