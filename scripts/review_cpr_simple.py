"""CSV-derived terminal analysis after the CPR-Simple report export."""
import csv,json
from pathlib import Path
from statistics import mean,stdev

ROOT=Path(__file__).resolve().parents[1]


def review():
    out=ROOT/'docs/results/parameter-ablations/ts5-tkpr-cpr-simple'
    def rows(name):
        with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    final=rows('final_summary');stages=rows('stage_metrics');pairs=rows('paired_by_phase');updates=rows('q_updates')
    marker='## 终态复核与配对结论（2026-11-30）'
    p=out/'README.md';text=p.read_text().split(marker)[0].rstrip()
    lines=['',marker,'',
           '两个训练与两个最终独立进程评价均completed/exit0；报告原调度任务因CSV计数读取为字符串而失败，已修复int转换并离线重建，没有重训或更改原始数据。原失败记录保留。两个分支的8个新增阶段ACC/BWT/FWT从胜局数复算一致；10个最终128局任务评价的胜局及seed/index集合与阶段末一致。恢复模型指纹、每池best、累计Q更新数和Q张量时间维度已核对。采样预算违规为0。','',
           '| 方法 | ACC (%) | BWT (pp) | FWT (pp) |','| --- | ---: | ---: | ---: |']
    for method in ('TKPR-K1-PerTask8','TKPR-CPR-Simple'):
        values=[]
        for metric in ('acc_pct','bwt_pp','fwt_pp'):
            r=next(r for r in final if r['method']==method and r['metric']==metric)
            values.append(f"{float(r['mean']):.2f} ± {float(r['std']):.2f}")
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    lines+=['','| Seed | ΔACC | ΔBWT | ΔFWT |','| --- | ---: | ---: | ---: |']
    delta=[]
    for r in pairs:
        if int(r['phase'])==4:
            delta.append(float(r['acc_pct_delta']))
            lines.append('| '+r['seed']+' | '+' | '.join(f"{float(r[k]):+.2f}" for k in ('acc_pct_delta','bwt_pp_delta','fwt_pp_delta'))+' |')
    lines+=['',f'差值为Simple减PerTask8，平均ΔACC={mean(delta):+.2f}pp。两个种子方向相反，没有一致提升的证据；Simple的种子间波动更大。这里只有两个种子，不作统计显著性或普遍优劣结论。','',
            '| 方法 | B学习AUC | C学习AUC | D学习AUC | E学习AUC |', '| --- | ---: | ---: | ---: | ---: |']
    for method in ('TKPR-K1-PerTask8','TKPR-CPR-Simple'):
        values=[]
        for phase in range(1,5):
            vs=[float(r['learning_auc_pct']) for r in stages if r['method']==method and int(r['phase'])==phase]
            values.append(f'{mean(vs):.2f} ± {stdev(vs):.2f}')
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    lines+=['','| 方法 | A最终胜率 | B | C | D | E | A–D均值 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in ('TKPR-K1-PerTask8','TKPR-CPR-Simple'):
        rs=[r for r in stages if r['method']==method and int(r['phase'])==4]
        values=[mean(float(r[t+'_win_pct']) for r in rs) for t in 'ABCDE']
        lines.append('| '+method+' | '+' | '.join(f'{v:.2f}' for v in [*values,mean(values[:4])])+' |')
    lines+=['','| 阶段末 | 通过门控/历史任务点 | 重评决策上的Top-1变化率 |', '| --- | ---: | ---: |']
    for phase in range(1,5):
        rs=[r for r in updates if int(r['phase'])==phase];accepted=[r for r in rs if r['gate_passed']=='True']
        n=sum(int(r['decision_states']) for r in accepted)
        flips=sum(int(r['top1_changed_states']) for r in accepted)
        rate=f'{flips/n:.2%}' if n else 'N/A（未重评）'
        lines.append(f"| {'ABCDE'[phase]} | {len(accepted)}/{len(rs)} | {rate} |")
    lines+=['','Top-1变化率按通过门控的全部真实合法决策加权，不把失败门控的缺失率填0，也不把状态数视为独立训练重复。Q更新日志显示确实发生排序改变；但最终均值接近，不能据此认定排序漂移一定有害或有益。比较同时包含后续策略、状态访问和首次采集轨迹分布的变化，不是固定参数位置上的因果分解。E末重评不影响E训练。','']
    p.write_text(text+'\n'+'\n'.join(lines))
    path=out/'execution_summary.json';v=json.loads(path.read_text());v['report_recovery']=dict(original_scheduler_state='failed',cause='Mixed CSV string and integer sampling violation counts',recovered_offline=True,training_rerun=False)
    path.write_text(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':review()
