"""Add CSV-derived terminal interpretation; never touches training artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]


def review():
    out=ROOT/'docs/results/parameter-ablations/ts5-tkpr-own-policy-refresh'
    def rows(name):
        with (out/(name+'.csv')).open() as stream:return list(csv.DictReader(stream))
    stages=rows('stage_metrics');pairs=rows('paired_by_phase');updates=rows('memory_updates')
    marker='## 终态复核与配对解读（2026-11-29）'
    p=out/'README.md';text=p.read_text().split(marker)[0].rstrip()
    lines=['',marker,'',
           '四项训练、四项最终评价及报告任务均completed/exit0；各新阶段ACC/BWT/FWT按评价胜局重新计算并与retention一致，20个最终任务评价的胜局数及seed/index集合与阶段末一致。最终评价复用focus种子，是独立进程复核。两方法实际采样预算违规记录均为0。旧中断批次的产物已按要求删除，不作为结果或新前缀。','',
           '| Seed | PerTask8 ACC | WinRefresh ACC | WinRefresh−PerTask8 (pp) |','| --- | ---: | ---: | ---: |']
    final=[]
    for seed in (2222,3535):
        a=next(r for r in stages if r['method']=='TKPR-K1-PerTask8' and int(r['seed'])==seed and int(r['phase'])==4)
        b=next(r for r in stages if r['method']=='TKPR-WinRefresh' and int(r['seed'])==seed and int(r['phase'])==4)
        delta=float(b['acc_pct'])-float(a['acc_pct']);final.append(delta)
        lines.append(f"| {seed} | {float(a['acc_pct']):.2f}% | {float(b['acc_pct']):.2f}% | {delta:+.2f} |")
    lines+=['',f'WinRefresh平均ΔACC={mean(final):+.2f}pp，两个种子方向相反；没有一致改善的证据。','',
            '| 方法 | B学习AUC | C学习AUC | D学习AUC | E学习AUC | A–D最终旧任务均值 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in ('TKPR-K1-PerTask8','TKPR-WinRefresh'):
        aucs=[mean(float(r['learning_auc_pct']) for r in stages if r['method']==method and int(r['phase'])==phase) for phase in range(1,5)]
        old=mean(mean(float(r[t+'_win_pct']) for t in 'ABCD') for r in stages if r['method']==method and int(r['phase'])==4)
        lines.append('| '+method+' | '+' | '.join(f'{v:.2f}' for v in [*aucs,old])+' |')
    lines+=['','门控比较当前池采集时保存的胜率，严格大于才重采；以下只统计已有历史池，不包含新任务首次初始化。', '',
            '| 阶段末 | 历史池门控通过/检查数 | 实际全量换池数 |', '| --- | ---: | ---: |']
    for phase in range(1,5):
        rs=[r for r in updates if r['method']=='TKPR-WinRefresh' and r.get('update_phase') and int(r['update_phase'])==phase and r['initialized']=='False']
        lines.append(f"| {'ABCDE'[phase]} | {sum(r['gate_passed']=='True' for r in rs)}/{len(rs)} | {sum(r['pool_changed']=='True' for r in rs)} |")
    lines+=['','B末没有历史池通过门控，因此两新方法B/C阶段的模型学习及表现一致；C末首次换池，差异从D开始。E末换池不会影响已经完成的E训练。WinRefresh的D/E学习AUC与最终A–D平均保持率更低；BWT均值略高也不能替代绝对任务保持表现，因为BWT依赖各任务学完时的参考胜率。','',
            '历史原生K1的55.00% ACC来自固定FT池协议；与本批自身策略采集的49.69%不能解释成纯预算效应。这里的直接配对是两新方法之间的换池规则比较。两种子不足以推断一般性结论。','']
    p.write_text(text+'\n'+'\n'.join(lines))


if __name__=='__main__':review()
