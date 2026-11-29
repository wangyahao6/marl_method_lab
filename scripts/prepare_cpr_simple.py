"""Schedule only two CPR-Simple branches against the completed own-policy PerTask8 control."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BATCH='ts5_tkpr_cpr_simple_20261129'


def prepare():
    main=Path('/home/wyh/marl_method_lab');out=main/'results'/BATCH;out.mkdir(parents=True,exist_ok=False)
    tasks=[]
    for seed in (2222,3535):
        parent=main/'runs/tc_coverage'/f'ts5_tc_coverage_20261123_reference_seed{seed}'
        rid=f'{BATCH}_seed{seed}_attempt001';run=ROOT/'runs'/rid
        cfg=f'configs/continual/action_preference/ts5/own_policy/tkpr_cpr_simple_seed{seed}.json'
        meta=dict(experiment_group_id=BATCH,experiment_group_title='TS5 CPR-Simple vs own-policy PerTask8',
                  branch_id=f'cpr_simple_seed{seed}',branch_title=f'TKPR-CPR-Simple seed{seed}',method='TKPR-CPR-Simple',seed=seed,
                  attempt=1,prefix_id=parent.name,results=str(out))
        tasks.append(dict(id=rid,argv=[str(ROOT/'.venv/bin/python'),'scripts/run.py','--suite','vdn_action_set','--algorithm','vdn_1ff',
                      '--method','tkpr_cpr_simple','--seed',str(seed),'--protocol',cfg,'--run-id',rid,'--preference-role','shared-branch','--parent',str(parent)],
                      cwd=str(ROOT),run_dir=str(run),type='training',dependencies=[],queue=BATCH,queue_limit=6,
                      resources=dict(gpu=0,gpu_mib=2000,ram_mib=7500),metadata=meta))
        tasks.append(dict(id=rid+'_independent_final',argv=[str(ROOT/'.venv/bin/python'),'scripts/evaluate.py','--run',str(run),'--episodes','128'],
                      cwd=str(ROOT),type='evaluation',dependencies=[rid],queue=BATCH,queue_limit=6,
                      resources=dict(gpu_mib=0,ram_mib=2500),metadata=meta))
    tasks.append(dict(id=BATCH+'_report',argv=[str(ROOT/'.venv/bin/python'),'scripts/report_k1_per_task8.py',str(out/'plan.json'),'--commit'],
                     cwd=str(ROOT),type='summary',dependencies=[t['id'] for t in tasks],dependency_mode='terminal',queue=BATCH,queue_limit=6,
                     resources=dict(gpu_mib=0,ram_mib=2500),metadata=dict(experiment_group_id=BATCH,results=str(out))))
    plan=dict(id=BATCH,seeds=[2222,3535],method='tkpr_cpr_simple',own_policy_history=True,tasks=tasks,nominal_new_steps=8000000,
              dataset_name='ts5-tkpr-cpr-simple',baseline_dataset=str(Path('/home/wyh/marl_method_lab_own_policy_refresh/docs/results/parameter-ablations/ts5-tkpr-own-policy-refresh')),
              comparison='CPR-Simple minus completed own-policy PerTask8; same seeds and A prefix, no baseline retraining')
    (out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');print(out/'plan.json')


if __name__=='__main__':prepare()
