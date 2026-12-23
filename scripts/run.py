"""Explicit single-run launcher. No automatic training or implicit queue."""
import argparse, datetime, hashlib, json, os, re, subprocess, sys, tarfile
from pathlib import Path
from detail_logs import archive_logs
from launchers import continual, suites, history, lbf, smac_sequence, network_similarity, smac, vdn_action_set, vdn_transfer
from launchers.common import DEFAULT_PROTOCOL, ROOT, save, resolve_selection


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def launch_run(plan, env, out):
    """Record and execute one actual training or evaluation process."""
    out.mkdir(parents=True, exist_ok=False)
    if os.name == 'nt':
        temp = out/'tmp'
        temp.mkdir()
        env.update(TEMP=str(temp), TMP=str(temp))
    if plan['request']['suite']=='smac':save(out/'config.json',plan['details']['config'])
    else:save(out/'protocol.json',plan['details']['protocol'])
    tracked=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z']).decode().split('\0')
    files={x for x in tracked if x and (ROOT/x).is_file()}
    for folder in ['src','scripts','drivers','configs']:
        files.update(str(x.relative_to(ROOT)) for x in (ROOT/folder).rglob('*') if x.is_file() and '__pycache__' not in x.parts and x.suffix!='.pyc')
    hashes={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in sorted(files)}
    save(out/'launch.json',dict(plan,git_commit=git('rev-parse','HEAD'),git_status=git('status','--porcelain'),source_sha256=hashes,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.executable,sc2path=env['SC2PATH'],temp_dir=env.get('TEMP')))
    with tarfile.open(out/'source.tar.gz','w:gz') as tar:
        for name in sorted(files):tar.add(ROOT/name,arcname=name,recursive=False)
    status={'state':'running','meaning':'process execution only; experiment completion requires result review'}
    save(out/'launcher_status.json',status)
    try:
        with (out/'console.log').open('w') as log:
            code=subprocess.call(plan['command'],cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
    except BaseException as e:
        save(out/'launcher_status.json',dict(status,state='interrupted',error=repr(e)));raise
    save(out/'launcher_status.json',dict(status,state='exited' if code==0 else 'failed',exit_code=code,ended=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    if code == 0:
        archive_logs(out)
    return code


def main():
    sys.path.insert(0, str(ROOT / 'drivers/continual'))
    from action_set_protocol import ASPR_MAX_METHODS, FORK_ROLES, PREFERENCE_RANK_METHODS, validate
    from common.exploration import epsilon_on_switch
    from launchers import shared_prefix
    preference_methods = (*ASPR_MAX_METHODS, *PREFERENCE_RANK_METHODS)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', required=True, metavar='{smac,smacv2,lbf}',
                   help='SMAC: --map or --task. SMACv2: --protocol or --task ts4 / ts5-var-0.5m. LBF: built-in or --protocol.')
    p.add_argument('--task', choices=('marines', 'sz', 'ts4', 'ts5-var-0.5m'), type=str.lower)
    p.add_argument('--architecture', choices=('padding','pia'), help='SMAC sequence agent (default: padding)')
    p.add_argument('--algorithm',choices=['qmix','qmix_h32','qmix_population','qmix_padded','qmix_attn','qplex','vdn','vdn_1ff','qmix_1ff'],
                   help='Default continual backbone: vdn; qmix_population only for variable-roster sequences. vdn_1ff/qmix_1ff are legacy aliases')
    p.add_argument('--method',choices=['baseline','reborn','redo','reset','softprotect','trhr','softprotect_chi',*preference_methods],
                   help='SMAC sequences and SMACv2 preferences default to topk_preference')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--run-id',required=True)
    p.add_argument('--map')
    p.add_argument('--steps',type=int)
    p.add_argument('--scenario',choices=['task_drift','task_switch'])
    p.add_argument('--protocol',default=DEFAULT_PROTOCOL)
    p.add_argument('--replay-on-switch', choices=('retain', 'ft', 'er'),
                   help='Replay mode for VDN continual training (ER supports baseline and CHI)')
    p.add_argument('--er-history-episodes-per-task', type=int,
                   help='Cap retained episodes per historical task for ER (e.g., 100 for ER-100)')
    p.add_argument('--set',action='append',default=[],metavar='KEY=YAML_VALUE')
    p.add_argument('--parent')
    p.add_argument('--preference-role', choices=FORK_ROLES)
    p.add_argument('--capture-timing', action='store_true')
    p.add_argument('--transfer-role', '--ts3-role', dest='ts3_role', choices=['prefix','branch','full'])
    p.add_argument('--transfer-group', '--ts3-group', dest='ts3_group', metavar='GROUP')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--experiment-metadata', help='JSON object with conversation and branch metadata')
    a=p.parse_args()
    suites.route(a, p)
    if a.suite in ('vdn_action_set', 'smac_sequence'):
        try:
            selection = resolve_selection(a)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    elif a.suite == 'lbf':
        a.algorithm = a.algorithm or 'vdn'
        if a.method is None:
            p.error('--method is required for lbf')
    elif a.algorithm is None or a.method is None:
        p.error('--algorithm and --method are required for this suite')
    if a.algorithm == 'qmix_population' and a.suite != 'smac_sequence':
        p.error('qmix_population requires Marines, SZ or TS5-VAR')
    if a.ts3_group is None:
        if a.method == 'softprotect_chi' and a.ts3_role in ('full', 'branch'):
            a.ts3_group = 'A_chi'
        else:
            a.ts3_group = 'N'

    metadata={}
    if a.experiment_metadata is not None:
        sys.path.insert(0,str(ROOT/'scheduler'))
        from experiment_metadata import fields
        try:
            metadata=fields(json.loads(a.experiment_metadata))
            if 'branch_id' in metadata and 'experiment_group_id' not in metadata:
                raise ValueError('branch_id requires experiment_group_id')
        except ValueError as exc:
            p.error(str(exc))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',a.run_id): p.error('run-id must be a simple directory name')
    out=ROOT/'runs'/a.run_id
    if a.suite == 'lbf':
        out = out.parent / 'lbf' / out.name
    env=os.environ.copy();env['MARL_RUN_DIR']=str(out)
    env.pop('MARL_MANAGED_PREFIX', None)
    env.pop('MARL_PREFIX_FINGERPRINT', None)
    env.setdefault('SC2PATH',str(ROOT/'runtime/StarCraftII'))
    env.setdefault('OMP_NUM_THREADS','1');env.setdefault('MKL_NUM_THREADS','1')
    if a.capture_timing and (a.suite, a.method, a.preference_role) != (
            'vdn_action_set', 'topk_preference', 'shared-branch'):
        p.error('--capture-timing requires a shared TKPR-K1 branch')
    if a.preference_role and a.suite != 'vdn_action_set':
        p.error('--preference-role requires an SMACv2 preference protocol')
    if a.method in preference_methods and a.suite not in ('vdn_action_set', 'smac_sequence', 'lbf'):
        p.error(f'{a.method} requires a preference protocol for smacv2, smac or lbf')
    trhr, trhr_overrides = vdn_transfer.method_options(a, p)
    if a.suite == 'smac':
        spec = smac.build(a, p, out, env, trhr, trhr_overrides)
    elif a.suite in ('ts4', 'ts5'):
        spec = vdn_transfer.build(a, p, out, env)
    else:
        builders = {
            'continual': continual.build,
            'history': history.build,
            'lbf': lbf.build,
            'smac_sequence': smac_sequence.build,
            'network_similarity': network_similarity.build,
            'vdn_action_set': vdn_action_set.build,
        }
        kwargs = {'selection': selection} if a.suite in ('smac_sequence', 'vdn_action_set') else {}
        spec = builders[a.suite](a, p, out, env, **kwargs)
    command, env, details = spec.command, spec.env, spec.details
    protocol = details.get('protocol')
    if a.suite == 'vdn_action_set' and protocol.get('pair_ablation_experiment'):
        out = out.parent / protocol['pair_ablation_experiment'] / out.name
        env['MARL_RUN_DIR'] = str(out)
        env['MARL_PROTOCOL'] = str(out / 'protocol.json')
    if 'protocol' in details and a.suite != 'network_similarity':
        try:
            protocol['epsilon_on_switch'] = epsilon_on_switch(protocol)
        except ValueError as exc:
            p.error(str(exc))
    configurable_replay = (a.suite == 'smac_sequence' or
                           (a.suite in ('ts4', 'ts5', 'history') and a.algorithm.startswith('vdn')))
    replay = a.replay_on_switch
    if replay is None and 'protocol' in details and a.suite != 'network_similarity':
        replay = protocol.get('replay_on_switch')
    if configurable_replay and replay is None:
        replay = 'ft'
    er_cap = a.er_history_episodes_per_task
    if er_cap is None and 'protocol' in details and a.suite != 'network_similarity':
        er_cap = protocol.get('er_history_episodes_per_task')
    if a.suite == 'vdn_action_set' and (replay is not None or er_cap is not None):
        updated = dict(protocol)
        if replay is not None:
            updated['replay_on_switch'] = replay
        if er_cap is not None:
            updated['er_history_episodes_per_task'] = er_cap
        try:
            protocol = validate(updated, a.algorithm, a.method)
        except ValueError as exc:
            p.error(str(exc))
        details['protocol'] = protocol
    elif (replay is not None or er_cap is not None) and a.suite != 'lbf':
        if replay not in ('retain', 'ft', 'er'):
            p.error('replay_on_switch must be retain, ft or er')
        if not configurable_replay:
            p.error('replay_on_switch is supported for VDN continual training')
        if replay == 'er' and a.method not in ('baseline', 'softprotect_chi'):
            p.error('VDN-ER is supported for VDN continual baselines and CHI')
        protocol['replay_on_switch'] = replay
        if er_cap is not None:
            if replay != 'er':
                p.error('er_history_episodes_per_task requires replay_on_switch=er')
            if er_cap <= 0:
                p.error('er_history_episodes_per_task must be a positive integer')
            protocol['er_history_episodes_per_task'] = er_cap
    plan={'request':vars(a),'command':command,'output':str(out),'details':details}
    prefix_mode = shared_prefix.mode(a, protocol)
    if prefix_mode:
        plan['prefix'] = dict(type=prefix_mode[0],
                              resolution='explicit-parent' if a.parent else 'registry-or-train')
    if metadata:
        plan['metadata']=metadata
    if a.dry_run:
        print(json.dumps(plan,ensure_ascii=False,indent=2));return
    if a.suite == 'smac_sequence':
        print(f"[smac_sequence] SC2PATH:   {details['sc2path']}")
        print(f"[smac_sequence] SMAC maps: {details['maps_dir']}")
        if details['missing_maps']:
            print(f"[smac_sequence] missing maps: {', '.join(details['missing_maps'])} "
                  "(run: python scripts/install_smac_sequence_maps.py --apply)")
    if (ROOT/'runtime/scheduler/enabled').exists():
        sys.path.insert(0,str(ROOT/'scheduler'))
        from service import forward_run
        task_type='evaluation' if a.suite=='network_similarity' else 'training'
        scheduled=forward_run(a.run_id,[sys.executable,'scripts/run.py']+sys.argv[1:],ROOT,out,task_type,metadata)
        if scheduled or metadata:
            plan['metadata']=dict(metadata,**scheduled)
    if prefix_mode:
        code = shared_prefix.execute(a, plan, env, out, launch_run)
    else:
        code = launch_run(plan, env, out)
    raise SystemExit(code)
if __name__=='__main__':main()
