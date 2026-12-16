"""Launch plans for VDN transfer, including legacy SZC CHI protocols."""
from pathlib import Path
import sys
import yaml

from .common import ROOT, LaunchSpec, load_protocol, prepare_smacv2


def trhr_settings(parser, overrides):
    settings = dict(target_rate=0.05, window_updates=100, low_windows=3,
                    min_condition_samples=128, ema_weight=0.25, gain=0.1, max_offset=0.25)
    for item in overrides:
        key, separator, value = item.partition('=')
        name = key[5:]
        if not separator or not key.startswith('trhr.') or name not in settings:
            parser.error('TRHR overrides require --set trhr.FIELD=VALUE (see docs/TRHR.md)')
        settings[name] = yaml.safe_load(value)
    for name in ('window_updates', 'low_windows', 'min_condition_samples'):
        if type(settings[name]) is not int or settings[name] <= 0:
            parser.error(f'trhr.{name} must be a positive integer')
    for name in ('target_rate', 'ema_weight', 'gain', 'max_offset'):
        value = settings[name]
        if type(value) not in (int, float) or not 0 < value < float('inf'):
            parser.error(f'trhr.{name} must be finite and positive')
    if settings['target_rate'] >= 1 or settings['ema_weight'] > 1:
        parser.error('trhr.target_rate must be below 1 and trhr.ema_weight at most 1')
    return settings


def method_options(a, p):
    trhr_overrides = [item for item in a.set if item.split('=', 1)[0].split('.')[0] == 'trhr']
    trhr = None
    if a.method == 'trhr':
        if (a.algorithm, a.suite) != ('vdn', 'smac'):
            p.error('TRHR requires static SMAC with VDN')
        trhr = trhr_settings(p, trhr_overrides)
    elif trhr_overrides:
        p.error('trhr.* overrides require --method trhr')
    return trhr, trhr_overrides


def build(a, p, out, env):
    chi = a.method == 'softprotect_chi'
    chi_control = a.algorithm == 'vdn_1ff' and a.method == 'softprotect' and a.ts3_group == 'A_union'
    # SZC CHI protocols use the historical ts4 environment registration.
    if a.suite == 'ts4' and not chi:
        p.error('TS4 retired. This suite is retained for SZC CHI only.')
    if chi or chi_control:
        if a.algorithm not in ('vdn', 'vdn_1ff', 'vdn_1ff_128'):
            p.error('CHI requires a VDN backbone')
        if a.set or a.steps is not None:
            p.error('CHI settings belong in the named protocol')
        groups = ('A1_chi', 'A2_chi', 'A2_chi_union') if a.algorithm == 'vdn' else ('A_chi', 'A_chi_union', 'A_chi_input', 'A_chi_union_input')
        if a.ts3_role not in ('full', 'prefix', 'branch') or bool(a.parent) != (a.ts3_role == 'branch'):
            p.error('CHI requires full, prefix, or branch with --parent')
        if chi_control:
            groups = ('A_union',)
        if a.ts3_group not in (('N',) if a.ts3_role == 'prefix' else groups):
            p.error('CHI uses N for a prefix and a CHI group matching the Agent for full or branch')
        protocol = load_protocol(a.protocol)
        protocol_id = protocol.get('id', '')
        if not ((a.suite == 'ts5' and protocol_id == 'ts5')
                or (a.suite == 'ts4' and protocol_id.startswith('szc_') and protocol.get('suite') == 'ts4'
                    and protocol.get('algorithm') == a.algorithm and a.ts3_group in protocol['groups'])):
            p.error('suite must match named protocol')
        if protocol.get('selection') == 'type_threshold_union':
            p.error('CHI requires overall selection')
        top_k = protocol.get('top_k')
        threshold = protocol.get('threshold_beta', protocol.get('single_ff_detection', {}).get('threshold'))
        if top_k is None and threshold is None:
            threshold = 3
        probe = protocol.get('chi_prefix_probe')
        if a.parent:
            if protocol.get('chi_release_trial'):
                event = Path(a.parent)/'release_event.json'
                if not event.is_file():
                    p.error('CHI release trial requires the parent release event record')
            elif not (ROOT/probe if probe else Path(a.parent)/'chi_probes'/'phase0.th').is_file():
                p.error('CHI branch requires a prefix with a saved fixed probe')
        matched = protocol.get('intervention') == 'single_ff_chi_comparison'
        if chi_control and (not matched or a.ts3_role != 'branch'):
            p.error('the matched soft protection control requires a CHI comparison protocol and prefix')
        intervention = 'single_ff_softprotect' if chi_control else 'vdn_chi'
        screening = ('latest-task threshold selection with historical union' if chi_control
                     else 'CHI fixed-probe reassessment with overall VDN activity')
        protocol.update(algorithm=a.algorithm, groups=['N', *groups], intervention=intervention,
                        chi_comparison=matched, threshold_beta=threshold, screening=screening)
    else:
        if (a.suite != 'ts5' or a.algorithm not in ('vdn_1ff','vdn_1ff_128')
                or a.method != 'baseline' or a.ts3_role != 'full' or a.ts3_group != 'N' or a.parent):
            p.error('TS5 transfer baseline requires single-feedforward VDN, full role and group N')
        protocol = load_protocol(a.protocol)
        if protocol.get('id') != 'ts5':
            p.error('expected a TS5 transfer protocol')
        protocol.update(algorithm=a.algorithm, groups=['N'],
                        screening='read-only VDN state-weighted activity at Agent A')
    prepare_smacv2(env, out)
    command=[sys.executable,str(ROOT/'drivers/continual/ts3_train.py'),'--role',a.ts3_role,
             '--seed',str(a.seed),'--group',a.ts3_group]
    if a.parent:
        command += ['--parent', a.parent]
    thresholds = protocol['thresholds']
    steps = {'prefix': thresholds[0], 'branch': thresholds[-1]-thresholds[0],
             'full': thresholds[-1]}[a.ts3_role]
    details = dict(protocol=protocol, parent=a.parent, group=a.ts3_group, steps=steps)
    return LaunchSpec(command, env, details)
