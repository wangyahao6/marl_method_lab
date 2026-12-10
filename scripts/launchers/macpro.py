"""Launch plan for the macpro suite (MACPro Marines / SZ traditional SMAC)."""
import sys

from .common import DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL, ROOT, LaunchSpec, load_protocol, prepare_smacv2


def build(a, p, out, env):
    from macpro_protocol import validate
    import sc2_runtime

    if a.protocol in (DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL):
        p.error('macpro requires --protocol configs/continual/macpro/{marines,sz}.json')
    if (a.map or a.steps is not None or a.set or a.ts3_role or a.hetero_role or a.scenario
            or a.ts3_group != 'N' or a.ts4_group != 'N' or a.group != 'N'
            or a.parent or a.preference_role or a.capture_timing):
        p.error('macpro takes its complete sequence and settings from a named --protocol JSON')
    try:
        raw = load_protocol(a.protocol)
        if a.replay_on_switch is not None:
            raw["replay_on_switch"] = a.replay_on_switch
        protocol = validate(raw, a.algorithm, a.method)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    prepare_smacv2(env, out)
    # The continual driver pins SC2PATH to the same runtime; record it explicitly.
    sc2path = str(sc2_runtime.resolve_sc2path())
    env['SC2PATH'] = sc2path
    report = sc2_runtime.runtime_report(names=protocol['tasks'], sc2path=sc2path)
    command = [sys.executable, str(ROOT / 'drivers/continual/macpro_train.py'), '--seed', str(a.seed)]
    return LaunchSpec(command, env, dict(
        protocol=protocol, group=protocol['group'],
        tasks=list(protocol['tasks']), sizes=protocol['sizes'],
        sc2path=sc2path, maps_dir=report['maps_dir'], missing_maps=report['missing'],
        steps=sum(stage['steps'] for stage in protocol['stages'])))