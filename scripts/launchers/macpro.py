"""Launch plan for the macpro suite (MACPro Marines / SZ traditional SMAC)."""
import sys

from .common import DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL, ROOT, LaunchSpec, load_protocol, prepare_smacv2


def build(a, p, out, env):
    from macpro_protocol import validate

    if a.protocol in (DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL):
        p.error('macpro requires --protocol configs/continual/macpro/{marines,sz}.json')
    if (a.map or a.steps is not None or a.set or a.ts3_role or a.hetero_role or a.scenario
            or a.ts3_group != 'N' or a.ts4_group != 'N' or a.group != 'N'
            or a.parent or a.preference_role or a.capture_timing):
        p.error('macpro takes its complete sequence and settings from a named --protocol JSON')
    try:
        protocol = validate(load_protocol(a.protocol), a.algorithm, a.method)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    prepare_smacv2(env, out)
    command = [sys.executable, str(ROOT / 'drivers/continual/macpro_train.py'), '--seed', str(a.seed)]
    return LaunchSpec(command, env, dict(
        protocol=protocol, group=protocol['group'],
        tasks=list(protocol['tasks']), sizes=protocol['sizes'],
        steps=sum(stage['steps'] for stage in protocol['stages'])))