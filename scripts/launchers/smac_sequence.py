"""Launch plan for the smac_sequence suite (Marines, SZ and SMACv2 TS5-VAR)."""
import sys

from .common import DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL, ROOT, LaunchSpec, load_action_protocol


def build(a, p, out, env, selection=None):
    from smac_sequence_protocol import GENERATED, validate
    import sc2_runtime

    if a.protocol in (DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL):
        p.error('smac_sequence requires --protocol configs/continual/smac_sequence/{marines,sz}.json')
    if (a.map or a.steps is not None or a.set or a.ts3_role or a.scenario
            or a.ts3_group != 'N'
            or a.parent or a.preference_role or a.capture_timing):
        p.error('SMAC sequence takes its complete sequence and settings from a named --protocol JSON')
    try:
        raw, parts = selection or load_action_protocol(a.protocol)
        if getattr(a, "architecture", None):
            if parts and raw.get("architecture", a.architecture) != a.architecture:
                raise ValueError("--architecture conflicts with backbone selection")
            raw["architecture"] = a.architecture
        if a.replay_on_switch is not None:
            raw["replay_on_switch"] = a.replay_on_switch
        if getattr(a, "er_history_episodes_per_task", None) is not None:
            raw["er_history_episodes_per_task"] = a.er_history_episodes_per_task
        protocol = validate(raw, a.algorithm, a.method)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    env["MARL_PROTOCOL"] = str(out / "protocol.json")
    # The continual driver pins SC2PATH to the same runtime; record it explicitly.
    variable = protocol["group"] in GENERATED
    if variable != (getattr(a, "family", "smac") == "smacv2"):
        p.error("TS4 and TS5-VAR require smacv2, Marines and SZ require smac")
    sc2path = str(sc2_runtime.CONTINUAL_SC2PATH if variable else sc2_runtime.SEQUENCE_SC2PATH)
    env['SC2PATH'] = sc2path
    report = sc2_runtime.runtime_report(names=['32x32_flat'] if variable else protocol['tasks'], sc2path=sc2path)
    command = [sys.executable, str(ROOT / 'drivers/continual/smac_sequence_train.py'), '--seed', str(a.seed)]
    return LaunchSpec(command, env, dict(
        protocol=protocol, components=parts, group=protocol['group'],
        tasks=list(protocol['tasks']), sizes=protocol['sizes'],
        sc2path=sc2path, maps_dir=report['maps_dir'], missing_maps=report['missing'],
        steps=sum(stage['steps'] for stage in protocol['stages'])))
