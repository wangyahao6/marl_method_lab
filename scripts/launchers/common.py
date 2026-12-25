"""Paths and data shared by launch plan builders."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = 'configs/continual/task_transfer/knife_fig6.json'
LEGACY_DEFAULT_PROTOCOL = 'configs/continual/knife_fig6.json'


@dataclass
class LaunchSpec:
    command: list[str]
    env: dict[str, str]
    details: dict


def resolve_protocol(path):
    candidate = ROOT / path
    if candidate.is_file():
        return candidate
    try:
        key = candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return candidate
    if key.startswith('configs/continual/'):
        aliases = json.loads((ROOT / 'configs/continual/path_aliases.json').read_text())
        if key in aliases:
            return ROOT / aliases[key]
    return candidate


def load_protocol(path):
    return json.loads(resolve_protocol(path).read_text())


def load_action_protocol(path):
    """Compose four disjoint protocol fragments, or read a flat historical file."""
    spec = load_protocol(path)
    if not isinstance(spec, dict) or "components" not in spec:
        return spec, None
    parts = spec["components"]
    names = ("sequence", "backbone", "method", "evaluation")
    if not isinstance(parts, dict) or set(parts) != set(names) or "id" not in spec or set(spec) - {"id", "components", "full_shared_prefix", "prefix_only", "fork_from", "save_final_replay"}:
        raise ValueError("expected id and sequence, backbone, method, evaluation components")
    root = resolve_protocol(path).parent
    result = {k: v for k, v in spec.items() if k != "components"}
    for name in names:
        fragment = json.loads(resolve_protocol(root / parts[name]).read_text())
        if not isinstance(fragment, dict) or result.keys() & fragment.keys():
            raise ValueError(f"invalid or overlapping {name} component")
        result.update(fragment)
    if not all(result.get(k) for k in ("algorithm", "method")):
        raise ValueError("components must specify algorithm and method")
    validation = result.get("reference_validation")
    if validation is not None and (not isinstance(validation, dict) or validation.get("version") != 2):
        raise ValueError("component protocols require reference_validation version 2")
    return result, parts


def resolve_selection(a):
    raw, parts = load_action_protocol(a.protocol)
    if parts:
        from common.prefix_spec import canonical_preset
        for key in ("algorithm", "method"):
            requested, configured = getattr(a, key), raw[key]
            if key == "algorithm":
                requested, configured = canonical_preset(requested), canonical_preset(configured)
                if raw.get("group") in ("marines", "sz", "ts4", "ts5_var") and requested == "qmix":
                    requested = "qmix_population"
                if raw.get("group") in ("marines", "sz", "ts4", "ts5_var") and configured == "qmix":
                    configured = "qmix_population"
            if requested not in (None, configured):
                raise ValueError(f"--{key} conflicts with component selection")
            setattr(a, key, raw[key])
    a.algorithm = a.algorithm or "vdn"
    a.method = a.method or "tkpr_cpr_simple_truncated_softplus"
    if parts:
        raw.pop("algorithm")
        raw.pop("method")
    return raw, parts


def prepare_smacv2(env, out):
    """Point the child at the continual SMACv2 runtime and resolved protocol.

    ``SC2PATH`` comes from the driver-side ``sc2_runtime`` resolver so the
    launcher, the environment check scripts and the training driver cannot
    disagree about where maps are installed.
    """
    from sc2_runtime import CONTINUAL_SC2PATH

    env['MARL_PROTOCOL'] = str(out / 'protocol.json')
    env['SC2PATH'] = str(CONTINUAL_SC2PATH)


def merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict):
            base[key] = merge(base.get(key, {}), value)
        else:
            base[key] = value
    return base


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
