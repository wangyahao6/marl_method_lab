"""Canonical algorithm presets and compatibility for archived launch commands."""
from pathlib import Path

import yaml


ALIASES = {"vdn_1ff": "vdn", "qmix_1ff": "qmix_h32"}


def canonical_preset(name):
    return ALIASES.get(name, name)


def load_algorithm_preset(root, name):
    canonical = canonical_preset(name)
    cfg = yaml.safe_load((Path(root) / "src/config/algs" / f"{canonical}.yaml").read_text())
    if name != canonical:
        cfg["name"] = name
    return cfg
