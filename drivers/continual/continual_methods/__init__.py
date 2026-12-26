"""Continual-learning baselines for the shared VDN and QMIX recurrent agents.

The public entry point is :func:`build`, which validates the independent
``continual_method`` protocol field and returns one method object (or ``None``
when the run is a plain FT/ER/preference run).  Heavy modules are imported
lazily so protocol validation alone stays cheap.
"""
from .config import DEFAULTS, NAMES, validate_continual_method

__all__ = ["DEFAULTS", "NAMES", "build", "validate_continual_method"]


def build(config, args, *, scheme=None, groups=None, seed=0, **extra):
    if config is None:
        return None
    effective = validate_continual_method(config)
    name = effective["name"]
    if name == "ewc":
        from .online_ewc import OnlineEWC
        return OnlineEWC(effective, args, scheme=scheme, groups=groups, seed=seed)
    if name == "mas":
        from .mas import MAS
        return MAS(effective, args, scheme=scheme, groups=groups, seed=seed)
    if name == "agem":
        from .agem import AGEM
        return AGEM(effective, args, scheme=scheme, groups=groups, seed=seed)
    if name == "gac":
        from .gac import GAC
        return GAC(effective, args, scheme=scheme, groups=groups, seed=seed)
    if name == "macpro":
        from .macpro import MACProMethod
        return MACProMethod(effective, args, scheme=scheme, groups=groups, seed=seed, **extra)
    raise ValueError(f"unknown continual method {name!r}")