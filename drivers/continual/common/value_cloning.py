"""Shared Value Cloning settings (pure Python, no torch import for CLI/protocol validation)."""
from math import isfinite

METHOD = "value_cloning"
DEFAULTS = dict(weight=1.0)


def validate_settings(values):
    """Validate and fill defaults for the ``value_cloning`` protocol block."""
    if not isinstance(values, dict):
        raise ValueError(f"{METHOD} settings must be a JSON object")
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{METHOD} has unsupported keys: {sorted(unknown)}")
    options = {**DEFAULTS, **values}
    weight = options["weight"]
    if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
        raise ValueError(f"{METHOD}.weight must be finite and nonnegative")
    return options
