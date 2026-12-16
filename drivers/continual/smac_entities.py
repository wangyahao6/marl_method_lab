"""Canonical SMAC features for Marines and Stalker/Zealot sequences."""
import numpy as np


def typed(rows, base, enemy=False):
    # Append shield, Marine, Stalker, Zealot. Preserve zeros for hidden rows.
    result = np.zeros((*rows.shape[:-1], base + 4), dtype=np.float32)
    result[..., :base] = rows[..., :base]
    if rows.shape[-1] == base:
        health = 4 if base == 5 else 0  # relative entity observations vs own/state rows
        result[..., base + 1] = rows[..., health] > 0
    else:
        result[..., base] = rows[..., base]
        # Original SMAC: custom allies [S,Z], standard enemy IDs [Z,S].
        bits = rows[..., base + 1:]
        result[..., -2:] = bits[..., ::-1] if enemy else bits
    return result


def observations(raw, n, e, protoss):
    obs = np.asarray(raw, dtype=np.float32)
    width = 8 if protoss else 5
    cut = 4 + e * width
    end = cut + (n - 1) * width
    enemies = typed(obs[:, 4:cut].reshape(n, e, width), 5, enemy=True)
    allies = typed(obs[:, cut:end].reshape(n, n - 1, width), 5)
    own = typed(obs[:, end:], 1)
    return np.concatenate((obs[:, :4], own, allies.reshape(n, -1), enemies.reshape(n, -1)), 1)


def global_state(state):
    return np.concatenate((typed(state['allies'], 4).ravel(),
                           typed(state['enemies'], 3, enemy=True).ravel(),
                           state['last_action'].ravel())).astype(np.float32, copy=False)
