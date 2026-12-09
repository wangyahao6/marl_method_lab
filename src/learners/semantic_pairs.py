"""Semantic eligibility and per-decision random matching for IGAPR."""
import torch as th


PAIR_FAMILIES = ("stop_move", "stop_attack", "move_move", "move_attack", "attack_attack")


class SemanticPairSelection:
    """Select only from the upstream legal, ordered, minimum-Gap pairs."""

    def __init__(self, mode, action_layout, device, seed):
        self.mode = mode
        actions = action_layout["action_semantics"]
        base = [label.split(":", 1)[0] for label in actions]
        if set(base) != {"noop", "stop", "move", "attack"} or len(actions) != action_layout["n_actions"]:
            raise ValueError("IGAPR semantic selection requires no-op, stop, directional moves and attack-only targets")
        self.left, self.right = th.triu_indices(len(actions), len(actions), offset=1, device=device)
        endpoints = list(zip(self.left.tolist(), self.right.tolist()))
        self.afg = th.tensor([base[a] != "noop" and base[b] != "noop" and actions[a] != actions[b]
                              for a, b in endpoints], dtype=th.bool, device=device)
        self.three_family = th.tensor([base[a] != "noop" and base[b] != "noop" and base[a] != base[b]
                                       for a, b in endpoints], dtype=th.bool, device=device)
        self.non_noop = th.tensor([base[a] != "noop" and base[b] != "noop" for a, b in endpoints],
                                  dtype=th.bool, device=device)
        members = [frozenset((base[a], base[b])) for a, b in endpoints]
        self.families = tuple(th.tensor([member == frozenset(name.split("_")) for member in members],
                                        dtype=th.bool, device=device) for name in PAIR_FAMILIES)
        self.generator = th.Generator(device=device).manual_seed(seed + 1_000_003)

    @th.no_grad()
    def __call__(self, candidates):
        pairs = candidates[..., self.left, self.right]
        afg = pairs & self.afg
        if self.mode == "afg":
            selected = afg
        elif self.mode == "three_family":
            selected = pairs & self.three_family
        else:
            eligible = pairs & self.non_noop
            budget = afg.sum(dim=-1, keepdim=True)
            priorities = th.rand(pairs.shape, dtype=th.float64, device=pairs.device, generator=self.generator)
            order = priorities.masked_fill(~eligible, th.inf).argsort(dim=-1)
            ranks = th.arange(order.size(-1), device=order.device)
            selected = th.zeros_like(eligible).scatter_(-1, order, ranks < budget)
        mask = th.zeros_like(candidates)
        mask[..., self.left, self.right] = selected
        mismatch = ((selected.sum(-1) != afg.sum(-1)).sum()
                    if self.mode == "random_matched" else selected.new_zeros((), dtype=th.long))
        stats = th.stack((afg.sum(), mismatch, *((selected & family).sum() for family in self.families)))
        return mask, stats
