"""PEAR pair selection and loss for per-agent action values."""
import torch as th
from torch.nn.functional import softplus


def truncated_softplus(inverted, margin, temperature):
    at_margin = softplus(inverted.new_tensor(-margin / temperature))
    return th.where(inverted > -margin, softplus(inverted / temperature) - at_margin, 0.)


@th.no_grad()
def _topk_actions(reference_q, legal, effective_k):
    # Stable descending sort breaks ties by ascending action index.
    order = th.sort(reference_q.masked_fill(~legal, -th.inf), dim=-1, descending=True, stable=True).indices
    sorted_legal = legal.gather(-1, order)
    selected = sorted_legal & (sorted_legal.cumsum(dim=-1) <= effective_k.unsqueeze(-1))
    return th.zeros_like(legal).scatter(-1, order, selected)


def _filter_topk_pairs(reference_q, legal, pairs, k):
    effective_k = (legal.sum(dim=-1) - 1).clamp(min=0, max=k)
    if k < legal.size(-1) - 1:
        top = _topk_actions(reference_q, legal, effective_k)
        pairs = pairs & (top.unsqueeze(-1) | top.unsqueeze(-2))
    return pairs, effective_k


@th.no_grad()
def select_pairs(current_q, reference_q, old, scale, legal, decisions, settings, pairs, k):
    """IGAPR-Set: select good/bad sets relative to historical best, with optional Top-k cap and hysteresis."""
    if "positive_gap" not in settings and "good_gap" not in settings:
        return _filter_topk_pairs(reference_q, legal, pairs, k)
    effective_k = (legal.sum(-1) - 1).clamp(min=0, max=k)
    gap = old.masked_fill(~legal, -th.inf).amax(dim=-1, keepdim=True) - old
    if "good_gap" in settings:
        best = reference_q.masked_fill(~legal, -th.inf).amax(dim=-1, keepdim=True)
        high = legal & ((best - reference_q) / scale <= settings["good_gap"])
        return pairs & (high.unsqueeze(-1) ^ high.unsqueeze(-2)), high.sum(-1)
    good = legal & (gap < settings["positive_gap"])
    if "positive_top_k" in settings:
        cap = legal.sum(dim=-1).clamp(max=settings["positive_top_k"])
        good = good & _topk_actions(reference_q, legal, cap)
    bad = legal & (gap >= settings["min_gap"]) & decisions.unsqueeze(-1)
    selector = settings.get("positive_selector", "max")
    score = current_q / scale - gap if selector == "hysteresis" else current_q
    winner = score.masked_fill(~good, -th.inf).argmax(dim=-1, keepdim=True)
    positive = th.zeros_like(legal).scatter_(-1, winner, True) & good
    # Native loss uses the reference sign and a single upper-triangular entry per pair.
    directed = positive.unsqueeze(-1) & bad.unsqueeze(-2)
    return (directed | directed.transpose(-1, -2)).triu(1), effective_k
