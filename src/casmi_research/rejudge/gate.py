"""Provenance: original.

Gate of the isomer re-judge (docs/05-isomer-rejudge-ranker.md "Notebook cell", REJUDGE-PLAN.md Task 8): which candidate takes rank 1
of a test list, and the list it makes. Standard library only. Kept apart from rejudge_features.py, whose bytes the slot-1 A100
jobs carry as copies (src/casmi_research/campaigns/module_copies.py).
"""
import math


def softmax_prob(scores, cand):
    """T=1 softmax probability of `cand` across all finite entries in `scores`, or None if unavailable."""
    val = scores.get(cand)
    if val is None or not math.isfinite(val):
        return None
    finite = [float(s) for s in scores.values() if s is not None and math.isfinite(s)]
    if not finite:
        return None
    mx = max(finite)
    denom = sum(math.exp(s - mx) for s in finite)
    return math.exp(float(val) - mx) / denom


def decide(scores, rank1, blocked, cut, kind='margin'):
    """The challenger of a list, or None. scores: {candidate: re-judge score} (NaN or None: no score); rank1: the list's rank 1;
    blocked: candidates that may never be promoted (E180X tier A); cut: margin threshold ('margin') or T=1 softmax probability
    threshold in (0, 1) ('softmax') (None: never fires). The challenger is the highest-scoring candidate other than rank1 and
    outside blocked (the first on ties, in the order of scores); it fires when margin > 0 and either margin >= cut ('margin')
    or softmax_prob(scores, best) >= cut ('softmax')."""
    if kind not in ('margin', 'softmax'):
        raise ValueError(f'unknown gate kind {kind!r}')
    if cut is None:
        return None
    if kind == 'softmax':
        cval = float(cut)
        if not math.isfinite(cval) or not (0.0 < cval < 1.0):
            raise ValueError(f'softmax cut must be finite in (0, 1), got {cut!r}')
    lead = scores.get(rank1)
    if lead is None or not math.isfinite(lead):
        return None
    best, top = None, -math.inf
    for c, s in scores.items():
        if c == rank1 or c in blocked or s is None or not math.isfinite(s):
            continue
        if s > top:
            best, top = c, s
    if best is None:
        return None
    margin = top - lead
    if margin <= 0:
        return None
    if kind == 'margin':
        return best if margin >= cut else None
    prob = softmax_prob(scores, best)
    return best if prob is not None and prob >= cval else None


def apply_promotion(lst, new, key=None, n=25):
    """The list with `new` at rank 1 and the old rank 1 at rank 2: every entry whose key equals new's is removed, the rest keep
    their order, and the list is cut at n. key: the identity of an entry (default: the string itself)."""
    key = key or (lambda s: s)
    k = key(new)
    return ([new] + [s for s in lst if key(s) != k])[:n]
