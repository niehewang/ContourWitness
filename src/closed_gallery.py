"""Conditional source identification on shared natural queries."""

from collections import Counter
from itertools import permutations
from math import factorial, lcm

import numpy as np


def relative(a):
    """Average the per-query leave-one-enrollment-out margin.

    Input [registered,candidate,policy,10]. Retain every candidate and policy.
    Additional source templates are required, but no new candidate responses.
    """
    a = np.asarray(a)
    if a.ndim != 4 or a.shape[0] < 2 or min(a.shape) < 1 or a.shape[-1] != 10:
        raise ValueError("Expected [registered>=2,candidate,policy,10]")
    if a.dtype.kind not in "fiu":
        raise TypeError("Expected real similarities")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Expected complete similarities in [0,1]")
    out = np.empty(a.shape[:-1], dtype=np.float64)
    for i, own in enumerate(a):
        rivals = np.delete(a, i, axis=0)
        # Multiply both terms by R-1. Sum the deficits before division to
        # avoid cancellation in 2 - own - mean(rivals) near perfect agreement.
        num = (own - rivals).sum(axis=0)
        den = ((1.0 - own) + (1.0 - rivals)).sum(axis=0)
        margin = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
        out[i] = margin.mean(axis=-1)
    return out


def identification(m):
    """Tie-shared top-1 and exact assignment tail for the fixed four policies.

    m is float64 [domain, registered, candidate, policy]. The first R
    candidates are descendants of the corresponding enrolled sources. Each
    assignment maps all four policies together within a domain. Independent
    domain assignments give a conditional reference, not a patient-level test.
    """
    if not isinstance(m, np.ndarray) or m.dtype != np.float64 or m.ndim != 4:
        raise TypeError("Expected float64 [domain,registered,candidate,policy]")
    d, r, c, p = m.shape
    if not d or r not in (2, 4) or c < r or p < 5:
        raise ValueError("Expected two or four sources, their descendants and policies 1..4")
    scores = m[:, :, :r, 1:5]
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete closed gallery")
    winners = scores == scores.max(axis=1, keepdims=True)
    multiplicity = winners.sum(axis=1, keepdims=True)
    # Integer counts make the >= tail exact even with three-way ties.
    scale = lcm(*range(1, r + 1))
    credit = winners * (scale // multiplicity)
    ids = np.arange(r)
    own = credit[:, ids, ids, :]
    observed = int(own.sum())

    # Enumerate every within-domain assignment, then the complete Cartesian
    # product by convolving integer histograms, preserving all multiplicities.
    counts = Counter({0: 1})
    for block in credit.sum(axis=-1):
        local = Counter(int(block[list(perm), ids].sum()) for perm in permutations(range(r)))
        combined = Counter()
        for previous, weight in counts.items():
            for score, n in local.items():
                combined[previous + score] += weight * n
        counts = combined
    total = sum(counts.values())
    tail = sum(n for score, n in counts.items() if score >= observed)
    if total != factorial(r) ** d or observed not in counts:
        raise ArithmeticError("Incomplete assignment distribution")
    return dict(
        top1=observed / (scale * d * r * 4),
        by_domain=(own.sum(axis=(1, 2)) / (scale * r * 4)).tolist(),
        by_policy=(own.sum(axis=(0, 1)) / (scale * d * r)).tolist(),
        chance=1 / r,
        n_permutations=total,
        p_random_assignment=tail / total,
        n_at_least=tail,
        n_decisions=d * r * 4,
        n_tied=int((multiplicity > 1).sum()),
    )
