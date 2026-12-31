"""Fixed-domain, two-way root-cluster inference for the crossed design.

Input axes: domain, registered root, candidate root, policy, method.
Larger scores indicate more agreement. No data access or threshold fitting.
"""

from __future__ import annotations

import numpy as np


MAIN_POLICIES = (1, 2, 3, 4)
BOOT_SEED = 20261231


def _integer(value, name, lower=0, upper=None):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < lower
        or (upper is not None and value >= upper)
    ):
        raise ValueError(f"Invalid {name}: {value!r}")
    return int(value)


def _index(scores, method, policies, negative):
    if not isinstance(scores, np.ndarray) or scores.dtype != np.float64 or scores.ndim != 5:
        raise TypeError("Expected float64 scores[domain,registered,candidate,policy,method]")
    d, r, c, p, m = scores.shape
    if not d or (r, c) not in ((4, 16), (2, 6)):
        raise ValueError("Expected at least one domain and (R,C) of (4,16) or (2,6)")
    method = _integer(method, "method", upper=m)
    if isinstance(policies, (int, np.integer)):
        policies = (policies,)
    ids = tuple(_integer(i, "policy", upper=p) for i in policies)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Supply one or more distinct policies")
    if negative != "same":
        negative = _integer(negative, "negative policy", upper=p)
    return method, ids, negative


def _select(scores, method, policies, negative, calibration=False):
    """Only inspect the entries used by this estimand, never unused opponents."""
    table = scores[..., method]
    _, r, c, _ = table.shape
    start = 8 if c == 16 else 2
    if calibration and start == r:
        raise ValueError("No held-out calibration roots in the six-root FPN design")
    owners = np.arange(r)
    positive = np.take(table[:, owners, owners, :], policies, axis=-1)
    neg_ids = policies if negative == "same" else (negative,)
    opponent = np.take(table[:, :, start:, :], neg_ids, axis=-1).swapaxes(2, 3)
    cal = table[:, :, r:start, 0] if calibration else None
    pieces = [positive, opponent.reshape(*positive.shape[:2], -1)]
    if calibration:
        pieces.append(cal)
    required = np.concatenate(pieces, axis=2)
    valid = np.isfinite(required).all(2)
    missing = np.isnan(required).all(2)
    if not (valid | missing).all():
        raise ValueError("Partial missingness or infinity in a required registration row")
    return positive, opponent, valid, cal


def wins(scores, method=0, policies=MAIN_POLICIES, negative=0):
    """Return float64 [D,R,K,T] with 1 for wins, .5 for exact ties, NaN if absent."""
    args = _index(scores, method, policies, negative)
    own, other, valid, _ = _select(scores, *args)
    pos = own[..., None]
    result = (pos > other).astype(np.float64) + 0.5 * (pos == other)
    result[~valid] = np.nan
    return result


def _intervals(point, samples):
    fields = {}
    for j, (estimate, interval) in enumerate(
        (("estimate", "ci"), ("reference_estimate", "reference_ci"), ("delta", "delta_ci"))
    ):
        if point is None or j >= len(point):
            fields[estimate] = fields[interval] = None
        else:
            fields[estimate] = float(point[j])
            fields[interval] = np.quantile(samples[:, j], [0.025, 0.975]).tolist()
    return fields


def _coverage(mask, k, t):
    n = int(mask.sum())
    active = int(mask.any(axis=1).sum())
    return dict(
        complete=bool(mask.all()),
        valid=bool(n),
        n_domains=active,
        n_domains_total=len(mask),
        n_registered=n,
        n_registered_total=int(mask.size),
        n_opponents=active * t,
        n_opponents_total=len(mask) * t,
        n_pairs=n * k * t,
        n_pairs_total=int(mask.size) * k * t,
        coverage=n / mask.size,
    )


def _bootstrap(table, d, seed, n_boot):
    """Sample roots independently on each axis, then take their Cartesian product."""
    n, t, _ = table.shape
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, d])))
    owners = rng.integers(n, size=(n_boot, n))
    opponents = rng.integers(t, size=(n_boot, t))
    # A single opponent draw applies to every sampled owner and every method.
    return table[owners[:, :, None], opponents[:, None, :]].mean((1, 2))


def compare(
    scores, method=0, reference=None, policies=MAIN_POLICIES, negative=0, *, seed=BOOT_SEED, n_boot=2000
):
    """Estimate wins and optional paired difference on the *same* available roots.

    Each observed domain contributes equal weight. Missing domains and roots are
    explicit in the coverage fields. All results are JSON-compatible.
    """
    method, ids, negative = _index(scores, method, policies, negative)
    seed = _integer(seed, "bootstrap seed")
    n_boot = _integer(n_boot, "bootstrap count", lower=1)
    a = wins(scores, method, ids, negative)
    d_count, _, k, t = a.shape
    valid_a = np.isfinite(a[:, :, 0, 0])
    valid_b = None
    keep = valid_a.copy()
    if reference is not None:
        reference = _integer(reference, "reference", upper=scores.shape[-1])
        b = wins(scores, reference, ids, negative)
        valid_b = np.isfinite(b[:, :, 0, 0])
        keep &= valid_b
    fields = _coverage(keep, k, t)
    fields.update(
        method=method,
        reference=reference,
        policies=list(ids),
        negative=negative,
        seed=seed,
        n_boot=n_boot,
        n_registered_method=int(valid_a.sum()),
        n_registered_reference=None if valid_b is None else int(valid_b.sum()),
    )
    per_domain, points, repeats = [], [], []
    for d in range(d_count):
        rows = np.flatnonzero(keep[d])
        entry = dict(
            domain=d,
            registered=rows.tolist(),
            n_registered=len(rows),
            n_pairs=len(rows) * k * t,
            registered_method=np.flatnonzero(valid_a[d]).tolist(),
            registered_reference=None if valid_b is None else np.flatnonzero(valid_b[d]).tolist(),
        )
        if not len(rows):
            entry.update(_intervals(None, None))
        else:
            wa = a[d, rows]
            cols = [wa]
            if reference is not None:
                wb = b[d, rows]
                cols.extend((wb, wa - wb))
            # Policies are fixed within a root pair. Never resample policies or images.
            table = np.stack(cols, axis=-1).mean(axis=1)
            point = table.mean((0, 1))
            samples = _bootstrap(table, d, seed, n_boot)
            entry.update(_intervals(point, samples))
            points.append(point)
            repeats.append(samples)
        per_domain.append(entry)
    if points:
        fields.update(_intervals(np.mean(points, axis=0), np.mean(repeats, axis=0)))
    else:
        fields.update(_intervals(None, None))
    fields["per_domain"] = per_domain
    return fields


def _nullable(array, ok):
    expanded = ok.reshape(ok.shape + (1,) * (array.ndim - ok.ndim))
    return np.where(expanded, array, None).tolist()


def _rates(pos, neg, ids, neg_ids):
    """Compute rates over the first dimension (roots or equally weighted domains)."""
    if not len(pos):
        return dict(
            tpr=None,
            fpr=None,
            tpr_by_policy={str(i): None for i in ids},
            fpr_by_policy={str(i): None for i in neg_ids},
        )
    tpr = pos.mean(axis=0)
    fpr = neg.mean(axis=0)
    return dict(
        tpr=float(tpr.mean()),
        fpr=float(fpr.mean()),
        tpr_by_policy={str(i): float(x) for i, x in zip(ids, tpr)},
        fpr_by_policy={str(i): float(x) for i, x in zip(neg_ids, fpr)},
    )


def calibrate(scores, method=0, policies=MAIN_POLICIES, negative=0):
    """Strict decisions above the maximum of roots 4:8 under native policy 0.

    Test opponents are roots 8:16. A fixed negative policy is counted once,
    independently of the positive policy count. Missing roots are null in JSON.
    """
    method, ids, negative = _index(scores, method, policies, negative)
    own, other, valid, cal = _select(scores, method, ids, negative, calibration=True)
    neg_ids = ids if negative == "same" else (negative,)
    threshold = cal.max(axis=-1)
    pos = own > threshold[..., None]
    neg = other > threshold[..., None, None]
    out = _coverage(valid, len(ids), other.shape[-1])
    # Pair counts are ranking denominators, not threshold-decision denominators.
    del out["n_pairs"], out["n_pairs_total"]
    out.update(
        method=method,
        policies=list(ids),
        negative=negative,
        negative_policies=list(neg_ids),
        calibration_ids=[4, 5, 6, 7],
        opponent_ids=list(range(8, 16)),
        n_calibration_roots=out["n_domains"] * 4,
        thresholds=_nullable(threshold, valid),
        accepted_positive=_nullable(pos, valid),
        accepted_negative=_nullable(neg, valid),
        n_positive_decisions=int(pos[valid].size),
        n_negative_decisions=int(neg[valid].size),
        true_positives=int(pos[valid].sum()),
        false_positives=int(neg[valid].sum()),
    )
    per_domain, domain_pos, domain_neg = [], [], []
    for d, mask in enumerate(valid):
        pd, nd = pos[d, mask], neg[d, mask]
        neg_fraction = nd.mean(axis=-1)
        entry = dict(
            domain=d,
            registered=np.flatnonzero(mask).tolist(),
            n_registered=int(mask.sum()),
            n_positive_decisions=int(pd.size),
            n_negative_decisions=int(nd.size),
            true_positives=int(pd.sum()),
            false_positives=int(nd.sum()),
        )
        entry.update(_rates(pd, neg_fraction, ids, neg_ids))
        if mask.any():
            domain_pos.append(pd.mean(axis=0))
            domain_neg.append(neg_fraction.mean(axis=0))
        per_domain.append(entry)
    out.update(_rates(np.asarray(domain_pos), np.asarray(domain_neg), ids, neg_ids))
    out["per_domain"] = per_domain
    return out
