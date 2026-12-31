"""Candidate-only morphological feasibility, then score canonical representatives."""

import numpy as np
from scipy import ndimage
from functools import lru_cache
import geometry as geo


@lru_cache(None)
def disk(r):
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    a = x * x + y * y <= r * r
    a.flags.writeable = False
    return a


def op(x, sign):
    assert x.ndim == 2 and x.dtype == bool
    if sign == 0:
        return x
    f = ndimage.maximum_filter if sign > 0 else ndimage.minimum_filter
    return f(x, footprint=disk(abs(sign)), mode='nearest')


def feasible(c, sign):
    return np.array_equal(op(op(c, -sign), sign), c)


def infer(arr):
    """Masks from a single candidate under a single unknown common policy."""
    assert arr.ndim == 3 and arr.dtype == bool
    if all(a.all() or not a.any() for a in arr):
        return 0
    for r in (4, 3, 2, 1):
        possible = [k for k in (r, -r) if all(feasible(a, k) for a in arr)]
        if possible:
            return possible[0] if len(possible) == 1 else 0
    return 0


def field_source(x, k):
    return geo.build_field(op(op(x, k), -k))


def field_candidate(c, k):
    return geo.build_field(op(c, -k))


def probe(payload):
    packed, original, n = payload
    bits = np.unpackbits(packed, axis=-1, bitorder='little').view(bool)
    assert bits.ndim == 5
    assert bits.shape[2] == 10 and bits.shape[1] == 15
    kmap = np.array([[infer(seq) for seq in root] for root in bits], dtype=np.int8)
    for row in bits:
        for p, r in [(1, 2), (2, -2), (4, 2), (8, 1), (9, -1), (10, 3), (11, -3)]:
            for a in row[p]:
                assert feasible(a, r)
    out = original[..., [8, 12, 7, 17]].copy()
    for q in range(10):
        fields = {}
        for i, p in zip(*np.nonzero(kmap)):
            k = int(kmap[i, p])
            tgt = field_candidate(bits[i, p, q], k)
            for j in range(n):
                if (j, k) not in fields:
                    fields[j, k] = field_source(bits[j, 0, q], k)
                ret = geo.from_fields(fields[j, k], tgt)
                out[j, i, p, q] = ret[[8, 12, 7, 17]]
                if (
                    p in (1, 2, 8, 9, 10, 11)
                    and j == i
                    and k == {1: 2, 2: -2, 8: 1, 9: -1, 10: 3, 11: -3}[p]
                ):
                    assert out[j, i, p, q, 1] == 1
    assert np.all((out >= 0) & (out <= 1.00001))
    return out, kmap


def worker(rec):
    """Parallelize by candidate root, share the unchanged source bank by position."""
    root, src, values = rec
    m = np.unpackbits(root, axis=-1, bitorder='little').view(bool)
    xs = np.unpackbits(src, axis=-1, bitorder='little').view(bool)
    assert m.shape[:2] == (15, 10) and xs.shape[1] == 10
    signs = np.array([infer(s) for s in m], dtype=np.int8)
    for p, r in [(1, 2), (2, -2), (4, 2), (8, 1), (9, -1), (10, 3), (11, -3)]:
        assert all(feasible(c, r) for c in m[p])
    out = values[..., [8, 12, 7, 17]].copy()
    for q in range(10):
        fields = {}
        for p in np.flatnonzero(signs):
            k = int(signs[p])
            tgt = field_candidate(m[p, q], k)
            for j in range(len(xs)):
                if (j, k) not in fields:
                    fields[j, k] = field_source(xs[j, q], k)
                ret = geo.from_fields(fields[j, k], tgt)
                out[j, p, q] = ret[[8, 12, 7, 17]]
    assert np.all((out >= 0) & (out <= 1.00001))
    return out, signs


def checks():
    # All pairs of subsets of a 2 x 3 rectangular image test finite adjunction.
    a = ((np.arange(64)[:, None] >> np.arange(6)) % 2).astype(bool).reshape(64, 2, 3)
    for r in range(1, 5):
        d = np.stack([op(x, r) for x in a])
        e = np.stack([op(x, -r) for x in a])
        assert np.array_equal(
            (d[:, None] <= a[None]).all((-2, -1)), (a[:, None] <= e[None]).all((-2, -1))
        )
        assert all(feasible(c, r) for c in d) and all(feasible(c, -r) for c in e)
        y = np.zeros((21, 24), bool)
        y[10, 12] = True
        demo = op(y, r)[None]
        # A convex digital disk is compatible with closure by larger disks.
        assert infer(demo) == (-4 if r < 4 else 0)
        x = np.random.default_rng(0).uniform(size=(10, 32, 32)) > 0.97
        z = np.stack([op(i, r) for i in x])
        assert infer(z) == r and infer(~z) == -r
    assert infer(a[[0, 63]]) == 0
    assert infer(np.indices((20, 20)).sum(0)[None] % 2 == 0) == 0
    rng = np.random.default_rng(123)
    x = rng.uniform(size=(2, 10, 24, 24)) > 0.94
    m = np.stack([x] * 15, axis=1)
    for p, k in [(1, 2), (2, -2), (4, 2), (8, 1), (9, -1), (10, 3), (11, -3)]:
        for j in range(2):
            for q in range(10):
                m[j, p, q] = op(m[j, 0, q], k)
    bits = np.packbits(m, axis=-1, bitorder='little')
    orig = np.zeros((2, 2, 15, 10, 18))
    literal, signs = probe((bits, orig, 2))
    for i in range(2):
        res, sg = worker((bits[i], bits[:, 0], orig[:, i]))
        assert np.array_equal(res, literal[:, i]) and np.array_equal(sg, signs[i])
    return True


if __name__ == '__main__':
    print('quotient controls', checks())
