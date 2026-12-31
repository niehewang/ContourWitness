"""Natural-input control. Optimize plain Dice over source disk morphology."""

from time import perf_counter
import numpy as np
from scipy import ndimage


def stack(source):
    x = np.unpackbits(source, axis=-1, bitorder='little').view(np.bool_)
    variants = [x]
    for r in range(1, 5):
        y, z = np.ogrid[-r : r + 1, -r : r + 1]
        disk = z * z + y * y <= r * r
        variants.extend(
            [
                ndimage.maximum_filter(x, footprint=disk[None], mode='nearest'),
                ndimage.minimum_filter(x, footprint=disk[None], mode='nearest'),
            ]
        )
    return np.packbits(np.stack(variants), axis=-1, bitorder='little')


def score(bits, n_owners):
    assert bits.ndim == 5 and bits.shape[2] == 40 and bits.dtype == np.uint8
    # The outer choice of source margin is over signed Euclidean disk radii.
    arity, pol, qn, side, w = bits.shape
    count = getattr(np, 'bitwise_count', None)
    if count is None:
        lookup = (
            np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)
        )

        def count(a):
            return lookup[a]

    out = np.empty((n_owners, arity, pol, qn, 9), dtype=np.float64)
    timing = []
    for i in range(n_owners):
        t0 = perf_counter()
        src = stack(bits[i, 0])
        t1 = perf_counter()
        areas = count(src).sum((-2, -1), dtype=np.int64)
        for q in range(qn):
            target = bits[:, :, q]
            denom = count(target).sum((-2, -1), dtype=np.int64)[..., None] + areas[:, q]
            for j in range(9):
                val = count(src[j, q] & target).sum((-2, -1), dtype=np.int64)
                total = denom[:, :, j]
                out[i, :, :, q, j] = np.divide(
                    2 * val, total, out=np.ones_like(val, dtype=float), where=total != 0
                )
        timing.append((t1 - t0, perf_counter() - t1))
    return out, np.asarray(timing)


def controls():
    # Independently specified target d2 with a disk of radius 2.
    z = np.zeros((2, 1, 40, 16, 16), bool)
    z[0, 0, 0, 6, 8] = True
    a, b = np.ogrid[:16, :16]
    z[1, 0, 0] = (a - 6) ** 2 + (b - 8) ** 2 <= 4
    v, t = score(np.packbits(z, axis=-1, bitorder='little'), 1)
    assert v[0, 1, 0, 0].argmax() == 3 and v[0, 1, 0, 0, 3] == 1
    assert v[0, 1, 0, 0, 0] == 2 / 14 and np.all(v[:, :, :, 1:] == 1)
    assert np.all((v >= 0) & (v <= 1))


if __name__ == '__main__':
    controls()
