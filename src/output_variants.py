"""Binary postprocessing study for stored hard responses."""

import numpy as np
import scipy.ndimage as ndi
import geometry as geo, orbit
from quotient import op, infer, field_source, field_candidate

OPS = ['component', 'close', 'square', 'horizontal', 'block', 'dilate_block']
NAMES = [
    'dice',
    'center',
    'peak',
    'cw',
    'orbit_fixed',
    'orbit_image',
    'qdice',
    'qcw',
    'akh',
    'sac_jc',
    'abf',
    'adv_tra',
]


def raster(x):
    h, w = x.shape
    assert h % 2 + w % 2 == 0
    y = x.reshape(h // 2, 2, w // 2, 2).sum((1, 3)) >= 2
    return y.repeat(2, axis=0).repeat(2, axis=1)


def process_single(x):
    c, n = ndi.label(x, np.ones((3, 3), bool))
    keep = np.bincount(c.ravel()) >= 32
    keep[0] = False
    return np.stack(
        (
            keep[c],
            op(op(x, 1), -1),
            ndi.maximum_filter(x, size=(3, 3), mode='nearest'),
            ndi.maximum_filter(x, size=(1, 5), mode='nearest'),
            raster(x),
            raster(op(x, 2)),
        )
    )


def process(pair):
    return np.concatenate([pair[:1]] + [process_single(x) for x in pair], axis=0)


def quality(m, y):
    def ratio(a, b):
        return float(a / b) if b else 1.0

    u = m & ~op(m, -1)
    v = y & ~op(y, -1)
    p = ratio(np.sum(u & op(v, 2)), np.sum(u))
    r = ratio(np.sum(v & op(u, 2)), np.sum(v))
    return [ratio(2 * np.sum(m & y), np.sum(m) + np.sum(y)), 2 * p * r / max(p + r, 1e-12)]


def decode(bits):
    return np.unpackbits(bits, axis=-1, bitorder='little').view(bool)


def test_case(item):
    x, y = item
    return np.stack([quality(v, y) for v in process(decode(x))])


def natural(item):
    src, pairs = item
    seq = np.stack([process(pair) for pair in decode(pairs)], axis=1)
    n = len(src)
    q = len(pairs)
    signs = np.array([infer(x) for x in seq])
    out = np.empty((n, len(seq), q, 7))
    # a single radius set is shared across the 10 images for each owner-candidate pair
    base = decode(src)
    orb = np.stack([decode(orbit.stack(row)) for row in src])
    all_dice = np.empty((n, len(seq), q, 9))
    for i in range(q):
        x = base[:, i]
        owner = [geo.build_field(s) for s in x]
        pre = orb[:, :, i]
        size = pre.sum((-1, -2))
        canon = {}
        for p, y in enumerate(seq[:, i]):
            k = int(signs[p])
            b = geo.build_field(y)
            c = field_candidate(y, k) if k else b
            denom = size + int(y.sum())
            overlap = (pre & y).sum((-2, -1))
            all_dice[:, p, i] = np.divide(
                2 * overlap, denom, out=np.ones_like(denom, dtype=float), where=denom > 0
            )
            for j in range(n):
                ordinary = geo.from_fields(owner[j], b)
                if k:
                    if (j, k) not in canon:
                        canon[j, k] = field_source(x[j], k)
                    adjusted = geo.from_fields(canon[j, k], c)
                else:
                    adjusted = ordinary
                out[j, p, i] = [*ordinary[[12, 2, 7, 8]], adjusted[12], adjusted[8], adjusted[17]]
    assert np.array_equal(out[..., 0], all_dice[..., 0])
    w = out.mean(2)
    return (
        np.concatenate(
            [
                w[:, :, :4],
                all_dice.mean(2).max(-1, keepdims=True),
                all_dice.max(3).mean(2, keepdims=True),
                w[:, :, 4:6],
            ],
            axis=-1,
        ),
        signs,
        w[:, :, 6],
    )


def external_task(item):
    from stress_ext import get, score

    owner, meth, index = item
    org = get(BANK, owner, meth, index, 0)
    aft = get(BANK, owner, meth, index, 3)
    seq = np.stack([process(z) for z in np.stack((org, aft), axis=1)], axis=1)
    vals = [score(BANK, owner, meth, y) for y in seq]
    return owner, meth, index, vals


def toy():
    z = np.zeros((32, 32), bool)
    z[8:16, 8:16] = 1
    z[2, 1] = 1
    z[10, 11] = 0
    a, b, c, d, e, f = process_single(z)
    assert a.sum() == 63 and b[10, 11] and b[2, 1] and c[7, 7] and not d[7, 7]
    assert e.sum() == 64 and d[2, 3] and not d[2, 4] and f.sum() > e.sum()
    assert quality(z, z) == [1.0, 1.0] and quality(z & False, z) == [0.0, 0.0]
    src = np.stack([np.repeat(z[None], 10, axis=0), np.repeat((~z)[None], 10, axis=0)])
    pack = lambda m: np.packbits(m, axis=-1, bitorder='little')
    mat, k, valid = natural((pack(src), pack(src.transpose(1, 0, 2, 3))))
    assert mat.shape == (2, 13, 8) and mat[0, 0, 0] == 1 and mat[1, 0, 0] == 0
    assert mat[0, 7, 0] == 0 and mat[1, 7, 0] < 1
    assert np.allclose(mat[0, 3, 0], quality(z, c)[0])
    return True


if __name__ == '__main__':
    print(toy())
