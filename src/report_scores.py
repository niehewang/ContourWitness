"""Compact pre-specified tabulation, independent of the GPU experiment."""

from pathlib import Path
import json, sys, argparse
import numpy as np

if __package__:
    from . import statistics_cw as st
    from .geometry import NAMES as CORE
else:
    import statistics_cw as st
    from geometry import NAMES as CORE
EXT = ['akh', 'sac_jc', 'abf', 'adv_tra', 'akh_pt', 'sac_fg', 'abf_pt', 'adv_tra_pt']
NAMES = CORE + ['orbit_fixed', 'orbit_image'] + EXT
DOM = ['kv', 'bra', 'fives', 'isic']
ARCH = ['resunet', 'mbfpn', 'swinfpn']
RAW = [i for i in range(len(CORE)) if i < 15 and i != 1] + [18, 19]
POL = [
    'native',
    'd2',
    'e2',
    'ft6',
    'ft6d2',
    't35',
    't65',
    'ft1',
    'd1',
    'e1',
    'd3',
    'e3',
    'blur',
    'half',
    'prune',
]
ALL = RAW + list(range(20, 28))
PRI = [1, 2, 3, 4]


def unpack(data, key):
    with np.load(data / (key + '_geometry.npz')) as a:
        assert a['names'].tolist() == CORE
        s = a['scores']
        o = a['orbit']
    n = int(4 if key.endswith('resunet') else 2)
    m = 16 if n == 4 else 6
    assert s.shape == (n, m, 15, 40, len(CORE)) and o.shape == (n, m, 15, 40, 9)
    assert np.allclose(s[..., 12], o[..., 0], rtol=0, atol=1e-12)
    assert np.isfinite(s).all() and np.isfinite(o).all()
    assert np.all((o >= 0) & (o <= 1))
    if key.startswith('imagenetv2'):
        return s, o, None, None
    with np.load(data / (key + '_comparison.npz')) as a:
        e = a['scores']
        u = a['quality']
    assert e.shape == (n, m, 8, 3, 4, 3) and u.shape == (m, 15, 80, 4)
    assert np.isfinite(u).all() and 0 <= u.min() and u[:, :, :, :2].max() <= 1.0
    for j in range(n):
        for k in range(4):
            for b in range(3):
                item = e[j, :, :, b, k, 0]
                assert np.isfinite(item).all() or np.isnan(item).all()
    return s, o, e, u


def collapse(data, b, start=0):
    s, o, e, _ = data
    assert 0 <= start and start + b <= 40
    u = s[:, :, :, start : start + b, :].mean(axis=3)
    v = o[:, :, :, start : start + b, :]
    orbit = np.stack([v.mean(axis=3).max(axis=-1), v.max(axis=-1).mean(axis=3)], axis=-1)
    ext = np.full(u.shape[:3] + (8,), np.nan)
    if e is not None and b >= 10 and start == 0:
        z = e[:, :, :, {10: 0, 20: 1, 40: 2}[b], :, :]
        ext[:, :, :8, :4] = z[..., 0]
        for j, h in enumerate((1, 2, 1, 1)):
            ext[:, :, :8, j + 4] = z[..., j, h]
    return np.concatenate((u, orbit, ext), axis=-1)


def mean(a):
    y = a[np.isfinite(a)]
    return float(y.mean()) if y.size else None


def domain_mean(a):
    summaries = [mean(v) for v in a]
    return mean(np.asarray([np.nan if v is None else v for v in summaries]))


def paired_utility(m, keep, other):
    x = st.wins(m, 8)
    y = st.wins(m, other)
    joint = keep & np.isfinite(x).all(-1) & np.isfinite(y).all(-1)

    def selected(a):
        return np.where(joint[..., None], a, np.nan)

    return dict(
        n=int(joint.sum()),
        n_pairs=int(joint.sum()) * x.shape[-1],
        n_by_domain=joint.sum((1, 2)).tolist(),
        n_roots=joint.any(2).sum(1).tolist(),
        estimate=domain_mean(selected(x)),
        reference_estimate=domain_mean(selected(y)),
        delta=domain_mean(selected(x - y)),
    )


def results(matrix, methods, policies=PRI, neg=0):
    out = {}
    for col in methods:
        w = st.wins(matrix, col, policies, neg)
        partial = [mean(d) for d in w]
        out[NAMES[col]] = dict(
            overall=mean(np.array([v if v is not None else np.nan for v in partial])),
            by_domain=partial,
            n=int(np.isfinite(w).sum()),
            by_policy=[domain_mean(w[:, :, i]) for i in range(len(policies))],
        )
    return out


def table(archives, keys):
    raw = [unpack(archives[k], k) for k in keys]
    natural_only = keys[0].startswith('imagenetv2')
    active = RAW if natural_only else ALL

    def matrix(b, s=0):
        return np.stack([collapse(d, b, s) for d in raw])

    m = matrix(10)
    info = dict(
        keys=keys,
        methods=NAMES,
        policies=POL,
        primary={},
        calibration={},
        agreements={},
        budget={},
        controls={},
    )
    for h in active:
        info['primary'][NAMES[h]] = st.compare(m, 8, h)
        if m.shape[1] == 4:
            info['calibration'][NAMES[h]] = st.calibrate(m, h, policies=PRI)
    info['matched'] = results(m, active, PRI, 'same')
    info['main'] = results(m, active)
    info['shift'] = results(m, active, [1, 2])
    info['adapt'] = results(m, active, [3, 4])
    for p in range(15):
        info['controls'][POL[p]] = results(m, active if p < 8 else RAW, [p])
    for b in [1, 4, 10, 20, 40]:
        info['budget'][str(b)] = results(matrix(b), active if b >= 10 else RAW)
        info['agreements'][str(b)] = [results(matrix(b, s), [8, 12, 18, 19, 7]) for s in range(0, 40, b)]
    if natural_only:
        info['support'] = [float(raw[0][0][:, :, i, :, -1].mean()) for i in range(15)]
        return info
    qual = np.stack([d[3] for d in raw])
    mean_dice = qual[:, :, :, :, 0].mean(-1)
    info['quality'] = [
        dict(
            mean=d.mean((0, 2)).tolist(),
            sd=d.mean(2).std(0).tolist(),
            registered=d[: m.shape[1]].mean((0, 2)).tolist(),
        )
        for d in qual
    ]
    keep = (mean_dice[:, : m.shape[1], PRI] - mean_dice[:, : m.shape[1], 0, None]) >= -0.05
    info['utility_preserved'] = dict(
        n=int(keep.sum()),
        nall=keep.size,
        count_per_domain=keep.sum((1, 2)).tolist(),
        paired={NAMES[i]: paired_utility(m, keep, i) for i in active},
    )
    info['support'] = [float(z[0][:, :, :, :, -1].mean()) for z in raw]
    ids = np.arange(m.shape[1])
    info['support_primary'] = [
        dict(
            own=z[0][ids, ids, :, :, -1].mean((0, 2)).tolist(),
            native_neg=float(z[0][:, (8 if len(ids) == 4 else 2) :, 0, :, -1].mean()),
        )
        for z in raw
    ]
    return info


def analyze(dirs, out, domains):
    where = {}
    for d in dirs:
        for path in d.glob('*_geometry.npz'):
            name = path.name.removesuffix('_geometry.npz')
            if name in where:
                raise ValueError('duplicate ' + name)
            where[name] = d
    out.mkdir(parents=True, exist_ok=True)

    def save(name, keys):
        result = table(where, keys)
        (out / (name + '.json')).write_text(
            json.dumps(result, allow_nan=False, indent=1), encoding='utf-8'
        )
        print(name, keys)
        for i in [8, 12, 18, 19, 7, 20, 21, 22, 23]:
            if NAMES[i] in result['main']:
                print(NAMES[i], result['main'][NAMES[i]]['overall'], result['main'][NAMES[i]]['n'])

    for a in ARCH:
        save(a, [d + '_' + a for d in domains])
        if 'busi_' + a in where:
            save('busi_' + a, ['busi_' + a])
    if 'imagenetv2_resunet' in where:
        save('imagenetv2', ['imagenetv2_resunet'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('dirs', type=Path, nargs='+')
    ap.add_argument('--domains', nargs='+', choices=DOM, default=DOM)
    cfg = ap.parse_args()
    analyze(cfg.dirs, cfg.out, cfg.domains)
