"""Secondary comparisons and gallery identification."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os, sys, time, traceback, json, shutil, hashlib
import numpy as np
import quotient as qr, geometry as g
import report_scores as a, statistics_cw as st
import closed_gallery as cg
import swap

O = Path(__file__).resolve().parent
start = time.time()


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    p.write_text(json.dumps(value, allow_nan=False))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def status(state, **info):
    print(state, info, flush=True)


def guard():
    if shutil.disk_usage(O).free < 128 * 2**20:
        raise OSError("Insufficient space for score arrays")


NAMES = a.NAMES + ['qcw', 'qdice', 'qpeak', 'relcw', 'reldice', 'relqcw', 'relqdice']
MAIN = [8, 12, 7, 2, 18, 19, 20, 21, 22, 23, 28, 29, 30, 31, 32, 33, 34]


def run_block(d, key, pool):
    meta = read(d / 'inventory.json')
    for suffix in ('_natural.npz', '_geometry.npz', '_comparison.npz'):
        name = key + suffix
        assert sha(d / name) == meta[name]['sha']
    bits = np.load(d / (key + '_natural.npz'))['hard'][:, :, :10].copy()
    raw = a.unpack(d, key)
    core = raw[0][:, :, :, :10]
    n = core.shape[0]
    assert n in (4, 2)
    base = a.collapse(raw, 10)
    assert len(a.NAMES) == 28 and a.NAMES[8] == 'coherent_peak'
    t = time.perf_counter()
    tasks = [(x, bits[:n, 0], core[:, k]) for k, x in enumerate(bits)]
    ret = list(pool.map(qr.worker, tasks))
    seconds = time.perf_counter() - t
    scores = np.stack([r[0] for r in ret], axis=1)
    choice = np.stack([r[1] for r in ret])
    assert scores.shape == core.shape[:-1] + (4,)
    for i in range(len(bits)):
        for p, r in [(1, 2), (2, -2), (8, 1), (9, -1), (10, 3), (11, -3)]:
            if choice[i, p] == r and i < n:
                assert (scores[i, i, p, :, 1] == 1).all()
        for p in range(15):
            if choice[i, p] == 0:
                assert np.array_equal(scores[:, i, p], core[:, i, p][:, :, [8, 12, 7, 17]])
    timing = []
    for p in range(15):
        t = time.perf_counter()
        mask = np.unpackbits(bits[0, p], axis=-1, bitorder='little').view(bool)
        src = np.unpackbits(bits[0, 0], axis=-1, bitorder='little').view(bool)
        r = qr.infer(mask)
        vals = np.stack(
            [
                g.from_fields(qr.field_source(x, r), qr.field_candidate(y, r))[[8, 12, 7, 17]]
                for x, y in zip(src, mask)
            ]
        )
        timing.append(time.perf_counter() - t)
        assert np.allclose(vals, scores[0, 0, p], rtol=2e-5, atol=2e-5)
    relative = np.stack(
        [cg.relative(v) for v in (core[..., 8], core[..., 12], scores[..., 0], scores[..., 1])], axis=-1
    )
    m = np.concatenate([base, scores[..., :3].mean(axis=3), relative], axis=-1)
    assert m.shape[-1] == len(NAMES)
    np.savez_compressed(O / (key + '_scores.npz'), choice=choice, scores=scores, table=m)
    hist = np.stack([np.bincount(t + 4, minlength=9) for t in choice.T])
    return m, dict(
        seconds=seconds,
        serial_10=timing,
        operator=hist.tolist(),
        names=a.POL,
        n_templates=n,
        n_models=len(bits),
        support=scores[..., 3].mean((0, 1, 3)).tolist(),
        top1={
            NAMES[h]: cg.identification(m[None, ..., h])['top1'] for h in MAIN if h not in range(20, 24)
        },
        wins={
            NAMES[h]: np.nanmean(
                st.wins(m[None], h, list(range(15)) if h not in range(20, 24) else list(range(8))),
                axis=(0, 1, 3),
            ).tolist()
            for h in MAIN
            if np.isfinite(m[:, :, :, h]).any()
        },
    )


def comparison(m):
    res = {}
    for h in MAIN:
        name = NAMES[h]
        rec = {}
        if h not in range(20, 24):
            rec['gallery'] = cg.identification(m[..., h])
        for label, pol, neg in [
            ('main', [1, 2, 3, 4], 0),
            ('shift', [1, 2], 0),
            ('adapt', [3, 4], 0),
            ('matched', [1, 2, 3, 4], 'same'),
        ]:
            w = st.wins(m, h, pol, neg)
            rec[label] = a.domain_mean(w) if np.isfinite(w).any() else None
            if h < 31:
                rec[label + '_contrast'] = st.compare(m, 28, h, pol, negative=neg)
        if m.shape[1] == 4:
            r = st.calibrate(m, h)
            rec['calibration'] = {
                k: r[k]
                for k in [
                    'n_positive_decisions',
                    'n_negative_decisions',
                    'true_positives',
                    'false_positives',
                    'fpr',
                    'tpr',
                    'tpr_by_policy',
                ]
            }
        res[name] = rec
    return res


def main():
    import argparse

    global O
    parser = argparse.ArgumentParser(description="Paired mask comparisons and readout crossover")
    parser.add_argument("responses", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    O = args.out
    O.mkdir(parents=True, exist_ok=False)
    assert qr.checks()
    locations = {b["key"]: args.responses for b in read(args.responses / "completed_sets.json")}
    required = {x + "_" + y for x in a.DOM + ["busi"] for y in a.ARCH}
    if set(locations) != required:
        raise ValueError(f"Expected all cohorts and architectures. Missing {required - set(locations)}")
    a.analyze([args.responses], O / "primary", a.DOM)
    arrays = {}
    summary = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, d in locations.items():
            guard()
            status('SCORING', domain=key)
            arrays[key], summary[key] = run_block(d, key, pool)
            save(O / 'blocks.json', summary)
        swap.analyze(locations, O, pool, guard, status)
    data = {}
    for arch in a.ARCH:
        guard()
        status('REPORT', architecture=arch)
        allsets = np.stack([arrays[domain + '_' + arch] for domain in a.DOM])
        data[arch] = {
            'new': comparison(allsets[2:]),
            'old': comparison(allsets[:2]),
            'pooled': comparison(allsets),
        }
    save(O / 'secondary.json', data)
    guard()
    save(O / "inventory.json", {p.name: {"sha": sha(p)} for p in O.glob("*.npz")})


if __name__ == "__main__":
    main()
