"""New policy stress test. Read only previously registered binary outputs."""

import sys, os, json, hashlib, time, shutil, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
import statistics_cw as st, report_scores as orig
import output_variants as v
from output_variants import NAMES, OPS
import stress_ext as ext

O = Path(__file__).resolve().parent
started = time.time()


def read(p):
    return json.loads(p.read_text())


def save(p, z):
    p.write_text(json.dumps(z, allow_nan=False))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def status(state, **info):
    print(state, info, flush=True)


def guard():
    if shutil.disk_usage(O).free < 128 * 2**20:
        raise OSError("Insufficient space for score arrays")


def work(pool, fn, arr):
    ans = []
    for i, r in enumerate(pool.imap(fn, arr, chunksize=2)):
        if i % 32 == 0:
            guard()
        ans.append(r)
    return ans


def run(d, domain):
    key = domain + '_resunet'
    status('INPUT', cohort=domain)
    digest = read(d / 'inventory.json')
    f = d / (key + '_natural.npz')
    assert sha(f) == digest[f.name]['sha']
    bits = np.load(f)['hard']
    assert bits.shape[0:2] == (16, 15) and bits.shape[2] >= 120
    reserve = d / (domain + "_reserved.npz")
    assert sha(reserve) == digest[reserve.name]["sha"]
    truth = np.load(reserve)['y'][80:]
    assert truth.shape[0] == 80
    core = orig.unpack(d, key)
    m0 = orig.collapse(core, 10)
    p = comparisons / (key + '_scores.npz')
    assert sha(p) == read(p.parent / 'inventory.json')[p.name]['sha']
    secondary = np.load(p)['table']
    assert np.allclose(m0, secondary[..., :28], rtol=0, atol=1e-12, equal_nan=True)
    sel = secondary[..., [12, 2, 7, 8, 18, 19, 29, 28, 20, 21, 22, 23]]
    v.BANK = ext.load(d, key)
    stats = ext.test(v.BANK)
    assert bool(np.all(v.BANK.valid)) and set(range(4)) | set(range(8, 16)) <= set(v.BANK.indices)
    status('SCORING', cohort=domain)
    matrix = np.zeros((4, 16, 13, 12))
    with mp.get_context('fork').Pool(workers) as pool:
        src = bits[:4, 0, :10]
        r = work(pool, v.natural, [(src, bits[j, [0, 3], :10].swapaxes(0, 1)) for j in range(16)])
        matrix[..., :8] = np.stack([z[0] for z in r], axis=1)
        radius = np.stack([z[1] for z in r])
        support = np.stack([z[2] for z in r], axis=1)
        verify = np.max(abs(matrix[:, :, 0, :8] - sel[:, :, 0, :8]))
        assert verify < 2e-5, verify
        status('EXTERNAL', cohort=domain)
        matrix[:, :, :, 8:] = np.nan
        for i, k, j, x in work(
            pool,
            v.external_task,
            [(i, k, j) for i in range(4) for k in range(4) for j in list(range(4)) + list(range(8, 16))],
        ):
            matrix[i, j, :, 8 + k] = x
        status('QUALITY', cohort=domain)
        qual = work(
            pool, v.test_case, [(bits[j, [0, 3], q + 40], truth[q]) for j in range(4) for q in range(80)]
        )
        qual = np.stack(qual).reshape(4, 80, 13, 2).transpose(0, 2, 1, 3)
        assert np.allclose(qual[:, 0], core[3][:4, 0, :, :2], rtol=0, atol=1.0e-12)
    del v.BANK
    for i in [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15]:
        assert np.maximum(abs(sel[:, i, 0] - matrix[:, i, 0]), 0).max() < 2e-5
        assert np.isfinite(matrix[:, i]).all()
    assert np.isfinite(qual).all()
    np.savez_compressed(
        O / (key + '_scores.npz'), scores=matrix, utilities=qual, signs=radius, support=support
    )
    return (
        matrix,
        qual,
        sel,
        core[3][:4, :, :, :2],
        dict(
            external_test=stats,
            natural_check=float(verify),
            hist=[np.bincount(u + 4, minlength=9).tolist() for u in radius.T],
            valid=support.mean(axis=(0, 1)).tolist(),
        ),
    )


def paired(m, q, policies):
    keep = q[..., 0][:, :, policies].mean(-1) >= q[:, :, 0, :, 0].mean(-1)[..., None] - 0.05
    res = {}
    for h, name in enumerate(NAMES):
        w = st.wins(m, h, policies)
        assert np.isfinite(w).all()
        z = [float(x[s].mean()) if s.any() else None for x, s in zip(w, keep)]
        res[name] = dict(
            overall=float(w.mean()),
            by_domain=w.mean(axis=(1, 2, 3)).tolist(),
            by_policy=w.mean(axis=(0, 1, 3)).tolist(),
            retained=orig.mean(np.array([np.nan if v is None else v for v in z])),
            retained_domain=z,
            n=int(w.size),
            retained_n=int(w[keep].size),
        )
    return dict(eligible=keep.sum((1, 2)).tolist(), summary=res)


def summarize(m, q, sel, quality):
    same = m.copy()
    same[:, :, 8:, 7:] = m[:, :, 8:, 1:7]
    policy = list(range(1, 13))
    report = dict(
        utility=q.mean((1, 3)).tolist(),
        domains=orig.DOM,
        names=NAMES,
        policies=OPS,
        prior=paired(sel, quality, [1, 2, 3, 4]),
    )
    for name, pol in [('all', policy), ('base', policy[:6]), ('ft', policy[6:])]:
        group = paired(m, q, pol)
        group['same'] = {
            k: st.wins(same, i, pol, negative='same').mean((0, 1, 3)).tolist()
            for i, k in enumerate(NAMES)
        }
        group['contrast'] = {k: st.compare(m, 7, i, pol) for i, k in enumerate(NAMES)}
        report[name] = group
    return report


def main():
    import argparse

    global O, comparisons, workers
    parser = argparse.ArgumentParser(description="Additional postprocessing policies for U-Net")
    parser.add_argument("responses", type=Path)
    parser.add_argument("comparisons", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    O, comparisons, workers = args.out, args.comparisons, args.workers
    O.mkdir(parents=True, exist_ok=False)
    assert v.toy()
    out = [run(args.responses, dom) for dom in orig.DOM]
    report = summarize(*[np.stack([z[i] for z in out]) for i in range(4)])
    report["checks"] = [r[-1] for r in out]
    save(O / "combined.json", report)


if __name__ == "__main__":
    main()
