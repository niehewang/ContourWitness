"""Synthetic, no actual cases or target outcomes."""

import tempfile, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.report_scores as r


def check():
    a = np.zeros((2, 4, 16, 15, 28), dtype=np.float64)
    for i in range(4):
        a[0, i, i, 1:5, :] = 1
        a[1, i, 8:, 0, :] = 1
    a[0, 1:, :, :, :] = np.nan
    c = r.results(a, [8])['coherent_peak']
    assert c['by_policy'] == [0.5] * 4 and c['overall'] == 0.5 and c['n'] == 160
    a[1, 0, :, :, 20] = np.nan
    kept = np.ones((2, 4, 4), bool)
    u = r.paired_utility(a, kept, 20)
    assert u['estimate'] == u['reference_estimate'] == 0.5 and u['delta'] == 0
    assert u['n_by_domain'] == [4, 12] and u['n_pairs'] == 128
    a[..., 20] = np.nan
    u = r.paired_utility(a, kept, 20)
    assert u['estimate'] is None and u['n_pairs'] == 0
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        g = np.random.default_rng(234)
        for k, m, n in [('resunet', 4, 16), ('mbfpn', 2, 6)]:
            key = 'synthetic_' + k
            s = g.random((m, n, 15, 40, 18))
            o = g.random((m, n, 15, 40, 9))
            o[..., 0] = s[..., 12]
            s[:, :, 1:5, :] = 0
            o[..., 0] = s[..., 12]
            for i in range(m):
                s[i, i, 1:5, :, 8] = 1
            z = g.random((m, n, 8, 3, 4, 3))
            z[0, :, :, :, 2, :] = np.nan
            z[:, :, :, :, 3, :] = np.nan
            np.savez(d / (key + '_geometry.npz'), scores=s, orbit=o, names=r.CORE)
            np.savez(d / (key + '_comparison.npz'), scores=z, quality=g.random((n, 15, 80, 4)))
            info = r.table({key: d}, [key])
            assert info['main']['coherent_peak']['overall'] == 1
            assert info['main']['adv_tra']['overall'] is None
            assert info['main']['abf']['n'] == (m - 1) * 4 * (8 if n == 16 else 4)
            assert info['main']['coherent_peak']['n'] == m * 4 * (8 if n == 16 else 4)
            assert info['primary']['abf']['complete'] == False
            assert info['main']['dice']['overall'] == 0
            r.json.dumps(info, allow_nan=False)
    print('Shape, matched missingness, dropout, null, positive, JSON pass.')


if __name__ == '__main__':
    check()
