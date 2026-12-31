"""Deterministic synthetic array checks."""

import numpy as np, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import second as s, quotient as q, orbit


class LocalPool:
    def map(self, task, it):
        return map(task, it)


def test():
    with tempfile.TemporaryDirectory() as td:
        s.O = Path(td)
        k = 'toy_mbfpn'
        y, x = np.indices((24, 24))
        mask = np.array([(x - 10 - i) ** 2 + (y - 12) ** 2 < 64 for i in range(6)])
        z = np.repeat(mask[:, None], 15, axis=1)
        for p, k0 in [(1, 2), (2, -2), (4, 2), (8, 1), (9, -1), (10, 3), (11, -3)]:
            for j in range(6):
                z[j, p] = q.op(z[j, 0], k0)
        body = np.repeat(z[:, :, None], 40, axis=2)
        bits = np.packbits(body, axis=-1, bitorder='little')
        raw = np.array([[[s.g.score_pair(src, y) for y in group] for group in z] for src in mask[:2]])
        scores = np.repeat(raw[:, :, :, None], 40, axis=3)
        np.savez(s.O / (k + '_natural.npz'), hard=bits)
        np.savez(
            s.O / (k + '_geometry.npz'), scores=scores, orbit=orbit.score(bits, 2)[0], names=s.a.CORE
        )
        np.savez(
            s.O / (k + '_comparison.npz'),
            scores=np.ones((2, 6, 8, 3, 4, 3)),
            quality=np.ones((6, 15, 80, 4)),
        )
        s.save(s.O / 'inventory.json', {p.name: {'sha': s.sha(p)} for p in s.O.glob('*.npz')})
        m, r = s.run_block(s.O, k, LocalPool())
        assert m.shape == (2, 6, 15, 35) and np.isclose(
            m[0, 0, 1, 12], raw[0, 0, 1, 12], rtol=0, atol=1.0e-14
        )
        assert sum(sum(a) for a in r['operator']) == 90
        ans = s.comparison(np.stack([m, m]))
        json.dumps(ans, allow_nan=False)
        assert ans['qcw']['gallery']['chance'] == 0.5
        primary = np.random.default_rng(1).random((2, 4, 16, 15, 35))
        z = s.comparison(primary)
        json.dumps(z, allow_nan=False)
        assert z['qcw']['main_contrast']['n_pairs'] == 256
        print('secondary synthetic test OK')


if __name__ == '__main__':
    test()
