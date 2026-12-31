from pathlib import Path
from tempfile import TemporaryDirectory
import json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import swap as s


class LocalPool:
    def map(self, func, args):
        return map(func, args)


def test():
    rng = np.random.default_rng(0)
    with TemporaryDirectory() as temp:
        d = Path(temp)

        def put(name, value):
            (d / name).write_text(json.dumps(value))

        a = 'small'
        names = s.a.EXT[:4]
        allseq = []
        count = {}
        for j in range(2):
            folder = f'{a}_{j:02d}'
            (d / folder).mkdir()
            for h, m in enumerate(names):
                n = 10 if h < 3 else 15
                x = np.packbits(rng.random((n, 1, 16, 16)) > 0.65, axis=-1, bitorder='little')
                allseq.append(x[:, 0])
                key = folder + '/' + m
                np.savez(d / (key + '.npz'), source_masks=x)
                put(key + '.json', dict(npz_sha256=s.sha(d / (key + '.npz')), bitorder='little'))
                count[f'{j}_{m}'] = n
        raw = np.vstack(allseq)
        put(
            a + '_banks.json',
            dict(
                methods=names,
                external_policies=s.a.POL[:8],
                roots=6,
                owner_count=2,
                queries=count,
                n_total=len(raw) + 120,
                n_natural=120,
            ),
        )
        put(a + '_timing.json', [dict(native_mismatches={k: 0 for k in names}) for j in range(6)])
        ys = np.stack([raw, ~raw, raw, ~raw, raw, ~raw, raw, raw])
        for j in range(6):
            np.savez(d / f'{a}_ext_{j:02d}.npz', hard=ys)
        np.savez(d / (a + '_comparison.npz'), scores=rng.random((2, 6, 8, 3, 4, 3)))
        put(
            'inventory.json',
            {p.relative_to(d).as_posix(): {'sha': s.sha(p)} for p in d.rglob('*') if p.is_file()},
        )
        m, meta = s.block(d, a, LocalPool())
        assert (
            m.shape == (2, 6, 5, 12) and (m[:, :, 0, 2::3] == 1).all() and (m[:, :, 1, 2::3] == 0).all()
        )
        t = s.comparison(m[None])
        assert t['adv_tra']['cw_vs_dice']['n_pairs'] == 32
        print('swap alignment and full assignment OK')


if __name__ == '__main__':
    test()
