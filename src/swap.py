"""Compare geometric and dense agreement on identical probe banks."""

from pathlib import Path
import json, hashlib
import numpy as np
import geometry as g
import report_scores as a
import statistics_cw as st


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def image(arg):
    source, targets = arg

    def field(x):
        return g.build_field(np.unpackbits(x, axis=-1, bitorder='little').view(bool))

    x = field(source)
    z = np.zeros((*targets.shape[:2], 2))
    seen = {}
    for j, arr in enumerate(targets):
        for p, y in enumerate(arr):
            k = y.tobytes()
            if k not in seen:
                seen[k] = g.from_fields(x, field(y))[[8, 12]]
            z[j, p] = seen[k]
    return z


def block(root, key, pool):
    inventory = read(root / 'inventory.json')

    def file(s):
        f = root / s
        assert sha(f) == inventory[s]['sha']
        return f

    b = read(file(key + '_banks.json'))
    assert a.EXT[:4] == b['methods'] and b['external_policies'] == a.POL[:8]
    t = read(file(key + '_timing.json'))
    r, m = b['owner_count'], b['roots']
    pos = 0
    spans = {}
    for owner in range(r):
        for h, method in enumerate(b['methods']):
            count = b['queries'][str(owner) + '_' + method]
            spans[owner, h] = (slice(pos, pos + 10), count)
            pos += count
    assert b['n_total'] == pos + b['n_natural']
    # Store only the 10 needed images per candidate per eligible bank in memory.
    response = {k: [] for k, (s, n) in spans.items() if n >= 10}
    for i in range(m):
        bits = np.load(file(key + f'_ext_{i:02d}.npz'))['hard']
        assert bits.shape[:2] == (8, pos)
        for k in response:
            response[k].append(bits[:5, spans[k][0]].copy())
        del bits
    matrix = np.full((r, m, 5, 12), np.nan)
    orig = np.load(file(key + '_comparison.npz'))['scores']
    meta = {}
    for (owner, h), values in response.items():
        method = b['methods'][h]
        f = file(key + f'_{owner:02d}/' + method + '.npz')
        audit = read(file(key + f'_{owner:02d}/' + method + '.json'))
        assert audit['npz_sha256'] == sha(f) and audit['bitorder'] == 'little'
        src = np.load(f)['source_masks']
        assert src.shape[:2] == (spans[owner, h][1], 1)
        src = src[:10, 0]
        y = np.stack(values)
        assert y.shape == (m, 5, *src.shape)
        raw = float(np.unpackbits(src ^ y[owner, 0], axis=-1).sum())
        assert raw <= t[owner]['native_mismatches'][method]
        bank_score = orig[owner, :, :5, 0, h, 0]
        assert np.isfinite(bank_score).all()
        pairs = [(src[q], y[:, :, q].copy()) for q in range(10)]
        extra = np.stack(list(pool.map(image, pairs)))
        assert extra.shape == (10, m, 5, 2)
        # One literal alignment and reduction audit.
        u = np.unpackbits(src[0], axis=-1, bitorder='little').view(bool)
        v = np.unpackbits(y[owner, 1, 0], axis=-1, bitorder='little').view(bool)
        assert np.allclose(g.score_pair(u, v)[[8, 12]], extra[0, owner, 1], atol=2e-5)
        matrix[owner, :, :, 3 * h] = bank_score
        matrix[owner, :, :, 3 * h + 1 : 3 * h + 3] = extra.mean(0)
        meta[str(owner) + '_' + method] = dict(n=int(spans[owner, h][1]), mismatch=int(raw))
    return matrix, meta


def comparison(m):
    report = {}
    for h, name in enumerate(a.EXT[:4]):
        z = 3 * h
        report[name] = dict(
            cw_vs_dense=st.compare(m, z + 1, z),
            cw_vs_dice=st.compare(m, z + 1, z + 2),
            same_cw_vs_dense=st.compare(m, z + 1, z, negative='same'),
            same_cw_vs_dice=st.compare(m, z + 1, z + 2, negative='same'),
        )
    return report


def analyze(locations, out, pool, guard, status):
    rows = {}
    meta = {}
    for key, root in locations.items():
        guard()
        status('CROSSOVER', domain=key)
        matrix, meta[key] = block(root, key, pool)
        rows[key] = matrix
        np.savez_compressed(out / (key + '_swap.npz'), table=matrix)
    result = {}
    for arch in a.ARCH:
        m = np.stack([rows[d + '_' + arch] for d in a.DOM])
        result[arch] = dict(
            new=comparison(m[2:]),
            old=comparison(m[:2]),
            pooled=comparison(m),
            external=comparison(rows['busi_' + arch][None]),
        )
    (out / 'crossover.json').write_text(json.dumps(dict(data=result, checks=meta), allow_nan=False))
