"""Score auditable natural responses. Uses only packed binary masks."""

from pathlib import Path
import os, hashlib, time
import numpy as np
import geometry as geo
import orbit
from score_natural import score_array


def controls():
    orbit.controls()
    z = np.zeros((2, 3, 40, 32, 32), bool)
    z[:, 0, :, 6:26, 6:26] = True
    z[1, 0, :, 6:8, :] = False
    z[0, 1, :, 4:28, 4:28] = True
    a = score_array(np.packbits(z, axis=-1, bitorder='little'), 1, workers=1)
    assert np.isclose(a[0, 0, 0, 0, 8], 1, atol=1e-6)
    assert abs(a[0, 0, 1, 0, 16] + 2) <= 0.5
    assert a[0, 1, 2, 0, 8] == 0 and a[0, 1, 2, 0, -1] == 0
    assert a[0, 1, 0, 0, 12] < 1 and a[0, 1, 0, 0, 12] > a[0, 0, 1, 0, 12]
    assert np.array_equal(a[0, 1, 0, 0], geo.score_pair(z[0, 0, 0], z[1, 0, 0]))


def assess_natural(out, info):
    key = info['key']
    path = out / (key + '_natural.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['natural_sha256']
    data = np.load(path)['hard']
    for start in [0, 120] if info['rows'] == 160 else [0]:
        bits = np.ascontiguousarray(data[:, :, start : start + 40])
        tag = key if not start else 'imagenetv2_resunet'

        def report(done, total):
            if done % 5 == 0:
                print(time.time(), 'GEOMETRY', tag, done, total, flush=True)

        t = time.perf_counter()
        a = score_array(
            bits, info['owners'], workers=int(os.environ.get("CW_WORKERS", "10")), progress=report
        )
        sec = time.perf_counter() - t
        assert np.isfinite(a).all()
        assert a.shape == (info['owners'], info['nroots'], 15, 40, len(geo.NAMES))
        timing = []
        for q in range(40):

            def mask(r, p):
                return np.unpackbits(bits[r, p, q], axis=-1, bitorder='little').view(bool)

            src = mask(0, 0)
            cand = mask(q % info['nroots'], q % 15)
            begin = time.perf_counter()
            v = geo.score_pair(src, cand)
            timing.append(time.perf_counter() - begin)
            assert np.array_equal(a[0, q % info['nroots'], q % 15, q], v)
        morphology, orbit_time = orbit.score(bits, info['owners'])
        assert np.allclose(morphology[..., 0], a[..., 12], rtol=1.0e-10, atol=1.0e-10)
        for j in range(info['owners']):
            for p, r in [(1, 3), (2, 4), (8, 1), (9, 2), (10, 5), (11, 6)]:
                assert (morphology[j, j, p, :, r] == 1).all()
        np.savez_compressed(
            out / (tag + '_geometry.npz'),
            scores=a,
            names=geo.NAMES,
            serial_sec=timing,
            parallel_sec=sec,
            orbit=morphology,
            orbit_sec=orbit_time,
        )
    return key
