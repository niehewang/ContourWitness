"""Only analytic arrays and an explicitly pinned definition-only Python file."""

import hashlib
from pathlib import Path
import unittest

import numpy as np


SOURCE = Path(__file__).with_name("reference_geometry.py")
src = SOURCE.read_bytes()
if hashlib.sha256(src).hexdigest() != "24254aeef9201f5e4c4c33d92ff350b5c44d507196ba6c926a8ee63542a99b37":
    raise RuntimeError("Recheck the frozen geometry definitions before using these tests")
module = {}
exec(compile(src, str(SOURCE), "exec"), module)
assert module["names"][7:9] == ["peak", "coherent_peak"]
GRID = np.arange(-8, 9) / 2
SIGMA = 1.5


def k(x):
    return np.exp(-np.square(x) / (2 * SIGMA**2))


def field(mask):
    return tuple(v[0] for v in module["fields"](mask[None, :, :]))


def frozen(a, b):
    return module["onemask"](field(a), field(b))


def score(a, b):
    return frozen(a, b)[8]


def front(i, h=9, w=64):
    return np.broadcast_to(np.arange(w) >= i, (h, w)).copy()


def profile(d, a):
    return (k(GRID[:, None] - np.asarray(d)[None, :]) * np.asarray(a)).mean(axis=1)


def components(m, n):
    """Independent float64 evaluation retaining the original pixel coordinates."""
    s, x, y = (a.astype(float) for a in field(m))
    t, u, v = (a.astype(float) for a in field(n))
    left, right = abs(s) <= 4, abs(t) <= 4
    assert min(left.sum(), right.sum()) >= 16
    band = left | right
    scale = np.maximum(np.sqrt((x * x + y * y) * (u * u + v * v)), 1e-5)
    a = np.clip((x * u + y * v) / scale, 0, 1) ** 2
    return band, s - t, a


class GeometryClaims(unittest.TestCase):
    def test_parallel_front_collision_clipping_and_indefinite_gram(self):
        masks = [front(i) for i in (12, 16, 20)]
        gram = np.array([[score(m, n) for n in masks] for m in masks])
        r = k(4)
        expected = [[1.0, 1.0, r], [1.0, 1.0, 1.0], [r, 1.0, 1.0]]
        np.testing.assert_allclose(gram, expected, atol=2e-6)
        self.assertAlmostEqual(np.linalg.det(gram), -((1 - r) ** 2), places=5)
        v = np.array([1, -2, 1])
        self.assertLess(v @ gram @ v, 0)
        self.assertGreater(1 - gram[0, 2], (1 - gram[0, 1]) + (1 - gram[1, 2]))

    def test_one_normal_offset_and_translation_differ(self):
        strip = front(16) & ~front(40)
        grown = front(14) & ~front(42)
        shifted = front(18) & ~front(42)
        self.assertAlmostEqual(score(strip, grown), 1)
        want = (k(GRID - 2) + k(GRID + 2)) / 2
        self.assertAlmostEqual(score(strip, shifted), want.max(), places=6)
        self.assertLess(want.max(), 1)
        # Two equally good modes. A unique estimated offset is not implied.
        np.testing.assert_array_equal(GRID[want == want.max()], [-2, 2])
        # Two independent image offsets differ from one shared offset.
        self.assertLess(want.max(), (k(GRID - 2).max() + k(GRID + 2).max()) / 2)

    def test_flat_gradient_and_nonuniform_pixel_dilation(self):
        pt = np.zeros((11, 11), bool)
        pt[5, 5] = True
        cross = pt.copy()
        cross[4:7, 5] = cross[5, 4:7] = True
        self.assertEqual((abs(field(pt)[0]) <= 4).sum(), 69)
        self.assertAlmostEqual(score(pt, pt), 68 / 69, places=6)
        _, d, _ = components(pt, cross)
        self.assertAlmostEqual(d[5, 5], 1 - np.sqrt(2), places=6)
        self.assertAlmostEqual(d[5, 7], -1.0, places=6)
        self.assertLess(score(pt, cross), 1)

    def test_swap_joint_complement_and_orthogonal_grid_relabelling(self):
        a = np.zeros((17, 21), bool)
        a[3:13, 6:16] = True
        b = a.copy()
        b[5:10, 5:8] ^= True
        s = score(a, b)
        for x, y in (
            (b, a),
            (~a, ~b),
            (a.T, b.T),
            (np.rot90(a), np.rot90(b)),
            (np.fliplr(a), np.fliplr(b)),
        ):
            self.assertAlmostEqual(score(x, y), s, places=6)
        self.assertEqual(score(a, ~a), 0.0)
        self.assertEqual(score(a, np.zeros_like(a)), 0.0)
        # Both fronts have fewer than 16 band pixels. The uncensored formula
        # would produce one, but the actual rule returns zero.
        edge = front(1, h=2, w=20)
        self.assertEqual((abs(field(edge)[0]) <= 4).sum(), 10)
        self.assertEqual(score(edge, edge), 0.0)
        self.assertEqual(score(front(7, 2, 20), front(7, 2, 20)), 1.0)

    def test_angular_debit_and_concentration(self):
        a = np.zeros((17, 21), bool)
        a[3:13, 6:16] = True
        b = a.copy()
        b[5:10, 5:8] ^= True
        u, residual, weight = components(a, b)
        d, g = residual[u], weight[u]
        f, h = profile(d, g), profile(d, np.ones_like(g))
        p, s = frozen(a, b)[7:9]
        np.testing.assert_allclose([p, s], [h.max(), f.max()], atol=2e-6)
        self.assertGreaterEqual(s + 2e-6, p + g.mean() - 1)
        self.assertLessEqual(s, min(p, g.mean()) + 2e-6)
        i = f.argmax()
        self.assertAlmostEqual(p - s, p - h[i] + ((1 - g) * k(d - GRID[i])).mean(), places=6)
        for radius in (0.25, 1.5, 3.0):
            near = abs(d[None, :] - GRID[:, None]) <= radius
            q = (near * g).mean(axis=1).max()
            self.assertGreaterEqual(s + 2e-6, k(radius) * q)
            self.assertLessEqual(s, q + k(radius) * (g.mean() - q) + 2e-6)
            for alpha in (0.25, 0.75):
                common = (near[i] & (g >= alpha)).mean()
                cap = max(alpha, k(radius))
                self.assertLessEqual(s, common + (1 - common) * cap + 2e-6)
                ideal = ((abs(d - 0.25) <= radius) & (g >= alpha)).mean()
                self.assertGreaterEqual(s + 2e-6, ideal * alpha * k(radius + 0.25))

    def test_grid_bound_exact_algebra(self):
        # Each mixture is symmetric about c and has spread < sigma, so c is
        # its unconstrained mode. The point mass attains the quantization bound.
        c = 0.25
        floor = np.exp(-1 / 72)
        for t in (0.0, 0.75, 1.25):
            d = np.array([c - t, c, c + t])
            a = np.array([1.0, 0.25, 1.0])
            best = np.mean(a * k(d - c))
            ratio = profile(d, a).max() / best
            self.assertGreaterEqual(ratio + 1e-14, floor)
            if not t:
                self.assertAlmostEqual(ratio, floor, places=12)
        self.assertAlmostEqual(profile([8], [1]).max(), k(4))
        self.assertLess(k(4), floor)  # no unrestricted optimum bound

    def test_support_change_bound(self):
        a = front(12) & ~front(36)
        b = front(11) & ~front(37)
        c = b.copy()
        c[2:6, 13:16] ^= True
        u, d, g = components(a, b)
        v, e, j = components(a, c)
        overlap = u & v
        den = max(u.sum(), v.sum())
        err = abs(g - j) + np.minimum(g, j) * abs(d - e) / (SIGMA * np.sqrt(np.e))
        bound = 1 - overlap.sum() / den + np.minimum(1, err[overlap]).sum() / den
        self.assertLessEqual(abs(score(a, b) - score(a, c)), bound + 2e-6)
        self.assertTrue(0 < bound < 1)


if __name__ == "__main__":
    unittest.main()
