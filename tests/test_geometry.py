"""Synthetic geometry controls. Never open response archives or clinical imagery."""

from pathlib import Path
import runpy
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as g


def _controls():
    rng = np.random.default_rng(113)
    for shape, iterations in [
        ((4, 4), 4),
        ((3, 7), 8),
        ((44, 44), 50),
        ((63, 102), 100),
        ((224, 224), 10),
        ((320, 320), 6),
    ]:
        for j in range(iterations):
            a, b = rng.normal(size=(2, *shape))
            if j % 4 == 0:
                x = gaussian_filter(a, 2) > 0.07
                y = gaussian_filter(b, 2) > 0.04
            elif j % 4 == 1:
                x, y = a > 0.95, b > 1.0
            elif j % 4 == 2:
                x, y = a > 2.5, b > 2.5
            else:
                x, y = a > 1.8, b > 0.1
            yield x, y
            if not j:
                yield x > 100, y > 110
                yield x < 100, y > 0
                yield x > 1, x > 1


class GeometryTests(unittest.TestCase):
    def test_frozen_columns_exact(self):
        path = ROOT / "tests/reference_geometry.py"
        ref = runpy.run_path(str(path))
        ref["controls"]()
        self.assertEqual(g.NAMES[:10], ref["names"])
        self.assertEqual(len(g.NAMES), len(set(g.NAMES)))
        self.assertEqual(len(g.NAMES), 18)
        n = 0
        for x, y in _controls():
            n += 1
            ra, rb = zip(*ref["fields"]([x, y]))
            expected = ref["onemask"](ra, rb)
            a, b = g.build_field(x), g.build_field(y)
            for field, original in ((a, ra), (b, rb)):
                for current, old in zip((field.distance, field.gx, field.gy), original):
                    np.testing.assert_array_equal(current, old)
            actual = g.from_fields(a, b)
            self.assertEqual(actual.shape, (18,))
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_array_equal(actual[:10], expected)
            np.testing.assert_array_equal(g.score_pair(x, y), actual)
            maps = g.visual_fields(a, b)
            np.testing.assert_array_equal(maps["scores"], actual)
            if maps["support_valid"]:
                self.assertEqual(maps["product"][maps["band"]].mean(), actual[8])
                self.assertEqual(maps["coherent_profile"][8], actual[10])
                self.assertEqual(maps["peak_profile"][8], actual[11])
        self.assertEqual(n, 196)

    def test_plane_sign_zero_kernel_and_clip(self):
        _, x = np.indices((32, 64))
        for shift in (0, -2, 1, 2, -4, 4, 7):
            a, b = x < 31, x < 31 - shift
            s = dict(zip(g.NAMES, g.score_pair(a, b)))
            self.assertEqual(s["support_valid"], 1)
            self.assertEqual(s["offset"], np.clip(shift, -4, 4))
            self.assertEqual(s["band_size"], 32 * (8 + abs(shift)))
            expected = np.exp(-0.5 * (shift / 1.5) ** 2)
            for key in ("zero_coherent", "zero_peak"):
                self.assertAlmostEqual(s[key], expected, places=6)
            expected_max = np.exp(-0.5 * ((shift - s["offset"]) / 1.5) ** 2)
            self.assertAlmostEqual(s["coherent_peak"], expected_max, places=6)
            self.assertEqual(s["coherent_peak"], s["peak"])
            self.assertEqual(s["normal_only"], 1.0)
            self.assertEqual(s["source_mae"], 0.0)
            self.assertAlmostEqual(s["pixel_agreement"], 1.0 - abs(shift) / 64)
            self.assertAlmostEqual(s["dice"], 2 * min(31, 31 - shift) / (62 - shift))
            self.assertAlmostEqual(s["iou"], min(31, 31 - shift) / max(31, 31 - shift))

    def test_opposite_direction_is_valid_even_at_zero(self):
        _, x = np.indices((29, 43))
        a = x < 21
        maps = g.visual_fields(a, ~a)
        self.assertTrue(maps["support_valid"])
        self.assertEqual(maps["offset"], 0)
        for name in ("normal_sq", "positive_dot", "product"):
            self.assertFalse(maps[name].any())
        s = dict(zip(g.NAMES, maps["scores"]))
        self.assertEqual(s["coherent_peak"], 0)
        self.assertEqual(s["zero_coherent"], 0)
        self.assertGreater(s["zero_peak"], 0)
        self.assertGreater(s["peak"], 0)
        self.assertEqual(s["pixel_agreement"], 0)
        self.assertEqual(s["dice"], 0)
        self.assertEqual(s["iou"], 0)

    def test_signed_tie_priority_and_absolute_priority(self):
        for offsets, answer in [([-3, 3], -3), ([-4, 2, 4], 2), ([-1, 0, 1], 0)]:
            curve = np.isin(g.GRID, offsets).astype(np.float32)
            self.assertEqual(g.GRID[g._best_index(curve)], answer)
        curve = np.zeros_like(g.GRID)
        curve[8], curve[-1] = np.float32(1), np.nextafter(np.float32(1), np.float32(2))
        self.assertEqual(g.GRID[g._best_index(curve)], 4.0)
        _, x = np.indices((32, 64))
        maps = g.visual_fields((x > 15) & (x <= 35), (x > 18) & (x <= 38))
        peaks = maps["grid"][maps["coherent_profile"] == maps["coherent_profile"].max()]
        np.testing.assert_array_equal(peaks, [-3.0, 3.0])
        self.assertEqual(maps["offset"], -3.0)

    def test_support_and_overlap_on_empty_and_full(self):
        _, x = np.indices((16, 20))
        empty, full, half = x < 0, x >= 0, x < 10
        for a, b, overlap, agreement, count in [
            (empty, empty, 1.0, 1.0, 0),
            (full, full, 1.0, 1.0, 0),
            (empty, full, 0.0, 0.0, 0),
            (empty, half, 0.0, 0.5, 128),
            (half, full, 2.0 / 3.0, 0.5, 128),
        ]:
            maps = g.visual_fields(a, b)
            s = maps["scores"]
            np.testing.assert_array_equal(s[:12], 0.0)
            self.assertFalse(maps["support_valid"])
            self.assertEqual(s[12], overlap)
            self.assertEqual(s[13], 0.5 if overlap == 2.0 / 3.0 else overlap)
            self.assertEqual(s[14], agreement)
            np.testing.assert_array_equal(s[15:], [count, 0.0, 0.0])
            self.assertFalse(maps["kernel"].any())
            self.assertFalse(maps["product"].any())
        for w, valid in ((7, 0), (8, 1)):
            a = np.indices((2, w))[1] < 4
            s = g.score_pair(a, a)
            self.assertEqual(s[15], 2 * w)
            self.assertEqual(s[17], valid)

    def test_visual_reconstruction_and_different_boundaries(self):
        y, x = np.indices((51, 67))
        a = (x - 29) ** 2 + (y - 22) ** 2 < 14**2
        b = (x - 30) ** 2 + (y - 22) ** 2 < 16**2
        unrelated = (x < 25) & (y > 32)
        m = g.visual_fields(g.build_field(a), b)
        s, t = m["source_distance"], m["candidate_distance"]
        active = (np.abs(s) <= 4) | (np.abs(t) <= 4)
        np.testing.assert_array_equal(m["band"], active)
        np.testing.assert_array_equal(m["delta"], s - t)
        ay, ax = np.gradient(s)
        by, bx = np.gradient(t)
        np.testing.assert_array_equal(ax, m["source_gx"])
        np.testing.assert_array_equal(by, m["candidate_gy"])
        den = np.maximum(np.hypot(ax, ay) * np.hypot(bx, by), 1.0e-5)
        cos = np.clip((ax * bx + ay * by) / den, 0, 1)
        gaussian = np.exp(-0.5 * ((s - t - m["offset"]) / 1.5) ** 2)
        np.testing.assert_array_equal(m["normal_sq"], np.where(active, cos**2, 0))
        np.testing.assert_array_equal(m["kernel"], np.where(active, gaussian, 0))
        np.testing.assert_array_equal(m["product"], m["normal_sq"] * m["kernel"])
        self.assertGreater(m["scores"][8], g.score_pair(a, unrelated)[8])
        rev = g.score_pair(b, a)
        np.testing.assert_array_equal(rev[2:9], m["scores"][2:9])
        self.assertEqual(rev[16], -m["offset"])

    def test_snapshot_singleton_and_rejection(self):
        x = np.indices((19, 48))[1] > 20
        reversed_view = x[:, ::-1]
        field = g.build_field(reversed_view)
        baseline = g.from_fields(field, field)
        x[:] = False
        np.testing.assert_array_equal(g.from_fields(field, field), baseline)
        self.assertTrue(field.mask.any())
        self.assertTrue(x.flags.writeable)
        for arr in field[:6]:
            self.assertFalse(arr.flags.writeable)
        row = np.arange(24)[None, :] < 8
        self.assertFalse(g.build_field(row).gy.any())
        self.assertFalse(g.build_field(row.T).gx.any())
        self.assertEqual(g.score_pair(row, row)[17], 0.0)
        with self.assertRaises(ValueError):
            g.score_pair(row, row.T)
        with self.assertRaises(ValueError):
            g.build_field(np.zeros((0, 19), bool))
        with self.assertRaises(TypeError):
            g.score_pair(row.astype(np.uint8), row)
        with self.assertRaises(TypeError):
            g.from_fields(row, field)


if __name__ == "__main__":
    unittest.main()
