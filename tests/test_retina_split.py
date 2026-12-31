"""Synthetic checks of the FIVES structural matching change. No RAR or image data."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import cohorts, fives_io, retina_split as rs


def _fakes(n, side):
    rng = np.random.default_rng(912)
    field = fives_io._field(side)
    x = np.zeros((n, side, side, 3), np.uint8)
    for sample in x:
        base = gaussian_filter(rng.normal(size=(side, side)), sigma=side / 128.0)
        grey = np.clip(np.rint(160 + base * (9.0 / base.std())), 10, 225).astype(np.uint8)
        sample[field] = grey[field, None]
    return x


def _edges(x):
    return {(i, j) for i, j, *_ in cohorts._near_links(x)}


class RetinaTests(unittest.TestCase):
    def test_shared_rim_does_not_join_unrelated_interiors(self):
        x = _fakes(6, 320)
        self.assertEqual(len(_edges(x)), 15)  # the legacy screen sees the common rim
        before = x.copy()
        self.assertEqual(_edges(rs._interior(x)), set())
        np.testing.assert_array_equal(x, before)
        # Arbitrary alteration outside the selected square cannot reach the filter.
        x[:, :80, :, :] = 255
        x[:, 240:, :, :] = 255
        x[:, :, :80, :] = 255
        x[:, :, 240:, :] = 255
        x[..., 0] = 0
        x[..., 2] = 1
        np.testing.assert_array_equal(rs._interior(x), rs._interior(before))
        self.assertTrue(fives_io._field(320)[80:240, 80:240].all())

    def test_structure_matches_mirrors_and_brightness_shift(self):
        x = _fakes(4, 320)
        x[1] = x[0, :, ::-1]
        x[2] = x[0] + 12
        self.assertEqual(_edges(rs._interior(x)), {(0, 1), (0, 2), (1, 2)})
        flat = np.stack([np.full((320, 320, 3), v, np.uint8) for v in (0, 100, 200)])
        self.assertEqual(_edges(rs._interior(flat)), set())

    def test_end_to_end_source_links_and_overlap_quarantine(self):
        x = _fakes(800, 64)
        y = np.zeros(x.shape[:3], dtype=bool)
        x[600] = x[0]  # cross-boundary exact match
        x[601] = x[1, :, ::-1]  # cross-boundary mirror
        rows = [
            dict(id=f"synthetic{i}", split="train" if i < 600 else "test", group=f"group{i}")
            for i in range(800)
        ]
        rows[601]["group"] = rows[602]["group"]  # transitive quarantine
        rows[603]["group"] = rows[604]["group"]  # keep within-test source links
        before = x.copy()
        with patch.object(cohorts, "load_fives", return_value=(x, y, rows)) as fake:
            images, labels, records = rs.load_cohort("fives", "synthetic", 64)
        fake.assert_called_once_with(Path("synthetic/r0/FIVES.rar"), size=64)
        np.testing.assert_array_equal(images, before)
        self.assertIs(labels, y)
        report = rs.validate_cohort(images, labels, records, include_order=False)
        self.assertEqual(report["held_by_pool"], {"dev": 2, "eval": 3})
        self.assertEqual(report["roles"]["hold"]["groups"], 2)
        self.assertEqual(report["roles"]["probe"]["groups"], 98)
        self.assertEqual(report["roles"]["test"]["groups"], 98)
        self.assertEqual(records[603]["group"], records[604]["group"])
        self.assertEqual(records[603]["role"], records[604]["role"])
        self.assertEqual(records[1]["group"], records[602]["group"])
        self.assertTrue(all(r["role"] in ("train", "adapt", "hold") for r in records[:600]))
        self.assertTrue(all(r["role"] in ("probe", "test", "hold") for r in records[600:]))
        self.assertEqual(len(rs.representative_indices(records, "probe")), 98)
        self.assertTrue(records[1]["near_links"][0]["view"].startswith("green_hp_"))

    def test_nonretinal_delegation_and_size_guard(self):
        with patch.object(cohorts, "load_cohort", return_value="unchanged") as original:
            for name in ("kv", "bra", "isic", "busi"):
                self.assertEqual(rs.load_cohort(name, "inputs", 224), "unchanged")
                original.assert_called_with(name, "inputs", 224)
            for size in (True, None, 31, 2049):
                with self.assertRaises(ValueError):
                    rs.load_cohort("fives", "inputs", size)
            self.assertEqual(original.call_count, 4)


if __name__ == "__main__":
    unittest.main()
