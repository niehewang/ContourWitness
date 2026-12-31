"""Synthetic rank/threshold checks. No task inputs, predictions or study outputs."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistics_cw import MAIN_POLICIES, calibrate, compare, wins


def blank(d=4, r=4, methods=3):
    return np.zeros((d, r, 16 if r == 4 else 6, 8, methods), np.float64)


def own(s, m, values):
    for r in range(s.shape[1]):
        s[:, r, r, 1:5, m] = values


class StatsTests(unittest.TestCase):
    def test_rank_roles_exact_ties_and_policy_selection(self):
        s = blank()
        own(s, 0, [1.0, 0.0, -1.0, np.nextafter(0.0, 1.0)])
        s[:, :, 4:8] = 99.0  # Calibration must not be used as an opponent.
        s[:, :, 8:, 1, 0] = 2.0
        s[:, :, 8:, 4, 0] = np.nextafter(0.0, 1.0)
        a = wins(s)
        self.assertEqual(a.shape, (4, 4, 4, 8))
        self.assertEqual(a.dtype, np.float64)
        self.assertTrue(np.all(a == np.array([1, 0.5, 0, 1])[None, None, :, None]))
        b = wins(s, policies=(4, 1), negative="same")
        self.assertTrue(np.all(b == np.array([0.5, 0])[None, None, :, None]))
        self.assertEqual(wins(s, policies=1, negative=1).sum(), 0)
        result = compare(s)
        self.assertEqual(result["n_pairs"], 512)
        self.assertEqual(result["n_registered"], 16)
        self.assertEqual(result["n_opponents"], 32)
        self.assertEqual(result["estimate"], 0.625)
        self.assertEqual(result["ci"], [0.625, 0.625])
        self.assertIsNone(result["delta_ci"])
        self.assertEqual(result["n_boot"], 2000)
        json.dumps(result, allow_nan=False)

    def test_complete_case_pairing_and_equal_domain_weights(self):
        s = blank(d=3)
        own(s, 0, 1)
        own(s, 1, -1)
        for i in range(4):
            s[1, i, i, 1:5, 0] = -1
        s[0, 0:2, ..., 0] = np.nan
        s[0, 2, ..., 1] = np.nan
        s[2, :, ..., 1] = np.nan
        pair = compare(s, 0, 1)
        self.assertTrue(pair["valid"])
        self.assertFalse(pair["complete"])
        self.assertEqual(pair["n_domains"], 2)
        self.assertEqual(pair["n_registered_method"], 10)
        self.assertEqual(pair["n_registered_reference"], 7)
        self.assertEqual(pair["n_registered"], 5)
        self.assertEqual(pair["n_pairs"], 5 * 4 * 8)
        self.assertEqual(pair["n_pairs_total"], 12 * 4 * 8)
        self.assertEqual(pair["per_domain"][0]["registered"], [3])
        self.assertIsNone(pair["per_domain"][2]["estimate"])
        # Equal domain weights give .5 rather than 1/5.
        self.assertEqual(pair["estimate"], 0.5)
        self.assertEqual(pair["reference_estimate"], 0)
        self.assertEqual(pair["delta_ci"], [0.5, 0.5])
        self.assertTrue(np.isnan(wins(s, 0)[0, :2]).all())
        s[..., 1] = np.nan
        for obj in (compare(s, 0, 1), compare(s, 1), calibrate(s, 1)):
            self.assertFalse(obj["valid"])
            self.assertEqual(obj["n_registered"], 0)
            self.assertIsNone(obj.get("estimate"))
            self.assertIsNone(obj.get("tpr"))
            json.dumps(obj, allow_nan=False)

    def test_literal_bootstrap_and_paired_difference(self):
        rng = np.random.default_rng(98)
        s = rng.integers(-2, 3, size=blank(d=2).shape).astype(np.float64)
        s[1, 1, ..., 1] = np.nan
        seed, count = 1921, 2000
        result = compare(s, 0, 1, seed=seed)
        a, b = wins(s, 0), wins(s, 1)
        expected = []
        for d, roots in enumerate(([0, 1, 2, 3], [0, 2, 3])):
            generator = np.random.default_rng([seed, d])
            rr = generator.integers(len(roots), size=(count, len(roots)))
            tt = generator.integers(8, size=(count, 8))
            # Literal nested loops, including repetitions of complete root clusters.
            ma, mb = a[d].mean(1), b[d].mean(1)
            points = []
            for rows, cols in zip(rr, tt):
                x = sum(ma[roots[i], j] for i in rows for j in cols) / (len(roots) * 8)
                y = sum(mb[roots[i], j] for i in rows for j in cols) / (len(roots) * 8)
                # Difference before reduction, as prescribed for aligned pairs.
                delta = sum(ma[roots[i], j] - mb[roots[i], j] for i in rows for j in cols)
                points.append([x, y, delta / (len(roots) * 8)])
            expected.append(points)
        expected = np.mean(expected, axis=0)
        for j, key in enumerate(("ci", "reference_ci", "delta_ci")):
            self.assertEqual(result[key], np.quantile(expected[:, j], [0.025, 0.975]).tolist())
        self.assertEqual(compare(s, 0, 1, seed=seed), result)
        same = compare(s, 0, 0, seed=seed)
        self.assertEqual(same["delta_ci"], [0.0, 0.0])
        self.assertNotEqual(same["ci"][0], same["ci"][1])
        rev = compare(s, 1, 0, seed=seed)
        np.testing.assert_allclose(
            rev["delta_ci"], -np.array(result["delta_ci"])[::-1], rtol=0.0, atol=1e-14
        )

    def test_exact_thresholds_native_and_same(self):
        s = blank()
        own(s, 0, [3, 3.1, 2, 4])
        s[:, :, 4:8, 0, 0] = [2, 3, -1, 0]
        s[:, :, 4:8, 1:, 0] = 99  # No alternate threshold fitting.
        s[:, :, 8:, 0, 0] = [3, 4, 2, -2, 0, 1, 0, 1]
        s[:, :, 8:, 2, 0] = 5.0
        a = calibrate(s)
        self.assertEqual(a["thresholds"], [[3.0] * 4] * 4)
        self.assertEqual(a["n_calibration_roots"], 16)
        self.assertEqual(a["n_opponents"], 32)
        self.assertEqual(a["accepted_positive"][0][2], [False, True, False, True])
        self.assertEqual(
            a["accepted_negative"][0][1][0], [False, True, False, False, False, False, False, False]
        )
        self.assertEqual(a["tpr"], 0.5)
        self.assertEqual(a["fpr"], 0.125)
        self.assertEqual((a["false_positives"], a["n_negative_decisions"]), (16, 128))
        self.assertEqual((a["true_positives"], a["n_positive_decisions"]), (32, 64))
        b = calibrate(s, policies=(1, 2), negative="same")
        self.assertEqual(b["thresholds"], a["thresholds"])
        self.assertEqual(b["fpr_by_policy"], {"1": 0.0, "2": 1.0})
        self.assertEqual(b["n_negative_decisions"], 256)
        s[0, 1, ..., 0] = np.nan
        c = calibrate(s)
        self.assertIsNone(c["thresholds"][0][1])
        self.assertEqual(c["accepted_positive"][0][1], [None] * 4)
        self.assertEqual(c["n_negative_decisions"], 120)
        json.dumps(c, allow_nan=False)

    def test_fpn_no_calibration_and_no_leakage(self):
        s = blank(r=2)
        own(s, 0, 1)
        s[:, :, 2:4, 0, 0] = 2
        a = wins(s)
        self.assertEqual(a.shape, (4, 2, 4, 4))
        self.assertTrue((a[..., :2] == 0).all())
        self.assertTrue((a[..., 2:] == 1).all())
        self.assertEqual(compare(s)["n_pairs"], 128)
        with self.assertRaises(ValueError):
            calibrate(s)

    def test_defensive_checks_and_unselected_slots(self):
        s = blank(d=1)
        s[:, :, 4:8, 0] = np.nan
        self.assertEqual(compare(s)["estimate"], 0.5)
        with self.assertRaises(ValueError):
            calibrate(s)
        for kwargs in (
            dict(method=-1),
            dict(reference=5),
            dict(policies=(1, 1)),
            dict(policies=()),
            dict(negative="other"),
            dict(n_boot=0),
        ):
            with self.assertRaises(ValueError):
                compare(s, **kwargs)
        with self.assertRaises(TypeError):
            wins(s.astype(np.float32))
        with self.assertRaises(ValueError):
            wins(s[:, :, :-1])
        for x in (np.inf, -np.inf, np.nan):
            s[0, 1, 10, 0, 0] = x
            with self.assertRaises(ValueError):
                wins(s)
        self.assertEqual(MAIN_POLICIES, (1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
