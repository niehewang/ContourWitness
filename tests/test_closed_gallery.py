"""Hand-built arrays only. No model output or image inputs."""

from itertools import permutations, product
from fractions import Fraction
from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.closed_gallery import identification, relative


class ClosedTests(unittest.TestCase):
    def test_relative_per_query_keep_all_candidates(self):
        a = np.ones((2, 6, 15, 10))
        # First five margins are +1, last five -1/3. Averaging scores
        # before computing the margin would give a different value.
        a[1, 5, 14, :5] = 0
        a[0, 5, 14, 5:] = 0.5
        a[1, 5, 14, 5:] = 0.75
        z = relative(a)
        self.assertEqual(z.shape, (2, 6, 15))
        self.assertEqual(np.count_nonzero(z), 2)
        np.testing.assert_allclose(z[:, 5, 14], [1 / 3, -1 / 3], atol=1e-15)
        a[1, 0, 0] = np.nextafter(1.0, 0.0)
        self.assertEqual(relative(a)[0, 0, 0], 1.0)

    def test_relative_four_rivals(self):
        a = np.broadcast_to(np.array([0.0, 0.25, 0.5, 0.75])[:, None, None, None], (4, 1, 2, 10))
        z = relative(a)
        self.assertEqual(z.shape, (4, 1, 2))
        self.assertAlmostEqual(z[0, 0, 1], -1 / 3)
        self.assertAlmostEqual(z[3, 0, 1], 0.5)
        self.assertTrue(np.all(relative(np.ones((4, 16, 15, 10))) == 0))

    def test_perfect_and_unselected_slots(self):
        for r, d, n in ((2, 2, 4), (4, 2, 576), (4, 4, 331776)):
            m = np.full((d, r, 16, 15), np.nan)
            m[:, :, :r, 1:5] = np.eye(r)[None, :, :, None]
            z = identification(m)
            self.assertEqual(z["top1"], 1)
            self.assertEqual(z["by_domain"], [1.0] * d)
            self.assertEqual(z["by_policy"], [1.0] * 4)
            self.assertEqual(z["chance"], 1 / r)
            self.assertEqual(z["p_random_assignment"], 1 / n)
            self.assertEqual(z["n_permutations"], n)
            self.assertEqual(z["n_at_least"], 1)
            json.dumps(z, allow_nan=False)

    def test_shared_policy_assignment(self):
        # Assignment identity is correct on policies 1,2 and wrong on 3,4.
        # The alternative assignment has exactly the same aggregate.
        m = np.zeros((1, 2, 6, 5))
        m[0, :, :2, 1:3] = np.eye(2)[:, :, None]
        m[0, :, :2, 3:5] = np.eye(2)[::-1, :, None]
        z = identification(m)
        self.assertEqual(z["by_policy"], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(z["p_random_assignment"], 1.0)
        self.assertEqual(z["n_permutations"], 2)

    def test_ties_and_literal_enumeration(self):
        m = np.zeros((2, 4, 4, 5))
        z = identification(m)
        self.assertEqual(z["top1"], 0.25)
        self.assertEqual(z["n_tied"], 32)
        self.assertEqual(z["p_random_assignment"], 1)
        # Rows are templates, columns are fixed observations.
        m[0, :, :, 1:] = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]])[:, :, None]
        m[1, :, :, 1:3] = np.eye(4)[:, :, None]
        z = identification(m)
        self.assertEqual(z["by_domain"], [11 / 24, 5 / 8])
        self.assertEqual(z["top1"], 13 / 24)

        def award(domain, perm):
            total = Fraction()
            for j, owner in enumerate(perm):
                for policy in range(1, 5):
                    x = list(m[domain, :, j, policy])
                    if x[owner] == max(x):
                        total += Fraction(1, x.count(max(x)))
            return total

        ref = [list(map(lambda perm: award(d, perm), permutations(range(4)))) for d in range(2)]
        tail = sum(x + y >= ref[0][0] + ref[1][0] for x, y in product(*ref))
        self.assertEqual(z["n_at_least"], tail)
        self.assertEqual(z["p_random_assignment"], tail / 576)

    def test_guards(self):
        for x in (np.nan, np.inf, -1.0, 2.0):
            with self.assertRaises(ValueError):
                relative(np.full((2, 6, 15, 10), x))
        with self.assertRaises(ValueError):
            relative(np.ones((2, 6, 15, 9)))
        with self.assertRaises(ValueError):
            identification(np.full((1, 4, 4, 5), np.nan))
        with self.assertRaises(TypeError):
            identification(np.ones((1, 4, 4, 5), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
