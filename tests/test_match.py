import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import match


class TestMatch(unittest.TestCase):
    def test_identical_and_displaced(self):
        a, b = match.example()
        same = match.compare(a, a)
        self.assertEqual(same["dice"], 1.0)
        result = match.compare(a, b)
        self.assertEqual(result["images"], 10)
        self.assertEqual(result["valid_pairs"], 10)
        self.assertEqual(result["signed_radius"], 2)
        self.assertGreater(result["cw"], result["dice"])
        self.assertGreater(result["qcw"], result["cw"])
        self.assertLessEqual(result["qcw"], 1.000001)

    def test_invalid_and_unsupported(self):
        a, b = match.example()
        with self.assertRaises(TypeError):
            match.compare(a, b.astype(float))
        with self.assertRaises(ValueError):
            match.compare(a, b[1:])
        z = match.compare(a, np.zeros_like(b))
        self.assertEqual(z["valid_pairs"], 0)
        self.assertEqual(z["qcw"], 0.0)


if __name__ == "__main__":
    unittest.main()
