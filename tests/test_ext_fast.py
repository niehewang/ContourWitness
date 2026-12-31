"""Strict synthetic parity checks and optional CPU throughput comparison."""

from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import baselines, ext_eval, ext_fast


def toy(method, size, seed, n=40, density=0.33):
    stride = baselines.STRIDE[method]
    n = n - n % stride
    g = n // stride
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    src = rand(n, 1, size, size) < 0.36
    dst = rand(n, 1, size, size) < 0.52
    eligible = rand(g, 1, size, size) < density
    index = torch.randint(size * size, (g,), generator=gen)
    eligible.flatten(1).scatter_(1, index[:, None], True)
    if method == "sac_jc":
        index.fill_(-1)
        eligible.fill_(True)
        src[:2] = False
        dst[1:3] = False
        src[3:4] = True
        dst[4:5] = True
    meta = {
        "budget": 40,
        "reason": None if n == 40 else "insufficient_eligible_groups",
        "groups": [{} for _ in range(g)],
    }
    bank = baselines.ProbeSet(
        method,
        torch.empty(n, 0, size, size),
        src,
        eligible.repeat_interleave(stride, dim=0),
        index.repeat_interleave(stride),
        meta,
    )
    return bank, dst


class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        ext_fast._source_grams.cache_clear()

    def parity(self, b, t):
        # Equality includes all floats, per-group vectors, reasons and null fields.
        self.assertEqual(ext_eval.evaluate(b, t), ext_fast.evaluate(b, t))

    def test_all_fields_partial_banks_and_support(self):
        for kind in ext_eval.METHODS:
            for n in (0, 5, 10, 18, 20, 33, 39, 40):
                for density in (0.0, 0.15, 1.0):
                    with self.subTest(method=kind, n=n, density=density):
                        b, t = toy(kind, 17, n, n, density)
                        self.parity(b, t.transpose(-2, -1))
                        self.parity(b, b.source_masks)
                        self.parity(b, ~b.source_masks)

    def test_full_resolutions(self):
        for kind in ext_eval.METHODS:
            for size in (224, 320):
                with self.subTest(method=kind, size=size):
                    b, t = toy(kind, size, 33 + size)
                    self.parity(b, t)
                    with torch.inference_mode():
                        self.parity(b, ~t)

    def test_sac_cache_and_aliasing(self):
        b, t = toy("sac_jc", 23, 2)
        ext_fast._source_grams.cache_clear()
        self.parity(b, t)
        self.parity(b, ~t)
        self.assertEqual(ext_fast._source_grams.cache_info().hits, 1)
        b.source_masks.numpy()[0] = True
        self.parity(b, t)
        self.assertEqual(ext_fast._source_grams.cache_info().misses, 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.parity(b, ~t)

    def test_invalid_candidate_and_anchor(self):
        for kind in ext_eval.METHODS:
            b, t = toy(kind, 11, 0)
            with self.assertRaises(TypeError):
                ext_fast.evaluate(b, t.float())
            with self.assertRaises(ValueError):
                ext_fast.evaluate(b, t[:-1])
            with self.assertRaises(ValueError):
                ext_fast.evaluate(b.prefix(10), t[:10])
            if kind != "sac_jc":
                b.support[0] = False
                with self.assertRaises(ValueError):
                    ext_fast.evaluate(b, t)


def compare():
    torch.set_num_threads(2)
    print("CPU ms per full candidate across all three budgets, median of 7")
    for size in (224, 320):
        for method in ext_eval.METHODS:
            b, t = toy(method, size, 13 + size)
            if ext_eval.evaluate(b, t) != ext_fast.evaluate(b, t):
                raise RuntimeError("Synthetic field mismatch")
            durations = [[], []]
            for i in range(7):
                candidate = t if i % 2 else ~t
                for j in [0, 1] if i % 2 else [1, 0]:
                    scorer = (ext_eval.evaluate, ext_fast.evaluate)[j]
                    start = perf_counter()
                    scorer(b, candidate)
                    durations[j].append(1000 * (perf_counter() - start))
            elapsed = list(map(median, durations))
            print(
                size, method, *(round(v, 3) for v in elapsed), "ratio", round(elapsed[0] / elapsed[1], 2)
            )


if __name__ == "__main__":
    if "--timing" in sys.argv:
        compare()
    else:
        unittest.main()
