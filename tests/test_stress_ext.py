"""In-memory fabricated archives and independent scalar score checks."""

from pathlib import Path
import hashlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import stress_ext as ext


def literal(method, source, support, candidate):
    """Pixel-loop reference, independent of the packed implementation."""
    if method == 1:
        gram = lambda x: (x[:, None] == x[None, :]).mean(axis=(2, 3))
        return 1.0 - np.mean(np.abs(gram(source) - gram(candidate)))
    stride = (1, 1, 2, 5)[method]
    groups = []
    for start in range(0, 10, stride):
        pixels = []
        for y, x in np.argwhere(support[start]):
            same = [source[t, y, x] == candidate[t, y, x] for t in range(start, start + stride)]
            if method == 2:
                pixels.append(0.5 * int(same[1]) + 0.5 * int(all(same)))
            else:
                pixels.append(sum(map(int, same)) / stride)
        groups.append(sum(pixels) / len(pixels))
    return sum(groups) / len(groups)


def archive(owners=2, short=False):
    """A synthetic directory with varying, non-contiguous spans."""
    files, sources, expected = {}, {}, {}
    key = "toy"
    roots = 6 if owners == 2 else 16
    rng = np.random.default_rng(318)
    gold = np.full((owners, roots, 8, 3, 4, 3), np.nan)
    counts = {}
    total = 0

    def js(path, obj):
        files[path] = json.dumps(obj).encode()

    def save(path, **values):
        buf = io.BytesIO()
        np.savez(buf, **values)
        files[path] = buf.getvalue()
        return hashlib.sha256(buf.getvalue()).hexdigest()

    def pack(x):
        return np.packbits(x, axis=-1, bitorder="little")

    def fabricate(n):
        return rng.integers(2, size=(n, 8, 8), dtype=np.uint8).astype(bool)

    for i in range(owners):
        for h, name in enumerate(ext.METHODS):
            s = ext.STRIDES[h]
            n = 5 if short and i == 0 and h == 3 else (11, 20, 12, 15)[h]
            counts[f"{i}_{name}"] = n
            src = fabricate(n)
            support = np.zeros_like(src)
            for j in range(0, n, s):
                k = 64 if h == 1 else (1 + j % 17)
                support[j : j + s].reshape(s, -1)[:, :k] = True
            anchors = np.zeros(n, dtype=np.int64)
            if h == 1:
                anchors.fill(-1)
            stem = f"{key}_{i:02d}/{name}"
            digest = save(
                stem + ".npz",
                source_masks=pack(src[:, None]),
                support=pack(support[:, None]),
                anchors=anchors,
            )
            js(
                stem + ".json",
                dict(
                    bitorder="little",
                    format="cw-e2-banks-v1",
                    npz_sha256=digest,
                    mask_shape=[n, 1, 8, 8],
                    metadata=dict(method=name, n_queries=n),
                    prefixes={"10": {"valid": n >= 10}},
                ),
            )
            if n >= 10:
                sources[i, h] = src[:10], support[:10], total
            total += n
    js(
        "toy_banks.json",
        dict(
            owner_count=owners,
            roots=roots,
            queries=counts,
            methods=ext.METHODS,
            n_total=total + 120,
            n_natural=120,
            external_policies=list(ext.STAGES) + ["t35", "t65", "ft1"],
        ),
    )
    for idx in range(roots):
        hard = fabricate(8 * total).reshape(8, total, 8, 8)
        save(f"toy_ext_{idx:02d}.npz", hard=pack(hard))
        for (i, h), (src, support, pos) in sources.items():
            for p in range(5):
                masks = hard[p, pos : pos + 10]
                expected[i, h, idx, p] = masks.copy()
                gold[i, idx, p, 0, h, 0] = literal(h, src, support, masks)
    save("toy_comparison.npz", scores=gold)
    js("inventory.json", {k: {"sha": hashlib.sha256(v).hexdigest()} for k, v in files.items()})
    return files, expected


def load(files):
    # No real image, directory, model, temporary file or network access.
    def read(path):
        return files[path.relative_to("fake").as_posix()]

    with patch.object(Path, "read_bytes", read):
        return ext.load(Path("fake"), "toy")


class ReplayTests(unittest.TestCase):
    def test_retained_prefixes_and_all_policies(self):
        files, expected = archive()
        bank = load(files)
        for tag, masks in expected.items():
            got = ext.get(bank, *tag)
            np.testing.assert_array_equal(got, masks)
            self.assertEqual(got.dtype, np.bool_)
            got[:] = False
            np.testing.assert_array_equal(ext.get(bank, *tag), masks)
        result = ext.test(bank)
        self.assertEqual(result["n"], 2 * 4 * 6 * 5)
        self.assertLessEqual(result["max_abs_error"], 1e-12)
        self.assertEqual(set(result["by_method"]), set(ext.METHODS))
        json.dumps(result, allow_nan=False)

    def test_source_support_and_group_weights(self):
        bank = load(archive()[0])
        for h in range(4):
            ref = bank.sources[0, h]
            x = ref.masks.copy()
            self.assertEqual(ext.score(bank, 0, h, x), 1.0)
            self.assertEqual(ext.score(bank, 0, h, ~x), float(h == 1))
            if h != 1:
                x[:, -1, -1] ^= True  # Always outside support in this fixture.
                self.assertEqual(ext.score(bank, 0, h, x), 1.0)
                x[0] ^= True
                self.assertAlmostEqual(ext.score(bank, 0, h, x), 0.9)
        y = bank.sources[0, 2].masks.copy()
        y[1::2] ^= True
        self.assertEqual(ext.score(bank, 0, 2, y), 0.0)
        y[:] ^= True
        self.assertEqual(ext.score(bank, 0, 2, y), 0.5)

    def test_missing_budget_and_original_indices(self):
        files, expected = archive(4, short=True)
        for j in range(4, 8):
            del files[f"toy_ext_{j:02d}.npz"]
        bank = load(files)
        self.assertEqual(bank.indices, (0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15))
        self.assertFalse(bank.valid[0, 3])
        np.testing.assert_array_equal(ext.get(bank, 1, 2, 8, 3), expected[1, 2, 8, 3])
        result = ext.test(bank)
        self.assertEqual(result["n_short_banks"], 1)
        self.assertEqual(result["n"], 15 * 12 * 5)
        for tag in ((0, 3, 0, 0), (0, 1, 6, 1), (0, 0, 8, -1), (0, 2, 3, 5)):
            with self.assertRaises(ValueError):
                ext.get(bank, *tag)

    def test_provenance_and_numeric_guards(self):
        files, _ = archive()
        for name in ("toy_00/abf.npz", "toy_ext_04.npz", "toy_comparison.npz"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load({**files, name: files[name] + b"x"})
        bank = load(files)
        with self.assertRaises(TypeError):
            ext.score(bank, 0, 0, np.zeros((10, 8, 8), dtype=np.uint8))
        with self.assertRaises(ValueError):
            ext.score(bank, 0, 0, np.ones((9, 8, 8), dtype=bool))
        bank.gold[0, 0, 0, 0] += 1.1e-12
        with self.assertRaisesRegex(ValueError, "Dense mismatch"):
            ext.test(bank)


if __name__ == "__main__":
    unittest.main()
