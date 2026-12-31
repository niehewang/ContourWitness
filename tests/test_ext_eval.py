"""Non-medical synthetic checks for artifact IO and exact score parity."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import baselines as base
from src.ext_eval import BUDGETS, METHODS, evaluate, load_scoring_bank, make_banks


class SimpleRule(nn.Module):
    def __init__(self):
        super().__init__()
        self.last = nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            self.last.weight.zero_()
            self.last.weight[0, 0] = 1
            self.last.bias.fill_(-0.5)

    def forward(self, x):
        return self.last(x)


class ExternalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        cls.state = torch.get_rng_state()
        torch.set_num_threads(1)
        cls.tmp = TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.model = SimpleRule()
        cls.x = torch.rand(80, 3, 13, 13, generator=torch.Generator().manual_seed(7))
        cls.x[:, 0] = torch.where(cls.x[:, 0] < 0.5, 0.43, 0.57)
        cls.y = cls.x[:, :1] >= 0.5
        cls.y[:, :, :2] = ~cls.y[:, :, :2]
        cls.banks = make_banks(cls.model, cls.x, cls.y, np.int64(13), cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.set_num_threads(cls.threads)
        torch.set_rng_state(cls.state)

    def test_saved_hashes_no_images_and_readback(self):
        self.assertEqual(tuple(self.banks), METHODS)
        self.assertEqual(len(list(self.out.iterdir())), 8)
        for name, bank in self.banks.items():
            with self.subTest(method=name):
                manifest = json.loads((self.out / f"{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["metadata"], bank.metadata)
                self.assertEqual(manifest["mask_shape"], [40, 1, 13, 13])
                self.assertEqual(
                    manifest["images_sha256"], hashlib.sha256(bank.images.numpy().tobytes()).hexdigest()
                )
                self.assertEqual(
                    manifest["image_sha256"],
                    [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in bank.images],
                )
                for q in BUDGETS:
                    self.assertTrue(manifest["prefixes"][str(q)]["valid"])
                    self.assertEqual(manifest["prefixes"][str(q)]["n_queries"], q)
                with np.load(self.out / f"{name}.npz", allow_pickle=False) as raw:
                    self.assertEqual(set(raw.files), {"source_masks", "support", "anchors"})
                    self.assertEqual(raw["source_masks"].shape, (40, 1, 13, 2))
                replay = load_scoring_bank(self.out, name)
                self.assertEqual(replay.images.numel(), 0)
                self.assertTrue(replay.valid)
                self.assertEqual(replay.metadata, bank.metadata)
                for k in ("source_masks", "support", "anchors"):
                    self.assertTrue(torch.equal(getattr(bank, k), getattr(replay, k)))

    def test_all_budgets_match_direct_reference(self):
        for method, bank in self.banks.items():
            with self.subTest(method=method):
                candidate = bank.source_masks.transpose(-1, -2)
                self.assertFalse(candidate.is_contiguous())
                scores = evaluate(bank, candidate)
                self.assertEqual(scores, evaluate(load_scoring_bank(self.out, method), candidate))
                self.assertEqual(set(scores), {"10", "20", "40"})
                for q in BUDGETS:
                    expected = base.score_probes(bank.prefix(q), candidate[:q])
                    self.assertEqual(scores[str(q)], expected)
                    self.assertTrue(expected["valid"])
                    self.assertIn("dense", expected)
                    self.assertIn("point", expected)
                json.dumps(scores, allow_nan=False)

    def test_mixed_validity_and_no_padding(self):
        for n in (0, 14, 33):
            with self.subTest(n=n), TemporaryDirectory() as out:
                y = self.x[:, :1] >= 0.5
                y[:n, :, :1] = ~y[:n, :, :1]
                bank = make_banks(self.model, self.x, y, 13, out)["akh"]
                self.assertEqual(len(bank.images), n)
                scores = evaluate(bank, bank.source_masks)
                self.assertEqual(scores, evaluate(load_scoring_bank(out, "akh"), bank.source_masks))
                for q in BUDGETS:
                    r = scores[str(q)]
                    self.assertEqual(r["valid"], n >= q)
                    self.assertEqual(r["n_queries"], min(q, n))
                    self.assertEqual(r["score"], 1.0 if n >= q else None)
                    self.assertEqual(r["reason"], None if n >= q else "insufficient_eligible_groups")
                json.dumps(scores, allow_nan=False)

    def test_reject_invalid_input_and_corruption(self):
        b = self.banks["akh"]
        with self.assertRaises(TypeError):
            evaluate(b, b.source_masks.float())
        with self.assertRaises(ValueError):
            evaluate(b, b.source_masks[:-1])
        with self.assertRaises(ValueError):
            evaluate(b.prefix(10), b.source_masks[:10])
        with self.assertRaises(TypeError):
            make_banks(self.model, self.x.half(), self.y, 0, self.out)
        with self.assertRaises(ValueError):
            make_banks(self.model, self.x[:-1], self.y[:-1], 0, self.out)
        with torch.inference_mode(), self.assertRaises(ValueError):
            make_banks(self.model, self.x, self.y, 0, self.out)
        with TemporaryDirectory() as out:
            root = Path(out)
            (root / "akh.json").write_bytes((self.out / "akh.json").read_bytes())
            (root / "akh.npz").write_bytes((self.out / "abf.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_scoring_bank(root, "akh")

    def test_standalone_import_and_repeatability(self):
        sys.path.insert(0, str(ROOT / "src"))
        try:
            isolated = importlib.import_module("ext_eval")
            with TemporaryDirectory() as out:
                banks = isolated.make_banks(self.model, self.x, self.y, 13, out)
                for name, bank in banks.items():
                    self.assertTrue(torch.equal(bank.images, self.banks[name].images))
                    self.assertEqual(bank.metadata, self.banks[name].metadata)
                    self.assertEqual(isolated.evaluate(bank, bank.source_masks)["40"]["score"], 1.0)
                self.assertTrue(self.model.training)
                self.assertFalse(self.model.last._forward_hooks)
                self.assertIsNone(self.model.last.weight.grad)
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
