"""CPU checks on exact toy rules and hand-built masks. No scientific data or runs."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import build_probes, score_probes, STRIDE


class PixelRule(nn.Module):
    """A fixed red-channel threshold. Never fitted."""

    def __init__(self, constant=False):
        super().__init__()
        self.features = nn.Identity()
        self.head = nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[0, 0] = 0 if constant else 1
            self.head.bias.fill_(-0.5)

    def forward(self, x):
        return self.head(self.features(x))


def data():
    gen = torch.Generator().manual_seed(9)
    x = torch.rand(43, 3, 8, 9, generator=gen)
    x[:, 0] = torch.where(x[:, 0] < 0.5, 0.43, 0.57)
    y = x[:, :1] >= 0.5
    y[:, :, :1] = ~y[:, :, :1]
    return x, y


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.x, cls.y = data()
        cls.source = PixelRule()
        cls.banks = {k: build_probes(k, cls.source, cls.x, cls.y, seed=11) for k in STRIDE}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_full_and_nested_budgets(self):
        for method, bank in self.banks.items():
            self.assertTrue(bank.valid, bank.metadata)
            for count in (10, 20, 40):
                b = bank.prefix(count)
                self.assertEqual(len(b.images), count)
                self.assertEqual(len(b.metadata["groups"]), count // STRIDE[method])
                ids = [g["index"] for g in b.metadata["groups"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertFalse(b.images.requires_grad)
                self.assertTrue(torch.equal(self.source(b.images) >= 0, b.source_masks))
                score = score_probes(b, b.source_masks.numpy())
                self.assertEqual(score["score"], 1.0)
                self.assertEqual(score["dense"], 1.0)
                json.dumps([b.metadata, score], allow_nan=False)
                with self.assertRaises(ValueError):
                    score_probes(b, b.source_masks.float() * 0.1 + 0.2)
                with self.assertRaises(ValueError):
                    score_probes(b, b.source_masks[:, 0])
                if method != "sac_jc":
                    self.assertEqual(score_probes(b, ~b.source_masks)["score"], 0)
        with self.assertRaises(ValueError):
            self.banks["akh"].prefix(10).prefix(20)

    def test_akh_ignores_correct_sites_and_weights_images(self):
        b = self.banks["akh"].prefix(10)
        self.assertTrue((b.support.flatten(1).sum(1) == 9).all())
        c = b.source_masks ^ ~b.support
        self.assertEqual(score_probes(b, c)["dense"], 1)
        c[0] = ~c[0]
        self.assertAlmostEqual(score_probes(b, c)["dense"], 0.9)
        c = b.source_masks.clone()
        c.flatten(1).scatter_(1, b.anchors[:, None], ~c.flatten(1).gather(1, b.anchors[:, None]))
        s = score_probes(b, c)
        self.assertEqual(s["point"], 0)
        self.assertAlmostEqual(s["dense"], 8 / 9)

    def test_sac_matches_explicit_onehot_gram(self):
        b = self.banks["sac_jc"].prefix(10)
        self.assertNotEqual(
            float((b.images[0] - self.x[b.metadata["groups"][0]["index"]]).abs().sum()), 0
        )
        c = b.source_masks.clone()
        c[::2] = False

        def gram(t):
            a = np.eye(2)[t.numpy().astype(int)].reshape(10, -1)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            return a @ a.T

        expected = 1 - np.abs(gram(b.source_masks) - gram(c)).mean()
        s = score_probes(b, c)
        self.assertAlmostEqual(s["score"], expected)
        self.assertTrue(0 <= s["foreground"] <= 1)
        # A global label swap leaves the one-hot Gram invariant.
        self.assertEqual(score_probes(b, ~b.source_masks)["score"], 1)

    def test_adv_bilateral_and_strict_mutation(self):
        b = self.banks["adv_tra"].prefix(10)
        self.assertEqual(b.metadata["stride"], 5)
        seq = b.source_masks.flatten(1).gather(1, b.anchors[:, None]).reshape(-1, 5)
        self.assertTrue((seq[:, 0] == seq[:, 1]).all())
        self.assertTrue((seq[:, 0] != seq[:, 2]).all())
        c = b.source_masks.clone()
        c[:3] = ~c[:3]
        s = score_probes(b, c)
        self.assertAlmostEqual(s["point"], 0.7)
        self.assertAlmostEqual(s["dense"], 0.7)
        self.assertAlmostEqual(s["trajectory_pass_point"], 0.5)

    def test_abf_ordered_pair_and_support(self):
        b = self.banks["abf"].prefix(10)
        self.assertTrue(
            torch.allclose(
                (b.images[::2] - b.images[1::2]).abs().flatten(1).amax(1), torch.full((5,), 8 / 255)
            )
        )
        self.assertEqual(b.metadata["selection"]["feature_layer"], "head")
        c = b.source_masks.clone()
        c[::2] = ~c[::2]
        s = score_probes(b, c)
        self.assertEqual(s["label_point"], 1)
        self.assertEqual(s["transition_point"], 0)
        self.assertEqual(s["dense"], 0.5)
        self.assertEqual(s["score"], 0.5)
        self.assertEqual(score_probes(b, ~c)["score"], 0.0)

    def test_no_silent_padding_or_fabricated_scores(self):
        b = build_probes("akh", self.source, self.x, self.source(self.x) >= 0)
        self.assertFalse(b.valid)
        self.assertEqual(len(b.images), 0)
        self.assertIsNone(score_probes(b, b.source_masks)["score"])
        b = build_probes("sac_jc", self.source, self.x[:19], self.y[:19])
        self.assertFalse(b.valid)
        self.assertTrue(b.prefix(10).valid)
        b = build_probes(
            "adv_tra", PixelRule(True), self.x[:2], self.y[:2], budget=10, max_adv_iterations=2
        )
        self.assertFalse(b.valid)
        self.assertEqual(b.metadata["selection"]["rejected_limit"], 2)
        b = build_probes("abf", self.source, self.x[:7], self.y[:7], budget=10, epsilon=0.2)
        self.assertFalse(b.valid)
        self.assertEqual(len(b.images), 0)
        self.assertGreater(b.metadata["selection"]["rejected_crossing"], 0)

    def test_repeatability_no_state_or_grad_changes(self):
        model = PixelRule()
        model.train()
        model.head.eval()
        model.head.weight.grad = torch.ones_like(model.head.weight)
        for name in STRIDE:
            kwargs = {"feature_layer": "features"} if name == "abf" else {}
            b = build_probes(name, model, self.x, self.y, seed=11, **kwargs)
            self.assertTrue(torch.equal(b.images, self.banks[name].images))
            self.assertTrue(model.training and not model.head.training)
            self.assertTrue((model.head.weight.grad == 1).all())
            self.assertIsNone(model.head.bias.grad)
            self.assertFalse(model.features._forward_hooks)
        with self.assertRaises(ValueError):
            build_probes("abf", model, self.x, self.y, feature_layer="missing")
        self.assertTrue(model.training and not model.head.training)


if __name__ == "__main__":
    unittest.main()
