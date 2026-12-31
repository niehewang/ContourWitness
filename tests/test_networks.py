"""CPU-only contracts. No datasets, downloaded files, training or model selection."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import _feature_hook, _features_at, build_probes
from src.networks import CHECKSUMS, WEIGHTS, _load_local, build_model


GROUPS = {
    "resunet": (11176512, 1512704, 33),
    "mbfpn": (2971952, 295024, 33),
    "swinfpn": (27519354, 324208, 33),
}


class ReferenceSegmenter(nn.Module):
    """Independent snapshot of the segmenter with the weights read omitted."""

    def __init__(self):
        super().__init__()
        b = models.resnet18(weights=None)
        self.enc = nn.ModuleList(
            [
                nn.Sequential(b.conv1, b.bn1, b.relu),
                nn.Sequential(b.maxpool, b.layer1),
                b.layer2,
                b.layer3,
                b.layer4,
            ]
        )

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

        self.up = nn.ModuleList(
            [
                nn.Sequential(blk(a + b, c), blk(c, c))
                for a, b, c in [(512, 256, 128), (128, 128, 96), (96, 64, 64), (64, 64, 32)]
            ]
        )
        self.last = nn.Conv2d(32, 1, 1)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        x = (x - self.mu) / self.sd
        fs = []
        for layer in self.enc:
            x = layer(x)
            fs.append(x)
        for layer, y in zip(self.up, fs[-2::-1]):
            x = layer(
                torch.cat(
                    [F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False), y], 1
                )
            )
        return F.interpolate(self.last(x), scale_factor=2, mode="bilinear", align_corners=False)


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        cls.rng = torch.get_rng_state()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        torch.set_rng_state(cls.rng)

    @torch.no_grad()
    def test_e1_exact(self):
        torch.manual_seed(22)
        ref = ReferenceSegmenter().eval()
        torch.manual_seed(22)
        net = build_model("resunet", None).eval()
        old = ref.state_dict()
        new = net.state_dict()
        self.assertEqual(list(old), list(new))
        for name, value in old.items():
            self.assertTrue(torch.equal(value, new[name]), name)
        net.load_state_dict(old, strict=True)
        for size in (160, 224, 320):
            x = torch.rand(1, 3, size, size)
            self.assertTrue(torch.equal(ref(x), net(x)), size)

    @torch.no_grad()
    def test_geometry_and_abf_features(self):
        torch.manual_seed(4)
        for arch in GROUPS:
            net = build_model(arch, None).eval().to(memory_format=torch.channels_last)
            self.assertIsInstance(net.last, nn.Conv2d)
            self.assertEqual(net.last.kernel_size, (1, 1))
            self.assertEqual(net.last.out_channels, 1)
            self.assertEqual(net.last.in_channels, 32)
            for size in (224, 320):
                with self.subTest(arch=arch, size=size):
                    x = torch.rand(2, 3, size, size).contiguous(memory_format=torch.channels_last)
                    with _feature_hook(net, None) as (cache, desc):
                        z = net(x)
                    self.assertEqual(z.shape, (2, 1, size, size))
                    self.assertTrue(z.isfinite().all())
                    self.assertEqual(desc, {"feature_layer": "last", "feature_side": "input"})
                    self.assertFalse(net.last._forward_hooks)
                    feat = cache["features"]
                    self.assertEqual(feat.shape, (2, 32, size // 2, size // 2))
                    # ABF's bilinear sample followed by the head must recover the
                    # source logit at the same full-resolution pixel, even at borders.
                    index = torch.tensor([size * size - 1, (size // 2 + 3) * size + 6])
                    sampled = _features_at(feat, index, (size, size))
                    predicted = F.linear(
                        torch.from_numpy(sampled).float(), net.last.weight.flatten(1), net.last.bias
                    )
                    torch.testing.assert_close(
                        predicted, z.flatten(1).gather(1, index[:, None]), rtol=2e-5, atol=2e-5
                    )
            self.assertEqual(net(torch.rand(1, 3, 129, 157)).shape, (1, 1, 129, 157))
            with self.assertRaises(ValueError):
                net(torch.zeros(1, 1, 224, 224))
            with self.assertRaises(ValueError):
                net(torch.zeros(1, 3, 224, 224, dtype=torch.uint8))

    def test_disjoint_exhaustive_and_connected_groups(self):
        torch.manual_seed(61)
        for arch, expected in GROUPS.items():
            with self.subTest(arch=arch):
                net = build_model(arch, None).train()
                groups = [list(g.parameters()) for g in (net.enc, net.up, net.last)]
                params = [p for group in groups for p in group]
                ids = [id(p) for p in params]
                self.assertEqual(len(set(ids)), len(ids))
                self.assertEqual(set(ids), {id(p) for p in net.parameters()})
                self.assertEqual(tuple(sum(p.numel() for p in g) for g in groups), expected)
                self.assertTrue(all(p.requires_grad for p in params))
                x = torch.rand(2, 3, 96, 96, requires_grad=True)
                value = net(x).square().mean()
                gradients = torch.autograd.grad(value, [x] + params)
                self.assertTrue(all(g.isfinite().all() for g in gradients))
                self.assertTrue(gradients[0].abs().sum() > 0)
                self.assertTrue(all(p.grad is None for p in params))

    def test_cpu_autocast_and_input_gradient(self):
        torch.manual_seed(7)
        for arch in GROUPS:
            with self.subTest(arch=arch):
                net = build_model(arch, None).train().to(memory_format=torch.channels_last)
                x = torch.rand(2, 3, 96, 96).contiguous(memory_format=torch.channels_last)
                x.requires_grad_(True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    z = net(x)
                (grad,) = torch.autograd.grad(z.float().square().mean(), x)
                self.assertEqual(z.shape, (2, 1, 96, 96))
                self.assertTrue(torch.isfinite(z).all())
                self.assertTrue(torch.isfinite(grad).all())

    def test_probe_integration(self):
        torch.manual_seed(19)
        for arch in GROUPS:
            with self.subTest(arch=arch):
                net = build_model(arch, None).eval()
                x = torch.rand(1, 3, 96, 96)
                with torch.no_grad():
                    y = net(x) >= 0
                for key in ("akh", "sac_jc", "abf", "adv_tra"):
                    bank = build_probes(
                        key,
                        net,
                        x,
                        ~y if key == "akh" else y,
                        budget=10,
                        batch_size=1,
                        max_adv_iterations=1,
                    )
                    # A single case deliberately cannot fill a scientific budget.
                    self.assertFalse(bank.valid)
                    self.assertEqual(bank.source_masks.shape, (len(bank.images), 1, 96, 96))
                    if key == "abf":
                        self.assertEqual(bank.metadata["selection"]["feature_layer"], "last")
                    if key in ("abf", "adv_tra"):
                        self.assertGreater(bank.metadata["source_backward_images"], 0)
                    self.assertFalse(net.last._forward_hooks)
                    self.assertFalse(net.training)
                    self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_offline_loading_and_integrity(self):
        import hashlib
        import io

        with self.assertRaises(ValueError):
            build_model("other", None)
        for arch, filename in {
            "resunet": "resnet18-f37072fd.pth",
            "mbfpn": "mobilenet_v3_large-5c1a4163.pth",
            "swinfpn": "swin_t-704ceda3.pth",
        }.items():
            self.assertEqual(WEIGHTS[arch].url, "https://download.pytorch.org/models/" + filename)
            self.assertRegex(CHECKSUMS[arch], r"^[0-9a-f]{64}$")
            self.assertIn(CHECKSUMS[arch][:8], filename)
            with patch.object(Path, "open", side_effect=FileNotFoundError):
                with self.assertRaises(FileNotFoundError):
                    _load_local(nn.Identity(), arch, Path("."))
            with patch.object(Path, "open", return_value=io.BytesIO(b"bad")), patch(
                "torch.load"
            ) as load:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    _load_local(nn.Identity(), arch, Path("."))
                load.assert_not_called()
        # Check the strict loading path with an in-memory toy state dict.
        src = nn.Linear(2, 3)
        buf = io.BytesIO()
        torch.save(src.state_dict(), buf)
        data = buf.getvalue()
        with patch.dict(CHECKSUMS, resunet=hashlib.sha256(data).hexdigest()):
            dst = nn.Linear(2, 3)
            with patch.object(Path, "open", return_value=io.BytesIO(data)):
                _load_local(dst, "resunet", ".")
            self.assertTrue(torch.equal(src.weight, dst.weight))
            with patch.object(Path, "open", return_value=io.BytesIO(data)):
                with self.assertRaises(RuntimeError):
                    _load_local(nn.Linear(2, 4), "resunet", ".")


if __name__ == "__main__":
    unittest.main()
