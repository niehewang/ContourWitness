"""Offline binary segmenters. Inputs are float RGB in [0, 1], outputs are logits.

The three disjoint parameter groups are model.enc, model.up and model.last.
The classifier checkpoint is strictly loaded on CPU, then its head is discarded.
Explicit weights_dir=None is for synthetic checks without ImageNet files only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


# torchvision 0.20.1. Do not follow DEFAULT aliases or fetch weights at runtime.
WEIGHTS = {
    "resunet": models.ResNet18_Weights.IMAGENET1K_V1,
    "mbfpn": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
    "swinfpn": models.Swin_T_Weights.IMAGENET1K_V1,
}
CHECKSUMS = {
    "resunet": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "mbfpn": "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997",
    "swinfpn": "704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b",
}


def _load_local(model, arch, weights_dir):
    if weights_dir is None:
        return
    filename = WEIGHTS[arch].url.rsplit("/", 1)[-1]
    path = Path(weights_dir) / filename
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != CHECKSUMS[arch]:
            raise ValueError(f"SHA-256 mismatch for {path}: {digest.hexdigest()}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)


def _conv(i, o, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


def _resize(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class _Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def _normalize(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
            raise ValueError("Expected floating RGB input [N,3,H,W] in [0,1]")
        return (x - self.mu) / self.sd

    def _logits(self, features, shape):
        # Crop only on odd or padded sizes.
        z = F.interpolate(self.last(features), scale_factor=2, mode="bilinear", align_corners=False)
        h, w = shape
        return z[..., :h, :w]


class ResUNet(_Segmenter):
    """the segmenter, with unchanged layer names, initialization order and operations."""

    def __init__(self, weights_dir):
        super().__init__()
        b = models.resnet18(weights=None)
        _load_local(b, "resunet", weights_dir)
        self.enc = nn.ModuleList(
            [
                nn.Sequential(b.conv1, b.bn1, b.relu),
                nn.Sequential(b.maxpool, b.layer1),
                b.layer2,
                b.layer3,
                b.layer4,
            ]
        )
        dims = [(512, 256, 128), (128, 128, 96), (96, 64, 64), (64, 64, 32)]
        self.up = nn.ModuleList([nn.Sequential(_conv(a + b, c), _conv(c, c)) for a, b, c in dims])
        self.last = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        shape = x.shape[-2:]
        x = self._normalize(x)
        features = []
        for stage in self.enc:
            x = stage(x)
            features.append(x)
        for block, skip in zip(self.up, features[-2::-1]):
            x = block(torch.cat([_resize(x, skip), skip], dim=1))
        return self._logits(x, shape)


class _PyramidDecoder(nn.Module):
    """Four-scale top-down pyramid with a shared stride-two detail branch."""

    def __init__(self, channels):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c, 96, 1, bias=False), nn.BatchNorm2d(96)) for c in channels]
        )
        self.smooth = nn.ModuleList([_conv(96, 32) for _ in channels])
        self.fuse = _conv(4 * 32, 48)
        self.detail = _conv(3, 16, stride=2)
        self.refine = _conv(48 + 16, 32)

    def forward(self, image, features):
        levels = [project(f) for project, f in zip(self.lateral, features)]
        for i in (2, 1, 0):
            levels[i] = levels[i] + _resize(levels[i + 1], levels[i])
        maps = [block(x) for block, x in zip(self.smooth, levels)]
        fused = self.fuse(torch.cat([maps[0]] + [_resize(m, maps[0]) for m in maps[1:]], 1))
        detail = self.detail(image)
        return self.refine(torch.cat([_resize(fused, detail), detail], 1))


class PyramidSegmenter(_Segmenter):
    def __init__(self, arch, weights_dir):
        super().__init__()
        self.is_swin = arch == "swinfpn"
        if self.is_swin:
            b = models.swin_t(weights=None)
            _load_local(b, arch, weights_dir)
            # Keep NHWC inside Swin stages, including its pretrained final LayerNorm.
            f = b.features
            self.enc = nn.ModuleList([f[:2], f[2:4], f[4:6], nn.Sequential(f[6:8], b.norm)])
            channels = (96, 192, 384, 768)
        elif arch == "mbfpn":
            b = models.mobilenet_v3_large(weights=None)
            _load_local(b, arch, weights_dir)
            f = b.features
            self.enc = nn.ModuleList([f[:4], f[4:7], f[7:13], f[13:]])
            channels = (24, 40, 112, 960)
        else:
            raise ValueError(f"Unknown pyramid encoder {arch!r}")
        self.up = _PyramidDecoder(channels)
        self.last = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        shape = x.shape[-2:]
        image = self._normalize(x)
        # Swin patch embedding would drop incomplete border patches.
        if self.is_swin and (shape[0] % 4 or shape[1] % 4):
            image = F.pad(image, (0, -shape[1] % 4, 0, -shape[0] % 4))
        x = image
        features = []
        for stage in self.enc:
            x = stage(x)
            features.append(x.permute(0, 3, 1, 2) if self.is_swin else x)
        return self._logits(self.up(image, features), shape)


def build_model(arch: str, weights_dir: str | Path | None) -> nn.Module:
    """Create an offline segmenter. A missing or invalid requested file is fatal."""
    if arch == "resunet":
        return ResUNet(weights_dir)
    if arch in ("mbfpn", "swinfpn"):
        return PyramidSegmenter(arch, weights_dir)
    raise ValueError(f"Unsupported arch {arch!r}, choose one of {tuple(WEIGHTS)}")
