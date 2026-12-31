"""Frozen probe banks and hard-label evaluation. No candidate inference here."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import features
import torch

if __package__:
    from . import baselines as _base
else:  # The isolated run directory ships both modules side by side.
    import baselines as _base


METHODS = ("akh", "sac_jc", "adv_tra", "abf")
BUDGETS = (10, 20, 40)
_OPTIONS = dict(
    batch_size=8,
    jpeg_quality=25,
    max_adv_iterations=300,
    epsilon=8 / 255,
    margin_limit=1.0,
    feature_layer=None,
)
_FORMAT = "cw-e2-banks-v1"


def _cpu_tensor(tensor, dtype, name):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a CPU {dtype} tensor")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _array(tensor):
    return tensor.detach().contiguous().numpy()


def _provenance(model, x, y):
    return {
        "format": _FORMAT,
        "options": dict(_OPTIONS),
        "pool_shape": list(x.shape),
        "pool_x_sha256": _digest(_array(x).astype("<f4", copy=False)),
        "pool_y_sha256": _digest(_array(y)),
        "model_class": type(model).__qualname__,
        "versions": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "jpeg": features.version("jpg"),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "source_sha256": {
            path.name: _digest(path.read_bytes()) for path in (Path(__file__), Path(_base.__file__))
        },
    }


def _save(bank, directory, provenance):
    arrays = io.BytesIO()
    np.savez(
        arrays,
        source_masks=np.packbits(_array(bank.source_masks), axis=-1, bitorder="little"),
        support=np.packbits(_array(bank.support), axis=-1, bitorder="little"),
        anchors=_array(bank.anchors).astype("<i8", copy=False),
    )
    payload = arrays.getvalue()
    images = _array(bank.images).astype("<f4", copy=False)
    # N may be zero. Empty rows must not be padded to the requested budget.
    meta = {
        **provenance,
        "metadata": bank.metadata,
        "prefixes": {},
        "mask_shape": list(bank.source_masks.shape),
        "bitorder": "little",
        "images_sha256": _digest(images) if len(images) else _digest(b""),
        "image_sha256": [_digest(image) for image in images],
        "npz_sha256": _digest(payload),
    }
    for q in BUDGETS:
        prefix = bank.prefix(q)
        meta["prefixes"][str(q)] = {
            k: prefix.metadata[k] for k in ("budget", "n_queries", "n_groups", "valid", "reason")
        }
    manifest = json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    # Commit the manifest last. A reader checks the exact corresponding archive.
    for suffix, data in ((".npz", payload), (".json", manifest)):
        path = directory / (bank.method + suffix)
        tmp = directory / (bank.method + suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def make_banks(model, x, y, seed, outdir):
    """Build each 40-image owner bank once and write image-free audit artifacts."""
    _cpu_tensor(x, torch.float32, "x")
    _cpu_tensor(y, torch.bool, "y")
    if (
        x.ndim != 4
        or x.shape[:2] != (80, 3)
        or x.shape[2] != x.shape[3]
        or x.shape[-1] == 0
        or y.shape != (80, 1, *x.shape[-2:])
    ):
        raise ValueError("Expected x[80,3,S,S] and y[80,1,S,S]")
    if torch.is_inference_mode_enabled():
        raise ValueError("Call make_banks outside inference_mode for source input gradients")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    x, y = x.detach().contiguous(), y.detach().contiguous()
    provenance = _provenance(model, x, y)
    banks = {}
    for method in METHODS:
        bank = _base.build_probes(method, model, x, y, budget=40, seed=int(seed), **_OPTIONS)
        _save(bank, directory, provenance)
        banks[method] = bank
    return banks


def load_scoring_bank(outdir, method):
    """Reload a bank only for scoring. Its images have zero channels by design."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    directory = Path(outdir)
    meta = json.loads((directory / f"{method}.json").read_text(encoding="utf-8"))
    data = (directory / f"{method}.npz").read_bytes()
    if meta["format"] != _FORMAT or meta["npz_sha256"] != _digest(data):
        raise ValueError("Invalid bank format or mismatched archive SHA-256")
    m = meta["metadata"]
    n, c, h, w = meta["mask_shape"]
    if (
        m["method"] != method
        or m["budget"] != 40
        or m["n_queries"] != n
        or not 0 <= n <= 40
        or n != len(m["groups"]) * _base.STRIDE[method]
        or n != len(meta["image_sha256"])
        or (c, h) != (1, w)
        or meta["pool_shape"] != [80, 3, h, w]
        or meta["bitorder"] != "little"
    ):
        raise ValueError("Inconsistent bank metadata")
    with np.load(io.BytesIO(data), allow_pickle=False) as raw:

        def restore(key):
            a = raw[key]
            if a.dtype != np.uint8 or a.shape != (n, c, h, (w + 7) // 8):
                raise ValueError(f"Invalid packed {key}")
            unpacked = np.unpackbits(a, axis=-1, count=w, bitorder="little")
            return torch.from_numpy(unpacked.view(np.bool_))

        masks = restore("source_masks")
        support = restore("support")
        anchors = torch.from_numpy(raw["anchors"])
    if anchors.shape != (n,) or anchors.dtype != torch.int64:
        raise ValueError("Invalid anchors")
    # ProbeSet.prefix uses the first dimension for cardinality. Do not invent RGB.
    return _base.ProbeSet(method, torch.empty(n, 0, h, w), masks, support, anchors, m)


@torch.no_grad()
def evaluate(bank, candidate):
    """Score the actual candidate responses in bank order, including short banks."""
    _cpu_tensor(candidate, torch.bool, "candidate")
    if bank.method not in METHODS or bank.metadata["budget"] != 40:
        raise ValueError("Expected a full construction bank with budget 40")
    if candidate.shape != bank.source_masks.shape:
        raise ValueError(f"Expected all available responses {tuple(bank.source_masks.shape)}")
    # One contiguous view per candidate. Each prefix shares storage with its parent.
    # SAC-JC must recompute its own q x q relation statistics at each budget.
    candidate = candidate.contiguous()
    return {
        str(q): _base.score_probes(bank if q == 40 else bank.prefix(q), candidate[:q]) for q in BUDGETS
    }
