"""Replay the ten-query dense readouts on candidate hard masks only.

The source templates and supports are the saved enrollment artifacts. A fresh
candidate response from its own parent must never replace those templates.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np


METHODS = ("akh", "sac_jc", "abf", "adv_tra")
STAGES = ("native", "d2", "e2", "ft6", "ft6d2")
STRIDES = (1, 1, 2, 5)
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)


@dataclass
class _Source:
    masks: np.ndarray
    support: np.ndarray
    sizes: np.ndarray
    gram: np.ndarray | None


@dataclass
class Bank:
    owners: int
    roots: int
    indices: tuple
    valid: dict
    sources: dict
    packed: dict
    gold: np.ndarray


def _gram(packed):
    """Binary one-hot Gram, including both classes and all diagonal terms."""
    bits = packed.reshape(10, -1)
    differences = bits[:, None, :] ^ bits[None, :, :]
    counts = np.bitwise_count(differences) if hasattr(np, "bitwise_count") else _POPCOUNT[differences]
    return 1.0 - counts.sum(axis=-1, dtype=np.int64) / (8 * bits.shape[1])


def _unpack(bits):
    return np.unpackbits(bits, axis=-1, bitorder="little").view(np.bool_)


def _source(raw, meta, method, n):
    stride = STRIDES[method]
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        src, support, anchors = (data[k] for k in ("source_masks", "support", "anchors"))
    if (
        src.ndim != 4
        or src.shape[:2] != (n, 1)
        or src.dtype != np.uint8
        or support.shape != src.shape
        or support.dtype != np.uint8
        or anchors.shape != (n,)
        or anchors.dtype != np.int64
    ):
        raise ValueError("Malformed packed source masks, supports or anchors")
    h, w = src.shape[2], 8 * src.shape[3]
    if h != w or meta["mask_shape"] != [n, 1, h, w]:
        raise ValueError("Source mask grid does not match its enrollment")
    src = src[:10, 0]
    support = _unpack(support[:10, 0])
    selected = support[::stride].copy()
    sites = anchors[:10:stride]
    if not np.array_equal(support, np.repeat(selected, stride, axis=0)) or not np.array_equal(
        anchors[:10], np.repeat(sites, stride)
    ):
        raise ValueError("A frozen group changes support or anchor within its prefix")
    sizes = selected.sum(axis=(1, 2), dtype=np.int64)
    if method == 1:
        if not selected.all():
            raise ValueError("SAC-JC requires full-frame support")
    elif (
        np.any(sites < 0)
        or np.any(sites >= h * w)
        or not selected.reshape(len(sites), -1)[np.arange(len(sites)), sites].all()
    ):
        raise ValueError("Source anchor is outside its support")
    return _Source(_unpack(src), selected, sizes, _gram(src) if method == 1 else None)


def load(root: Path, key: str) -> Bank:
    """Load only the frozen mask banks, retained responses and score controls.

    Retained root IDs keep their original values. Calibration roots 4..7 of
    the 16-root design are excluded. Each input is checked against inventory.
    """
    if not re.fullmatch(r"[A-Za-z0-9_]+", key):
        raise ValueError("Invalid block key")
    root = Path(root)
    inventory = json.loads((root / "inventory.json").read_bytes())

    def verified(name):
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != inventory[name]["sha"]:
            raise ValueError("SHA-256 mismatch for " + name)
        return raw

    block = json.loads(verified(key + "_banks.json"))
    r, m = block["owner_count"], block["roots"]
    if (
        (r, m) not in ((2, 6), (4, 16))
        or tuple(block["methods"]) != METHODS
        or tuple(block["external_policies"]) != STAGES + ("t35", "t65", "ft1")
    ):
        raise ValueError("Unexpected roots, method order or policy order")
    indices = tuple(i for i in range(m) if m == 6 or i < 4 or i >= 8)
    with np.load(io.BytesIO(verified(key + "_comparison.npz")), allow_pickle=False) as arr:
        gold = arr["scores"]
    if gold.dtype != np.float64 or gold.shape != (r, m, 8, 3, 4, 3):
        raise ValueError("Malformed comparison table")
    gold = gold[:, :, :5, 0, :, 0].copy()
    starts, sources, valid = {}, {}, {}
    pos = 0
    for owner in range(r):
        for h, method in enumerate(METHODS):
            tag = owner, h
            n = block["queries"][f"{owner}_{method}"]
            if not isinstance(n, int) or not 0 <= n <= 40 or n % STRIDES[h]:
                raise ValueError("Invalid number of complete queries")
            starts[tag] = pos
            pos += n  # Full saved span, including unused suffixes and short banks.
            stem = f"{key}_{owner:02d}/{method}"
            meta = json.loads(verified(stem + ".json"))
            valid[tag] = n >= 10
            if (
                meta["bitorder"] != "little"
                or meta["format"] != "cw-e2-banks-v1"
                or meta["metadata"]["method"] != method
                or meta["metadata"]["n_queries"] != n
                or meta["prefixes"]["10"]["valid"] != valid[tag]
            ):
                raise ValueError("Inconsistent source manifest for " + stem)
            expected = gold[owner, :, :, h]
            if not valid[tag]:
                if not np.isnan(expected).all():
                    raise ValueError("Short bank has a nonmissing reference score")
                continue
            if not np.isfinite(expected).all():
                raise ValueError("Missing reference for a ten-query bank")
            raw = verified(stem + ".npz")
            if meta["npz_sha256"] != inventory[stem + ".npz"]["sha"]:
                raise ValueError("Enrollment payload hash disagrees with inventory")
            sources[tag] = _source(raw, meta, h, n)
    if pos + block["n_natural"] != block["n_total"]:
        raise ValueError("External query offsets do not cover the recorded bank")
    packed = {}
    for idx in indices:
        with np.load(io.BytesIO(verified(f"{key}_ext_{idx:02d}.npz")), allow_pickle=False) as arr:
            hard = arr["hard"]
        if (
            hard.ndim != 4
            or hard.dtype != np.uint8
            or hard.shape[:2] != (8, pos)
            or hard.shape[2] != hard.shape[3] * 8
        ):
            raise ValueError("Invalid candidate response shape")
        for (owner, h), source in sources.items():
            if source.masks.shape[1] != hard.shape[2]:
                raise ValueError("Candidate grid differs from registration")
            start = starts[owner, h]
            packed[owner, h, idx] = hard[:5, start : start + 10].copy()
        del hard
    return Bank(r, m, indices, valid, sources, packed, gold)


def _check(bank, owner, method):
    if not bank.valid.get((owner, method), False):
        raise ValueError("Unknown owner/method or fewer than ten available queries")


def get(bank: Bank, owner: int, method: int, idx: int, stage: int) -> np.ndarray:
    """Return an independent bool [10,H,W] array for a retained root."""
    _check(bank, owner, method)
    if idx not in bank.indices or stage not in range(5):
        raise ValueError("Unavailable root or policy")
    return _unpack(bank.packed[owner, method, idx][stage])


def score(bank: Bank, owner: int, method: int, masks: np.ndarray) -> float:
    """Dense agreement for one ten-image prefix, with fixed source support."""
    _check(bank, owner, method)
    src = bank.sources[owner, method]
    if not isinstance(masks, np.ndarray) or masks.dtype != np.bool_:
        raise TypeError("Candidate masks must be a boolean NumPy array")
    if masks.shape != src.masks.shape:
        raise ValueError("Expected the complete [10,H,W] prefix on the enrolled grid")
    if method == 1:
        gram = _gram(np.packbits(masks, axis=-1, bitorder="little"))
        return 1.0 - float(np.abs(src.gram - gram).mean())
    step = STRIDES[method]
    eq = (src.masks == masks).reshape(-1, step, *masks.shape[1:])
    if method == 0:
        total = (eq[:, 0] & src.support).sum(axis=(1, 2), dtype=np.int64)
    elif method == 2:
        # Both endpoints must agree for the transition term.
        last = eq[:, 1] & src.support
        both = eq[:, 0] & last
        total = 0.5 * (last.sum(axis=(1, 2)) + both.sum(axis=(1, 2)))
    else:
        # Divide per site first, including masked zero terms, as in ext_fast.
        matches = eq.sum(axis=1, dtype=np.uint8) * src.support
        total = (matches.astype(np.float64) / step).sum(axis=(1, 2))
    return float((total / src.sizes).mean())


def test(bank: Bank) -> dict:
    """Verify every retained method/owner/root/stage against the dense control."""
    result = {"n": 0, "max_abs_error": 0.0, "by_method": {}, "n_short_banks": 0}
    for h, name in enumerate(METHODS):
        counts = {"n": 0, "max_abs_error": 0.0, "n_exact": 0}
        for owner in range(bank.owners):
            if not bank.valid[owner, h]:
                result["n_short_banks"] += 1
                continue
            for idx in bank.indices:
                for stage in range(5):
                    value = score(bank, owner, h, get(bank, owner, h, idx, stage))
                    expected = float(bank.gold[owner, idx, stage, h])
                    diff = abs(value - expected)
                    if not diff <= 1e-12:
                        raise ValueError(
                            f"Dense mismatch {owner=} {name=} {idx=} {stage=} " f"{value=} {expected=}"
                        )
                    counts["n"] += 1
                    counts["n_exact"] += int(diff == 0.0)
                    counts["max_abs_error"] = max(counts["max_abs_error"], diff)
        result["by_method"][name] = counts
        result["n"] += counts["n"]
        result["max_abs_error"] = max(result["max_abs_error"], counts["max_abs_error"])
    return result
