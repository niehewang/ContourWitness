"""CPU geometry for one hard-mask pair, with reusable signed-distance fields."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt


NAMES = [
    "self_center",
    "source_mae",
    "symmetric_center",
    "normal",
    "transport",
    "normal_only",
    "profile",
    "peak",
    "coherent_peak",
    "one_sided_peak",
    "zero_coherent",
    "zero_peak",
    "dice",
    "iou",
    "pixel_agreement",
    "band_size",
    "offset",
    "support_valid",
]
INDEX = {key: i for i, key in enumerate(NAMES)}
GRID = np.arange(-4.0, 4.01, 0.5, dtype=np.float32)
GRID.flags.writeable = False
_PREFERENCE = np.array(sorted(range(len(GRID)), key=lambda i: (abs(GRID[i]), GRID[i])))
_ZERO = int(_PREFERENCE[0])


class Field(NamedTuple):
    """Read-only snapshot, positive signed distance inside, gx along columns."""

    mask: np.ndarray
    distance: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    length: np.ndarray
    band: np.ndarray
    band_count: int
    area: int


def _mask(mask):
    x = np.asarray(mask)
    if x.ndim != 2 or x.dtype != bool:
        raise TypeError("Expected a 2-D boolean mask")
    if min(x.shape) == 0:
        raise ValueError("Mask axes must be nonempty")
    return x


def build_field(mask):
    """Snapshot an input for repeated queries. Nothing is cached globally."""
    m = _mask(mask).copy(order="C")
    area = int(np.count_nonzero(m))
    if area == 0 or area == m.size:
        d = np.full(m.shape, (1 if area else -1) * max(m.shape), dtype=np.float32)
    else:
        d = np.where(m, distance_transform_edt(m) - 0.5, 0.5 - distance_transform_edt(~m)).astype(
            np.float32
        )
    # np.gradient has no finite difference on an axis of length one.
    gx = np.gradient(d, axis=1) if d.shape[1] > 1 else np.zeros_like(d)
    gy = np.gradient(d, axis=0) if d.shape[0] > 1 else np.zeros_like(d)
    length = np.hypot(gx, gy)
    band = np.abs(d) <= 4.0
    for arr in (m, d, gx, gy, length, band):
        arr.flags.writeable = False
    return Field(m, d, gx, gy, length, band, int(np.count_nonzero(band)), area)


def _best_index(curve):
    # Only exact ties use this order: 0, -0.5, +0.5, ..., -4, +4.
    return int(_PREFERENCE[np.argmax(curve[_PREFERENCE])])


def _gaussian(delta):
    # One C-contiguous float32 buffer. The row-major reduction matches the reference implementation.
    z = delta[None, :] - GRID[:, None]
    z /= 1.5
    np.square(z, out=z)
    z *= -0.5
    np.exp(z, out=z)
    return z


def _score(a, b, render=False):
    if not isinstance(a, Field) or not isinstance(b, Field):
        raise TypeError("Use build_field on both masks before from_fields")
    if a.mask.shape != b.mask.shape:
        raise ValueError("Mask dimensions differ")
    out = np.zeros(len(NAMES), dtype=np.float64)
    intersection = int(np.count_nonzero(a.mask & b.mask))
    total = a.area + b.area
    union = total - intersection
    band = a.band | b.band
    count = int(np.count_nonzero(band))
    valid = a.band_count >= 16 and b.band_count >= 16
    out[12:] = (
        2 * intersection / total if total else 1.0,
        intersection / union if union else 1.0,
        (a.mask.size - total + 2 * intersection) / a.mask.size,
        count,
        0.0,
        float(valid),
    )
    if render:
        maps = dict(
            source_mask=a.mask,
            candidate_mask=b.mask,
            source_distance=a.distance,
            candidate_distance=b.distance,
            source_gx=a.gx,
            source_gy=a.gy,
            candidate_gx=b.gx,
            candidate_gy=b.gy,
            source_band=a.band,
            candidate_band=b.band,
            band=band,
            delta=a.distance - b.distance,
            grid=GRID,
            scores=out,
            support_valid=bool(valid),
            offset=0.0,
        )
        for key in ("positive_dot", "normal_sq", "kernel", "product"):
            maps[key] = np.zeros(a.mask.shape, dtype=np.float32)
        for key in ("peak_profile", "coherent_profile"):
            maps[key] = np.zeros_like(GRID)
    if not valid:
        return maps if render else out

    # Reuse one sorted flattened union for all gathers. No mask-dependent
    # reordering: the reference reductions use exactly this C pixel order.
    ids = np.flatnonzero(band)
    left, right = a.band.ravel()[ids], b.band.ravel()[ids]
    dif = a.distance.ravel()[ids] - b.distance.ravel()[ids]
    u = dif if a.band_count == count else dif[left]
    v = dif if b.band_count == count else dif[right]
    dx, dy = a.gx.ravel()[ids], a.gy.ravel()[ids]
    ex, ey = b.gx.ravel()[ids], b.gy.ravel()[ids]
    dot = dx * ex + dy * ey
    length = a.length.ravel()[ids] * b.length.ravel()[ids]
    positive = np.clip(dot / np.maximum(length, 1e-5), 0, 1)
    align = positive**2

    l = np.median(u)
    m = l if u is dif else np.median(dif)
    mc = (l + (m if v is dif else np.median(v))) * 0.5
    centered = np.abs(dif - m)
    quant = np.exp(-centered / 2.0)
    source_error = np.abs(u - l)
    out[:7] = (
        np.exp(-source_error / 2.0).mean(),
        -source_error.mean(),
        quant.mean(),
        (quant * align).mean(),
        0.5 * (np.exp(-abs(u - mc) / 2.0).mean() + np.exp(-abs(v - mc) / 2.0).mean()),
        align.mean(),
        np.exp(-centered / 0.7).mean(),
    )

    kernel = _gaussian(dif)
    curve = kernel.mean(axis=1)
    # Gather a contiguous submatrix so that NumPy performs the same rowwise
    # float32 reductions as it would on a freshly computed source-only bank.
    one_side = curve.max() if u is dif else np.take(kernel, np.flatnonzero(left), axis=1).mean(1).max()
    if render:
        products = kernel * align
    else:
        products = kernel
        products *= align
    coherent = products.mean(axis=1)
    k = _best_index(coherent)
    out[7:12] = (curve.max(), coherent[k], one_side, coherent[_ZERO], curve[_ZERO])
    out[16] = GRID[k]
    if not render:
        return out
    maps.update(offset=float(GRID[k]), peak_profile=curve, coherent_profile=coherent)
    for key, values in (
        ("positive_dot", positive),
        ("normal_sq", align),
        ("kernel", kernel[k]),
        ("product", products[k]),
    ):
        maps[key].ravel()[ids] = values
    return maps


def score_pair(source, candidate):
    """One pair of same-size boolean masks. The result is indexed by NAMES."""
    a, b = _mask(source), _mask(candidate)
    if a.shape != b.shape:
        raise ValueError("Mask dimensions differ")
    return from_fields(build_field(a), build_field(b))


def from_fields(a, b):
    """As score_pair, using two Field snapshots without recomputing the EDT."""
    return _score(a, b)


def visual_fields(a, b):
    """Reconstruct the same scores, full signed fields, bands and pixel maps.

    Accept either boolean masks or Field snapshots. Positive cosine, squared
    cosine, Gaussian kernel and product are zero outside the union or when
    support fails. The offset is a single shared maximizer, never per pixel.
    Array components are in image coordinates, x right and y down.
    """
    if not isinstance(a, Field):
        a = build_field(a)
    if not isinstance(b, Field):
        b = build_field(b)
    return _score(a, b, render=True)
