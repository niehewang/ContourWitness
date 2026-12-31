"""Offline FIVES split using retinal structure inside the redacted field."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from . import cohorts as _base
else:
    import cohorts as _base

SIZES = _base.SIZES
ROLES = _base.ROLES
representative_indices = _base.representative_indices
validate_cohort = _base.validate_cohort


def _interior(images):
    """Grayscale high-pass proxies for matching only, never model inputs."""
    side = images.shape[1]
    width = side // 2
    start = (side - width) // 2
    region = slice(start, start + width)
    proxies = np.empty((len(images), width, width), dtype=np.uint8)
    for i, image in enumerate(images):
        # Crop first so that filtering cannot import redaction edges.
        green = image[region, region, 1].astype(np.float32)
        low = gaussian_filter(green, sigma=side / 64.0, mode="reflect")
        proxies[i] = np.clip(np.rint(128.0 + (green - low)), 0, 255).astype(np.uint8)
    return proxies


def _retinal_components(x, rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    first_group, first_hash = {}, {}
    for i, row in enumerate(rows):
        # Keep all official/test links and exact full redacted RGB duplicates.
        join(i, first_group.setdefault(row["source_group"], i))
        digest = sha256(np.ascontiguousarray(x[i])).hexdigest()
        join(i, first_hash.setdefault(digest, i))
        row.update(cohort="fives", input_sha256=digest, near_links=[])
    seen = set()
    for i, j, view, op, corr, distance in _base._near_links(_interior(x)):
        if (i, j) in seen:
            continue
        seen.add((i, j))
        join(i, j)
        for left, right in ((i, j), (j, i)):
            rows[left]["near_links"].append(
                dict(
                    id=rows[right]["id"],
                    view="green_hp_" + view,
                    op=op,
                    corr=round(corr, 8),
                    hamming=distance,
                )
            )
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    return list(groups.values())


def load_cohort(name, inputs, size):
    """Drop-in interface. Only FIVES changes the near-image matching signal."""
    if name != "fives":
        return _base.load_cohort(name, inputs, size)
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048:
        raise ValueError("Expected integer side between 32 and 2048")
    x, y, rows = _base._load(name, Path(inputs), size)
    _base._assign(name, rows, _retinal_components(x, rows))
    validate_cohort(x, y, rows, include_order=False)
    return x, y, rows
