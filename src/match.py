"""Compare two aligned stacks of hard masks with a common image order."""

import argparse
from pathlib import Path
import json
import numpy as np
import geometry as geom
import quotient as morph


def compare(source, candidate):
    """Return trial scores for two boolean arrays [images, height, width]."""
    x, y = np.asarray(source), np.asarray(candidate)
    if x.dtype != bool or y.dtype != bool:
        raise TypeError("Both stacks must be boolean")
    if x.ndim != 3 or x.shape != y.shape or min(x.shape) < 1:
        raise ValueError("Expected identical nonempty [N,H,W] stacks")
    k = morph.infer(y)
    raw = np.stack([geom.score_pair(a, b) for a, b in zip(x, y)])
    canonical = (
        np.stack(
            [
                geom.from_fields(morph.field_source(a, k), morph.field_candidate(b, k))
                for a, b in zip(x, y)
            ]
        )
        if k
        else raw
    )
    return dict(
        images=len(x),
        dice=float(raw[:, 12].mean()),
        cw=float(raw[:, 8].mean()),
        qcw=float(canonical[:, 8].mean()),
        signed_radius=int(k),
        valid_pairs=int(raw[:, 17].sum()),
    )


def example():
    """Ten synthetic shapes with a coherent outward displacement."""
    y, x = np.indices((80, 96))
    masks = []
    for i in range(10):
        a = ((x - 42 - i) / 24) ** 2 + ((y - 39) / (20 + i)) ** 2 <= 1
        a[10:44, 38 + i : 43 + i] = False
        a[55:60, 15 + i : 23 + i] = True
        masks.append(a)
    src = np.stack(masks)
    return src, np.stack([morph.op(a, 2) for a in src])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "masks",
        type=Path,
        nargs="*",
        help="source.npy candidate.npy or no arguments for a synthetic example",
    )
    files = parser.parse_args().masks
    if len(files) not in (0, 2):
        parser.error("Pass exactly two arrays, or no arguments")
    a, b = [np.load(f, allow_pickle=False) for f in files] if files else example()
    print(json.dumps(compare(a, b), indent=2))


if __name__ == "__main__":
    main()
