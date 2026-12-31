"""Summarize contour displacements, ranking reversals and task quality at ten queries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import report_scores as report
    from .statistics_cw import compare, wins
else:
    import report_scores as report
    from statistics_cw import compare, wins


CW = report.NAMES.index("coherent_peak")
DICE = report.NAMES.index("dice")
PEAK = report.NAMES.index("peak")
ORBIT = report.NAMES.index("orbit_fixed")
GRID = np.arange(-4.0, 4.01, 0.5)
CONDITIONS = {
    "shift": [1, 2],
    "adapt": [3, 4],
    "ft6": [3],
    "ft6d2": [4],
    "threshold": [5, 6],
    "ft1": [7],
    "all_interventions": list(range(1, 15)),
}


def mean(arr):
    return float(np.mean(arr))


def numerical(data, key):
    """Return per-policy counts against native opponents for one domain and architecture."""
    core, _, _, quality = data
    matrix = report.collapse(data, 10)[None]
    owners = core.shape[0]
    first_test = 8 if owners == 4 else 2
    idx = np.arange(owners)
    source = core[idx, idx, :, :10]
    rival = core[:, first_test:, 0, :10]
    area = (320 if key.startswith("fives_") else 224) ** 2
    policies = list(range(len(report.POL)))
    cw, dice, peak, orbit = [wins(matrix, h, policies)[0] for h in (CW, DICE, PEAK, ORBIT)]
    native = quality[:owners, 0, :, 0].mean(-1)
    rival_scores = rival[..., CW].mean(-1)
    rows = {}
    for p, policy in enumerate(report.POL):
        pairs = source[:, p]
        valid = pairs[..., report.CORE.index("support_valid")] > 0
        offsets = pairs[..., report.CORE.index("offset")][valid]
        counts = np.histogram(offsets, np.arange(-4.25, 4.5, 0.5))[0]
        if counts.sum() != valid.sum():
            raise ValueError("Offset outside the search grid")
        margin = pairs[..., CW].mean(-1)[:, None] - rival_scores
        task_dice = quality[:owners, p, :, 0].mean(-1)
        task_bf = quality[:owners, p, :, 1].mean(-1)
        good, bad = cw[:, p] == 1, cw[:, p] == 0
        # A strict reversal requires opposite, nonzero margins. Ties still receive half credit.
        rows[policy] = dict(
            dice=mean(task_dice),
            bf=mean(task_bf),
            delta_dice=mean(task_dice - native),
            dice_kept=int(((task_dice - native) >= -0.05).sum()),
            invalid_support=int((~valid).sum()),
            support_total=int(valid.size),
            offset_hist=counts.tolist(),
            positive_direction_loss=mean(pairs[..., PEAK] - pairs[..., CW]),
            negative_direction_loss=mean(rival[..., PEAK] - rival[..., CW]),
            s_margin=mean(margin),
            wins=mean(cw[:, p]),
            pairs=int(cw[:, p].size),
            reversals=int((dice[:, p] == 0).sum()),
            recoveries=int(((dice[:, p] == 0) & good).sum()),
            lost=int(((dice[:, p] == 1) & bad).sum()),
            angular_gain=int(((peak[:, p] == 0) & good).sum()),
            angular_loss=int(((peak[:, p] == 1) & bad).sum()),
            orbit_gain=int(((orbit[:, p] == 0) & good).sum()),
            orbit_loss=int(((orbit[:, p] == 1) & bad).sum()),
            empty=mean(quality[:, p, :, 2] == 0),
            full=mean(quality[:, p, :, 2] == area),
        )
    return rows


def contrasts(matrix):
    """Use identical resampled model pairs for CW and each comparison method."""
    result = {}
    for name, policies in CONDITIONS.items():
        cols = [
            PEAK,
            DICE,
            ORBIT,
            report.NAMES.index("orbit_image"),
            report.NAMES.index("zero_coherent"),
            report.NAMES.index("symmetric_center"),
        ]
        if max(policies) < 8:
            cols.extend(report.NAMES.index(k) for k in report.EXT[:4])
        result[name] = {report.NAMES[h]: compare(matrix, CW, h, policies) for h in cols}
    return result


def collect(root):
    inventory = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
    completed = json.loads((root / "completed_sets.json").read_text(encoding="utf-8"))
    allowed = {f"{d}_{a}" for d in report.DOM + ["busi"] for a in report.ARCH}
    records, matrices = {}, {}
    for item in completed:
        key = item["key"]
        if key not in allowed or key in records:
            raise ValueError(f"Unexpected or duplicate response set: {key}")
        for suffix in ("geometry", "comparison"):
            name = f"{key}_{suffix}.npz"
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != inventory[name]["sha"]:
                raise ValueError(f"Checksum mismatch for {name}")
        data = report.unpack(root, key)
        records[key] = numerical(data, key)
        matrices[key] = report.collapse(data, 10)
    if not records:
        raise ValueError("No completed response sets")
    summary, totals = {}, {}
    for arch in report.ARCH:
        keys = [f"{d}_{arch}" for d in report.DOM]
        if not all(k in records for k in keys):
            continue
        summary[arch] = contrasts(np.stack([matrices[k] for k in keys]))
        rows = [records[k][report.POL[p]] for k in keys for p in report.PRI]
        totals[arch] = {
            name: sum(row[name] for row in rows)
            for name in (
                "pairs",
                "recoveries",
                "lost",
                "angular_gain",
                "angular_loss",
                "invalid_support",
                "support_total",
            )
        }
    return dict(offset_grid=GRID.tolist(), primary_counts=totals, summary=summary, domains=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path, help="Directory produced by queries.py")
    parser.add_argument("out", type=Path, help="New JSON file for aggregate diagnostics")
    args = parser.parse_args()
    result = collect(args.responses)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(f"Summarized {len(result['domains'])} response sets in {args.out}")


if __name__ == "__main__":
    main()
