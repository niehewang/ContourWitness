"""Deterministic BUSI loader for the public 780-image naming scheme.

Use dataset_comment_list.csv by Pawłowska,
Karwat and Żołek (2023), doi:10.17632/k8t3gnx9h6.1, CC BY 4.0.
Groups are published image-similarity groups. Patient identities are unknown.
No network requests, archive extraction, ranking by model scores or random split.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image


_NAME = re.compile(r"((benign|malignant|normal) \([1-9]\d*\))(_mask(?:_([1-9]\d*))?)?\.png")
_FLAGS = ("text", "overlay", "measurement", "doppler", "pictogram")


def _screening_rows(path):
    """Reconstruct the representative of each eligible published similarity group."""
    data = path.read_bytes()
    expected = "e3c2abc0ce027401dc717bf8a7ec76442e30c3cda2df32a0bc8aa197ff1c74a4"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Use the original dataset_comment_list.csv from Mendeley Data v1")
    table = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";")
    rows = []
    for n, record in enumerate(table, 2):
        r = {k.strip().lower(): v.strip() for k, v in record.items() if k}
        ids = [int(i.strip()) for i in r["id"].strip("{}").split("&")]
        flags = r["annotation"].lower().strip("{} ")
        objection = r["objection"].lower().strip("{} ")
        for i in ids:
            label, base = (
                ("benign", 0) if i <= 437 else (("malignant", 437) if i <= 647 else ("normal", 647))
            )
            keep = i == min(ids) and not flags and not objection
            rows.append(
                dict(
                    global_id=i,
                    id=f"BUSI-{i:03d}",
                    filename=f"{label} ({i-base}).png",
                    original_class=label,
                    group=f"BUSI-G{min(ids):03d}",
                    group_size=len(ids),
                    annotation=flags,
                    objection=objection,
                    source_row=n,
                    decision="selected" if keep else "excluded",
                    keep_clean=str(int(keep)),
                    keep_lesion=str(int(keep and label != "normal")),
                    **{"flag_" + f: str(int(f in flags)) for f in _FLAGS},
                )
            )
    rows.sort(key=lambda a: a["global_id"])
    if [r["global_id"] for r in rows] != list(range(1, 781)):
        raise ValueError("Unexpected public image numbering")
    selected = ",".join(str(r["global_id"]) for r in rows if r["keep_clean"] == "1")
    if (
        hashlib.sha256(selected.encode()).hexdigest()
        != "66f930eab9e99da2cdf50f2ad0ff15cfbe21f19bde3b9bfbb4317300c365f340"
    ):
        raise ValueError("Group selection differs from the 399 clean representatives")
    return rows


def _archive_index(z, rows):
    """Validate the full file inventory without decoding any excluded image."""
    index = {row["filename"]: {} for row in rows}
    roots = set()
    for member in z.infolist():
        p = PurePosixPath(member.filename.replace("\\", "/"))
        if member.is_dir() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if p.suffix.lower() != ".png":
            continue
        m = _NAME.fullmatch(p.name)
        if not m or not p.parent.name == m[2] or p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unrecognized BUSI member {member.filename!r}")
        base = m[1] + ".png"
        if base not in index:
            raise ValueError(f"Unexpected BUSI image number {base}")
        roots.add(str(p.parent.parent))
        # -1 denotes the image, 0 the first lesion, 1+ the extra lesions.
        key = -1 if m[3] is None else int(m[4] or 0)
        if key in index[base]:
            raise ValueError(f"Repeated BUSI archive member for {base}, key {key}")
        index[base][key] = member
    if len(roots) != 1:
        raise ValueError("Expected a single BUSI archive root")
    for row in rows:
        files = index[row["filename"]]
        if -1 not in files or 0 not in files:
            raise ValueError(f"Missing image or primary mask for {row['id']}")
        if sorted(files) != list(range(-1, len(files) - 1)):
            raise ValueError(f"Missing lesion-mask index for {row['id']}")
    return index


def _read_png(z, member, mode):
    data = z.read(member)  # Includes ZIP integrity validation for this member.
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Expected one frame in {member.filename!r}")
        return im.convert(mode), hashlib.sha256(data).hexdigest()


def load_busi(path, size=256, *, include_normal=False):
    """Read one selected member per eligible group from a local BUSI ZIP.

    The default is the 332 lesion-positive groups. Set include_normal=True
    to also return 67 normal groups. Separate the latter when reporting Dice.
    Return RGB uint8 [N,size,size,3], bool masks [N,size,size], and metadata.
    An unexpected archive, shape or empty-mask condition raises an error. No
    record is silently skipped or replaced. Source hashes support later checks.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer")
    if not isinstance(include_normal, bool):
        raise TypeError("include_normal must be boolean")
    rows = _screening_rows(Path(path).with_name("dataset_comment_list.csv"))
    keep = "keep_clean" if include_normal else "keep_lesion"
    selected = [row for row in rows if row[keep] == "1"]
    expected = {"benign": 205, "malignant": 127}
    if include_normal:
        expected["normal"] = 67
    if Counter(row["original_class"] for row in selected) != expected:
        raise ValueError("Unexpected BUSI class totals")
    if len({row["group"] for row in selected}) != len(selected):
        raise ValueError("Repeated BUSI group")

    rgb = np.empty((len(selected), size, size, 3), dtype=np.uint8)
    masks = np.empty((len(selected), size, size), dtype=np.bool_)
    records = []
    with ZipFile(path, "r") as archive:
        index = _archive_index(archive, rows)
        for k, row in enumerate(selected):
            files = index[row["filename"]]
            image, digest = _read_png(archive, files[-1], "RGB")
            union = np.zeros((image.height, image.width), dtype=np.bool_)
            mask_members, mask_digests = [], []
            for idx in sorted(j for j in files if j >= 0):
                mask, mask_digest = _read_png(archive, files[idx], "L")
                if mask.size != image.size:
                    raise ValueError(f"Image/mask geometry mismatch for {row['id']}, mask {idx}")
                lesion = np.asarray(mask) >= 128
                if bool(lesion.any()) == (row["original_class"] == "normal"):
                    raise ValueError(f"Unexpected mask foreground for {row['id']}, mask {idx}")
                union |= lesion
                mask_members.append(files[idx].filename)
                mask_digests.append(mask_digest)
            rgb[k] = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
            masks[k] = np.asarray(Image.fromarray(union).resize((size, size), Image.Resampling.NEAREST))
            if bool(masks[k].any()) != bool(union.any()):
                raise ValueError(f"Resampling removed the lesion for {row['id']}")
            records.append(
                {
                    "id": row["id"],
                    "global_id": int(row["global_id"]),
                    "group": row["group"],
                    "group_size": int(row["group_size"]),
                    "original_class": row["original_class"],
                    "class": row["original_class"],
                    "filename": row["filename"],
                    "member": files[-1].filename,
                    "mask_members": mask_members,
                    "image_sha256": digest,
                    "mask_sha256": mask_digests,
                    "rgb_native_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                    "native_hw": [image.height, image.width],
                    "foreground_native": int(union.sum()),
                    "foreground_resized": int(masks[k].sum()),
                    "source_row": int(row["source_row"]),
                    "screening": row["decision"],
                    "annotation": row["annotation"],
                    "objection": row["objection"],
                    "flags": [f for f in _FLAGS if row["flag_" + f] == "1"],
                }
            )
    return rgb, masks, records
