"""Offline segmentation inputs. No extraction, training, balancing by labels or RNG."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.fft import dctn

if __package__:
    from .busi_io import load_busi
    from .fives_io import load_fives
else:
    from busi_io import load_busi
    from fives_io import load_fives


ROLES = ("train", "adapt", "probe", "test", "hold")
SIZES = {"kv": 224, "bra": 224, "isic": 224, "busi": 224, "fives": 320}
_EXPECTED = {"kv": 1000, "bra": 1875, "isic": 2594, "busi": 332, "fives": 800}
_EARLY = 528
_CASES = 1064
_FOLDS = {1: 376, 2: 385, 3: 366, 4: 365, 5: 383}
_INPUT = "ISIC2018_Task1-2_Training_Input"
_TARGET = "ISIC2018_Task1_Training_GroundTruth"


def _key(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _files(archive):
    seen = set()
    for member in archive.infolist():
        path = PurePosixPath(member.filename.replace("\\", "/"))
        if member.is_dir() or "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if not path.parts or path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
            raise ValueError("Unexpected archive path")
        if path in seen:
            raise ValueError("Repeated ZIP member")
        seen.add(path)
        yield path, member


def _register(table, key, member):
    if key in table:
        raise ValueError("Repeated image, mask or metadata key")
    table[key] = member


def _bra_info(archive, metadata):
    def read(leaf):
        if leaf not in metadata:
            raise ValueError("Missing BUS-BRA five-fold assignment or case table")
        data = archive.read(metadata[leaf]).decode("utf-8-sig")
        return csv.DictReader(io.StringIO(data))

    cases, folds = {}, {}
    for row in read("bus_data.csv"):
        case = row["Case"].strip()
        if not re.fullmatch("[0-9]+", case):
            raise ValueError("Invalid BUS-BRA Case")
        _register(cases, row["ID"], _key("CW-E2|bra|case|" + str(int(case))))
    for row in read("5-fold-cv.csv"):
        _register(folds, row["ID"], int(row["kFold"]))
    if (
        cases.keys() != folds.keys()
        or len(set(cases.values())) != _CASES
        or Counter(folds.values()) != _FOLDS
    ):
        raise ValueError("Unexpected BUS-BRA case or fold inventory")
    return cases, folds


def _index_shared(name, archive):
    images, masks, metadata = {}, {}, {}
    for p, member in _files(archive):
        leaf, folder = p.name, p.parent.name.lower()
        if name == "bra" and leaf in ("bus_data.csv", "5-fold-cv.csv"):
            _register(metadata, leaf, member)
            continue
        if p.suffix.lower() not in (".jpeg", ".jpg", ".png"):
            continue
        if folder not in ("images", "masks"):
            raise ValueError("Unexpected image directory")
        target = images if folder == "images" else masks
        if name == "kv":
            if not re.fullmatch(r"[a-zA-Z0-9]+\.jpg", leaf):
                raise ValueError("Unexpected Kvasir-SEG filename")
            key = leaf  # Keep the exact basename, including .jpg.
        else:
            prefix = "bus_" if folder == "images" else "mask_"
            match = re.fullmatch(prefix + r"([0-9]+-[lrs])\.png", leaf)
            if not match:
                raise ValueError("Unexpected BUS-BRA filename")
            key = "bus_" + match[1]
        _register(target, key, member)
    if name == "kv":
        order = sorted(images, key=lambda leaf: _key("CW-E0|" + leaf))
        rows = [
            dict(id=leaf, e0_rank=i, source_group=leaf, pool="dev" if i < _EARLY else "eval")
            for i, leaf in enumerate(order)
        ]
    else:
        cases, folds = _bra_info(archive, metadata)
        if images.keys() != cases.keys():
            raise ValueError("BUS-BRA image and case IDs differ")
        order = sorted(images)
        rows = [
            dict(
                id="bra-" + _key("CW-E2|bra|image|" + k)[:24],
                source_group=cases[k],
                fold=folds[k],
                pool="train" if folds[k] <= 3 else "adapt" if folds[k] == 4 else "eval",
            )
            for k in order
        ]
    return images, masks, order, rows


def _index_isic(archive, folder, suffix):
    result = {}
    for p, member in _files(archive):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        match = re.fullmatch(r"(ISIC_[0-9]{7})" + re.escape(suffix), p.name)
        if p.parent.name != folder or not match:
            raise ValueError("Unexpected ISIC 2018 Task 1 directory or filename")
        _register(result, match[1], member)
    return result


def _decode(archive, member, mode):
    blob = archive.read(member)
    fmt = "PNG" if member.filename.endswith(".png") else "JPEG"
    with Image.open(io.BytesIO(blob), formats=[fmt]) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single frame")
        return image.convert(mode), sha256(blob).hexdigest()


def _pairs(name, image_zip, mask_zip, size):
    if name == "isic":
        images = _index_isic(image_zip, _INPUT, ".jpg")
        masks = _index_isic(mask_zip, _TARGET, "_segmentation.png")
        order = sorted(images)
        rows = [dict(id=k, source_group=k, pool="internal") for k in order]
    else:
        images, masks, order, rows = _index_shared(name, image_zip)
    if images.keys() != masks.keys() or len(images) != _EXPECTED[name]:
        raise ValueError("Incomplete or mismatched image and mask inventories")
    x = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    y = np.empty((len(rows), size, size), dtype=bool)
    for i, (key, row) in enumerate(zip(order, rows)):
        image, row["image_sha256"] = _decode(image_zip, images[key], "RGB")
        mask, row["mask_sha256"] = _decode(mask_zip, masks[key], "L")
        if image.size != mask.size:
            raise ValueError("Native image and mask dimensions differ")
        row["native_hw"] = [image.height, image.width]
        row["rgb_native_sha256"] = sha256(image.tobytes()).hexdigest()
        x[i] = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
        threshold = 1 if mask.getextrema()[1] == 1 else 128
        y[i] = np.asarray(mask.resize((size, size), Image.Resampling.NEAREST)) >= threshold
        del image, mask
    return x, y, rows


def _load(name, inputs, size):
    if name in ("kv", "bra"):
        with ZipFile(inputs / ("kvasir-seg.zip" if name == "kv" else "BUSBRA.zip")) as z:
            return _pairs(name, z, z, size)
    root = inputs / "r0"
    if name == "isic":
        with ZipFile(root / (_INPUT + ".zip")) as images, ZipFile(root / (_TARGET + ".zip")) as masks:
            return _pairs(name, images, masks, size)
    if name == "fives":
        # The upstream reader strips headers and redacts native pixels before resize.
        x, y, rows = load_fives(root / "FIVES.rar", size=size)
        for r in rows:
            r.update(source_group=r["group"], pool="dev" if r["split"] == "train" else "eval")
    else:
        x, y, rows = load_busi(root / "BUSI.zip", size=size)
        for r in rows:
            r.update(source_group=r["group"], pool="eval")
    return x, y, rows


def _features(thumbs):
    # 63 AC coefficients. Exclude DC so a brightness change cannot dominate.
    ac = dctn(thumbs, axes=(-2, -1), norm="ortho")[:, :8, :8].reshape(len(thumbs), -1)[:, 1:]
    codes = ac > np.median(ac, axis=1, keepdims=True)
    vectors = thumbs.reshape(len(thumbs), -1).astype(np.float64)
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors /= np.maximum(1e-10, np.linalg.norm(vectors, axis=1, keepdims=True))
    return vectors, codes


def _near_links(images):
    """Yield high-similarity edges, independent of masks, classes and model outputs."""
    thumbs = np.empty((len(images), 32, 32), dtype=np.float64)
    for i, im in enumerate(images):
        grey = Image.fromarray(im).convert("L")
        thumbs[i] = np.asarray(grey.resize((32, 32), Image.Resampling.BILINEAR))
    for view, base in (("full", thumbs), ("center", thumbs[:, 4:-4, 4:-4])):
        a, h = _features(base)
        af = a.astype(np.float32)
        for op, transformed in (
            ("same", base),
            ("lr", base[:, :, ::-1]),
            ("ud", base[:, ::-1]),
            ("rot180", base[:, ::-1, ::-1]),
        ):
            b, g = (a, h) if op == "same" else _features(transformed)
            bf = b.T.astype(np.float32)
            for start in range(0, len(a), 256):
                end = min(start + 256, len(a))
                # Use float32 only to shortlist, then recheck in float64.
                score = af[start:end] @ bf[:, start:]
                ii, jj = np.nonzero(np.triu(score >= 0.9399, 1))
                for i, j in zip(ii + start, jj + start):
                    corr = float(a[i] @ b[j])
                    distance = int(np.count_nonzero(h[i] != g[j]))
                    if corr >= 0.985 or (corr >= 0.94 and distance <= 6):
                        yield int(i), int(j), view, op, corr, distance


def _components(name, x, rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    first_group, first_hash, first_native = {}, {}, {}
    for i, r in enumerate(rows):
        join(i, first_group.setdefault(r["source_group"], i))
        digest = sha256(np.ascontiguousarray(x[i])).hexdigest()
        join(i, first_hash.setdefault(digest, i))
        if "rgb_native_sha256" in r:
            native = (tuple(r["native_hw"]), r["rgb_native_sha256"])
            join(i, first_native.setdefault(native, i))
        r.update(cohort=name, input_sha256=digest, near_links=[])
    seen = set()
    for i, j, view, op, corr, distance in _near_links(x):
        if (i, j) in seen:
            continue
        seen.add((i, j))
        join(i, j)
        for left, right in ((i, j), (j, i)):
            rows[left]["near_links"].append(
                dict(id=rows[right]["id"], view=view, op=op, corr=round(corr, 8), hamming=distance)
            )
    components = defaultdict(list)
    for i in range(len(rows)):
        components[find(i)].append(i)
    return list(components.values())


def _assign(name, rows, components):
    pools = defaultdict(list)
    for members in components:
        ids = sorted(rows[i]["id"] for i in members)
        group = name + "-" + _key("CW-E2|group|" + "|".join(ids))[:24]
        rep = min(members, key=lambda i: _key("CW-E2|rep|" + rows[i]["id"]))
        boundaries = {rows[i]["pool"] for i in members}
        pool = next(iter(boundaries)) if len(boundaries) == 1 else "hold"
        for i in members:
            rows[i].update(
                group=group,
                representative=(i == rep),
                hold_reason="cross_boundary" if pool == "hold" else "",
            )
        pools[pool].append((group, members))
    for pool, groups in pools.items():
        groups.sort(key=lambda g: _key("CW-E2|role|" + g[0]))
        n = len(groups)
        for rank, (_, members) in enumerate(groups):
            if pool == "dev":
                role = "train" if rank < 4 * n // 5 else "adapt"
            elif pool == "eval":
                role = "probe" if rank < n // 2 else "test"
            elif pool == "internal":
                role = (
                    "train"
                    if rank < 6 * n // 9
                    else "adapt" if rank < 7 * n // 9 else "probe" if rank < 8 * n // 9 else "test"
                )
            else:
                role = pool
            for i in members:
                rows[i]["role"] = role


def representative_indices(rows, role):
    """Indices in a role-specific fixed order, one representative per group."""
    if role not in ROLES:
        raise ValueError("Unknown role")
    indices = [i for i, r in enumerate(rows) if r["role"] == role and r["representative"]]
    return sorted(indices, key=lambda i: _key("CW-E2|order|" + role + "|" + rows[i]["group"]))


def _check_pools(name, rows):
    if name == "kv":
        order = sorted(rows, key=lambda r: _key("CW-E0|" + r["id"]))
        for rank, r in enumerate(order):
            if r["e0_rank"] != rank or r["pool"] != ("dev" if rank < _EARLY else "eval"):
                raise ValueError("Screening boundary violated")
    elif name == "bra":
        if Counter(r["fold"] for r in rows) != _FOLDS:
            raise ValueError("Unexpected official fold inventory")
        for r in rows:
            expected = "train" if r["fold"] <= 3 else "adapt" if r["fold"] == 4 else "eval"
            if r["pool"] != expected:
                raise ValueError("Official BUS-BRA fold boundary violated")
    elif name == "fives":
        for r in rows:
            if (r["split"], r["pool"]) not in (("train", "dev"), ("test", "eval")):
                raise ValueError("Official FIVES boundary violated")
    elif any(r["pool"] != ("eval" if name == "busi" else "internal") for r in rows):
        raise ValueError("Non-official role assignment pool")


def validate_cohort(x, y, rows, *, min_groups=80, include_order=True):
    """Reject overlaps, report per-role counts and optionally ordered integer indices."""
    if (
        not rows
        or x.dtype != np.uint8
        or y.dtype != bool
        or x.ndim != 4
        or x.shape[-1] != 3
        or x.shape[1] != x.shape[2]
        or x.shape[:-1] != y.shape
        or len(x) != len(rows)
    ):
        raise ValueError("Expected aligned square NHWC RGB uint8 and NHW bool")
    name = rows[0]["cohort"]
    if name not in SIZES or len(rows) != _EXPECTED[name]:
        raise ValueError("Unexpected cohort or size")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Repeated ID")
    _check_pools(name, rows)
    sources, hashes, assigned = {}, {}, {}
    reps = Counter()
    pool_sets = defaultdict(set)
    allowed = {
        "dev": {"train", "adapt"},
        "eval": {"probe", "test"},
        "internal": set(ROLES[:-1]),
        "train": {"train"},
        "adapt": {"adapt"},
    }
    for i, r in enumerate(rows):
        role, group = r["role"], r["group"]
        pool_sets[group].add(r["pool"])
        if r["cohort"] != name or role not in ROLES or not group or not r["source_group"]:
            raise ValueError("Missing group, unknown role or mixed cohort")
        if sha256(np.ascontiguousarray(x[i])).hexdigest() != r["input_sha256"]:
            raise ValueError("Image and record order or image content changed")
        if (
            assigned.setdefault(group, role) != role
            or sources.setdefault(r["source_group"], group) != group
            or hashes.setdefault(r["input_sha256"], group) != group
            or any(by_id[link["id"]]["group"] != group for link in r["near_links"])
        ):
            raise ValueError("Group, source or duplicate overlap")
        if role != "hold" and role not in allowed[r["pool"]]:
            raise ValueError("Source boundary violated")
        if r["representative"]:
            reps[group] += 1
    if set(reps) != set(assigned) or any(c != 1 for c in reps.values()):
        raise ValueError("Expected one representative per group")
    if any((len(pools) > 1) != (assigned[group] == "hold") for group, pools in pool_sets.items()):
        raise ValueError("Unexpected quarantine status")
    empty = ~y.any(axis=(1, 2))
    report = {
        "cohort": name,
        "size": x.shape[1],
        "images": len(rows),
        "groups": len(assigned),
        "source_groups": len(sources),
        "unique_inputs": len(hashes),
        "near_pairs": sum(len(r["near_links"]) for r in rows) // 2,
        "held_by_pool": dict(Counter(r["pool"] for r in rows if r["role"] == "hold")),
        "plan_sha256": _key("\n".join("|".join((r["id"], r["group"], r["role"])) for r in rows)),
        "empty_masks": int(empty.sum()),
        "roles": {},
    }
    for role in ROLES:
        idx = [i for i, r in enumerate(rows) if r["role"] == role]
        order = representative_indices(rows, role)
        if role in ("probe", "test") and len(order) < min_groups:
            raise ValueError(f"{name} {role} has {len(order)} groups, need {min_groups}")
        result = {
            "images": len(idx),
            "groups": len(order),
            "empty_masks": int(empty[idx].sum()),
            "order_sha256": _key("\n".join(rows[i]["id"] for i in order)),
        }
        if include_order:
            result["representative_indices"] = order
        report["roles"][role] = result
    return report


def load_cohort(name, inputs, size):
    """Return uint8 RGB NHWC, bool NHW, and per-image id/group/role records.

    Split units are connected components at the specified preprocessing size.
    Never fit, adapt or evaluate with hold rows. For independent group queries
    use representative_indices. No images, metadata or reports are written.
    """
    if name not in SIZES:
        raise ValueError("Expected kv, bra, fives, isic or busi")
    if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 2048:
        raise ValueError("Expected integer side between 32 and 2048")
    x, y, rows = _load(name, Path(inputs), size)
    _assign(name, rows, _components(name, x, rows))
    validate_cohort(x, y, rows, include_order=False)
    return x, y, rows
