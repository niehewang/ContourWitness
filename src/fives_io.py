"""Offline FIVES v1 reader. No extraction, OCR, text export or network access."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
import re
import stat
import struct
from typing import Iterator

import numpy as np
from PIL import Image


class FivesError(ValueError):
    """An unusable archive or pair. Messages omit local and archive filenames."""


_ARCHIVE_EOF = 1
_CHUNK = 128 * 1024
_MAX_PNG = 32 * 1024 * 1024
_SPLITS = {"train": 600, "test": 200}
_KINDS = {"original": "image", "groundtruth": "mask"}
_STEM = re.compile(r"([0-9]{1,4})_([ADGN])\.PNG", re.ASCII)
# Conservative, test-only links from the third-party FIVES audit. These are
# grouping constraints, not adjudications about patient identity or labels.
_TEST_LINKS = (
    ("32_A", "48_A"),
    ("22_A", "23_A"),
    ("3_A", "33_A"),
    ("9_A", "35_A"),
    ("14_A", "15_A"),
    ("84_D", "85_D"),
)


def _libarchive():
    """Declare each ABI signature. In particular, never truncate pointer returns."""
    p, s, n, i = ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.c_int
    signatures = {
        "archive_read_new": (p,),
        "archive_read_support_format_rar": (i, p),
        "archive_read_support_format_rar5": (i, p),
        "archive_read_open_filename": (i, p, s, n),
        "archive_read_next_header": (i, p, ct.POINTER(p)),
        "archive_entry_pathname_utf8": (s, p),
        "archive_entry_pathname": (s, p),
        "archive_entry_filetype": (ct.c_uint, p),
        "archive_entry_hardlink": (s, p),
        "archive_entry_size": (ct.c_int64, p),
        "archive_read_data": (ct.c_ssize_t, p, p, n),
        "archive_read_data_skip": (i, p),
        "archive_read_free": (i, p),
    }
    try:
        lib = ct.CDLL("libarchive.so.13")
        for name, (result, *args) in signatures.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, result
    except (OSError, AttributeError):
        raise FivesError("Need system libarchive.so.13 with RAR and RAR5 support") from None
    return lib


def _parse_name(path: bytes) -> tuple[str, str, str] | None:
    """Only pass whitelisted official components to downstream code."""
    path = path.replace(b"\\", b"/")
    parts = [b for b in path.split(b"/") if b not in (b".", b"")]
    if not parts or not parts[-1].lower().endswith(b".png"):
        return None
    if path.startswith(b"/") or b".." in parts or b":" in parts[0]:
        raise FivesError("Unsafe PNG member path")
    if b"__MACOSX" in parts or parts[-1].startswith(b"._"):
        return None
    if len(parts) < 3:
        raise FivesError("Missing split or role in PNG path")
    split, kind, leaf = (p.decode("ascii", "replace") for p in parts[-3:])
    split = split.lower()
    role = _KINDS.get(re.sub(r"[ _-]", "", kind.lower()))
    match = _STEM.fullmatch(leaf.upper())
    if not role or not match or split not in _SPLITS:
        raise FivesError("Unexpected PNG member in FIVES archive")
    number = int(match[1])
    if not 1 <= number <= _SPLITS[split]:
        raise FivesError("Out-of-range FIVES image number")
    return split, f"{number}_{match[2]}", role


def _ok(result: int, step: str) -> None:
    # Fail closed on truncated input, warnings or unsupported RAR variants.
    if result != 0:
        raise FivesError(f"libarchive failed during {step} (status {result})")


def _read_png(lib, handle, length: int) -> bytes:
    if not 24 <= length <= _MAX_PNG:
        raise FivesError("Invalid PNG member size")
    data = BytesIO()
    chunk = ct.create_string_buffer(_CHUNK)
    while True:
        read = lib.archive_read_data(handle, chunk, _CHUNK)
        if read == 0:
            break
        if read < 0 or data.tell() + read > length:
            raise FivesError("Damaged PNG member or unsupported RAR compression")
        data.write(chunk[:read])
    if data.tell() != length:
        raise FivesError("Truncated PNG member")
    return data.getvalue()


@lru_cache(maxsize=4)
def _field(side: int) -> np.ndarray:
    """Pixel centres in a fixed inner disk minus the leftmost eighth."""
    centres = 2 * np.arange(side, dtype=np.int32) + 1
    r2 = (centres - side) ** 2
    keep = (r2[:, None] + r2[None, :]) <= (0.9 * side) ** 2
    keep[:, 4 * centres < side] = False
    keep.flags.writeable = False
    return keep


@lru_cache(maxsize=4)
def _output_field(side: int, size: int) -> np.ndarray:
    # A nearest-neighbour label can round to an excluded source pixel
    # even when the output pixel centre is barely inside the disk.
    native = Image.fromarray(_field(side).astype(np.uint8))
    valid = np.asarray(native.resize((size, size), Image.Resampling.NEAREST), bool)
    return valid & _field(size)


def _decode(blob: bytes, role: str, size: int) -> tuple[int, np.ndarray]:
    if blob[:8] != b"\x89PNG\r\n\x1a\n" or blob[12:16] != b"IHDR":
        raise FivesError("Invalid PNG signature")
    side, height = struct.unpack_from(">II", blob, 16)
    if side != height or not 8 <= side <= 4096:
        raise FivesError("Unexpected FIVES source geometry")
    try:
        with Image.open(BytesIO(blob), formats=["PNG"]) as raw:
            if raw.size != (side, side) or getattr(raw, "n_frames", 1) != 1:
                raise FivesError("Unexpected PNG geometry or frame count")
            # Fresh arrays strip headers, profiles and text. Zero the input
            # border BEFORE interpolation to prevent leakage at its boundary.
            pixels = np.array(raw.convert("RGB" if role == "image" else "L"))
    except (OSError, SyntaxError, ValueError, struct.error):
        raise FivesError("Cannot decode a single-frame FIVES PNG") from None
    pixels[~_field(side)] = 0
    if role == "mask":
        pixels = (pixels >= (1 if pixels.max() <= 1 else 128)).astype(np.uint8)
    method = Image.Resampling.BILINEAR if role == "image" else Image.Resampling.NEAREST
    out = np.array(Image.fromarray(pixels).resize((size, size), method))
    out[~_output_field(side, size)] = 0
    return side, out if role == "image" else out.astype(bool)


def iter_fives_png(
    path: os.PathLike | str, size: int = 256
) -> Iterator[tuple[str, str, str, np.ndarray]]:
    """Yield (split, stem, role, redacted array) in archive order, one PNG at a time.

    The iterator checks individual entries. Use load_fives to validate all pairs
    and assign duplicate groups. Close the iterator on early exit.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 2048:
        raise ValueError("size must be an integer between 1 and 2048")
    filename = os.fsencode(path)
    if b"\0" in filename:
        raise FivesError("Invalid archive path")
    lib = _libarchive()
    handle = lib.archive_read_new()
    if not handle:
        raise FivesError("Could not allocate a libarchive reader")
    try:
        _ok(lib.archive_read_support_format_rar(handle), "RAR registration")
        _ok(lib.archive_read_support_format_rar5(handle), "RAR5 registration")
        _ok(lib.archive_read_open_filename(handle, filename, _CHUNK), "open")
        entry = ct.c_void_p()
        shapes = {}
        seen = set()
        while True:
            status = lib.archive_read_next_header(handle, ct.byref(entry))
            if status == _ARCHIVE_EOF:
                return
            _ok(status, "read header")
            name = lib.archive_entry_pathname_utf8(entry) or lib.archive_entry_pathname(entry)
            if not name:
                raise FivesError("Missing archive member path")
            key = _parse_name(name)
            if key is None:
                _ok(lib.archive_read_data_skip(handle), "skip ancillary member")
                continue
            if (
                lib.archive_entry_filetype(entry) != stat.S_IFREG
                or lib.archive_entry_hardlink(entry) is not None
            ):
                raise FivesError("Only ordinary PNG files are accepted")
            if key in seen or len(seen) >= 2 * sum(_SPLITS.values()):
                raise FivesError("Duplicate or excess PNG member")
            seen.add(key)
            side, arr = _decode(_read_png(lib, handle, lib.archive_entry_size(entry)), key[2], size)
            if shapes.setdefault(key[:2], side) != side:
                raise FivesError("Source image and mask dimensions differ")
            yield (*key, arr)
    finally:
        lib.archive_read_free(handle)


def _groups(ids: list[str], images: np.ndarray) -> list[str]:
    """Transitive union of identical model inputs and prespecified test links."""
    parent = list(range(len(ids)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        i, j = find(a), find(b)
        parent[max(i, j)] = min(i, j)

    first = {}
    for i, image in enumerate(images):
        digest = sha256(image).digest()
        join(i, first.setdefault(digest, i))
    index = {name: i for i, name in enumerate(ids)}
    for a, b in _TEST_LINKS:
        i, j = index.get("test/" + a), index.get("test/" + b)
        if i is not None and j is not None:
            join(i, j)
    return [ids[find(i)] for i in range(len(ids))]


def load_fives(
    path: os.PathLike | str, size: int = 256
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Return complete v1 RGB uint8 NHWC, vessel bool NHW and id/split/group.

    Official splits are preserved. Downstream fitting must exclude training
    groups present in test. A group is not a verified patient identity.
    """
    pairs = {}
    for split, stem, role, array in iter_fives_png(path, size):
        pairs.setdefault((split, stem), {})[role] = array
    if any(set(p) != {"image", "mask"} for p in pairs.values()):
        raise FivesError("Missing FIVES image or mask")
    for split, count in _SPLITS.items():
        if sum(key[0] == split for key in pairs) != count:
            raise FivesError("Expected complete FIVES v1 with 600 train and 200 test pairs")
    keys = sorted(pairs, key=lambda k: (k[0] == "test", int(k[1][:-2]), k[1][-1]))
    ids = [f"{split}/{stem}" for split, stem in keys]
    images = np.empty((len(keys), size, size, 3), dtype=np.uint8)
    masks = np.empty((len(keys), size, size), dtype=bool)
    for i, key in enumerate(keys):
        pair = pairs.pop(key)
        images[i], masks[i] = pair["image"], pair["mask"]
    groups = _groups(ids, images)
    meta = [dict(id=name, split=key[0], group=group) for key, name, group in zip(keys, ids, groups)]
    return images, masks, meta
