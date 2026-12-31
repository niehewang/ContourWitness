"""Synthetic-only tests. Fixtures are stored RAR4/RAR5 members, never clinical data."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from zlib import crc32

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fives_io as fio


def _png(a):
    out = BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "test-only metadata")
    Image.fromarray(a).save(out, format="PNG", pnginfo=meta)
    return out.getvalue()


def _v(i):
    """RAR5 unsigned variable-length integer."""
    return bytes([i]) if i < 128 else bytes([128 | (i & 127)]) + _v(i >> 7)


def _rar5(files):
    def block(header):
        body = _v(len(header)) + header
        return struct.pack("<I", crc32(body)) + body

    yield b"Rar!\x1a\x07\x01\x00" + block(b"\x01\x00\x00")
    for name, data in files:
        name = name.encode()
        yield block(
            b"\x02\x02"
            + _v(len(data))
            + b"\x04"
            + _v(len(data))
            + b"\x20"
            + struct.pack("<I", crc32(data))
            + b"\x00\x00"
            + _v(len(name))
            + name
        )
        yield data
    yield block(b"\x05\x00\x00")


def _rar4(files):
    def block(kind, flags, rest):
        body = struct.pack("<BHH", kind, flags, len(rest) + 7) + rest
        return struct.pack("<H", crc32(body) & 65535) + body

    yield b"Rar!\x1a\x07\x00" + block(0x73, 0, bytes(6))
    for name, data in files:
        name = name.encode()
        head = struct.pack(
            "<IIBIIBBHI", len(data), len(data), 2, crc32(data), 0, 20, 0x30, len(name), 0x20
        )
        yield block(0x74, 0x8020, head + name)
        yield data
    yield block(0x7B, 0x4000, b"")


@contextmanager
def _fixture(files, encoder=_rar5):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic.rar"
        with path.open("wb") as fp:
            fp.writelines(encoder(files))
        yield path
        if list(path.parent.iterdir()) != [path]:
            raise AssertionError("Unexpected output in fixture directory")


def _sample(i):
    return _png(np.full((16, 16, 3), [i % 256, i // 256, 125], np.uint8))


def _complete():
    """Deliberately unsorted split order, masks far from their images."""
    yield "FIVES/Quality Assessment.xlsx", b"not a spreadsheet"
    for split, num in (("Test", 200), ("train", 600)):

        def stem(n):
            return f"{n}_{'ADGN'[(n-1)//(num//4)]}.png"

        masks = [_png(np.full((16, 16), c, np.uint8)) for c in [0, 1]]
        for i in range(1, num + 1):
            yield f"FIVES/{split}/Ground Truth/{stem(i)}", masks[i % 2]
        for i in range(num, 0, -1):
            # Only train/2_A and test/48_A are equal. test/32_A is a known
            # grouping constraint with test/48_A, so all three must be linked.
            code = i if split == "train" else (2 if i == 48 else 600 + i)
            yield f"FIVES/{split}/Original/{stem(i)}", _sample(code)


class FivesChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform == "win32":
            # Test only. Use the existing equivalent libarchive C ABI in
            # this interpreter's environment. The production target is Linux.
            dll = Path(sys.prefix) / "Library" / "bin" / "archive.dll"
            lib = fio.ct.CDLL(os.environ.get("LIBARCHIVE_DLL", str(dll)))
            redirect = patch.object(fio.ct, "CDLL", return_value=lib)
            redirect.start()
            cls.addClassCleanup(redirect.stop)

    def test_full_rar5(self):
        with _fixture(_complete()) as path:
            x, y, rows = fio.load_fives(path, 12)
        self.assertEqual((x.shape, x.dtype), ((800, 12, 12, 3), np.uint8))
        self.assertEqual((y.shape, y.dtype), ((800, 12, 12), bool))
        self.assertEqual([d["split"] for d in rows], ["train"] * 600 + ["test"] * 200)
        self.assertTrue(all(set(d) == {"id", "group", "split"} for d in rows))
        self.assertEqual((rows[0]["id"], rows[600]["id"]), ("train/1_A", "test/1_A"))
        np.testing.assert_array_equal(y[:, 6, 6], np.arange(800) % 2 == 0)
        self.assertTrue((x[0, 6, 6] == [1, 0, 125]).all())
        groups = {d["id"]: d["group"] for d in rows}
        for a, b in fio._TEST_LINKS:
            self.assertEqual(groups["test/" + a], groups["test/" + b])
        self.assertEqual(groups["train/2_A"], groups["test/32_A"])
        self.assertNotEqual(groups["train/32_A"], groups["train/48_A"])
        self.assertEqual(len(set(groups.values())), 793)

    def test_rar4_5_redaction_and_stream(self):
        # Include an incompressible PNG larger than the reader's 128 KiB block.
        a = np.random.default_rng(2).integers(0, 256, (512, 512, 3), np.uint8)
        b = a.copy()
        b[:, :64] ^= 255
        b[:24] ^= 255
        mask = _png(np.full((512, 512), 255, np.uint8))
        files = [
            (r"dataset\TEST\Original\001_a.PNG", _png(a)),
            ("dataset/test/Original/2_A.png", _png(b)),
            ("dataset/Test/Ground_Truth/1_A.png", mask),
            ("dataset/Test/Ground Truth/2_A.png", mask),
        ]
        self.assertGreater(len(files[0][1]), fio._CHUNK)
        for encoder in (_rar4, _rar5):
            with self.subTest(format=encoder.__name__), _fixture(files, encoder) as path:
                gen = fio.iter_fives_png(path, 64)
                first = next(gen)
                self.assertEqual(first[:3], ("test", "1_A", "image"))
                gen.close()
                (_, _, _, x), (_, _, _, z), (_, _, _, y), _ = fio.iter_fives_png(path, 64)
                np.testing.assert_array_equal(x, z)  # no contamination by resize
                self.assertFalse(x[:, :8].any() or y[:, :8].any())
                self.assertFalse(x[0].any() or y[0].any())
                self.assertTrue(x[32, 32].any() and y[32, 32])
                self.assertFalse(x[~y].any())

    def test_bad_members_and_pairing(self):
        rgb = ("train/Original/1_A.png", _sample(1))
        mask = ("train/Ground Truth/1_A.png", _png(np.ones((16, 16), np.uint8)))
        samples = [
            [rgb],
            [rgb, mask],
            [rgb, rgb],
            [("train/Original/private.png", rgb[1])],
            [("../test/Original/1_A.png", rgb[1])],
            [rgb, (mask[0], _png(np.ones((32, 32), np.uint8)))],
            [(rgb[0], bytes(72))],
            [(rgb[0], b"short")],
        ]
        for i, files in enumerate(samples):
            with self.subTest(case=i), _fixture(files) as path:
                with self.assertRaises(fio.FivesError) as error:
                    fio.load_fives(path, 16)
                self.assertNotIn("private", str(error.exception))

    def test_truncated_archive(self):
        with _fixture([("test/Original/1_A.png", _sample(1))]) as path:
            with path.open("rb+") as fp:
                fp.truncate(100)
            with self.assertRaises(fio.FivesError):
                list(fio.iter_fives_png(path))

    def test_invalid_geometry(self):
        for size in (0, -1, 2049, True, 8.5):
            with self.assertRaises(ValueError):
                fio.load_fives("unused.rar", size)


if __name__ == "__main__":
    unittest.main()
