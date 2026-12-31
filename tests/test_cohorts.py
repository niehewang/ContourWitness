"""Synthetic-only cohort tests. No patient images, network or training."""

import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import cohorts as c


def _picture(pixels, fmt="PNG"):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format=fmt)
    return out.getvalue()


def _synthetic(n):
    return np.random.default_rng(808).integers(16, 226, size=(n, 32, 32, 3), dtype=np.uint8)


def _mask(n=32):
    mask = np.zeros((n, n), dtype=np.uint8)
    mask[4:12, 8:24] = 255
    return mask


def _zip(members):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name, blob in members:
            z.writestr(name, blob)
    data.seek(0)
    return ZipFile(data)


class TestCohorts(unittest.TestCase):
    def test_kv_probe_is_never_from_early_or_linked_groups(self):
        # Actual 528/472 boundary but all inputs here are seeded random patterns.
        with tempfile.TemporaryDirectory() as directory:
            files = sorted(
                (f"x{j}.jpg" for j in range(1000)),
                key=lambda s: hashlib.sha256(("CW-E0|" + s).encode()).hexdigest(),
            )
            x = _synthetic(1000)
            x[528] = x[0, :, ::-1]  # mirror subject to JPEG recompression
            x[529] = x[528]
            mask = _picture(_mask(), "JPEG")
            with ZipFile(Path(directory) / "kvasir-seg.zip", "w") as z:
                for i in reversed(range(1000)):
                    z.writestr("Kvasir-SEG/images/" + files[i], _picture(x[i], "JPEG"))
                    z.writestr("Kvasir-SEG/masks/" + files[i], mask)
                z.writestr("Kvasir-SEG/kavsir_bboxes.json", "IGNORE")
            x, y, rows = c.load_cohort("kv", directory, 32)
            self.assertEqual([r["id"] for r in rows], files)
            self.assertEqual({rows[i]["role"] for i in (0, 528, 529)}, {"hold"})
            self.assertEqual(len({rows[i]["group"] for i in (0, 528, 529)}), 1)
            self.assertTrue(all(i >= 530 for i, r in enumerate(rows) if r["role"] in ("probe", "test")))
            before = c.validate_cohort(x, y, rows)
            self.assertEqual(before["held_by_pool"], {"dev": 1, "eval": 2})
            self.assertEqual(before["roles"]["hold"]["groups"], 1)
            self.assertEqual(before["roles"]["probe"]["groups"], 235)
            self.assertEqual(before["roles"]["test"]["groups"], 235)
            p = c.representative_indices(rows, "probe")
            self.assertEqual(before["roles"]["probe"]["representative_indices"], p)
            y[p[0]] = False
            self.assertEqual(c.validate_cohort(x, y, rows)["roles"]["probe"]["empty_masks"], 1)
            rows[0]["role"] = "train"
            with self.assertRaises(ValueError):
                c.validate_cohort(x, y, rows)

    def test_bra_cases_and_folds(self):
        # Include two views of one case in fold 5 and one cross-boundary case.
        cases = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 1), (5, 5), (6, 5), (6, 5)]
        cases += [(i, 5) for i in range(7, 167)]
        m = "ID,Case,Histology\n"
        folds = "ID,kFold,valid_1\n"
        x = _synthetic(len(cases))
        with tempfile.TemporaryDirectory() as directory:
            with ZipFile(Path(directory) / "BUSBRA.zip", "w") as archive:
                for i, (case, fold) in enumerate(cases):
                    stem = f"{i:04}-l"
                    m += f"bus_{stem},{case},ignored\n"
                    folds += f"bus_{stem},{fold},ignored\n"
                    archive.writestr(f"BUSBRA/Images/bus_{stem}.png", _picture(x[i, :, :, 1]))
                    archive.writestr(f"BUSBRA/Masks/mask_{stem}.png", _picture(_mask() > 0))
                archive.writestr("BUSBRA/bus_data.csv", m)
                archive.writestr("BUSBRA/5-fold-cv.csv", folds)
            with (
                patch.dict(c._EXPECTED, bra=len(cases)),
                patch.object(c, "_CASES", 166),
                patch.object(c, "_FOLDS", {1: 2, 2: 1, 3: 1, 4: 1, 5: 163}),
            ):
                x, y, rows = c.load_cohort("bra", directory, 32)
                self.assertTrue(np.array_equal(y[0], _mask() > 0))
                self.assertEqual(
                    [r["role"] for r in rows[:6]], ["train", "train", "train", "adapt", "hold", "hold"]
                )
                self.assertEqual(rows[6]["group"], rows[7]["group"])
                self.assertEqual(rows[6]["role"], rows[7]["role"])
                report = c.validate_cohort(x, y, rows)
                self.assertEqual(report["roles"]["probe"]["groups"], 80)
                self.assertEqual(report["roles"]["test"]["groups"], 81)
                self.assertEqual(report["roles"]["hold"]["groups"], 1)
                self.assertEqual(len(c.representative_indices(rows, "hold")), 1)
                with self.assertRaises(ValueError):
                    c.validate_cohort(x, y, rows, min_groups=81)

    def test_isic_paired_by_id_not_traversal(self):
        images = [
            (f"{c._INPUT}/ISIC_{i:07}.jpg", _picture(a, "JPEG")) for i, a in enumerate(_synthetic(2))
        ]
        masks = [
            (f"{c._TARGET}/ISIC_{i:07}_segmentation.png", _picture(np.rot90(_mask(), i))) for i in (1, 0)
        ]
        with patch.dict(c._EXPECTED, isic=2), _zip(images) as zi, _zip(masks) as zm:
            x, y, rows = c._pairs("isic", zi, zm, 32)
            self.assertEqual(rows[0]["id"], "ISIC_0000000")
            self.assertTrue(np.array_equal(y[0], _mask() > 0))
            self.assertTrue(np.array_equal(y[1], np.rot90(_mask()) > 0))
            self.assertEqual(x.shape, (2, 32, 32, 3))
            c._assign("isic", rows, c._components("isic", x, rows))
            self.assertEqual(c.validate_cohort(x, y, rows, min_groups=0)["groups"], 2)
            with _zip(masks[:1]) as missing, self.assertRaises(ValueError):
                c._pairs("isic", zi, missing, 32)
            bad = [(masks[0][0], _picture(_mask(30))), masks[1]]
            with _zip(bad) as wrong_size, self.assertRaises(ValueError):
                c._pairs("isic", zi, wrong_size, 32)
            with _zip([("other/ISIC_0000000.jpg", images[0][1])]) as wrong_folder:
                with self.assertRaises(ValueError):
                    c._pairs("isic", wrong_folder, zm, 32)

    def test_busi_external_only_and_no_source_representative_drift(self):
        rows = [dict(id=f"id{i}", group=f"old{i}") for i in range(332)]
        x = _synthetic(len(rows))
        x[1] = x[0] + 10
        y = np.zeros(x.shape[:3], dtype=bool)
        with patch.object(c, "load_busi", return_value=(x, y, rows)) as loader:
            c.load_cohort("busi", Path("synthetic"), 32)
        loader.assert_called_once_with(Path("synthetic/r0/BUSI.zip"), size=32)
        self.assertEqual({r["role"] for r in rows}, {"probe", "test"})
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        roles = {r["id"]: (r["role"], r["group"], r["representative"]) for r in rows}
        backwards = rows[::-1]
        c._assign("busi", backwards, c._components("busi", x[::-1], backwards))
        self.assertEqual(
            roles, {r["id"]: (r["role"], r["group"], r["representative"]) for r in backwards}
        )
        with self.assertRaises(ValueError):
            c.validate_cohort(x[::-1], y, rows)

    def test_fives_respects_redacting_reader_and_split(self):
        rows = [dict(id=str(i), group=str(i), split="train" if i < 600 else "test") for i in range(800)]
        x = _synthetic(len(rows))
        x[600] = x[0]
        rows[601]["group"] = rows[602]["group"]
        y = np.zeros(x.shape[:3], dtype=bool)
        with patch.object(c, "load_fives", return_value=(x, y, rows)) as loader:
            c.load_cohort("fives", "synthetic", 32)
        loader.assert_called_once_with(Path("synthetic/r0/FIVES.rar"), size=32)
        self.assertEqual(rows[0]["role"], "hold")
        self.assertEqual(rows[600]["role"], "hold")
        self.assertEqual(rows[601]["role"], rows[602]["role"])
        self.assertEqual(rows[601]["group"], rows[602]["group"])
        self.assertTrue(all(r["role"] in ("probe", "test") for r in rows[601:]))
        self.assertTrue(all(r["role"] in ("train", "adapt") for r in rows[1:600]))

    def test_transitive_links_and_invalid_arguments(self):
        x = _synthetic(4)
        x[1] = x[0, ::-1, ::-1]
        x[3] = x[2]
        rows = [dict(id=str(i), source_group=str(g)) for i, g in enumerate((0, 1, 1, 2))]
        self.assertEqual(c._components("bra", x, rows), [[0, 1, 2, 3]])
        for name, size in (("x", 224), ("kv", True), ("kv", 31), ("kv", 2049)):
            with self.assertRaises(ValueError):
                c.load_cohort(name, "synthetic", size)


if __name__ == "__main__":
    unittest.main()
