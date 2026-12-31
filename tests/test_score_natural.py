"""Synthetic CPU checks. File entry point exercises the same-directory spawn path."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import geometry
import score_natural as sn


def _bank():
    rng = np.random.default_rng(8407)
    bits = rng.uniform(size=(4, 3, 40, 17, 24)) > 0.84
    yy, xx = np.indices((17, 24))
    bits[0, 0, 0] = xx < 11
    bits[0, 1, 0] = xx < 13
    bits[1, 0, 0] = yy > 8
    bits[2, 0, ::2] = bits[0, 0, ::2]  # equal native sources on alternating queries
    bits[3, 1, :] = bits[0, 0, :]
    bits[1, 2, :] = bits[1, 1, :]
    bits[:, :, 12] = False
    bits[:, :, 22] = True
    bits[3, 0, 33] = False
    bits[0, 0, 37] = False
    return bits, np.packbits(bits, axis=-1, bitorder="little")


class NaturalTests(unittest.TestCase):
    def test_inline_spawn_and_random_raw_pairs(self):
        masks, bits = _bank()
        frozen = bits.copy()
        bits.flags.writeable = False
        events = []
        # A lambda deliberately cannot be pickled. All callbacks must be local.
        progress = lambda done, total: events.append((os.getpid(), done, total))
        with patch.object(sn, "ProcessPoolExecutor", side_effect=AssertionError("not inline")):
            serial = sn.score_array(bits, np.int64(3), workers=1, progress=progress)
        expected = [(os.getpid(), i, 40) for i in range(1, 41)]
        self.assertEqual(expected, events)
        events.clear()
        parallel = sn.score_array(bits, 3, workers=2, progress=progress)
        self.assertEqual(expected, events)
        self.assertEqual(sn.NAMES, geometry.NAMES)
        self.assertEqual(parallel.shape, (3, 4, 3, 40, len(geometry.NAMES)))
        self.assertEqual(parallel.dtype, np.float64)
        self.assertTrue(parallel.flags.c_contiguous)
        self.assertTrue(np.isfinite(parallel).all())
        np.testing.assert_array_equal(serial, parallel)
        np.testing.assert_array_equal(bits, frozen)
        rng = np.random.default_rng(930)
        selected = [
            (0, 0, 1, 0),
            (0, 1, 0, 0),
            (2, 3, 1, 0),
            (1, 2, 2, 12),
            (2, 1, 2, 22),
            (0, 3, 0, 33),
            (0, 1, 1, 37),
            (2, 3, 2, 39),
        ]
        selected.extend(rng.integers([3, 4, 3, 40], size=(120, 4)).tolist())
        for owner, root, policy, q in selected:
            direct = geometry.score_pair(masks[owner, 0, q], masks[root, policy, q])
            np.testing.assert_array_equal(direct, parallel[owner, root, policy, q])
        self.assertEqual(parallel[0, 0, 1, 0, geometry.INDEX["offset"]], -2.0)
        np.testing.assert_array_equal(parallel[0, :, :, ::2], parallel[2, :, :, ::2])

    def test_one_field_per_distinct_mask_per_query(self):
        _, bits = _bank()
        q = np.ascontiguousarray(bits[:, :, 0])
        distinct = len({a.tobytes() for a in q.reshape(-1, *q.shape[-2:])})
        native_count = len({a.tobytes() for a in q[:3, 0]})
        with (
            patch.object(sn.geometry, "build_field", wraps=geometry.build_field) as build,
            patch.object(sn.geometry, "from_fields", wraps=geometry.from_fields) as pair,
            patch.object(sn.np, "unpackbits", wraps=np.unpackbits) as unpack,
        ):
            sn._score_query(q, 3)
            self.assertEqual(build.call_count, distinct)
            self.assertEqual(unpack.call_count, distinct)
            self.assertTrue(all(item.args[0].ndim == 2 for item in unpack.call_args_list))
            self.assertEqual(pair.call_count, native_count * distinct)

    def test_empty_single_policy_and_no_cross_query_cache(self):
        packed = np.zeros((1, 1, 40, 11, 2), np.uint8)
        with patch.object(sn.geometry, "build_field", wraps=geometry.build_field) as build:
            out = sn.score_array(packed, 1, workers=1)
            self.assertEqual(build.call_count, 40)
        self.assertEqual(out.shape, (1, 1, 1, 40, 18))
        np.testing.assert_array_equal(out[..., geometry.INDEX["dice"]], 1.0)
        np.testing.assert_array_equal(out[..., geometry.INDEX["support_valid"]], 0.0)

    def test_input_contract(self):
        _, x = _bank()
        for invalid in (x.astype(bool), x.astype(np.int8), None):
            with self.assertRaises(TypeError):
                sn.score_array(invalid, 1, workers=1)
        for invalid in (
            x[:, :, :39].copy(),
            x[0],
            x[:, :, :, ::-1],
            x[:, :0],
            x.transpose(1, 0, 2, 3, 4),
        ):
            with self.assertRaises(ValueError):
                sn.score_array(invalid, 1, workers=1)
        for owner in (0, -2, len(x) + 1, 0.5, True):
            with self.assertRaises((TypeError, ValueError)):
                sn.score_array(x, owner, workers=1)
        for count in (0, -2, 1.2, np.bool_(False)):
            with self.assertRaises((TypeError, ValueError)):
                sn.score_array(x, 1, workers=count)
        with self.assertRaises(TypeError):
            sn.score_array(x, 1, workers=1, progress=4)

    def test_progress_exception_propagates(self):
        def stop(done, total):
            if done == 2:
                raise RuntimeError("synthetic stop")

        x = np.zeros((1, 1, 40, 9, 1), np.uint8)
        with self.assertRaisesRegex(RuntimeError, "synthetic stop"):
            sn.score_array(x, 1, workers=2, progress=stop)


if __name__ == "__main__":
    unittest.main()
