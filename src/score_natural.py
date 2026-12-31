"""CPU-only scoring for packed probe responses. No model or device imports."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing as mp
import operator

import numpy as np

if __package__:
    from . import geometry
else:
    import geometry


NAMES = geometry.NAMES
_QUERIES = 40


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        n = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if n < 1:
        raise ValueError(f"{name} must be positive")
    return n


def _field(bits):
    # unpackbits produces bytes of value 0 or 1. The view adds no copy.
    mask = np.unpackbits(bits, axis=-1, bitorder="little").view(np.bool_)
    return geometry.build_field(mask)


def _score_query(bits, n_owners):
    """Process one [root, policy, H, packed_width] slice in isolation."""
    roots, policies, h, wb = bits.shape
    # The keys compare the actual bytes. Equal hashes alone never merge masks.
    sources = {}
    owner_map = []
    for i in range(n_owners):
        native = bits[i, 0]
        key = native.tobytes()
        if key not in sources:
            sources[key] = (len(sources), _field(native))
        owner_map.append(sources[key][0])

    scores = np.empty((len(sources), roots * policies, len(NAMES)), dtype=np.float64)
    seen = {}
    for k, mask in enumerate(bits.reshape(roots * policies, h, wb)):
        key = mask.tobytes()
        previous = seen.get(key)
        if previous is not None:
            scores[:, k] = scores[:, previous]
            continue
        seen[key] = k
        native = sources.get(key)
        candidate = native[1] if native is not None else _field(mask)
        for slot, source in sources.values():
            scores[slot, k] = geometry.from_fields(source, candidate)
        # Keep all native fields for this query but no bank of candidate fields.
        del candidate
    if len(sources) != n_owners:
        scores = scores[owner_map]
    return scores.reshape(n_owners, roots, policies, len(NAMES))


def score_array(packed, n_owners, workers=8, *, progress=None):
    """Return float64 [owner, root, policy, 40, len(NAMES)] in input order.

    Input is C-contiguous uint8 [root, policy, 40, H, W//8] from np.packbits
    with axis=-1, bitorder="little" and W divisible by eight. For owner i the
    source always comes from [i, 0] at the same query index as the candidate.

    workers=1 runs inline. Multiple workers use spawn even on Linux: invoke
    from a guarded script entry point. progress(done, total), if supplied, runs
    in the parent after the corresponding query result has been copied.
    """
    if not isinstance(packed, np.ndarray) or packed.dtype != np.uint8:
        raise TypeError("packed must be a NumPy uint8 array")
    if (
        packed.ndim != 5
        or packed.shape[2] != _QUERIES
        or min(packed.shape) == 0
        or not packed.flags.c_contiguous
    ):
        raise ValueError("Expected nonempty C-contiguous [root,policy,40,H,W//8]")
    n_owners = _positive_integer(n_owners, "n_owners")
    workers = min(_positive_integer(workers, "workers"), _QUERIES)
    roots, policies = packed.shape[:2]
    if n_owners > roots:
        raise ValueError("n_owners cannot exceed the number of roots")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None")

    out = np.empty((n_owners, roots, policies, _QUERIES, len(NAMES)), dtype=np.float64)
    if workers == 1:
        for q in range(_QUERIES):
            bits = np.ascontiguousarray(packed[:, :, q])
            out[:, :, :, q] = _score_query(bits, n_owners)
            if progress is not None:
                progress(q + 1, _QUERIES)
        return out

    # A task carries just one compressed query, never the entire input.
    # Bound the queue so fast producers cannot duplicate the full bank.
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    pending = {}
    submitted = completed = 0
    try:
        while completed < _QUERIES:
            while submitted < _QUERIES and len(pending) < workers + 2:
                bits = np.ascontiguousarray(packed[:, :, submitted])
                job = pool.submit(_score_query, bits, n_owners)
                pending[job] = submitted
                submitted += 1
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in finished:
                q = pending.pop(job)
                out[:, :, :, q] = job.result()
                completed += 1
                if progress is not None:
                    progress(completed, _QUERIES)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return out
