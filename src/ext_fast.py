"""CPU scoring for repeated comparisons. Reference implementation: ext_eval."""

from functools import lru_cache

import numpy as np
import torch

if __package__:
    from . import ext_eval as ref
else:
    import ext_eval as ref


def _grams(masks):
    """A single binary intersection matrix supplies both SAC-JC readouts."""
    pixels = masks.shape[1]
    # Each dot product sums zeros and ones, exactly representable up to 2**24
    # with full float32 matmul. Retain double outside this regime.
    single = pixels <= 2**24 and torch.get_float32_matmul_precision() == "highest"
    with torch.autocast("cpu", enabled=False):
        a = masks.float() if single else masks.double()
        inter = (a @ a.T).double()
    n = inter.diagonal()
    total = n[:, None] + n[None, :]
    norm = (n[:, None] * n[None, :]).sqrt()
    foreground = torch.where(norm > 0, inter / norm.clamp_min(1), (total == 0).double())
    return 1 - (total - 2 * inter) / pixels, foreground


@lru_cache(maxsize=16)
def _source_grams(bits, n, pixels):
    # The key contains the *actual* source bits. Tensor reuse or aliasing cannot
    # silently select an older matrix. No candidate response enters this cache.
    flat = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), count=n * pixels)
    return _grams(torch.from_numpy(flat.reshape(n, pixels)))


def _sac(masks, candidate):
    n = len(masks)
    bits = np.packbits(masks.numpy(), axis=None).tobytes()
    owner = _source_grams(bits, n, masks.numel() // n)
    other = _grams(candidate.flatten(1))
    return tuple((a - b).abs() for a, b in zip(owner, other))


def _groups(bank, candidate, n, stride):
    """Per-group values, keeping the reference's float64 mean order."""
    group_count = n // stride
    shape = (group_count, stride, -1)
    src = bank.source_masks[:n].numpy().reshape(shape)
    other = candidate[:n].numpy().reshape(shape)
    valid = bank.support[:n:stride].numpy().reshape(group_count, -1)
    pixels = bank.anchors[:n:stride].numpy()
    ix = (np.arange(group_count), pixels)
    if (pixels < 0).any() or (pixels >= valid.shape[1]).any() or not valid[ix].all():
        raise ValueError("A source anchor is outside its eligible support")
    denom = torch.from_numpy(valid.sum(axis=1, dtype=np.int64))
    values = {}

    def pool(matches, name=""):
        # matches is already restricted to eligible sites.
        values[name + "point"] = torch.from_numpy(matches[ix]).double()
        counts = torch.from_numpy(matches.sum(axis=1, dtype=np.int64))
        values[name + "dense"] = counts.double() / denom

    if bank.method == "akh":
        matches = src[:, 0] == other[:, 0]
        matches &= valid
        pool(matches)
    elif bank.method == "abf":
        agree = src[:, 1] == other[:, 1]
        agree &= valid
        pair = src[:, 0] == other[:, 0]
        pair &= agree
        pool(agree, "label_")
        pool(pair, "transition_")
        # Add integer counts before division, matching the reference's per-site
        # 0, 1/2, 1 weighting even when the support count is odd.
        pool(np.add(agree, pair, dtype=np.uint8))
        values["point"] *= 0.5
        values["dense"] *= 0.5
    else:
        # Each pixel contributes k/5. Divide *before* spatial averaging to retain
        # the reference's floating-point summation order, including masked zeros.
        matches = (src == other).sum(axis=1, dtype=np.uint8)
        matches *= valid
        values["point"] = torch.from_numpy(matches[ix]).double() / stride
        values["dense"] = torch.from_numpy(matches).double().div_(stride).sum(1) / denom
        pool(matches > stride // 2, "trajectory_pass_")
    return values


@torch.no_grad()
def evaluate(bank, candidate):
    """Equivalent to ext_eval.evaluate for full banks and CPU bool responses."""
    ref._cpu_tensor(candidate, torch.bool, "candidate")
    if bank.method not in ref.METHODS or bank.metadata["budget"] != 40:
        raise ValueError("Expected a full construction bank with budget 40")
    if candidate.shape != bank.source_masks.shape:
        raise ValueError(f"Expected all available responses {tuple(bank.source_masks.shape)}")
    available = len(candidate)
    n = max((q for q in ref.BUDGETS if q <= available), default=0)
    if not n or available > 40:
        return ref.evaluate(bank, candidate)
    candidate = candidate.contiguous()
    kind = bank.method
    stride = ref._base.STRIDE[kind]
    if kind == "sac_jc":
        dense, fg = _sac(bank.source_masks[:n], candidate[:n])
    else:
        values = _groups(bank, candidate, n, stride)
    output = {}
    for q in ref.BUDGETS:
        prefix = bank if q == 40 else bank.prefix(q)
        if not prefix.valid:
            output[str(q)] = ref._base.score_probes(prefix, candidate[:q])
            continue
        k = q // stride
        item = dict(
            method=kind,
            valid=True,
            n_queries=q,
            n_groups=k,
            score=None,
            point=None,
            dense=None,
            reason=prefix.metadata["reason"],
        )
        if kind == "sac_jc":
            # Rows must be re-averaged over q columns, not over the full bank.
            sub = dense[:q, :q].contiguous()
            item["dense"] = 1 - float(sub.mean())
            item["dense_by_group"] = (1 - sub.mean(1)).tolist()
            item["foreground"] = 1 - float(fg[:q, :q].contiguous().mean())
        else:
            for name, values_by_group in values.items():
                item[name] = float(values_by_group[:k].mean())
                if name in ("dense", "point"):
                    item[name + "_by_group"] = values_by_group[:k].tolist()
        item["score"] = item["dense" if kind in ("akh", "sac_jc") else "point"]
        output[str(q)] = item
    return output
