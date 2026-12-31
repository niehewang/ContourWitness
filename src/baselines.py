"""Offline mask-only adaptations. No candidate model is accepted by the scorer.

See docs/comparisons.md for the source papers and the transfer choices.
Only pass local, owned, frozen binary segmentation networks to build_probes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


STRIDE = {"akh": 1, "sac_jc": 1, "adv_tra": 5, "abf": 2}
BUDGETS = (10, 20, 40)


def _hard(value, shape, name):
    t = torch.as_tensor(value).detach().cpu()
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(t.shape)}")
    if t.dtype != torch.bool and not bool(((t == 0) | (t == 1)).all()):
        raise ValueError(f"{name} must contain exact binary labels 0/1")
    return t.bool().contiguous()


@dataclass
class ProbeSet:
    """Each row is one charged image. Supports and anchors repeat inside a group."""

    method: str
    images: torch.Tensor
    source_masks: torch.Tensor
    support: torch.Tensor
    anchors: torch.Tensor
    metadata: dict[str, Any]

    @property
    def valid(self):
        return len(self.images) == self.metadata["budget"]

    def prefix(self, budget: int) -> "ProbeSet":
        """Keep complete trajectories or pairs and retain the full offline cost."""
        if budget not in BUDGETS or budget > self.metadata["budget"]:
            raise ValueError("A prefix must be 10, 20 or 40 and not exceed its parent")
        n = min(budget, len(self.images))
        records = self.metadata["groups"][: n // STRIDE[self.method]]
        meta = {
            **self.metadata,
            "budget": budget,
            "n_queries": n,
            "groups": records,
            "valid": n == budget,
            "n_groups": len(records),
            "reason": None if n == budget else "insufficient_eligible_groups",
        }
        return ProbeSet(
            self.method, self.images[:n], self.source_masks[:n], self.support[:n], self.anchors[:n], meta
        )


class _Source:
    def __init__(self, model):
        self.model = model
        first = next(model.parameters(), None)
        if first is None:
            first = next(model.buffers(), torch.empty(0))
        self.device = first.device
        self.forward_images = 0
        self.backward_images = 0

    def __call__(self, x):
        z = self.model(x)
        self.forward_images += len(x)
        if not torch.is_tensor(z) or z.shape != (len(x), 1, *x.shape[2:]):
            raise ValueError("Source model must return logits [N,1,H,W]")
        if not bool(torch.isfinite(z).all()):
            raise ValueError("Non-finite source logits")
        return z

    def step(self, x, anchors, labels, sizes, targeted):
        """Differentiate only local source logits at a fixed spatial location."""
        with torch.enable_grad():
            t = x.detach().requires_grad_(True)
            z = self(t)
            logit = _at(z, anchors)
            loss = F.binary_cross_entropy_with_logits(logit, labels.float(), reduction="sum")
            grad = torch.autograd.grad(loss, t, allow_unused=True)[0] if loss.requires_grad else None
        self.backward_images += len(x)
        if grad is None:
            grad = torch.zeros_like(x)
        if not bool(torch.isfinite(grad).all()):
            raise ValueError("Non-finite source input derivative")
        delta = grad.sign() * sizes.reshape(-1, 1, 1, 1)
        if targeted:
            nxt = x - delta
            # ADV-TRA's implementation leaves out-of-range coordinates unchanged.
            nxt = torch.where((nxt >= 0) & (nxt <= 1), nxt, x)
        else:
            nxt = (x + delta).clamp(0, 1)
        return nxt.detach(), z.detach()


def _at(x, index):
    return x.flatten(1).gather(1, index[:, None]).squeeze(1)


def _batches(entries, size):
    for i in range(0, len(entries), size):
        yield entries[i : i + size]


def _jpeg(x, quality):
    rgb = (255 * x).floor().byte().permute(1, 2, 0).numpy()
    with BytesIO() as stream:
        Image.fromarray(rgb).save(stream, format="JPEG", quality=quality)
        stream.seek(0)
        with Image.open(stream) as decoded:
            out = np.array(decoded.convert("RGB"), copy=True)
    return torch.from_numpy(out).permute(2, 0, 1).float() / 255


@contextmanager
def _feature_hook(model, feature_layer):
    """Default to the tensor entering the final single-channel convolution."""
    modules = dict(model.named_modules())
    if feature_layer is None:
        heads = [(n, m) for n, m in modules.items() if isinstance(m, nn.Conv2d) and m.out_channels == 1]
        if not heads:
            raise ValueError("ABF needs feature_layer when a 1-channel head cannot be found")
        name, module = heads[-1]
        use_input = True
    else:
        module = modules.get(feature_layer) if isinstance(feature_layer, str) else feature_layer
        name = next((n for n, m in modules.items() if m is module), None)
        if name is None:
            raise ValueError("feature_layer is not a module of the source model")
        use_input = False
    cache = {}

    def capture(_, inputs, output):
        feat = inputs[0] if use_input else output
        if not torch.is_tensor(feat) or feat.ndim not in (2, 4):
            raise ValueError("ABF features must have shape [N,C] or [N,C,H,W]")
        cache["features"] = feat.detach().clone()

    handle = module.register_forward_hook(capture)
    try:
        yield cache, {"feature_layer": name, "feature_side": "input" if use_input else "output"}
    finally:
        handle.remove()


def _features_at(features, anchors, shape):
    if features.shape[0] != len(anchors):
        raise ValueError("Feature batch size mismatch")
    if features.ndim == 2:
        values = features
    else:
        h, w = shape
        cols = 2 * ((anchors % w) + 0.5) / w - 1
        rows = 2 * ((anchors // w) + 0.5) / h - 1
        grid = torch.stack((cols, rows), dim=-1)[:, None, None, :]
        values = F.grid_sample(features.float(), grid, align_corners=False, padding_mode="border")[
            :, :, 0, 0
        ]
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite source features")
    return values.cpu().numpy().astype(np.float64)


def _choose_abf(candidates, needed, tau):
    """Alternate class quotas, prefer the paper's margin band, then joint ranks."""
    chosen, used = [], set()
    for k in range(needed):
        pool = [c for c in candidates if c["index"] not in used]
        if not pool:
            break
        # A relaxed candidate is only used if the margin band is exhausted.
        strict = [c for c in pool if c["margin"] <= tau]
        pool = strict or pool
        pool = [c for c in pool if c["label"] == k % 2] or pool
        previous = [c for c in chosen if c["label"] == pool[0]["label"]]
        margins = np.array([c["margin"] for c in pool])
        if previous and strict:
            bank = np.stack([c["feature"] for c in previous])
            dist = np.array([np.linalg.norm(c["feature"] - bank, axis=1).min() for c in pool])
            # Equal values get equal ranks. Sum of two ranks avoids units mixing.
            rank = np.searchsorted(np.sort(margins), margins) + np.searchsorted(np.sort(-dist), -dist)
            idx = np.lexsort((margins, rank))[0]
        else:
            idx = margins.argmin()
        chosen.append(pool[idx])
        used.add(pool[idx]["index"])
    return chosen


def _abf(source, x, y, clean, order, rng, needed, batch, layer, eps, tau, stats):
    # One random originally correct site per available class per case.
    proposed = []
    for i in order:
        for label in (0, 1):
            sites = torch.where(((clean[i] == y[i]) & (y[i] == label)).flatten())[0]
            if len(sites):
                proposed.append((i, int(sites[rng.integers(len(sites))]), label))
    stats.update({"proposed_anchors": len(proposed), "epsilon": eps, "margin_limit": tau})
    candidates, pairs = [], {}
    with _feature_hook(source.model, layer) as (cache, description):
        stats.update(description)
        for group in _batches(proposed, batch):
            ids, pix, label = zip(*group)
            a = torch.tensor(pix, device=source.device)
            labels = torch.tensor(label, device=source.device)
            size = torch.full_like(a, eps, dtype=torch.float32)
            adv, z0 = source.step(x[list(ids)].to(source.device), a, labels, size, False)
            cache.clear()
            z = source(adv)
            if "features" not in cache:
                raise ValueError("The chosen feature layer was not executed")
            f = _features_at(cache.pop("features"), a, x.shape[-2:])
            margin = (_at(z, a) * (2 * labels - 1)).tolist()
            correct = ((_at(z, a) >= 0) == labels).tolist()
            # Preserve exact FGSM inputs and masks. Rebatching can perturb small
            # input gradients, particularly for mixed spatial resolutions on GPU.
            adv_cpu, z_cpu, original = adv.cpu(), z.cpu(), (z0 >= 0).cpu()
            for j, (i, u, c) in enumerate(group):
                if correct[j] and margin[j] >= 0:
                    pred1 = z_cpu[j] >= 0
                    eligible = (original[j] == y[i]) & (pred1 == y[i])
                    eligible &= z_cpu[j].abs() <= max(tau, margin[j])
                    if not bool(eligible.flatten()[u]):
                        raise RuntimeError("ABF source anchor stability check failed")
                    pairs[(i, u)] = (adv_cpu[j].clone(), torch.stack((original[j], pred1)), eligible)
                    candidates.append(
                        dict(index=i, anchor=u, label=c, margin=float(margin[j]), feature=f[j])
                    )
    stats.update(
        non_crossing=len(candidates),
        in_margin=sum(c["margin"] <= tau for c in candidates),
        rejected_crossing=len(proposed) - len(candidates),
    )
    selected = _choose_abf(candidates, needed, tau)
    for c in selected:
        i, u = c["index"], c["anchor"]
        adv, masks, eligible = pairs[(i, u)]
        details = {k: v for k, v in c.items() if k != "feature"}
        details["relaxed"] = c["margin"] > tau
        yield torch.stack([x[i], adv]), masks, eligible, u, details


def _adv_tra(source, x, y, clean, order, rng, needed, batch, max_iter, stats):
    """Binary specialization of the two-sided trajectory, one transition per case."""
    proposed = []
    for i in order:
        preferred = len(proposed) % 2
        good = clean[i] == y[i]
        sites = torch.where((good & (y[i] == preferred)).flatten())[0]
        if not len(sites):
            sites = torch.where(good.flatten())[0]
        if len(sites):
            u = int(sites[rng.integers(len(sites))])
            proposed.append((i, u, int(y[i].flatten()[u])))
    stats.update(
        max_iterations=max_iter,
        initial_step=0.05,
        brake=0.95,
        length_factor=0.9,
        attempted=0,
        converged=0,
        rejected_steps=0,
        rejected_limit=0,
        no_correct=len(x) - len(proposed),
    )
    remaining = needed
    for group in _batches(proposed, min(batch, needed)):
        ids, pixel, classes = zip(*group)
        stats["attempted"] += len(group)
        initial = x[list(ids)].to(source.device)
        a = torch.tensor(pixel, device=source.device)
        target = 1 - torch.tensor(classes, device=source.device)
        active = torch.arange(len(group), device=source.device)
        steps = torch.full((len(group),), 0.05, device=source.device)
        found = {}
        for k in range(max_iter):
            if not len(active):
                break
            x0, u, t, s = initial[active], a[active], target[active], steps[active]
            # Enforce the positive zero-brake-loss solution s1 = 0.95*s0.
            x1, z0 = source.step(x0, u, t, s, True)
            x2, z1 = source.step(x1, u, t, 0.95 * s, True)
            z2 = source(x2)
            early = (_at(z1, u) >= 0) == t
            arrived = (_at(z2, u) >= 0) == t
            hit = (~early) & arrived
            if bool(hit.any()):
                x3, _ = source.step(x2[hit], u[hit], t[hit], 0.95 * s[hit], True)
                x4, z3 = source.step(x3, u[hit], t[hit], s[hit], True)
                z4 = source(x4)
                seq = torch.stack((x0[hit], x1[hit], x2[hit], x3, x4), 1).cpu()
                pred = (torch.stack((z0[hit], z1[hit], z2[hit], z3, z4), 1) >= 0).cpu()
                for j, pos in enumerate(active[hit].tolist()):
                    i, site, label = group[pos]
                    masks = pred[j]
                    support = (masks[0] == y[i]) & (masks[1] == masks[0]) & (masks[2] != masks[0])
                    if not bool(support.flatten()[site]):
                        raise RuntimeError("ADV-TRA first-crossing check failed")
                    details = dict(
                        index=i, anchor=site, label=label, step=float(steps[pos]), iterations=k + 1
                    )
                    found[pos] = (seq[j], masks, support, site, details)
            scale = torch.where(early, 0.9 + 0.049 * k / max_iter, 1 / 0.9 - 0.049 * k / max_iter)
            steps[active] = s * scale
            within = (steps[active] <= 1) & (steps[active] > 1e-8)
            stats["rejected_steps"] += int((~hit & ~within).sum())
            active = active[~hit & within]
        stats["rejected_limit"] += len(active)
        stats["converged"] += len(found)
        for pos in sorted(found):
            yield found[pos]
            remaining -= 1
            if not remaining:
                return


@torch.no_grad()
def build_probes(
    method,
    model,
    x,
    y,
    budget=40,
    seed=0,
    *,
    feature_layer=None,
    batch_size=8,
    jpeg_quality=25,
    epsilon=8 / 255,
    margin_limit=1.0,
    max_adv_iterations=300,
):
    """Generate an owner-only query bank on an already separated probe cohort.

    RGB [N,3,H,W] in [0,1], binary labels [N,1,H,W]. CPU tensors are returned.
    A short bank is flagged invalid. No padding, repetition or hidden retries.
    """
    method = method.lower().replace("-", "_")
    if method not in STRIDE or budget not in BUDGETS:
        raise ValueError("Use akh, sac_jc, adv_tra or abf with budget 10, 20 or 40")
    if batch_size < 1 or max_adv_iterations < 1 or not 1 <= jpeg_quality <= 100:
        raise ValueError("Invalid batch size, iteration limit or JPEG quality")
    if not 0 < epsilon <= 1 or not np.isfinite(margin_limit) or margin_limit < 0:
        raise ValueError("Invalid ABF settings")
    if torch.is_inference_mode_enabled() and method in ("adv_tra", "abf"):
        raise ValueError("Source-gradient probe construction must run outside inference_mode")
    x = torch.as_tensor(x).detach().cpu().float().contiguous()
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape) < 1:
        raise ValueError("Expected nonempty [N,3,H,W] input")
    if not bool(((x >= 0) & (x <= 1)).all()):
        raise ValueError("Images must be finite and in [0,1]")
    y = _hard(y, (len(x), 1, *x.shape[2:]), "y")
    source = _Source(model)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x)).tolist()
    desired = budget // STRIDE[method]
    stats = {"pool_size": len(x)}
    groups = []
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        if method == "sac_jc":
            stats["jpeg_quality"] = jpeg_quality
            for ids in _batches(order[:desired], batch_size):
                jpg = torch.stack([_jpeg(x[i], jpeg_quality) for i in ids])
                masks = (source(jpg.to(source.device)) >= 0).cpu()
                for j, i in enumerate(ids):
                    groups.append(
                        (jpg[j : j + 1], masks[j : j + 1], torch.ones_like(y[i]), -1, dict(index=i))
                    )
        else:
            clean = torch.cat([(source(b.to(source.device)) >= 0).cpu() for b in x.split(batch_size)])
            if method == "akh":
                error = clean != y
                stats["no_error"] = int((~error.flatten(1).any(1)).sum())
                for i in order:
                    sites = torch.where(error[i].flatten())[0]
                    if len(sites):
                        u = int(sites[rng.integers(len(sites))])
                        groups.append(
                            (x[i : i + 1], clean[i : i + 1], error[i], u, dict(index=i, anchor=u))
                        )
                    if len(groups) == desired:
                        break
            elif method == "adv_tra":
                groups = list(
                    _adv_tra(
                        source, x, y, clean, order, rng, desired, batch_size, max_adv_iterations, stats
                    )
                )
            else:
                groups = list(
                    _abf(
                        source,
                        x,
                        y,
                        clean,
                        order,
                        rng,
                        desired,
                        batch_size,
                        feature_layer,
                        epsilon,
                        margin_limit,
                        stats,
                    )
                )
    finally:
        for module, state in modes:
            module.training = state
    stride = STRIDE[method]
    records = [{**g[4], "sites": int(g[2].sum())} for g in groups]
    meta = dict(
        method=method,
        seed=int(seed),
        build_budget=budget,
        budget=budget,
        stride=stride,
        n_groups=len(groups),
        n_queries=len(groups) * stride,
        batch_size=batch_size,
        source_forward_images=source.forward_images,
        source_backward_images=source.backward_images,
        groups=records,
        valid=len(groups) == desired,
        selection=stats,
        reason=None if len(groups) == desired else "insufficient_eligible_groups",
    )
    images = torch.cat([g[0] for g in groups]) if groups else x[:0]
    masks = torch.cat([g[1] for g in groups]) if groups else y[:0]
    support = torch.stack([g[2] for g in groups]).repeat_interleave(stride, 0) if groups else y[:0]
    anchors = torch.tensor([g[3] for g in groups], dtype=torch.long).repeat_interleave(stride)
    return ProbeSet(method, images, masks, support, anchors, meta)


def _gram(masks, foreground):
    """One-hot cosine equals the fraction of matching labels per image pair."""
    a = masks.flatten(1).double()
    n = a.sum(1)
    inter = a @ a.T
    if foreground:
        norm = (n[:, None] * n[None, :]).sqrt()
        empty = (n[:, None] + n[None, :]) == 0
        return torch.where(norm > 0, inter / norm.clamp_min(1), empty.double())
    return 1 - (n[:, None] + n[None, :] - 2 * inter) / a.shape[1]


@torch.no_grad()
def score_probes(probes: ProbeSet, candidate_masks):
    """Higher scores indicate more agreement. No candidate internals or probabilities."""
    o = probes.source_masks
    c = _hard(candidate_masks, o.shape, "candidate_masks")
    kind, stride = probes.method, STRIDE[probes.method]
    result = dict(
        method=kind,
        valid=probes.valid,
        n_queries=len(o),
        n_groups=len(o) // stride,
        score=None,
        point=None,
        dense=None,
        reason=probes.metadata["reason"],
    )
    if not probes.valid:
        return result
    if kind == "sac_jc":
        for fg, key in ((False, "dense"), (True, "foreground")):
            dist = (_gram(o, fg) - _gram(c, fg)).abs()
            result[key] = 1 - float(dist.mean())
            if not fg:
                result["dense_by_group"] = (1 - dist.mean(1)).tolist()
        result["score"] = result["dense"]
        return result
    equal = (o == c).reshape(-1, stride, o.shape[-2] * o.shape[-1])
    mask = probes.support[::stride].flatten(1)
    idx = probes.anchors[::stride, None]
    if not bool(mask.gather(1, idx).all()):
        raise ValueError("A source anchor is outside its eligible support")

    def pool(per_pixel, name=""):
        point = per_pixel.gather(1, idx).squeeze(1)
        dense = (per_pixel * mask).sum(1) / mask.sum(1)
        for key, val in (("point", point), ("dense", dense)):
            result[name + key] = float(val.mean())
            if not name:
                result[key + "_by_group"] = val.tolist()

    if kind == "abf":
        agree = equal[:, 1].double()
        same_pair = equal.all(1).double()
        pool(0.5 * (agree + same_pair))
        pool(agree, "label_")
        pool(same_pair, "transition_")
    else:
        agreement = equal.double().mean(1)
        pool(agreement)
        if kind == "adv_tra":
            pool((agreement > 0.5).double(), "trajectory_pass_")
    result["score"] = result["dense" if kind == "akh" else "point"]
    return result
