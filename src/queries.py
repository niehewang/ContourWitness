"""Collect hard predictions and probe-bank scores from local segmenter checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from ext_eval import make_banks, evaluate
from ext_fast import evaluate as fast
from networks import build_model
from train import DOMAINS, COUNTS, EPOCHS, EXPECTED, seed_for, prepare, sha, write_json

O: Path


def save(name, data):
    write_json(O / name, data)


POL = [
    'native',
    'd2',
    'e2',
    'ft6',
    'ft6d2',
    't35',
    't65',
    'ft1',
    'd1',
    'e1',
    'd3',
    'e3',
    'blur',
    'half',
    'prune',
]
ARCH = ['resunet', 'mbfpn', 'swinfpn']
EXT = ['akh', 'sac_jc', 'abf', 'adv_tra']


def image_net(side, file):
    from PIL import Image

    assert sha(file) == 'f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c'
    samples = []
    ids = []
    classes = set()
    with tarfile.open(file, 'r|*') as tar:
        for member in tar:
            if (
                not member.isfile()
                or member.size > 25000000
                or member.name.split('/')[-1].startswith('.')
            ):
                continue
            if not member.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            tag = member.name.split('/')[-2]
            if tag in classes or not tag.isdigit():
                continue
            with tar.extractfile(member) as s:
                blob = s.read()
            with Image.open(io.BytesIO(blob)) as im:
                samples.append(
                    np.array(im.convert('RGB').resize((side, side), Image.Resampling.BILINEAR))
                )
            ids.append((member.name, hashlib.sha256(blob).hexdigest()))
            classes.add(tag)
            if len(ids) == 40:
                break
    assert len(classes) == len(ids) == 40
    save('imagenetv2.json', ids)
    return np.stack(samples)


def pack(x):
    assert x.dtype == torch.bool and x.ndim == 4 and x.shape[1] == 1
    return np.packbits(x.detach().cpu().numpy()[:, 0], axis=-1, bitorder='little')


def unpack(p):
    return torch.from_numpy(np.unpackbits(p, axis=-1, bitorder='little').view(bool))[:, None]


def npz(path, **data):
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=2) as zp:
        for key, a in data.items():
            with zp.open(key + '.npy', 'w') as s:
                np.lib.format.write_array(s, np.ascontiguousarray(a), allow_pickle=False)


def getmodel(arch):
    return build_model(arch, None).cuda().to(memory_format=torch.channels_last).eval()


def weights(model, files, idx, epoch):
    fp = files[(idx, epoch)]
    model.load_state_dict(torch.load(fp, map_location='cpu', weights_only=True))
    model.eval()


def zero_small(model):
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim < 2:
                continue
            val = p.abs().flatten()
            k = int(0.2 * val.numel())
            if k:
                p.masked_fill_(p.abs() <= val.kthvalue(k).values, 0)


def logits(model, x):
    with torch.no_grad():
        z = torch.cat([model(b.contiguous(memory_format=torch.channels_last)) for b in x.split(8)])
        if not torch.isfinite(z).all():
            raise ValueError('invalid response')
        return z


def morphology(m, r):
    a = torch.arange(-r, r + 1, device=m.device)
    disk = (a[:, None] ** 2 + a[None, :] ** 2 <= r * r).float()[None, None]
    d = F.conv2d(F.pad(m.float(), (r, r, r, r), mode='replicate'), disk)
    return d > 0.5, d > disk.sum() - 0.5


def process(z, z1, z6, extra=None):
    m = z >= 0
    f = z6 >= 0
    d2, e2 = morphology(m, 2)
    out = [m, d2, e2, f, morphology(f, 2)[0], z.sigmoid() >= 0.35, z.sigmoid() >= 0.65, z1 >= 0]
    if extra is not None:
        a = torch.arange(-6, 7, device=z.device, dtype=torch.float32)
        k = torch.exp(-a.square() / 8.0)
        k = k / k.sum()
        g = (k[:, None] * k[None, :])[None, None]
        sm = F.conv2d(F.pad(m.float(), (6, 6, 6, 6), mode='replicate'), g) >= 0.5
        low = (
            F.interpolate(
                F.avg_pool2d(m.float(), 2), scale_factor=2, mode='bilinear', align_corners=False
            )
            >= 0.5
        )
        out.extend([*morphology(m, 1), *morphology(m, 3), sm, low, extra >= 0])
    return out


def task_quality(m, truth):
    # Dice and boundary F at 2px with a 4-connected inner boundary.
    def area(z):
        return z.sum((1, 2, 3)).double()

    def boundary(z):
        return z & (~morphology(z, 1)[1])

    def ratio(a, b):
        return torch.where(b > 0, a / b.clamp_min(1), torch.ones_like(a))

    a, b = area(m), area(truth)
    dice = ratio(2 * area(m & truth), a + b)
    u, v = boundary(m), boundary(truth)
    p = ratio(area(u & morphology(v, 2)[0]), area(u))
    r = ratio(area(v & morphology(u, 2)[0]), area(v))
    bf = 2 * p * r / (p + r).clamp_min(1e-12)
    return torch.stack([dice, bf, a, b], 1).cpu().numpy()


def control():
    a = torch.full((4, 1, 32, 32), -1.0, device='cuda')
    a[0, 0, 10:20, 10:20] = 1
    a[1] = 1
    a[3, 0, 0, 0] = 1
    v = process(a, a, a, a)
    assert len(v) == len(POL) and v[0].sum() == 1125 and v[1][0].sum() == 184 and v[2][0].sum() == 36
    assert all(m[1].all() and not m[2].any() for m in v)
    assert all(torch.equal(v[j], v[0]) for j in (3, 5, 6, 7, 14))
    assert torch.equal(v[4], v[1]) and torch.equal(unpack(pack(v[0])), v[0].cpu())
    assert torch.equal(unpack(pack(v[2])), v[2].cpu())
    assert np.allclose(task_quality(v[0], v[0])[:, :2], 1)
    assert np.allclose(task_quality(v[0][:1], v[0][2:3])[:, :2], 0)


def load_states(models, domains):
    """Require the specified roots, their exact seeds and their complete 0, 1, 6 chains."""
    data = json.loads((models / 'checkpoints.json').read_text(encoding='utf-8'))
    rows = {s['path']: s for s in data['states']}
    if len(rows) != len(data['states']):
        raise ValueError('Duplicate model state in checkpoint list')
    states = {}
    for name in domains:
        plan = data['plans'][name]
        reserved = name + '_reserved.npz'
        assert plan['split'] == EXPECTED[name]['plan_sha256']
        assert sha(models / reserved) == plan['reserved']
        shutil.copyfile(models / reserved, O / reserved)
        assert sha(O / reserved) == plan['reserved']
        for arch in ARCH:
            group = states[name, arch] = {}
            for j in range(COUNTS[arch]):
                parent = None
                model = f'{name}_{arch}_{j:02d}'
                for epoch in (0, 1, 6):
                    file = model + f'_{epoch}.pt'
                    path = models / file
                    rec = rows[file]
                    assert rec['model'] == model and rec['seed'] == seed_for(name, arch, j)
                    assert rec['epoch'] == EPOCHS[name] + epoch and rec['parent'] == parent
                    assert path.stat().st_size == rec['bytes'] and sha(path) == rec['sha256']
                    parent = rec['sha256']
                    group[j, epoch] = path
    return states


def xrgb(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0


def calibrate_routine(side):
    from baselines import build_probes

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Conv2d(3, 1, 1)
            with torch.no_grad():
                self.head.weight.fill_(1 / 3)
                self.head.bias.fill_(-0.5)

        def forward(self, x):
            return self.head(x)

    m = Plain().cuda().eval()
    x = torch.linspace(0.01, 0.99, 3 * side * side).reshape(1, 3, side, side).repeat(48, 1, 1, 1)
    y = x.mean(1, keepdim=True) > 0.53
    for method in EXT:
        p = build_probes(method, m, x, y, 40, 1987, max_adv_iterations=10)
        for cand in (p.source_masks, ~p.source_masks):
            assert fast(p, cand) == evaluate(p, cand)
        if method == 'akh':
            assert p.valid and fast(p, p.source_masks)['40']['dense'] == 1
            assert fast(p, p.source_masks)['10']['dense'] == 1
            assert fast(p, ~p.source_masks)['10']['dense'] == 0
        if method == 'sac_jc':
            assert p.valid and fast(p, p.source_masks)['40']['dense'] == 1


def register(model, x, y, seed, bankdir):
    # A timing wrapper records source cost; the generator is unchanged.
    durations = {}
    from baselines import build_probes
    import baselines

    def timed(*a, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        bank = build_probes(*a, **kw)
        torch.cuda.synchronize()
        durations[bank.method] = time.perf_counter() - t
        return bank

    baselines.build_probes = timed
    try:
        banks = make_banks(model, x, y, seed, bankdir)
    finally:
        baselines.build_probes = build_probes
    return banks, durations


def assess(cohort, arch, files, data, ood):
    nroot, nref = (16, 4) if arch == 'resunet' else (6, 2)
    key = cohort + '_' + arch
    x, y = data
    side = x.shape[1]
    assert len(x) == len(y) == 160
    x = xrgb(x).contiguous()
    y = torch.from_numpy(y)[:, None]
    model = getmodel(arch)
    banks = {}
    times = {}
    count = {}
    # All offline query banks come before any candidate score for this set.
    for j in range(nref):
        print('Register', key, j, flush=True)
        weights(model, files, j, 0)
        b, ts = register(model, x[:80], y[:80], 7800 + j, O / (key + f'_{j:02d}'))
        for meth in EXT:
            banks[j, meth] = b[meth]
            times[str(j) + '_' + meth] = ts[meth]
            count[str(j) + '_' + meth] = len(b[meth].images)
    natural = torch.cat([x[:40], x[80:]] + ([xrgb(ood)] if ood is not None else []), dim=0)
    nt = len(natural)
    positions = {}
    parts = [natural]
    end = nt
    for k, b in banks.items():
        n = len(b.images)
        positions[k] = slice(end, end + n)
        parts.append(b.images)
        end += n
    inp = torch.cat(parts).cuda()
    assert end == len(inp)
    save(
        key + '_banks.json',
        dict(
            methods=EXT,
            constructed=times,
            queries=count,
            owner_count=nref,
            roots=nroot,
            policies=POL,
            external_policies=POL[:8],
            n_natural=nt,
            n_total=end,
        ),
    )
    outputs = []
    tm = []
    quality = []
    truth = y[80:].cuda()
    extarr = np.full((nref, nroot, 8, 3, len(EXT), 3), np.nan)
    for idx in range(nroot):
        print('Query', key, idx, flush=True)
        rec = {'model': idx, 'actual': 3 * end + nt, 'external': {}}
        weights(model, files, idx, 0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        z = logits(model, inp)
        torch.cuda.synchronize()
        rec['fp32_seconds'] = time.perf_counter() - t
        zero_small(model)
        zp = logits(model, inp[:nt])
        weights(model, files, idx, 1)
        z1 = logits(model, inp)
        weights(model, files, idx, 6)
        z6 = logits(model, inp)
        # All outputs shared in postprocessing, data are hard labels only from here.
        masks = process(z[:nt], z1[:nt], z6[:nt], zp)
        quality.append(np.stack([task_quality(v[40:120], truth) for v in masks]))
        outputs.append(np.stack([pack(v) for v in masks]))
        ext = process(z[nt:], z1[nt:], z6[nt:])
        out = np.stack([pack(v) for v in ext])
        npz(O / (key + f'_ext_{idx:02d}.npz'), hard=out)
        details = {}
        for (j, meth), span in positions.items():
            b = banks[j, meth]
            col = EXT.index(meth)
            vals = []
            t = time.perf_counter()
            cand = unpack(out[0, span.start - nt : span.stop - nt])
            if idx == j:
                rec.setdefault('native_mismatches', {})[meth] = int((b.source_masks != cand).sum())
            if idx == 0:
                assert fast(b, cand) == evaluate(b, cand)
            t = time.perf_counter()
            for pi in range(8):
                c = unpack(out[pi, span.start - nt : span.stop - nt])
                scores = fast(b, c)
                vals.append(scores)
                for qi, q in enumerate(('10', '20', '40')):
                    value = scores[q]
                    if value['valid']:
                        assert value['dense'] is not None
                        extarr[j, idx, pi, qi, col, :] = [
                            float(value[k]) if value.get(k) is not None else np.nan
                            for k in ['dense', 'point', 'foreground']
                        ]
            rec['external'][str(j) + '_' + meth] = (time.perf_counter() - t) / 8
            details[str(j) + '_' + meth] = vals
        save(key + f'_scores_{idx:02d}.json', details)
        tm.append(rec)
        save(key + '_timing.json', tm)
        del z, z1, z6, zp, out, masks, ext
    final = np.stack(outputs)
    assert final.shape == (nroot, len(POL), nt, side, side // 8)
    npz(O / (key + '_natural.npz'), hard=final)
    npz(O / (key + '_comparison.npz'), scores=extarr, quality=np.stack(quality))
    return dict(
        key=key,
        rows=nt,
        nroots=nroot,
        owners=nref,
        banks=count,
        physical=sum(v['actual'] for v in tm),
        natural_sha256=sha(O / (key + '_natural.npz')),
    )


def check_outputs(info):
    """Cross-check recorded query counts, valid budget prefixes and packed shapes."""
    key = info['key']

    def read(path):
        return json.loads((O / path).read_text(encoding='utf-8'))

    meta = read(key + '_banks.json')
    q = meta['queries']
    m, n = meta['roots'], meta['owner_count']
    assert len(q) == n * 4 and all(0 <= v <= 40 for v in q.values())
    assert info['physical'] == m * (4 * info['rows'] + 3 * sum(q.values()))
    with np.load(O / (key + '_comparison.npz'), allow_pickle=False) as summary:
        c = summary['scores']
        assert c.shape == (n, m, 8, 3, 4, 3) and summary['quality'].shape == (m, 15, 80, 4)
    for j in range(n):
        for k, method in enumerate(meta['methods']):
            b = read(key + f'_{j:02d}/' + method + '.json')
            assert b['metadata']['n_queries'] == q[str(j) + '_' + method]
            for qi, budget in enumerate([10, 20, 40]):
                good = q[str(j) + '_' + method] >= budget
                assert good == b['prefixes'][str(budget)]['valid']
                values = c[j, :, :, qi, k, 0]
                assert np.isfinite(values).all() if good else np.isnan(values).all()
    for idx in range(m):
        with np.load(O / (key + f'_ext_{idx:02d}.npz'), allow_pickle=False) as a:
            sem = a['hard']
            assert sem.shape[:2] == (8, sum(q.values()))
            assert sem.dtype == np.uint8 and sem.shape[2] == sem.shape[3] * 8
    raw = read(key + '_scores_00.json')
    for j in range(n):
        for k, method in enumerate(meta['methods']):
            for i, item in enumerate(raw[str(j) + '_' + method]):
                val = item['10']['dense']
                assert (val is None and np.isnan(c[j, 0, i, 0, k, 0])) or val == c[j, 0, i, 0, k, 0]
    with np.load(O / (key + '_natural.npz'), allow_pickle=False) as a:
        assert a['hard'].shape[:3] == (m, 15, info['rows'])


def run():
    global O
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument(
        '--out', type=Path, required=True, help='New local directory for responses and scores'
    )
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    args = parser.parse_args()
    if len(set(args.domains)) != len(args.domains):
        parser.error('Specify each domain once')
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    if not torch.cuda.is_available():
        raise RuntimeError('Inference requires a CUDA device')
    from measure import controls, assess_natural

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(107)
    control()
    controls()
    calibrate_routine(48)
    O = args.out
    O.mkdir(mode=0o700, parents=True, exist_ok=False)
    stages = load_states(args.models, args.domains)
    domains = list(args.domains)
    if 'bra' in domains:
        prepare('busi', args.inputs, O)
        domains.insert(domains.index('bra') + 1, 'busi')
    ood = (
        image_net(224, args.inputs / 'imagenetv2-matched-frequency.tar.gz') if 'kv' in domains else None
    )
    rows = []
    for name in domains:
        source = 'bra' if name == 'busi' else name
        with np.load(O / (name + '_reserved.npz'), allow_pickle=False) as reserve:
            dataset = (reserve['x'], reserve['y'])
        side = dataset[0].shape[1]
        for arch in ARCH:
            m = getmodel(arch)
            x = torch.rand(8, 3, side, side, device='cuda')
            pred = logits(m, x)
            assert pred.shape == (8, 1, side, side) and torch.equal(pred, logits(m, x))
            del m, x, pred
            extra = ood if name == 'kv' and arch == 'resunet' else None
            data = assess(name, arch, stages[source, arch], dataset, extra)
            check_outputs(data)
            assert assess_natural(O, data) == data['key']
            rows.append(data)
    save('completed_sets.json', rows)
    inventory = {
        p.relative_to(O).as_posix(): dict(sha=sha(p), size=p.stat().st_size)
        for p in sorted(O.rglob('*'))
        if p.is_file() and p.suffix in ('.json', '.npz')
    }
    save('inventory.json', inventory)


if __name__ == '__main__':
    run()
