"""Fit independent segmenters and save three states per model for mask tracing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from networks import build_model

DOMAINS = ('kv', 'bra', 'fives', 'isic')
ARCH = ('resunet', 'mbfpn', 'swinfpn')
COUNTS = dict(zip(ARCH, (16, 6, 6)))
EPOCHS = dict(zip(DOMAINS, (20, 14, 22, 14)))
ARCHIVES = {
    'kv': 'kvasir-seg.zip',
    'bra': 'BUSBRA.zip',
    'fives': 'r0/FIVES.rar',
    'isic': 'r0/ISIC2018_Task1-2_Training_Input.zip',
    'busi': 'r0/BUSI.zip',
}
# Digests cover complete archives, decoded tensors and role assignments.
EXPECTED = {
    "kv": {
        "input": "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7",
        "pixel_images": "edce00bad82862589812bb05c938c940499d673b11273676dc10ff9cf6b4c6ae",
        "pixel_masks": "a59067e51f43747aee966920446fb523be1bf415cea7eca478ef5e562f8517e0",
        "plan_sha256": "9a87edf5d70f324739bee34f836a6b5c407a4b72b5c9610944e1ba6ed43e4964",
    },
    "bra": {
        "input": "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff",
        "pixel_images": "0bd50e9c4460daf3787da4e0a0dfed15c8e1520353cb95f0c4b8485f2fbd511e",
        "pixel_masks": "7f1075b624274b141502382529fd490eaf9971f2fa2980689a5f990f30511f74",
        "plan_sha256": "4fa6cf6fbcec8a199129c27a58c4e50451acb649913b6bd475dfbd9344c0cb86",
    },
    "busi": {
        "input": "7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d",
        "pixel_images": "bfd2b02fcad1aeebe52b4d689398dd14d23d7993805a1a50cc25fd340be27824",
        "pixel_masks": "926fc39d37b81585561fb9af0274450e4ac9f7b60d39a73bae8efa36d5870967",
        "plan_sha256": "44e4eff13390a8d1867f2cdc388c91cb5fc5db75dcc276f8c7858375eceecda4",
    },
    "fives": {
        "input": "be72f9af286b107bcebcc08a9dae7fc55c3fb0959409b689e14c72f9fdc4ad8e",
        "pixel_images": "4a904d564c7c490c8cf2f0af295242838a5ef24bb444383e4bb4751f0bd24422",
        "pixel_masks": "5db1260478bd89c9ce95116acdfc6703b44770a8f2233af302d290d0b08f2a3e",
        "plan_sha256": "5ab57a69b66e6ff22c0ece064b57efa22666aa7c2643615f7cc9bd04d26f0249",
    },
    "isic": {
        "input": "80f98572347a2d7a376227fa9eb2e4f7459d317cb619865b8b9910c81446675f",
        "pixel_images": "7cd2e6a6f23ae46a60b472f05411981cce1cd8d303a88bafbdfb965680772cf4",
        "pixel_masks": "496a794b3e885b4d74dc0e9ebf0ab2c677486e8dd479e6b59981ff3de170363d",
        "plan_sha256": "d2a1ef3b389c12a4a761ba0002b561044a3b282673250789d3d5b77601661899",
    },
}
ISIC_MASKS = "99f8b2bb3c4d6af483362010715f7e7d5d122d9f6c02cac0e0d15bef77c7604c"
ISIC_MEMBERS = "b67ac10bc80b3201763c849f071907f60b27d526e0fc90f42f856a2fff1d8113"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as src:
        while block := src.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def seed_for(domain, arch, index):
    """Seeds stay fixed if domains are run separately or in a different order."""
    return 43000 + DOMAINS.index(domain) * 1000 + ARCH.index(arch) * 100 + index


def link_isic(rows, metadata):
    """Join images by available lesion and patient labels before image matching."""
    parent = {r['id']: r['id'] for r in rows}
    members = hashlib.sha256('\n'.join(sorted(parent)).encode()).hexdigest()
    if members != ISIC_MEMBERS:
        raise ValueError('ISIC image list does not match the training collection')

    def find(k):
        while k != parent[k]:
            k = parent[k]
        return k

    seen, representatives, links = set(), {}, set()
    with metadata.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'isic_id', 'lesion_id', 'patient_id'}.issubset(reader.fieldnames or ()):
            raise ValueError('Download the metadata CSV for ISIC collection 63')
        for row in reader:
            key = row['isic_id']
            if key not in parent or key in seen:
                raise ValueError('Unexpected or duplicate metadata row')
            seen.add(key)
            for field in ('lesion_id', 'patient_id'):
                value = (row[field] or '').strip()
                if value.lower() in ('', 'nan', 'na', 'none', 'unknown', 'null', 'n/a'):
                    continue
                first = representatives.setdefault((field, value), key)
                if first != key:
                    links.add(tuple(sorted((first, key))))
    if seen != set(parent) or len(links) != 55:
        raise ValueError('ISIC metadata coverage or grouping has changed')
    for u, v in sorted(links):
        a, b = find(u), find(v)
        parent[max(a, b)] = min(a, b)
    for row in rows:
        row['source_group'] = find(row['id'])
    return links


def prepare(domain, inputs, out):
    """Validate inputs and split, then persist the fixed probe and utility samples locally."""
    import cohorts
    import retina_split

    target = EXPECTED[domain]
    if sha(inputs / ARCHIVES[domain]) != target['input']:
        raise ValueError('Unexpected source archive for ' + domain)
    size = cohorts.SIZES[domain]
    if domain == 'isic':
        if sha(inputs / 'r0/ISIC2018_Task1_Training_GroundTruth.zip') != ISIC_MASKS:
            raise ValueError('Unexpected ISIC mask archive')
        x, y, rows = cohorts._load(domain, inputs, size)
        links = link_isic(rows, inputs / 'r0/isic_metadata.csv')
        cohorts._assign(domain, rows, cohorts._components(domain, x, rows))
        lookup = {r['id']: r['role'] for r in rows}
        assert all(lookup[u] == lookup[v] for u, v in links)
        roles_by_mask = {}
        for rec, mask in zip(rows, y):
            if mask.any() and not mask.all():
                digest = hashlib.sha256(mask.tobytes()).hexdigest()
                if roles_by_mask.setdefault(digest, rec['role']) != rec['role']:
                    raise ValueError('An identical nonconstant mask spans multiple roles')
    else:
        x, y, rows = retina_split.load_cohort(domain, inputs, size)
    report = cohorts.validate_cohort(x, y, rows)
    for what, array in [('pixel_images', x), ('pixel_masks', y)]:
        if hashlib.sha256(np.ascontiguousarray(array)).hexdigest() != target[what]:
            raise ValueError(f'{domain} {what} differs after decoding and resizing')
    if report['plan_sha256'] != target['plan_sha256']:
        raise ValueError('Different group or role assignment for ' + domain)
    roles = [[k for k, r in enumerate(rows) if r['role'] == s] for s in ('train', 'adapt')]
    chosen = []
    for role in ('probe', 'test'):
        chosen.extend(report['roles'][role]['representative_indices'][:80])
    assert len(chosen) == len(set(chosen)) == 160 and not set(roles[0] + roles[1]) & set(chosen)
    if domain != 'busi':
        assert min(map(len, roles)) > 80 and not set(roles[0]) & set(roles[1])
    reserved = out / (domain + '_reserved.npz')
    np.savez_compressed(reserved, x=x[chosen], y=y[chosen], rows=chosen)
    plan = dict(split=report['plan_sha256'], roles=list(map(len, roles)), reserved=sha(reserved))
    return x, y, roles, plan


def build(arch, seed, weights_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return build_model(arch, weights_dir).cuda().to(memory_format=torch.channels_last)


def lossfun(h, b):
    p = h.float().sigmoid()
    return (
        F.binary_cross_entropy_with_logits(h.float(), b)
        + 1
        - ((2 * (p * b).sum((2, 3)) + 1) / ((p + b).sum((2, 3)) + 1)).mean()
    )


def control(arch, side, weights_dir):
    m = build(arch, 300, weights_dir).eval()
    x = torch.zeros(2, 3, side, side, device='cuda').contiguous(memory_format=torch.channels_last)
    b = torch.zeros_like(x[:, :1])
    b[:, :, 10:100, 10:100] = 1
    assert lossfun((b * 2 - 1) * 20, b) < 1e-4 and lossfun(-(b * 2 - 1) * 20, b) > 20
    p = list(m.enc.parameters()) + list(m.up.parameters()) + list(m.last.parameters())
    assert len({id(t) for t in p}) == len(p) == len(list(m.parameters()))
    f = m(x)
    assert f.shape == b.shape and torch.isfinite(f).all() and torch.allclose(f[:1], f[1:], atol=1e-5)
    m.train()
    torch.manual_seed(301)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = m(x + 0.3 * torch.rand_like(x))
    val = lossfun(h, b)
    val.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in p)
    return [sum(t.numel() for t in p), float(val.detach())]


def train(name, arch, j, seed, x, y, sel, epochs, weights_dir, out):
    start = time.time()
    m = build(arch, seed, weights_dir)
    rate = 0.00005 if arch == 'swinfpn' else 0.00025
    opt = torch.optim.AdamW(
        [
            dict(params=m.enc.parameters(), lr=rate),
            dict(params=m.up.parameters()),
            dict(params=m.last.parameters()),
        ],
        lr=0.001,
        weight_decay=0.001,
    )
    key = f'{name}_{arch}_{j:02d}'
    parent = None
    records = []
    for epoch in range(epochs + 6):
        isft = epoch >= epochs
        if epoch == epochs:
            for g in opt.param_groups:
                g['lr'] = 0.00012
            if arch == 'swinfpn':
                opt.param_groups[0]['lr'] = 0.00003
        table = sel[int(isft)]
        perm = table[torch.randperm(len(table), device='cuda')]
        m.train()
        s = 0.0
        for ids in perm.split(24 if arch == 'swinfpn' else 32):
            a, b = x[ids], y[ids]
            k = len(ids)
            flip = torch.rand(k, 1, 1, 1, device='cuda') < 0.5
            a, b = torch.where(flip, a.flip(3), a), torch.where(flip, b.flip(3), b)
            a = (a * (0.85 + 0.3 * torch.rand(k, 1, 1, 1, device='cuda'))).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = m(a.contiguous(memory_format=torch.channels_last))
            loss = lossfun(h, b)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward()
            opt.step()
            s += float(loss.detach()) * k
        rec = dict(
            model=key,
            seed=seed,
            epoch=epoch + 1,
            adapt=isft,
            n=len(perm),
            loss=s / len(perm),
            elapsed=time.time() - start,
        )
        if epoch + 1 in (epochs, epochs + 1, epochs + 6):
            target = key + f'_{epoch+1-epochs}.pt'
            fp = out / target
            if fp.exists():
                raise FileExistsError(fp)
            torch.save(m.state_dict(), fp)
            rec.update(path=target, sha256=sha(fp), parent=parent, bytes=fp.stat().st_size)
            parent = rec['sha256']
        records.append(rec)
        write_json(out / (key + '.json'), records)
        print(key, 'epoch', epoch + 1, 'loss', round(rec['loss'], 6), flush=True)
    return [r for r in records if 'path' in r]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument(
        '--out',
        type=Path,
        required=True,
        help='New directory for model states and evaluation samples',
    )
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    args = parser.parse_args()
    if len(set(args.domains)) != len(args.domains):
        parser.error('Specify each domain once')
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Training requires a CUDA device with bfloat16 support')
    from cohorts import SIZES

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for arch in ARCH:
        for side in sorted({SIZES[n] for n in args.domains}):
            control(arch, side, args.weights)
    plans = {}
    checkpoints = []
    for name in args.domains:
        xx, yy, roles, plans[name] = prepare(name, args.inputs, out)
        x = torch.tensor(xx, device='cuda').permute(0, 3, 1, 2).float() / 255
        y = torch.tensor(yy, device='cuda')[:, None].float()
        sel = [torch.as_tensor(ids, device='cuda') for ids in roles]
        for arch in ARCH:
            for j in range(COUNTS[arch]):
                seed = seed_for(name, arch, j)
                checkpoints.extend(
                    train(name, arch, j, seed, x, y, sel, EPOCHS[name], args.weights, out)
                )
        del x, y, xx, yy, sel
    assert len(set(r['sha256'] for r in checkpoints)) == len(checkpoints) == 84 * len(args.domains)
    write_json(out / 'checkpoints.json', dict(plans=plans, states=checkpoints))


if __name__ == '__main__':
    run()
