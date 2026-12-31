"""CPU synthetic dry run of orchestration. Only substitute device and model reader."""

import json, sys, unittest, tempfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ext_eval import make_banks, evaluate
from ext_fast import evaluate as fast
import torch.nn.functional as F
import queries


def cpu_dry_run():
    source = Path(queries.__file__).read_text(encoding='utf-8')
    s = (
        source.replace("'cuda'", "'cpu'")
        .replace('"cuda"', '"cpu"')
        .replace('.cuda()', '.cpu()')
        .replace('torch.cuda.synchronize()', 'pass')
    )
    ns = dict(__file__=str(Path(queries.__file__)), __name__='synthetic')
    exec(compile(s, '<device_substitution>', 'exec'), ns)
    torch.set_num_threads(2)
    ns.update(np=np, torch=torch, F=F, make_banks=make_banks, evaluate=evaluate, fast=fast)
    ns['control']()
    ns['calibrate_routine'](48)

    class Mini(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.last = torch.nn.Conv2d(3, 1, 1)

        def forward(self, x):
            return self.last(x)

    def weights(m, files, idx, epoch):
        with torch.no_grad():
            m.last.weight.fill_(1 / 3)
            m.last.bias.fill_(-0.5 + idx * 0.005 - epoch * 0.01)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        ns.update(
            O=path,
            getmodel=lambda a: Mini().eval(),
            guard=lambda: None,
            status=lambda *a, **kw: None,
            weights=weights,
        )
        x = np.random.default_rng(23).integers(0, 256, size=(160, 32, 32, 3), dtype='uint8')
        y = x.mean(3) > 130
        result = ns['assess']('toy', 'mbfpn', None, (x, y), None)
        assert result['rows'] == 120
        raw = np.load(path / 'toy_mbfpn_natural.npz')['hard']
        assert raw.shape == (6, 15, 120, 32, 4)
        assert np.array_equal(
            ns['unpack'](raw[0, 0]).numpy()[:, 0],
            (x.mean(3) >= 127.5)[list(range(40)) + list(range(80, 160))],
        )
        values = np.load(path / 'toy_mbfpn_comparison.npz')['scores']
        assert values.shape == (2, 6, 8, 3, 4, 3)
        assert values[0, 0, 0, 0, 0, 0] == 1.0
        from measure import assess_natural

        assert assess_natural(path, result) == result["key"]
        ns["check_outputs"](result)
        print(result)


if __name__ == "__main__":
    cpu_dry_run()
