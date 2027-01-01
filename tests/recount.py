"""Counts a real run again from its raw read-outs, with an own majority vote only: python tests/recount.py runs/real-..."""
import json, sys
from pathlib import Path
import numpy as np
F = Path(sys.argv[1]); R = 10
for name, c in json.loads((F / 'result.json').read_text())['chips'].items():
    z = np.load(F / f'raw-{name}.npz'); d, n = c['plan']['d'], len(c['plan']['lines']); W = (d - 1) * R + d
    for kind in ('bit', 'phase'):
        bad = runs = 0
        for v in (0, 1):
            x = np.unpackbits(z[f'{kind}_{v}'], axis=1)[:, :W * n].reshape(-1, n, W)[:, :, -d:]; bad += int(((x.sum(2) * 2 > d) != v).sum()); runs += x.shape[0] * n
        print(name, kind, 'runs', runs, 'majority vote wrong', bad, 'result file says', c['vote_wrong'][kind]); assert runs == c['result'][kind]['judged'] and bad == c['vote_wrong'][kind]
