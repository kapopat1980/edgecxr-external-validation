"""Checks the scoring code against pycocotools and the weighted bootstrap against real resampling. Run: python tests/test_metrics.py"""
import contextlib, io, os, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); t = tempfile.mkdtemp(); os.environ.update(WORK=t, CACHE=t, DATA_IN=t)
import experiment as e
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

rng = np.random.default_rng(0); D, G = [], []
for _ in range(300):
    k = rng.integers(0, 5); xy = rng.uniform(0, 400, (k, 2)); wh = rng.uniform(20, 200, (k, 2)); g = np.c_[rng.integers(0, 9, k), xy, xy + wh]; G.append(g)
    d = [[*(b[1:] + rng.normal(0, 4, 4)), rng.random(), b[0] if rng.random() < .8 else rng.integers(0, 9)] for b in g if rng.random() < .7]
    d += [[*(p := rng.uniform(0, 400, 2)), *(p + rng.uniform(20, 200, 2)), rng.random() * .7, rng.integers(0, 9)] for _ in range(rng.integers(0, 6))]
    D.append(np.array(d, float).reshape(-1, 6))
thr = np.arange(.5, .96, .05); M = e.match(D, G, thr); count = lambda gs: np.array([np.bincount(g[:, 0].astype(int), minlength=9) for g in gs], float); ng = count(G)
ours = np.stack([e.ap_all(M, ng, t=i) for i in range(10)])
ann = [dict(image_id=i, category_id=int(b[0]), bbox=[b[1], b[2], b[3] - b[1], b[4] - b[2]], area=float((b[3] - b[1]) * (b[4] - b[2])), iscrowd=0) for i, g in enumerate(G) for b in g]
for i, a in enumerate(ann): a['id'] = i + 1
with contextlib.redirect_stdout(io.StringIO()):
    c = COCO(); c.dataset = dict(info={}, images=[dict(id=i) for i in range(len(G))], categories=[dict(id=k) for k in range(9)], annotations=ann); c.createIndex()
    dt = c.loadRes([dict(image_id=i, category_id=int(b[5]), bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=float(b[4])) for i, d in enumerate(D) for b in d]); E = COCOeval(c, dt, 'bbox'); E.evaluate(); E.accumulate(); E.summarize()
assert abs(ours[0].mean() - E.stats[1]) < 1e-9 and abs(ours.mean() - E.stats[0]) < 1e-9
ix = rng.integers(0, 300, 300); w = np.bincount(ix, minlength=300).astype(float); real = np.nanmean(e.ap_all(e.match([D[i] for i in ix], [G[i] for i in ix], [.5]), count([G[i] for i in ix])))
assert abs(real - e.ap_fast(e.presplit((M[0], M[1], M[2], M[3][:, :1])), ng, w)) < 1e-3
print('all metric checks passed')
