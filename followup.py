"""Follow-up analysis of the finished runs. No training. Uses the saved detections, weights and logs.
Exploratory: these analyses were added after the main results were known, and must be reported as such."""
import os, sys, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
import experiment as e
SM = e.SMOKE; OUT = e.OUT / 'followup'; IOUS = [.1, .3, .5]; NB = 40 if SM else 1000; NF = 40 if SM else 900
CON = e.CONTRASTS + [('v8n_erm', 'v8n_scratch'), ('v11n_erm', 'v8n_erm')]

def setup():
    for p in (e.TMP, OUT, e.RES, e.RUNS): p.mkdir(parents=True, exist_ok=True)
    e.restore(); runs = sorted(p.parent.name for p in e.RUNS.glob('*/run.json'))
    need = len(e.CONFIGS) * len(e.SEEDS)
    if len(runs) != need: sys.exit(f'STOP: found {len(runs)} of {need} finished runs. Attach the output of the completed experiment notebook.')
    old = next((p for p in e.IN.rglob('results/vindr_split.csv')), None); e.prep()
    if old is not None:
        a, b = pd.read_csv(old).set_index('image_id').split, pd.read_csv(e.RES / 'vindr_split.csv').set_index('image_id').split
        if not a.sort_index().equals(b.sort_index()): sys.exit('STOP: the data split differs from the original run.')
        e.log('data split identical to the original run')
    return runs

def auc(y, s):
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = len(y) - n1
    return np.nan if not n1 or not n0 else (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def boot(a):
    seed, n, ng, P, A, have = a; rng = np.random.default_rng([77, seed]); N = len(ng); out = []
    for _ in range(n):
        ix = rng.integers(0, N, N); w = np.bincount(ix, minlength=N).astype(float); u = rng.random(len(e.SEEDS)); Y = ng[ix] > 0; row = []
        for c in have:
            sd = [have[c][int(x * len(have[c]))] for x in u]
            f = {q: [e.ap_fast(P[t][f'{c}_s{q}'], ng, w) for t in range(len(IOUS))] + [np.nanmean([auc(Y[:, k], A[f'{c}_s{q}'][ix, k]) for k in range(9)])] for q in set(sd)}
            row.append(np.mean([f[q] for q in sd], 0))
        out.append(row)
    return out

def main():
    import torch; from concurrent.futures import ProcessPoolExecutor
    runs = setup(); R = {}; cfg = list(e.CONFIGS); have = {c: list(e.SEEDS) for c in cfg}; met = [f'map@{t}' for t in IOUS] + ['auroc']
    for s in ('test', 'ext'):
        ids, ims, gts = e.load_set(s); N = len(ids); ng = np.array([np.bincount(g[:, 0].astype(int), minlength=9) for g in gts], float); P = [{} for _ in IOUS]; A = {}; per = {}
        for r in runs:
            z = np.load(e.RUNS / r / f'dets_{s}.npz')
            if len(z['n']) != N: sys.exit(f'STOP: {r} has detections for {len(z["n"])} images, expected {N}')
            D = np.split(z['d'], np.cumsum(z['n'])[:-1]); M = e.match(D, gts, IOUS); S = np.zeros((N, 9))
            np.maximum.at(S, (M[2], M[1]), M[0]); A[r] = S
            for t in range(len(IOUS)): P[t][r] = [(M[2][M[1] == c], M[3][M[1] == c, t]) for c in range(9)]
            per[r] = {**{m: e.ap_all(M, ng, t=t).tolist() for t, m in enumerate(met[:-1])}, 'auroc': [float(auc(ng[:, k] > 0, S[:, k])) for k in range(9)]}
        parts = 8; a = [(k, -(-NB // parts), ng, P, A, have) for k in range(parts)]
        with ProcessPoolExecutor(os.cpu_count()) as ex: X = np.concatenate([np.array(x) for x in ex.map(boot, a)])
        ci = lambda v: [float(q) for q in np.percentile(v, (2.5, 97.5))]; pt = lambda c, m: float(np.mean([np.nanmean(per[f'{c}_s{q}'][m]) for q in have[c]]))
        R[s] = dict(models={c: {m: dict(mean=pt(c, m), ci=ci(X[:, i, j]), per_class=np.mean([per[f'{c}_s{q}'][m] for q in have[c]], 0).round(4).tolist()) for j, m in enumerate(met)} for i, c in enumerate(cfg)},
            contrasts=[dict(a=x, b=y, metric=m, diff=pt(x, m) - pt(y, m), ci=ci(X[:, cfg.index(x), j] - X[:, cfg.index(y), j])) for x, y in CON if x in cfg and y in cfg for j, m in enumerate(met)])
        if s == 'ext': keep = (ids, ims, gts)
        e.log('scored', s)
    # box geometry: do the two datasets draw boxes of different size?
    size = {}
    for s in ('test', 'ext'):
        g = np.concatenate([x for x in e.load_set(s)[2] if len(x)]); a = (g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2]) / e.IMG ** 2 * 100
        size[s] = {c: [round(float(v), 3) for v in np.percentile(a[g[:, 0] == k], (25, 50, 75))] if (g[:, 0] == k).any() else None for k, c in enumerate(e.CLASSES)}
    # training logs: best epoch, and the adversary's loss (chance level is ln 3 = 1.099)
    logs = {}
    for r in runs:
        d = pd.read_csv(e.RUNS / r / 'log.csv'); d.columns = d.columns.str.strip(); fit = d['metrics/mAP50(B)'] * 0 + d['metrics/mAP50-95(B)']
        logs[r] = dict(best_epoch=int(d.epoch[fit.idxmax()]), val_map50=float(d['metrics/mAP50(B)'][fit.idxmax()]), adv_loss=d['train/adv_loss'].round(4).tolist() if 'train/adv_loss' in d else None)
    # did alignment remove domain information? Linear probe on the pooled features that feed the detection head
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import cross_val_score; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
    dom = json.load(open(e.DATA / 'domains.json')); rng = np.random.default_rng(0); import cv2
    def pick(sub, n): q = sorted((e.DATA / 'images' / sub).glob('*.png')); return [q[i] for i in sorted(rng.choice(len(q), min(n, len(q)), replace=False))]
    tr, te, ex = pick('train', NF), pick('test', NF), pick('ext', NF)
    def load(p): im = cv2.imread(str(p), 0); c = np.full((e.IMG, e.IMG), 114, np.uint8); y, x = (e.IMG - im.shape[0]) // 2, (e.IMG - im.shape[1]) // 2; c[y:y + im.shape[0], x:x + im.shape[1]] = im; return c
    X0 = np.stack([load(p) for p in tr + te + ex]); probe = {}
    for r in runs:
        c = r.rsplit('_s', 1)[0]
        if c not in ('edge_erm', 'edge_adal', 'v8n_erm', 'v8n_adal'): continue
        m = e.plain(e.CONFIGS[c][0], torch.load(e.RUNS / r / 'weights.pt', map_location='cpu')); F = []
        h = m.model[-1].register_forward_pre_hook(lambda mod, a: F.append(torch.cat([x.mean((2, 3)) for x in a[0]], 1)))
        with torch.inference_mode():
            for i in range(0, len(X0), 16): m(torch.from_numpy(X0[i:i + 16]).float().div(255)[:, None].repeat(1, 3, 1, 1))
        h.remove(); F = torch.cat(F).numpy(); n = len(tr); cv = lambda x, y: float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.1)), x, y, cv=5, scoring='balanced_accuracy').mean())
        probe[r] = dict(pseudo_domain=cv(F[:n], np.array([dom[p.stem] for p in tr])), dataset=cv(F[n:], np.r_[np.zeros(len(te)), np.ones(len(ex))])); e.log('probed', r)
    json.dump(dict(note='exploratory, added after the main results', ious=IOUS, bootstrap=NB, classes=e.CLASSES, results=R, box_area_percent_quartiles=size, logs=logs, probe_balanced_accuracy=probe), open(OUT / 'followup.json', 'w'), indent=1)
    # examples by rule: per-image F1 at IoU 0.5; best quartile median, overall non-zero median, and a complete miss
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ids, ims, gts = keep; run = 'v8n_erm_s0' if 'v8n_erm_s0' in runs else runs[0]; z = np.load(e.RUNS / run / 'dets_ext.npz'); D = [d[d[:, 4] >= .25] for d in np.split(z['d'], np.cumsum(z['n'])[:-1])]
    f = np.array([np.nan if not len(g) else 2 * e.match([d], [g], [.5])[3].sum() / max(1, len(d) + len(g)) for d, g in zip(D, gts)]); nz = np.where(f > 0)[0]; ze = np.where((f == 0) & (np.array([len(d) for d in D]) > 0))[0]
    if len(nz) > 1 and len(ze):
        o = nz[np.argsort(f[nz], kind='stable')]; ch = [o[int(.75 * (len(o) - 1))], o[int(.25 * (len(o) - 1))], ze[len(ze) // 2]]; fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1))
        ab = ['Atel', 'Calc', 'Card', 'Cons', 'Eff', 'Fib', 'N/M', 'PlTh', 'PTX']
        for a, i, l in zip(ax, ch, 'abc'):
            a.imshow(ims[i], cmap='gray'); a.axis('off'); a.set_title(f'({l}) F1 = {f[i]:.2f}', fontsize=9, loc='left')
            for g in gts[i]: a.add_patch(plt.Rectangle(g[1:3], g[3] - g[1], g[4] - g[2], fill=False, ec='#4FC3F7', lw=1.4)); a.text(g[1], g[2] - 6, ab[int(g[0])], color='#4FC3F7', fontsize=7.5)
            for d in D[i]: a.add_patch(plt.Rectangle(d[:2], d[2] - d[0], d[3] - d[1], fill=False, ec='#FFB74D', lw=1.3, ls='--')); a.text(d[2], d[3] + 22, ab[int(d[5])], color='#FFB74D', fontsize=7.5, ha='right')
        fig.savefig(OUT / 'fig_examples2.png', dpi=400, bbox_inches='tight')
        json.dump(dict(run=run, images=[ids[i] for i in ch], share_of_images_with_f1_zero=float((f[~np.isnan(f)] == 0).mean())), open(OUT / 'examples.json', 'w'))
    shutil.make_archive(str(e.OUT / 'followup'), 'zip', OUT); print('\nDONE. Results are in followup.zip.')
if __name__ == '__main__': main()
