"""Draws Figures 2 and 3 of the article from results/results.json."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parent; r = json.load(open(ROOT / 'results/results.json')); S, C = r['stats'], r['classes']; OUT = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False})
LABEL = {'edge_erm': 'EdgeCXR', 'edge_adal': 'EdgeCXR + alignment', 'edge_style': 'EdgeCXR + intensity augmentation', 'v8n_scratch': 'YOLOv8n', 'v8n_erm': 'YOLOv8n, COCO', 'v8n_adal': 'YOLOv8n, COCO + alignment', 'v11n_erm': 'YOLO11n, COCO'}
SETS = (('test', 'o', '#2F4B6E', 'Internal (VinDr-CXR)'), ('ext', 's', '#A8560F', 'External (ChestX-Det)'))

fig, ax = plt.subplots(figsize=(6.4, 3.5)); y = np.arange(len(LABEL))[::-1]
for (s, mk, col, lb), dy in zip(SETS, (.13, -.13)):
    m = [S[s]['models'][c]['map50_mean'] * 100 for c in LABEL]; ci = np.array([S[s]['models'][c]['map50_ci'] for c in LABEL]) * 100
    ax.hlines(y + dy, ci[:, 0], ci[:, 1], color=col, lw=1.6); ax.plot(m, y + dy, mk, color=col, ms=5, label=lb)
ax.set_yticks(y, list(LABEL.values())); ax.set_xlim(0, 34); ax.grid(axis='x', alpha=.25); ax.set_xlabel('Mean average precision at IoU 0.5 (%), with 95% confidence interval')
ax.legend(loc='upper center', bbox_to_anchor=(.35, -.17), ncols=2); fig.savefig(OUT / 'fig2_accuracy.png'); plt.close(fig)

ap = {s: np.array([[v[s]['ap50'][k] for k in C] for v in r['per_run'].values() if v['config'] == 'v8n_erm']) * 100 for s in ('test', 'ext')}
o = np.argsort(-ap['test'].mean(0)); fig, ax = plt.subplots(figsize=(6.4, 3.6)); y = np.arange(len(C))[::-1]
ax.hlines(y, ap['ext'].mean(0)[o], ap['test'].mean(0)[o], color='#BBBBBB', lw=1.2, zorder=1)
for s, mk, col, lb in SETS:
    ax.plot(ap[s].mean(0)[o], y, mk, color=col, ms=5.5, label=lb, zorder=3)
    for q in ap[s]: ax.plot(q[o], y, '|', color=col, ms=7, alpha=.6, zorder=2)
ax.set_yticks(y, [C[i] for i in o]); ax.set_xlim(-2, 100); ax.grid(axis='x', alpha=.25); ax.set_xlabel('Average precision at IoU 0.5 (%)')
ax.legend(loc='upper center', bbox_to_anchor=(.4, -.17), ncols=2); fig.savefig(OUT / 'fig3_classes.png'); plt.close(fig)
