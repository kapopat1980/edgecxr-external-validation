"""Training-only domain alignment for lightweight chest X-ray detectors.
Train: VinDr-CXR (VinBigData release). External test: ChestX-Det (never used for training or selection).

  prep -> train (one process per GPU, resumable) -> evaluate -> int8/latency -> statistics -> results.zip
Every number in results.json is computed from saved detections; nothing is typed in by hand.
"""
import os, sys, json, functools, glob, time, random, shutil, zipfile, platform, subprocess, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2

SMOKE = os.environ.get('SMOKE') == '1'
IN = Path(os.environ.get('DATA_IN', '/kaggle/input'))
OUT = Path(os.environ.get('WORK', '/kaggle/working')); TMP = Path(os.environ.get('CACHE', '/tmp/cxr_cache'))
DATA = TMP / 'cxr'; RUNS = OUT / 'runs'; RES = OUT / 'results'
IMG = 160 if SMOKE else 640
EPOCHS = 2 if SMOKE else 50
BATCH = 4 if SMOKE else 16
SEEDS = [0, 1] if SMOKE else [0, 1, 2]
BUDGET_H = float(os.environ.get('BUDGET_H', 11.0))   # stop starting new work after this (12 h session limit)
T0 = float(os.environ.setdefault('T_START', str(time.time())))
K_DOM, ADV_W, N_BOOT = 3, 0.1, (50 if SMOKE else 2000)

CLASSES = ['Atelectasis', 'Calcification', 'Cardiomegaly', 'Consolidation', 'Effusion', 'Fibrosis',
           'Nodule/Mass', 'Pleural thickening', 'Pneumothorax']
VIN = {'Atelectasis': 0, 'Calcification': 1, 'Cardiomegaly': 2, 'Consolidation': 3, 'Pleural effusion': 4,
       'Pulmonary fibrosis': 5, 'Nodule/Mass': 6, 'Pleural thickening': 7, 'Pneumothorax': 8}
CXD = {'Atelectasis': 0, 'Calcification': 1, 'Cardiomegaly': 2, 'Consolidation': 3, 'Effusion': 4, 'Fibrosis': 5,
       'Nodule': 6, 'Mass': 6, 'Diffuse Nodule': 6, 'Pleural Thickening': 7, 'Pneumothorax': 8}

# Compact ghost-module detector: Ultralytics' YOLOv8-ghost layout with the deepest stage capped at 512 channels.
EDGE_YAML = """nc: 9
scale: n
scales:
  n: [0.33, 0.25, 512]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, GhostConv, [128, 3, 2]]
  - [-1, 3, C3Ghost, [128, True]]
  - [-1, 1, GhostConv, [256, 3, 2]]
  - [-1, 6, C3Ghost, [256, True]]
  - [-1, 1, GhostConv, [512, 3, 2]]
  - [-1, 6, C3Ghost, [512, True]]
  - [-1, 1, GhostConv, [1024, 3, 2]]
  - [-1, 3, C3Ghost, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 3, C3Ghost, [512]]
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 3, C3Ghost, [256]]
  - [-1, 1, GhostConv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 3, C3Ghost, [512]]
  - [-1, 1, GhostConv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 3, C3Ghost, [1024]]
  - [[15, 18, 21], 1, Detect, [nc]]
"""
# name: (network, start weights, adversarial alignment, intensity randomisation)
CONFIGS = {
    'edge_erm':     ('edge', None, False, False),
    'edge_adal':    ('edge', None, True, False),
    'v8n_erm':      ('yolov8n', 'coco', False, False),
    'v8n_adal':     ('yolov8n', 'coco', True, False),
    'edge_style':   ('edge', None, False, True),
    'v8n_scratch':  ('yolov8n', None, False, False),
    'v11n_erm':     ('yolo11n', 'coco', False, False)}
if SMOKE: CONFIGS = {k: CONFIGS[k] for k in ('edge_erm', 'edge_adal', 'edge_style')}
LABEL = {'edge_erm': 'EdgeCXR', 'edge_adal': 'EdgeCXR + alignment', 'edge_style': 'EdgeCXR + intensity augmentation', 'v8n_scratch': 'YOLOv8n, no pretraining',
         'v8n_erm': 'YOLOv8n, COCO pretrained', 'v8n_adal': 'YOLOv8n, COCO + alignment', 'v11n_erm': 'YOLO11n, COCO pretrained'}
CONTRASTS = [('edge_adal', 'edge_erm'), ('v8n_adal', 'v8n_erm'), ('edge_style', 'edge_erm'), ('edge_erm', 'v8n_scratch')]

log = lambda *a: print(f'[{(time.time() - T0) / 3600:5.2f} h]', *a, flush=True)
left = lambda: BUDGET_H - (time.time() - T0) / 3600


# ------------------------------------------------------------------ data
def to8(a, invert=False):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5)); a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return ((1 - a if invert else a) * 255).round().astype(np.uint8)

def shrink(im):
    s = IMG / max(im.shape); wh = (max(1, round(im.shape[1] * s)), max(1, round(im.shape[0] * s)))
    return cv2.resize(im, wh, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

def style_vec(im):
    a = im.astype(np.float32) / 255; g = cv2.Laplacian(a, cv2.CV_32F)
    return [a.mean(), a.std(), *np.percentile(a, (5, 25, 50, 75, 95)), float(np.abs(g).mean())]

def do_img(job):
    src, dst, kind = job
    try:
        if kind == 'dicom':
            import pydicom
            d = pydicom.dcmread(src); im = to8(d.pixel_array, d.PhotometricInterpretation == 'MONOCHROME1')
        else:
            im = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            im = to8(im if im.ndim == 2 else im[..., :3].mean(-1))
        h, w = im.shape; im = shrink(im); Path(dst).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), im); return dict(id=Path(dst).stem, h=h, w=w, style=[float(v) for v in style_vec(im)])
    except Exception as e:
        return dict(id=Path(dst).stem, error=repr(e)[:200])

def fuse(g, thr=0.5):
    """Merge same-class boxes drawn by different readers when IoU >= thr (mean of members). Unmatched boxes are kept."""
    out = []
    for c, q in g.groupby('cls'):
        cl = []
        for b in q[['x_min', 'y_min', 'x_max', 'y_max']].to_numpy(float):
            best = max(cl, key=lambda m: iou1(np.mean(m, 0), b), default=None)
            if best is not None and iou1(np.mean(best, 0), b) >= thr: best.append(b)
            else: cl.append([b])
        out += [[c, *np.mean(m, 0)] for m in cl]
    return out

def iou1(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def find_inputs():
    csv = [p for p in IN.rglob('train.csv') if {'rad_id', 'x_min', 'class_name'} <= set(pd.read_csv(p, nrows=1).columns)]
    js = sorted(IN.rglob('ChestX_Det_*.json'))
    if not csv: sys.exit('STOP: VinBigData train.csv not found. Accept the competition rules and attach the competition data.')
    if len({p.name for p in js}) < 2: sys.exit('STOP: ChestX_Det_train.json / ChestX_Det_test.json not found. Attach the ChestX-Det dataset.')
    return csv[0], {p.name: p for p in js}

def prep():
    if (DATA / 'done.json').exists():
        for f in ('data_summary.json', 'vindr_split.csv'): shutil.copy(DATA / f, RES / f)
        return
    csv, js = find_inputs(); log('VinDr table', csv, '| ChestX-Det', list(js))
    df = pd.read_csv(csv); df['cls'] = df.class_name.map(VIN); dcm = csv.parent / 'train'
    gt, box = {}, df[df.cls.notna()]
    for i, g in box.groupby('image_id'): gt[i] = fuse(g)
    clean = sorted(set(df[df.class_name == 'No finding'].image_id) - set(df[df.class_name != 'No finding'].image_id))
    other = sorted(set(df.image_id) - set(gt) - set(clean))      # only findings outside the nine shared classes: excluded
    pos = sorted(gt); rng = random.Random(2026); neg = rng.sample(clean, min(len(clean), len(pos) // 2))
    freq = pd.Series([b[0] for v in gt.values() for b in v]).value_counts()
    strata = {}
    for i in pos: strata.setdefault(min((b[0] for b in gt[i]), key=lambda c: freq[c]), []).append(i)
    strata['neg'] = neg; split = {}
    for k in sorted(strata, key=str):
        v = strata[k][:]; rng.shuffle(v); a, b = round(.7 * len(v)), round(.8 * len(v))
        for j, i in enumerate(v): split[i] = 'train' if j < a else 'val' if j < b else 'test'
    ext = {}
    where = {}
    for p in IN.rglob('*.png'):
        q = p.parent.name.lower()
        if q.startswith(('train', 'test')): where.setdefault(('train' if q.startswith('train') else 'test', p.name), p)
    jobs, miss = [], 0
    for part in ('train', 'test'):
        for r in json.load(open(js[f'ChestX_Det_{part}.json'])):
            src = where.get((part, r['file_name']))
            if src is None: miss += 1; continue
            i = f"cxd_{part}_{Path(r['file_name']).stem}"
            ext[i] = [[CXD[s], *map(float, b)] for s, b in zip(r['syms'], r['boxes']) if s in CXD]
            jobs.append((src, DATA / 'images/ext' / f'{i}.png', 'png')); split[i] = 'ext'
    if miss: log(f'WARNING: {miss} ChestX-Det images listed in the JSON were not found')
    if len(ext) < (1 if SMOKE else 3000): sys.exit(f'STOP: only {len(ext)} ChestX-Det images found (expected 3,578).')
    jobs += [(dcm / f'{i}.dicom', DATA / 'images' / split[i] / f'{i}.png', 'dicom') for i in pos + neg]
    gt.update({i: [] for i in neg}); gt.update(ext)
    log('converting', len(jobs), 'images')
    with ProcessPoolExecutor(os.cpu_count()) as ex: meta = list(ex.map(do_img, jobs, chunksize=8))
    bad = [m for m in meta if 'error' in m]; meta = {m['id']: m for m in meta if 'error' not in m}
    if len(bad) > .01 * len(jobs): sys.exit(f'STOP: {len(bad)} images failed to convert, e.g. {bad[0]}')
    for i, m in meta.items():
        p = DATA / 'labels' / split[i] / f'{i}.txt'; p.parent.mkdir(parents=True, exist_ok=True); L = []
        for c, x1, y1, x2, y2 in gt[i]:
            x1, x2 = np.clip([x1, x2], 0, m['w']); y1, y2 = np.clip([y1, y2], 0, m['h'])
            if x2 - x1 > 1 and y2 - y1 > 1:
                L.append(f"{int(c)} {(x1 + x2) / 2 / m['w']:.6f} {(y1 + y2) / 2 / m['h']:.6f} {(x2 - x1) / m['w']:.6f} {(y2 - y1) / m['h']:.6f}")
        p.write_text('\n'.join(L))
    # pseudo acquisition domains from intensity statistics of TRAINING images only
    from sklearn.cluster import KMeans; from sklearn.preprocessing import StandardScaler
    tr = [i for i in meta if split[i] == 'train']; sc = StandardScaler().fit([meta[i]['style'] for i in tr])
    km = KMeans(K_DOM, n_init=10, random_state=0).fit(sc.transform([meta[i]['style'] for i in tr]))
    dom = dict(zip(tr, map(int, km.labels_))); json.dump(dom, open(DATA / 'domains.json', 'w'))
    (DATA / 'data.yaml').write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\nnames: {json.dumps(CLASSES)}\n")
    count = {s: dict(images=sum(split[i] == s for i in meta), without_findings=sum(split[i] == s and not gt[i] for i in meta),
             boxes={CLASSES[c]: int(sum(b[0] == c for i in meta if split[i] == s for b in gt[i])) for c in range(9)}) for s in ('train', 'val', 'test', 'ext')}
    ex_dom = km.predict(sc.transform([meta[i]['style'] for i in meta if split[i] == 'ext']))
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(dict(splits=count, excluded_only_unshared_findings=len(other), conversion_errors=bad, missing_external=miss,
        domain_sizes=np.bincount(km.labels_, minlength=K_DOM).tolist(), external_nearest_domain=np.bincount(ex_dom, minlength=K_DOM).tolist()),
        open(RES / 'data_summary.json', 'w'), indent=1)
    pd.Series({i: split[i] for i in meta if split[i] != 'ext'}).to_csv(RES / 'vindr_split.csv', header=['split'], index_label='image_id')
    for f in ('data_summary.json', 'vindr_split.csv'): shutil.copy(RES / f, DATA / f)
    json.dump(dict(ok=1), open(DATA / 'done.json', 'w')); log('data ready', {k: v['images'] for k, v in count.items()})


# ------------------------------------------------------------------ models
@functools.lru_cache(None)
def torch_parts():
    import torch, torch.nn as nn
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class Rev(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
        @staticmethod
        def backward(ctx, g): return -ctx.lam * g, None

    class AlignModel(DetectionModel):
        """Detector plus a training-only classifier that tries to name the pseudo-domain through a gradient reversal layer."""
        def __init__(self, cfg, ch=3, nc=None, verbose=False):
            super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
            c = sum(m[0].conv.in_channels for m in self.model[-1].cv2)
            self.dom_head = nn.Sequential(nn.Linear(c, 128), nn.ReLU(inplace=True), nn.Linear(128, K_DOM)); self.progress = 0.0
        def loss(self, batch, preds=None):
            if not (self.training and 'dom' in batch):
                l, items = super().loss(batch, preds); return torch.cat([l, l.new_zeros(1)]), {**items, 'adv_loss': l.new_zeros(()).detach()}
            keep = {}
            h = self.model[-1].register_forward_pre_hook(lambda m, a: keep.__setitem__('f', list(a[0])))
            preds = self.forward(batch['img']); h.remove()
            l, items = super().loss(batch, preds)
            f = torch.cat([x.float().mean((2, 3)) for x in keep['f']], 1); lam = 2 / (1 + np.exp(-10 * self.progress)) - 1
            adv = nn.functional.cross_entropy(self.dom_head(Rev.apply(f, lam)).float(), batch['dom'])
            return torch.cat([l, (ADV_W * adv * len(f)).reshape(1)]), {**items, 'adv_loss': adv.detach()}

    class Trainer(DetectionTrainer):
        align = style = wide = False; dom = None
        def get_model(self, cfg=None, weights=None, verbose=True):
            M = AlignModel if self.align else DetectionModel
            m = M(cfg, nc=self.data['nc'], ch=self.data['channels'], verbose=False)
            if weights: m.load(weights)
            elif self.wide: widen_head(m, 80)
            return m
        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch); n = len(batch['img'])
            if self.align:
                unwrap_model(self.model).progress = self.epoch / max(1, self.epochs)
                batch['dom'] = torch.tensor([self.dom[Path(p).stem] for p in batch['im_file']], device=batch['img'].device)
            if self.style:
                u = lambda a, b: torch.empty(n, 1, 1, 1, device=batch['img'].device).uniform_(a, b)
                x = batch['img'].float().clamp(0, 1); y = x ** torch.exp(u(-.5, .5)); mu = y.mean((1, 2, 3), keepdim=True)
                y = ((y - mu) * u(.7, 1.3) + mu + u(-.1, .1)).clamp(0, 1)
                batch['img'] = torch.where(u(0, 1) < .8, y, x)
            return batch
    # checkpoints are pickled, so the class must be reachable as experiment.AlignModel
    AlignModel.__qualname__ = 'AlignModel'; AlignModel.__module__ = __name__; globals()['AlignModel'] = AlignModel
    return torch, DetectionModel, Trainer

def net_cfg(net):
    if net == 'edge':
        p = TMP / 'edgecxr-n.yaml'; p.write_text(EDGE_YAML); return str(p)
    return f'{net}.yaml'

def widen_head(m, width):
    """COCO weights carry a class branch `width` channels wide. Give scratch and rebuilt models the same branch,
    so that pretrained and scratch versions of one network are identical in structure."""
    _, DM, _ = torch_parts(); import torch.nn as nn; h = m.model[-1]
    if h.cv3[0][-1].in_channels == width: return m
    h.cv3 = DM(m.yaml, ch=3, nc=width, verbose=False).model[-1].cv3
    for q in h.cv3: q[-1] = nn.Conv2d(q[-1].in_channels, h.nc, 1)
    h.bias_init(); return m

def plain(net, state=None):
    _, DM, _ = torch_parts(); m = DM(net_cfg(net), ch=3, nc=9, verbose=False)
    if net != 'edge': widen_head(m, 80)
    if state is not None: m.load_state_dict(state)
    return m.eval()

def train_one(name, seed, gpu):
    torch, DM, Trainer = torch_parts(); net, w, align, style = CONFIGS[name]; d = RUNS / f'{name}_s{seed}'
    over = dict(model=f'{net}.pt' if w else net_cfg(net), data=str(DATA / 'data.yaml'), epochs=EPOCHS, imgsz=IMG, batch=BATCH, nbs=BATCH * 4 if SMOKE else 64,
        seed=seed, deterministic=True, device='cpu' if gpu < 0 else str(gpu), workers=0 if SMOKE else 2, cache='ram', optimizer='SGD', lr0=.01, lrf=.1, momentum=.937,
        weight_decay=5e-4, cos_lr=True, warmup_epochs=3, patience=1000, mosaic=0, mixup=0, copy_paste=0, fliplr=0, flipud=0, hsv_h=0, hsv_s=0, hsv_v=.2,
        translate=.1, scale=.2, degrees=5, project=str(TMP / 'ul'), name=f'{name}_s{seed}', exist_ok=True, plots=False, verbose=False, amp=gpu >= 0)
    t = time.time(); tr = Trainer(overrides=over); tr.wide = net != 'edge'; tr.align, tr.style, tr.dom = align, style, json.load(open(DATA / 'domains.json'))
    tr.train()
    ck = torch.load(tr.best, map_location='cpu', weights_only=False); m = (ck.get('ema') or ck['model']).float()
    state = {k: v for k, v in m.state_dict().items() if not k.startswith('dom_head')}
    plain(net, state)      # proves that the deployed graph is the plain detector, without the domain classifier
    d.mkdir(parents=True, exist_ok=True); shutil.copy(tr.csv, d / 'log.csv'); torch.save(state, d / 'weights.pt')
    json.dump(dict(config=name, net=net, seed=seed, align=align, style=style, start=w, epochs=EPOCHS, best_epoch=int(ck['epoch']) + 1 if ck['epoch'] >= 0 else None,
        minutes=(time.time() - t) / 60, args={k: str(v) for k, v in over.items()}), open(d / 'run.json', 'w'), indent=1)

def queue(): return [(n, s) for s in SEEDS for n in CONFIGS]

def worker(gpu):
    for n, s in queue():
        d = RUNS / f'{n}_s{s}'
        if (d / 'run.json').exists(): continue
        took = [json.load(open(p))['minutes'] / 60 for p in RUNS.glob('*/run.json')]
        if left() < 1.3 * max(took, default=.9 if not SMOKE else 0) + (1.0 if not SMOKE else 0): log('time budget reached; remaining runs go to the next session'); return
        lock = TMP / f'{n}_s{s}.lock'
        try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        log(f'GPU {gpu}: training {n} seed {s}')
        r = subprocess.run([sys.executable, '-c', f"import experiment as e; e.train_one('{n}', {s}, {gpu})"], cwd=Path(__file__).parent, stdout=open(TMP / f'{n}_s{s}.txt', 'w'), stderr=subprocess.STDOUT)
        if r.returncode: log(f'FAILED {n} seed {s}:\n' + (TMP / f'{n}_s{s}.txt').read_text()[-3000:])
        else: log(f'done {n} seed {s}')

def restore():
    """Copy finished runs from an attached earlier output, so that a second session continues."""
    for p in list(IN.rglob('runs/*/run.json')):
        q = RUNS / p.parent.name
        r = json.load(open(p))
        if not (q / 'run.json').exists() and r['epochs'] == EPOCHS: shutil.copytree(p.parent, q, dirs_exist_ok=True); log('restored', q.name)

def train_all():
    import torch
    RUNS.mkdir(parents=True, exist_ok=True); restore(); [p.unlink() for p in TMP.glob('*.lock')]; n = torch.cuda.device_count()
    if not n and not SMOKE: sys.exit('STOP: no GPU. In Kaggle choose Settings > Accelerator > GPU T4 x2.')
    if not SMOKE:
        from ultralytics.utils.downloads import attempt_download_asset
        for a in ('yolov8n.pt', 'yolo11n.pt', 'yolo26n.pt'): attempt_download_asset(a)
        for a in glob.glob('*.pt'):
            if Path(a).resolve().parent != Path(__file__).parent.resolve(): shutil.copy(a, Path(__file__).parent)
    ps = [subprocess.Popen([sys.executable, '-c', f'import experiment as e; e.worker({g})'], cwd=Path(__file__).parent) for g in (range(n) if n else [-1])]
    [p.wait() for p in ps]


# ------------------------------------------------------------------ evaluation
def load_set(s):
    ids, ims, gts = [], [], []
    for p in sorted((DATA / 'images' / s).glob('*.png')):
        im = cv2.imread(str(p), 0); h, w = im.shape; c = np.full((IMG, IMG), 114, np.uint8); y, x = (IMG - h) // 2, (IMG - w) // 2; c[y:y + h, x:x + w] = im
        L = np.array([l.split() for l in (DATA / 'labels' / s / f'{p.stem}.txt').read_text().splitlines()], float).reshape(-1, 5)
        g = np.c_[L[:, 0], (L[:, 1] - L[:, 3] / 2) * w + x, (L[:, 2] - L[:, 4] / 2) * h + y, (L[:, 1] + L[:, 3] / 2) * w + x, (L[:, 2] + L[:, 4] / 2) * h + y]
        ids.append(p.stem); ims.append(c); gts.append(g)
    return ids, np.stack(ims), gts

def nms(raw):
    from ultralytics.utils.nms import non_max_suppression
    return [d.cpu().numpy() for d in non_max_suppression(raw, conf_thres=.001, iou_thres=.6, max_det=100)]

def predict(m, ims, dev, bs=32):
    import torch; out = []; m = m.to(dev)
    with torch.inference_mode():
        for i in range(0, len(ims), bs):
            x = torch.from_numpy(ims[i:i + bs]).to(dev).float().div(255)[:, None].repeat(1, 3, 1, 1); r = m(x); out += nms(r[0] if isinstance(r, (tuple, list)) else r)
    return out

def match(dets, gts, thrs):
    """Greedy matching by score within image and class. Returns score, class, image index, TP flag for each IoU threshold."""
    S, C, I, T = [], [], [], []
    for i, (d, g) in enumerate(zip(dets, gts)):
        if not len(d): continue
        d = d[np.argsort(-d[:, 4], kind='stable')]; tp = np.zeros((len(d), len(thrs)), bool)
        if len(g):
            a, b = d[:, None, :4], g[None, :, 1:]; wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None); it = wh.prod(-1)
            io = it / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - it + 1e-9); io[d[:, 5][:, None] != g[:, 0][None]] = 0
            for t, th in enumerate(thrs):
                used = np.zeros(len(g), bool)
                for k in range(len(d)):
                    q = np.where(used, 0, io[k]); j = q.argmax()
                    if q[j] >= th: used[j] = tp[k, t] = True
        S.append(d[:, 4]); C.append(d[:, 5].astype(int)); I.append(np.full(len(d), i)); T.append(tp)
    if not S: return np.zeros(0), np.zeros(0, int), np.zeros(0, int), np.zeros((0, len(thrs)), bool)
    S, C, I, T = map(np.concatenate, (S, C, I, T)); o = np.argsort(-S, kind='stable'); return S[o], C[o], I[o], T[o]

def ap_all(M, ng, w=None, t=0):
    """101-point interpolated AP per class; w = weight (bootstrap count) of each image."""
    S, C, I, T = M; w = np.ones(len(ng)) if w is None else w; r = np.full(9, np.nan); g = 0.0; grid = np.linspace(0, 1, 101)
    for c in range(9):
        n = float(ng[:, c] @ w)
        if n == 0: continue
        k = C == c; v = w[I[k]]; tp = np.cumsum(T[k, t] * v); tot = np.cumsum(v); ok = tot > 0
        if not ok.any() or tp[-1] == 0: r[c] = 0; continue
        rec, pr = tp[ok] / n, tp[ok] / tot[ok]; pr = np.maximum.accumulate(pr[::-1])[::-1]; j = np.searchsorted(rec, grid - 1e-12)
        r[c] = np.where(j < len(pr), pr[np.minimum(j, len(pr) - 1)], 0).mean()
    return r

def presplit(M):
    S, C, I, T = M; return [(I[C == c], T[C == c, 0]) for c in range(9)]

def ap_fast(P, ng, w):
    """Same value as ap_all at IoU 0.5, using arrays already split by class (tested against ap_all)."""
    r = np.full(9, np.nan); N = w @ ng
    for c, (I, T) in enumerate(P):
        if N[c] == 0: continue
        v = w[I]; tp = np.cumsum(np.where(T, v, 0)); tot = np.cumsum(v)
        if not len(tp) or tp[-1] == 0: r[c] = 0; continue
        a = np.searchsorted(tot, .5); rec, pr = tp[a:] / N[c], tp[a:] / tot[a:]; pr = np.maximum.accumulate(pr[::-1])[::-1]
        j = np.searchsorted(rec, GRID); r[c] = np.where(j < len(pr), pr[np.minimum(j, len(pr) - 1)], 0).mean()
    return np.nanmean(r)

GRID = np.linspace(0, 1, 101) - 1e-12

def boot_chunk(a):
    """One block of bootstrap replicates; every model sees the same resampled images and seed draws."""
    seed, nrep, ng, Ps, have = a; rng = np.random.default_rng([2026, seed]); n = len(ng); out = []
    for _ in range(nrep):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); u = rng.random(len(SEEDS)); row = []
        for c in have:
            sd = [have[c][int(x * len(have[c]))] for x in u]; v = {q: ap_fast(Ps[f'{c}_s{q}'], ng, w) for q in set(sd)}; row.append(np.mean([v[q] for q in sd]))
        out.append(row)
    return out

def froc(M, ng, rates=(.25, .5, 1)):
    S, C, I, T = M; fp = np.cumsum(~T[:, 0]) / len(ng); tp = np.cumsum(T[:, 0]) / ng.sum()
    return {str(r): float(tp[fp <= r][-1]) if (fp <= r).any() else 0.0 for r in rates}

def evaluate():
    import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; thrs = np.arange(.5, .96, .05); R = {}; keep = {}
    runs = sorted(p.parent for p in RUNS.glob('*/run.json'))
    for s in ('test', 'ext'):
        ids, ims, gts = load_set(s); ng = np.array([np.bincount(g[:, 0].astype(int), minlength=9) for g in gts], float); keep[s] = (ng, {})
        for d in runs:
            info = json.load(open(d / 'run.json')); f = d / f'dets_{s}.npz'
            if f.exists() and len(np.load(f)['n']) == len(ids): z = np.load(f); dets = np.split(z['d'], np.cumsum(z['n'])[:-1])
            else:
                dets = predict(plain(info['net'], torch.load(d / 'weights.pt', map_location='cpu')), ims, dev)
                np.savez_compressed(f, d=np.concatenate(dets).astype(np.float32).reshape(-1, 6), n=[len(x) for x in dets])
            M = match(dets, gts, thrs); A = np.stack([ap_all(M, ng, t=t) for t in range(len(thrs))])
            keep[s][1][d.name] = (M[0], M[1], M[2], M[3][:, :1])
            R.setdefault(d.name, dict(config=info['config'], seed=info['seed'], best_epoch=info['best_epoch'], minutes=info['minutes']))[s] = dict(
                map50=float(np.nanmean(A[0])), map5095=float(np.nanmean(A)), ap50=dict(zip(CLASSES, A[0].round(5).tolist())), sens_at_fppi=froc(M, ng))
        log('evaluated', s, len(ids), 'images')
    json.dump(R, open(RES / 'per_run.json', 'w'), indent=1); return R, keep

def statistics(R, keep):
    """Bootstrap over images and training seeds. Paired: the same resampled images and seeds for both arms."""
    names = [c for c in CONFIGS if any(r['config'] == c for r in R.values())]; S = {}
    for s in ('test', 'ext'):
        ng, Ms = keep[s]; have = {c: sorted(r['seed'] for r in R.values() if r['config'] == c) for c in names}
        Ps = {k: presplit(M) for k, M in Ms.items()}; parts = 40; per = -(-N_BOOT // parts)
        with ProcessPoolExecutor(os.cpu_count()) as ex: X = np.concatenate(list(ex.map(boot_chunk, [(k, per, ng, Ps, have) for k in range(parts)])))
        B = {c: X[:, k] for k, c in enumerate(names)}
        ci = lambda x: [float(v) for v in np.percentile(x, (2.5, 97.5))]; pt = lambda c, k='map50': [r[s][k] for r in R.values() if r['config'] == c]
        S[s] = dict(models={c: dict(seeds=have[c], map50_mean=float(np.mean(pt(c))), map50_sd=float(np.std(pt(c), ddof=1)) if len(have[c]) > 1 else None, map50_ci=ci(B[c]),
                    map5095_mean=float(np.mean(pt(c, 'map5095')))) for c in names}, contrasts=[])
        for a, b in CONTRASTS:
            if a in names and b in names and have[a] == have[b]:
                d = np.array(B[a]) - np.array(B[b]); p = min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))
                S[s]['contrasts'].append(dict(a=a, b=b, diff=S[s]['models'][a]['map50_mean'] - S[s]['models'][b]['map50_mean'], ci=ci(d), p=float(p)))
        q = sorted(S[s]['contrasts'], key=lambda x: x['p']); m = 0
        for i, x in enumerate(q): m = max(m, min(1, x['p'] * (len(q) - i))); x['p_holm'] = m
    return S


# ------------------------------------------------------------------ deployment
def deploy(R):
    import torch, onnxruntime as ort; from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat, CalibrationMethod
    from onnxruntime.quantization.shape_inference import quant_pre_process; from ultralytics.utils.torch_utils import get_flops
    D = TMP / 'onnx'; D.mkdir(exist_ok=True); lat, q8 = [], []
    def sess(p, th): o = ort.SessionOptions(); o.intra_op_num_threads = th; o.inter_op_num_threads = 1; return ort.InferenceSession(str(p), o, providers=['CPUExecutionProvider'])
    cal = [cv2.imread(str(p), 0) for p in sorted((DATA / 'images/train').glob('*.png'))[:: max(1, len(list((DATA / 'images/train').glob('*.png'))) // (8 if SMOKE else 200))]]
    def pad(im): c = np.full((IMG, IMG), 114, np.uint8); y, x = (IMG - im.shape[0]) // 2, (IMG - im.shape[1]) // 2; c[y:y + im.shape[0], x:x + im.shape[1]] = im; return np.repeat(c[None, None].astype(np.float32) / 255, 3, 1)
    class Cal(CalibrationDataReader):
        def __init__(s): s.i = iter([{'x': pad(c)} for c in cal])
        def get_next(s): return next(s.i, None)
    def export(run):
        net = json.load(open(RUNS / run / 'run.json'))['net']; m = plain(net, torch.load(RUNS / run / 'weights.pt', map_location='cpu')); g = float(get_flops(plain(net), IMG)); m.model[-1].export = True; m.model[-1].format = 'onnx'
        a = D / f'{run}.onnx'; torch.onnx.export(m, torch.zeros(1, 3, IMG, IMG), str(a), opset_version=17, input_names=['x'], output_names=['y'], dynamo=False)
        pre = D / f'{run}_pre.onnx'; quant_pre_process(str(a), str(pre)); b = D / f'{run}_int8.onnx'; head = f'/model.{len(m.model) - 1}/'
        import onnx; ex = [n.name for n in onnx.load(str(pre)).graph.node if n.name.startswith(head) and 'cv2' not in n.name and 'cv3' not in n.name]
        quantize_static(str(pre), str(b), Cal(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=ex)
        return m, a, b, g
    seen = set(); data = {}
    for run in sorted(R):
        c, sd = R[run]['config'], R[run]['seed']; arch = json.load(open(RUNS / run / 'run.json'))['net']
        do_lat = arch not in seen; do_acc = c in ('edge_erm', 'edge_adal')
        if not (do_lat or do_acc) or (left() < .3 and not SMOKE): continue
        m, a, b, g = export(run)
        if do_lat:
            seen.add(arch)
            for tag, p in (('FP32', a), ('INT8', b)):
                for th in (1, 4):
                    s = sess(p, th); x = pad(cal[0]); [s.run(None, {'x': x}) for _ in range(5 if SMOKE else 30)]; t = []
                    for _ in range(10 if SMOKE else 200): q = time.perf_counter(); s.run(None, {'x': x}); t.append((time.perf_counter() - q) * 1e3)
                    lat.append(dict(net=arch, precision=tag, threads=th, median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), size_mb=p.stat().st_size / 1e6, params_m=sum(v.numel() for v in m.parameters()) / 1e6, gflops=float(g)))
        if do_acc:
            for sname in ('test', 'ext'):
                if sname not in data: data[sname] = load_set(sname)
                ids, ims, gts = data[sname]; s = sess(b, os.cpu_count()); dets = []
                for im in ims: dets += nms(torch.from_numpy(s.run(None, {'x': np.repeat(im[None, None].astype(np.float32) / 255, 3, 1)})[0]))
                ng = np.array([np.bincount(g[:, 0].astype(int), minlength=9) for g in gts], float)
                q8.append(dict(run=run, config=c, seed=sd, set=sname, fp32=R[run][sname]['map50'], int8=float(np.nanmean(ap_all(match(dets, gts, [.5]), ng)))))
        log('deployment checks done for', run)
    cpu = next((l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l), platform.processor())
    return dict(cpu=cpu, cpu_count=os.cpu_count(), onnxruntime=ort.__version__, latency=lat, int8=q8)


# ------------------------------------------------------------------ figures
def figures(S):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    n = [c for c in CONFIGS if c in S['ext']['models']]; fig, ax = plt.subplots(figsize=(5.6, .42 * len(n) + 1.2)); y = np.arange(len(n))[::-1]
    for s, dy, mk, col, lb in (('test', .13, 'o', '#2F4B6E', 'Internal (VinDr-CXR)'), ('ext', -.13, 's', '#A8560F', 'External (ChestX-Det)')):
        v = [S[s]['models'][c] for c in n]; m = np.array([q['map50_mean'] for q in v]) * 100; c = np.array([q['map50_ci'] for q in v]) * 100
        ax.hlines(y + dy, c[:, 0], c[:, 1], color=col, lw=1.5); ax.plot(m, y + dy, mk, color=col, ms=5, label=lb)
    ax.set_yticks(y, [LABEL[c] for c in n]); ax.set_xlabel('mAP at IoU 0.5 (%), 95% confidence interval'); ax.grid(axis='x', alpha=.25); ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.4, -.22), ncols=2)
    fig.savefig(RES / 'fig_accuracy.png'); plt.close(fig)
    # examples chosen by rule: external images nearest the 75th, 50th and 25th percentile of per-image F1
    run = next((r for r in ('edge_adal_s0', 'edge_erm_s0') if (RUNS / r / 'dets_ext.npz').exists()), None)
    if run:
        ids, ims, gts = load_set('ext'); z = np.load(RUNS / run / 'dets_ext.npz'); D = [d[d[:, 4] >= .25] for d in np.split(z['d'], np.cumsum(z['n'])[:-1])]
        f = np.array([np.nan if not len(g) else 2 * match([d], [g], [.5])[3].sum() / max(1, len(d) + len(g)) for d, g in zip(D, gts)]); ok = np.where(~np.isnan(f))[0]
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9)); used = set()
        for a, q in zip(axs, (75, 50, 25)):
            i = next(j for j in ok[np.argsort(np.abs(f[ok] - np.percentile(f[ok], q)), kind='stable')] if j not in used); used.add(i); a.imshow(ims[i], cmap='gray'); a.axis('off'); a.set_title(f'{q}th percentile, F1 = {f[i]:.2f}', fontsize=8)
            for g in gts[i]: a.add_patch(plt.Rectangle(g[1:3], g[3] - g[1], g[4] - g[2], fill=False, ec='#4FC3F7', lw=1.3))
            for d in D[i]: a.add_patch(plt.Rectangle(d[:2], d[2] - d[0], d[3] - d[1], fill=False, ec='#FFB74D', lw=1.1, ls='--'))
        fig.savefig(RES / 'fig_examples.png'); plt.close(fig)

def finish():
    import torch, ultralytics, sklearn, onnxruntime
    todo = [f'{n}_s{s}' for n, s in queue() if not (RUNS / f'{n}_s{s}' / 'run.json').exists()]
    R, keep = evaluate()
    if not R: sys.exit('STOP: no finished training run to evaluate. See the FAILED messages above.')
    S = statistics(R, keep); log('statistics done'); dep = None
    if not todo or SMOKE:
        try: dep = deploy(R)
        except Exception: log('deployment step failed:\n' + traceback.format_exc()); dep = dict(error=traceback.format_exc()[-1500:])
    figures(S)
    env = dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__, onnxruntime=onnxruntime.__version__, sklearn=sklearn.__version__,
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], hours=(time.time() - T0) / 3600)
    json.dump(dict(complete=not todo, missing_runs=todo, smoke_test=SMOKE, settings=dict(img=IMG, epochs=EPOCHS, batch=BATCH, seeds=SEEDS, domains=K_DOM, adv_weight=ADV_W, bootstrap=N_BOOT),
        classes=CLASSES, data=json.load(open(RES / 'data_summary.json')), stats=S, per_run=R, deployment=dep, environment=env), open(RES / 'results.json', 'w'), indent=1)
    z = OUT / 'results.zip'; z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in [*RES.rglob('*'), *RUNS.rglob('*'), Path(__file__)]:
            if p.is_file(): f.write(p, p.relative_to(OUT) if OUT in p.parents else p.name)
    log(f'results.zip written ({z.stat().st_size / 1e6:.0f} MB)')
    print('\n' + ('ALL RUNS COMPLETE. Results are in results.zip.' if not todo else f'{len(todo)} RUNS STILL TO DO. Start a second session with this output attached.'))

def check():
    """One-minute test of the Kaggle settings, to run before the long job."""
    import torch, urllib.request
    csv, js = find_inputs(); d = next((csv.parent / 'train').glob('*.dicom'), None); probs = []
    TMP.mkdir(parents=True, exist_ok=True)
    if d is None: probs.append('no DICOM files beside train.csv')
    else:
        m = do_img((d, TMP / 'probe.png', 'dicom')); (TMP / 'probe.png').unlink(missing_ok=True)
        if 'error' in m: probs.append('cannot read DICOM: ' + m['error'])
    names = {p.name for p in IN.rglob('*.png')}; want = {r['file_name'] for j in js.values() for r in json.load(open(j))}
    if len(want & names) < len(want): probs.append(f'only {len(want & names)} of {len(want)} ChestX-Det images found')
    if torch.cuda.device_count() < 1: probs.append('no GPU: choose Accelerator > GPU T4 x2')
    try: urllib.request.urlopen('https://github.com', timeout=15)
    except Exception: probs.append('internet is off: turn it on in the notebook settings')
    old = len(list(IN.rglob('runs/*/run.json'))); print(f'GPUs: {torch.cuda.device_count()} | earlier finished runs attached: {old}')
    print('\nREADY. Now use Save Version > Save & Run All.' if not probs else '\nFIX BEFORE RUNNING:\n- ' + '\n- '.join(probs))

def main():
    for p in (TMP, OUT, RES): p.mkdir(parents=True, exist_ok=True)
    prep(); train_all(); finish()

if __name__ == '__main__': check() if sys.argv[1:] == ['check'] else main()
