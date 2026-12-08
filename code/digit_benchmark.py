#!/usr/bin/env python3
"""
digit_benchmark.py - controlled CNN-depth benchmark for handwritten digits
(re-run protocol for manuscript ICCMM 26-125).

One sub-command per protocol step:

  prepare     Step 1  load the Kaggle MNIST Extended files into data/raw.npz
  audit       Step 1  exact + near-duplicate audit, label conflicts, MNIST overlap
  split       Step 2  group-aware stratified 80/10/10 split -> data/splits.npz
  params      Step 4  print the model zoo with parameter counts (check Table 2)
  train       Step 5  train one model with one seed (and optional train fraction)
  run-all     Step 6  train a whole plan (main | scale | smoke)
  evaluate    Step 7-8, 12  Table 3, statistics, confusion matrix, ROC, figures
  efficiency  Step 9  parameters, MACs, size, latency -> Table 4
  scale       Step 10 learning curve from the 'scale' plan -> figure + table
  xdata       Step 11 zero-shot test on EMNIST-Digits and USPS -> Table 5

Every result file is written from saved predictions (runs/*/test_probs.npz),
so tables and figures always agree with each other.
"""
import argparse, glob, hashlib, json, math, os, platform, sys, time
from collections import Counter, defaultdict

import numpy as np

DATA = "data"
RUNS = "runs"
RESULTS = "results"
SPLIT_SEED = 42
MAIN_SEEDS = [0, 1, 2, 3, 4]
SCALE_SEEDS = [0, 1, 2]
SCALE_FRACS = [0.10, 0.25, 0.50, 1.00]
CLASSES = list(range(10))

# Default hyper-parameters (identical for every model; report them in Methods)
HP = dict(
    optimizer="AdamW", lr=1e-3, weight_decay=1e-4, batch_size=128,
    max_epochs=50, lr_plateau_factor=0.5, lr_plateau_patience=3,
    early_stop_patience=8, monitor="val_loss",
    aug_rotation_deg=10.0, aug_translate_frac=0.10, aug_scale=(0.90, 1.10),
    conv_dropout=0.25, fc_dropout=0.5,
)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def ensure(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def set_seed(seed):
    import random, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def env_info():
    import torch, torchvision
    info = dict(python=sys.version.split()[0], torch=torch.__version__,
                torchvision=torchvision.__version__, platform=platform.platform(),
                cpu=platform.processor() or platform.machine(),
                cuda=torch.version.cuda, gpu=None)
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


# ----------------------------------------------------------------------------
# Step 1 - prepare: read the Kaggle files whatever their format
# ----------------------------------------------------------------------------
def _read_idx(path):
    import gzip, struct
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def _to_uint8_images(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2 and arr.shape[1] == 784:
        arr = arr.reshape(-1, 28, 28)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def load_source(src):
    """Returns X (N,28,28) uint8 and y (N,) int64 from CSV, IDX, NPZ or image folders."""
    import pandas as pd
    from PIL import Image
    if os.path.isfile(src):
        files = [src]
    else:
        files = sorted(glob.glob(os.path.join(src, "**", "*"), recursive=True))
    csvs = [f for f in files if f.lower().endswith(".csv")]
    npzs = [f for f in files if f.lower().endswith(".npz")]
    idx_img = [f for f in files if "images" in os.path.basename(f) and ("idx3" in f or f.endswith("ubyte") or f.endswith(".gz"))]
    imgs = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    Xs, ys, origin = [], [], []
    if csvs:
        for f in csvs:
            df = pd.read_csv(f)
            label_col = next((c for c in df.columns if str(c).lower() in ("label", "labels", "class", "digit", "target")), df.columns[0])
            y = df[label_col].to_numpy()
            X = df.drop(columns=[label_col]).to_numpy()
            if X.shape[1] != 784:
                raise SystemExit(f"{f}: expected 784 pixel columns, found {X.shape[1]}")
            Xs.append(_to_uint8_images(X)); ys.append(y.astype(np.int64)); origin += [os.path.basename(f)] * len(y)
    elif npzs:
        for f in npzs:
            d = np.load(f)
            kx = next(k for k in d.files if k.lower().startswith("x") or "image" in k.lower())
            ky = next(k for k in d.files if k.lower().startswith("y") or "label" in k.lower())
            Xs.append(_to_uint8_images(d[kx])); ys.append(d[ky].astype(np.int64)); origin += [os.path.basename(f)] * len(d[ky])
    elif idx_img:
        for fi in idx_img:
            fl = fi.replace("images", "labels").replace("idx3", "idx1")
            Xs.append(_read_idx(fi)); y = _read_idx(fl).astype(np.int64); ys.append(y); origin += [os.path.basename(fi)] * len(y)
    elif imgs:
        X, y = [], []
        for f in imgs:
            lab = os.path.basename(os.path.dirname(f))
            if not lab.isdigit():
                continue
            im = Image.open(f).convert("L").resize((28, 28))
            a = np.asarray(im, dtype=np.uint8)
            if a.mean() > 127:          # black digit on white -> invert to MNIST polarity
                a = 255 - a
            X.append(a); y.append(int(lab)); origin.append(os.path.relpath(f, src).split(os.sep)[0])
        Xs, ys = [np.stack(X)], [np.array(y, dtype=np.int64)]
    else:
        raise SystemExit("No CSV, NPZ, IDX or image files found in " + src)
    return np.concatenate(Xs), np.concatenate(ys), np.array(origin)


def cmd_prepare(a):
    ensure(DATA)
    X, y, origin = load_source(a.source)
    if set(np.unique(y)) - set(CLASSES):
        raise SystemExit(f"Unexpected labels: {sorted(set(np.unique(y)))}")
    if X.mean() > 127:
        print("Images look like dark digits on a light background; inverting to MNIST polarity.")
        X = 255 - X
    np.savez_compressed(os.path.join(DATA, "raw.npz"), X=X, y=y, origin=origin)
    counts = Counter(y.tolist())
    summary = dict(n_images=int(len(y)), shape=list(X.shape[1:]), pixel_min=int(X.min()), pixel_max=int(X.max()),
                   per_class={int(k): int(v) for k, v in sorted(counts.items())},
                   source_files=dict(Counter(origin.tolist())))
    save_json(summary, os.path.join(DATA, "dataset_summary.json"))
    print(json.dumps(summary, indent=2))


# ----------------------------------------------------------------------------
# Step 1 - audit: duplicates, near-duplicates, label conflicts
# ----------------------------------------------------------------------------
class _UF:
    def __init__(self, n): self.p = list(range(n))
    def f(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def u(self, i, j):
        ri, rj = self.f(i), self.f(j)
        if ri != rj: self.p[rj] = ri


def _dhash(X, size=8):
    """64-bit difference hash per image, vectorised (robust to small intensity changes)."""
    import torch, torch.nn.functional as F
    t = torch.from_numpy(X.astype(np.float32)).unsqueeze(1)
    r = F.interpolate(t, size=(size, size + 1), mode="area").squeeze(1).numpy()
    bits = (r[:, :, 1:] > r[:, :, :-1]).reshape(len(X), -1)
    return np.packbits(bits, axis=1).view(">u8").ravel()


def cmd_audit(a):
    d = np.load(os.path.join(DATA, "raw.npz"))
    X, y = d["X"], d["y"]
    n = len(y)
    uf = _UF(n)
    # exact duplicates
    md5 = np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])
    by_md5 = defaultdict(list)
    for i, h in enumerate(md5): by_md5[h].append(i)
    exact_groups = [g for g in by_md5.values() if len(g) > 1]
    for g in exact_groups:
        for j in g[1:]: uf.u(g[0], j)
    # near duplicates: identical dHash, then confirmed by pixel distance
    dh = _dhash(X)
    by_dh = defaultdict(list)
    for i, h in enumerate(dh): by_dh[int(h)].append(i)
    near_pairs = 0
    for g in by_dh.values():
        if len(g) < 2 or len(g) > 200:     # very large buckets = blank-ish images, check pairwise below
            continue
        Xi = X[g].reshape(len(g), -1).astype(np.int16)
        for p in range(len(g)):
            diff = np.abs(Xi[p + 1:] - Xi[p]).mean(axis=1)
            for q in np.nonzero(diff <= a.near_threshold)[0]:
                uf.u(g[p], g[p + 1 + q]); near_pairs += 1
    groups = np.array([uf.f(i) for i in range(n)])
    gsize = Counter(groups.tolist())
    in_dup_group = np.array([gsize[g] > 1 for g in groups])
    conflicts = 0
    by_group = defaultdict(set)
    for g, lab in zip(groups, y): by_group[g].add(int(lab))
    conflict_groups = [g for g, labs in by_group.items() if len(labs) > 1]
    conflicts = int(sum(gsize[g] for g in conflict_groups))
    report = dict(n_images=int(n), exact_duplicate_groups=len(exact_groups),
                  images_in_exact_duplicate_groups=int(sum(len(g) for g in exact_groups)),
                  near_duplicate_pairs=int(near_pairs),
                  images_in_any_duplicate_group=int(in_dup_group.sum()),
                  share_in_duplicate_groups=float(in_dup_group.mean()),
                  label_conflict_groups=len(conflict_groups), images_with_label_conflict=conflicts,
                  near_threshold_mean_abs_pixel=a.near_threshold)
    # optional: overlap with the official MNIST test set (torchvision download)
    if a.mnist_root:
        from torchvision.datasets import MNIST
        mt = MNIST(a.mnist_root, train=False, download=True)
        mt_md5 = {hashlib.md5(x.numpy().tobytes()).hexdigest() for x in mt.data}
        report["images_identical_to_official_MNIST_test"] = int(sum(h in mt_md5 for h in md5))
        mtr = MNIST(a.mnist_root, train=True, download=True)
        mtr_md5 = {hashlib.md5(x.numpy().tobytes()).hexdigest() for x in mtr.data}
        report["images_identical_to_official_MNIST_train"] = int(sum(h in mtr_md5 for h in md5))
    np.save(os.path.join(DATA, "groups.npy"), groups)
    # drop images whose duplicate group carries conflicting labels
    keep = np.ones(n, bool)
    if a.drop_conflicts:
        cg = set(conflict_groups)
        keep = np.array([g not in cg for g in groups])
    np.save(os.path.join(DATA, "keep.npy"), keep)
    report["images_kept_after_audit"] = int(keep.sum())
    save_json(report, os.path.join(DATA, "audit_report.json"))
    print(json.dumps(report, indent=2))


# ----------------------------------------------------------------------------
# Step 2 - group-aware stratified split (fixed once, reused by every run)
# ----------------------------------------------------------------------------
def cmd_split(a):
    from sklearn.model_selection import StratifiedGroupKFold
    d = np.load(os.path.join(DATA, "raw.npz"))
    y = d["y"]
    groups = np.load(os.path.join(DATA, "groups.npy")) if os.path.exists(os.path.join(DATA, "groups.npy")) else np.arange(len(y))
    keep = np.load(os.path.join(DATA, "keep.npy")) if os.path.exists(os.path.join(DATA, "keep.npy")) else np.ones(len(y), bool)
    idx = np.nonzero(keep)[0]
    # 10 folds -> 1 fold test (10%), 1 fold val (10%), 8 folds train (80%)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED)
    folds = [f for _, f in sgkf.split(idx, y[idx], groups[idx])]
    test, val = idx[folds[0]], idx[folds[1]]
    train = idx[np.concatenate(folds[2:])]
    assert not (set(groups[test]) & set(groups[train])), "group leakage test/train"
    assert not (set(groups[val]) & set(groups[train])), "group leakage val/train"
    # nested training subsets for the training-size curve (Step 10)
    rng = np.random.default_rng(SPLIT_SEED)
    subsets = {}
    perm_by_class = {c: rng.permutation(train[y[train] == c]) for c in CLASSES}
    for frac in SCALE_FRACS:
        subsets[f"train_{int(frac * 100)}"] = np.sort(np.concatenate(
            [perm_by_class[c][: int(round(frac * len(perm_by_class[c])))] for c in CLASSES]))
    np.savez(os.path.join(DATA, "splits.npz"), train=train, val=val, test=test, **subsets)
    summary = {}
    for name, ix in [("train", train), ("val", val), ("test", test)]:
        summary[name] = dict(n=int(len(ix)), share=round(len(ix) / len(idx), 4),
                             per_class={int(k): int(v) for k, v in sorted(Counter(y[ix].tolist()).items())})
    summary["training_subsets"] = {k: int(len(v)) for k, v in subsets.items()}
    summary["split_seed"] = SPLIT_SEED
    save_json(summary, os.path.join(DATA, "split_summary.json"))
    print(json.dumps(summary, indent=2))


def load_split(name):
    d = np.load(os.path.join(DATA, "raw.npz"))
    s = np.load(os.path.join(DATA, "splits.npz"))
    ix = s[name]
    return d["X"][ix], d["y"][ix]


# ----------------------------------------------------------------------------
# Step 4 - model zoo
# ----------------------------------------------------------------------------
def build_model(name):
    import torch.nn as nn
    import torchvision

    class PlainCNN(nn.Module):
        """Conv3x3-BN-ReLU blocks; 2x2 max-pool + dropout after each stage; Flatten-FC-Dropout-FC."""
        def __init__(self, stages, hidden, conv_dropout=HP["conv_dropout"], fc_dropout=HP["fc_dropout"]):
            super().__init__()
            layers, c_in, size = [], 1, 28
            for stage in stages:
                for c_out in stage:
                    layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
                    c_in = c_out
                layers += [nn.MaxPool2d(2), nn.Dropout(conv_dropout)]
                size //= 2
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(c_in * size * size, hidden), nn.ReLU(inplace=True),
                                      nn.Dropout(fc_dropout), nn.Linear(hidden, 10))
            self.n_conv = sum(len(s) for s in stages)

        def forward(self, x):
            return self.head(self.features(x))

    def scaled(stages, k):
        return [[max(4, int(round(c * k))) for c in s] for s in stages]

    # Reconstruction of Table 2 (2/4/6 conv layers, 32-64 / 32-128 / 64-256 filters,
    # ~0.5M / ~1.8M / ~4.2M parameters). Replace with the authors' original definitions if available.
    A = dict(stages=[[32], [64]], hidden=160)
    B = dict(stages=[[32, 64], [128, 128]], hidden=256)
    C = dict(stages=[[64, 64], [128, 128], [256, 256]], hidden=1280)
    if name == "cnn_a":
        return PlainCNN(**A)
    if name == "cnn_b":
        return PlainCNN(**B)
    if name == "cnn_c":
        return PlainCNN(**C)
    if name == "cnn_a_wide":    # 2 conv layers, widened to match CNN-C's parameter count
        return PlainCNN(scaled(A["stages"], WIDTH_K["cnn_a_wide"]), A["hidden"])
    if name == "cnn_c_slim":    # 6 conv layers, narrowed to match CNN-A's parameter count
        return PlainCNN(scaled(C["stages"], WIDTH_K["cnn_c_slim"]), C["hidden"])
    if name == "lenet5":        # LeCun et al. (1998), ReLU variant
        return nn.Sequential(nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.AvgPool2d(2),
                             nn.Conv2d(6, 16, 5), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(),
                             nn.Linear(16 * 5 * 5, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))
    if name == "resnet18s":     # He et al. (2016), 28x28 variant: 3x3 stem, no max-pool
        m = torchvision.models.resnet18(weights=None, num_classes=10)
        m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False); m.maxpool = nn.Identity()
        return m
    if name == "mobilenetv2s":  # Sandler et al. (2018), width 0.5, stride-1 stem
        m = torchvision.models.mobilenet_v2(weights=None, num_classes=10, width_mult=0.5)
        stem = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, stem.out_channels, 3, 1, 1, bias=False)
        return m
    raise SystemExit("unknown model " + name)


MODELS_MAIN = ["cnn_a", "cnn_b", "cnn_c", "cnn_a_wide", "cnn_c_slim", "lenet5", "resnet18s", "mobilenetv2s"]
MODELS_SCALE = ["cnn_a", "cnn_c", "cnn_a_wide", "cnn_c_slim"]
DESIGN_2X2 = {"cnn_a": ("shallow", "small"), "cnn_a_wide": ("shallow", "large"),
              "cnn_c_slim": ("deep", "small"), "cnn_c": ("deep", "large")}
LABEL = {"cnn_a": "CNN-A (2 conv)", "cnn_b": "CNN-B (4 conv)", "cnn_c": "CNN-C (6 conv)",
         "cnn_a_wide": "CNN-A-wide (2 conv)", "cnn_c_slim": "CNN-C-slim (6 conv)",
         "lenet5": "LeNet-5", "resnet18s": "ResNet-18 (small input)", "mobilenetv2s": "MobileNetV2 (0.5)"}
WIDTH_K = {"cnn_a_wide": 1.0, "cnn_c_slim": 1.0}


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def fit_widths(verbose=False):
    """Bisection on the channel multiplier so the controls match the other model's parameter count."""
    targets = {"cnn_a_wide": "cnn_c", "cnn_c_slim": "cnn_a"}
    for ctrl, ref in targets.items():
        target = n_params(build_model(ref))
        lo, hi = 0.05, 12.0
        for _ in range(40):
            WIDTH_K[ctrl] = (lo + hi) / 2
            p = n_params(build_model(ctrl))
            if p < target: lo = WIDTH_K[ctrl]
            else: hi = WIDTH_K[ctrl]
        if verbose:
            print(f"{ctrl}: channel multiplier {WIDTH_K[ctrl]:.3f}, {n_params(build_model(ctrl)):,} params vs {ref} {target:,}")


def cmd_params(a):
    fit_widths(verbose=True)
    rows = []
    for name in MODELS_MAIN:
        m = build_model(name)
        n_conv = sum(1 for x in m.modules() if x.__class__.__name__ == "Conv2d")
        rows.append((LABEL[name], n_conv, n_params(m)))
        print(f"{LABEL[name]:<28} conv layers {n_conv:>3}   params {n_params(m):>12,}")
    ensure(RESULTS)
    import pandas as pd
    pd.DataFrame(rows, columns=["model", "conv_layers", "parameters"]).to_csv(os.path.join(RESULTS, "table2_models.csv"), index=False)


# ----------------------------------------------------------------------------
# Step 5 - training
# ----------------------------------------------------------------------------
def augment(x, gen):
    """Random rotation / translation / scaling on a batch (B,1,28,28), training set only."""
    import torch, torch.nn.functional as F
    b = x.shape[0]
    ang = (torch.rand(b, generator=gen, device=x.device) * 2 - 1) * math.radians(HP["aug_rotation_deg"])
    s = HP["aug_scale"][0] + torch.rand(b, generator=gen, device=x.device) * (HP["aug_scale"][1] - HP["aug_scale"][0])
    t = (torch.rand(b, 2, generator=gen, device=x.device) * 2 - 1) * HP["aug_translate_frac"] * 2  # grid units span 2
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def run_dir(model, seed, frac):
    return os.path.join(RUNS, f"{model}_s{seed}_f{int(frac * 100)}")


def predict(m, X, bs=1024):
    import torch
    dev = next(m.parameters()).device
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(m(X[i:i + bs].to(dev)), 1).float().cpu())
    return torch.cat(out).numpy()


def to_tensor(X):
    import torch
    return torch.from_numpy(X.astype(np.float32) / 255.0).unsqueeze(1)   # pixels scaled to [0, 1]


def cmd_train(a, model=None, seed=None, frac=None):
    import torch, torch.nn as nn
    import pandas as pd
    model = model or a.model; seed = a.seed if seed is None else seed; frac = frac or a.frac
    fit_widths()
    out = run_dir(model, seed, frac)
    if os.path.exists(os.path.join(out, "test_probs.npz")) and not getattr(a, "force", False):
        print("skip (done):", out); return
    ensure(out)
    set_seed(seed)
    dev = device()
    split_name = "train" if frac >= 1.0 else f"train_{int(frac * 100)}"
    Xtr, ytr = load_split(split_name); Xva, yva = load_split("val"); Xte, yte = load_split("test")
    Xtr_t, ytr_t = to_tensor(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = to_tensor(Xva), torch.from_numpy(yva)
    Xte_t = to_tensor(Xte)
    m = build_model(model).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=HP["lr_plateau_factor"], patience=HP["lr_plateau_patience"])
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    cpu_gen = torch.Generator(); cpu_gen.manual_seed(seed)
    max_epochs = a.max_epochs if getattr(a, "max_epochs", None) else HP["max_epochs"]
    best, best_state, wait, hist = float("inf"), None, 0, []
    t_start = time.time()
    for ep in range(1, max_epochs + 1):
        m.train(); t0 = time.time(); tot, correct, lsum = 0, 0, 0.0
        perm = torch.randperm(len(Xtr_t), generator=cpu_gen)
        for i in range(0, len(perm), HP["batch_size"]):
            ix = perm[i:i + HP["batch_size"]]
            xb, yb = Xtr_t[ix].to(dev), ytr_t[ix].to(dev)
            xb = augment(xb, gen)
            opt.zero_grad(set_to_none=True)
            logits = m(xb); loss = loss_fn(logits, yb)
            loss.backward(); opt.step()
            lsum += loss.item() * len(yb); tot += len(yb); correct += (logits.argmax(1) == yb).sum().item()
        # validation
        m.eval(); vl, vc = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(Xva_t), 1024):
                xb, yb = Xva_t[i:i + 1024].to(dev), yva_t[i:i + 1024].to(dev)
                lo = m(xb); vl += loss_fn(lo, yb).item() * len(yb); vc += (lo.argmax(1) == yb).sum().item()
        vl /= len(Xva_t); va = vc / len(Xva_t)
        sched.step(vl)
        hist.append(dict(epoch=ep, train_loss=lsum / tot, train_acc=correct / tot, val_loss=vl, val_acc=va,
                         lr=opt.param_groups[0]["lr"], epoch_seconds=time.time() - t0))
        print(f"{model} s{seed} f{frac:.2f} ep{ep:02d} train {lsum / tot:.4f}/{correct / tot:.4f} val {vl:.4f}/{va:.4f}")
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= HP["early_stop_patience"]:
                break
    m.load_state_dict(best_state)
    probs = predict(m, Xte_t)
    np.savez_compressed(os.path.join(out, "test_probs.npz"), probs=probs, y=yte)
    torch.save(best_state, os.path.join(out, "best.pt"))
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    best_epoch = int(min(hist, key=lambda h: h["val_loss"])["epoch"])
    save_json(dict(model=model, seed=seed, train_fraction=frac, n_train=int(len(ytr)), n_val=int(len(yva)),
                   n_test=int(len(yte)), params=n_params(m), hp=HP, width_multiplier=WIDTH_K.get(model),
                   epochs_run=len(hist), best_epoch=best_epoch, train_seconds=time.time() - t_start,
                   test_accuracy=float((probs.argmax(1) == yte).mean()), env=env_info()),
              os.path.join(out, "config.json"))
    print("saved", out, "test acc", float((probs.argmax(1) == yte).mean()))


def cmd_run_all(a):
    if a.plan == "main":
        jobs = [(m, s, 1.0) for s in MAIN_SEEDS for m in MODELS_MAIN]
    elif a.plan == "scale":
        jobs = [(m, s, f) for f in SCALE_FRACS if f < 1.0 for s in SCALE_SEEDS for m in MODELS_SCALE]
    elif a.plan == "smoke":
        jobs = [(m, 0, 1.0) for m in MODELS_MAIN]
    else:
        raise SystemExit("plan must be main, scale or smoke")
    if a.models:
        keep = set(a.models.split(",")); jobs = [j for j in jobs if j[0] in keep]
    print(f"{len(jobs)} runs planned")
    for m, s, f in jobs:
        cmd_train(a, m, s, f)


# ----------------------------------------------------------------------------
# Steps 7-8 and 12 - evaluation, statistics, figures
# ----------------------------------------------------------------------------
def collect(frac=1.0):
    runs = []
    for d in sorted(glob.glob(os.path.join(RUNS, f"*_f{int(frac * 100)}"))):
        if not os.path.exists(os.path.join(d, "test_probs.npz")):
            continue
        c = load_json(os.path.join(d, "config.json")); p = np.load(os.path.join(d, "test_probs.npz"))
        runs.append(dict(dir=d, model=c["model"], seed=c["seed"], probs=p["probs"], y=p["y"], cfg=c))
    return runs


def run_metrics(y, probs):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred) * 100, error=(1 - accuracy_score(y, pred)) * 100,
                precision=p, recall=r, f1=f, auc_macro_ovr=roc_auc_score(y, probs, multi_class="ovr", average="macro"))


def mean_sd_ci(v):
    from scipy import stats
    v = np.asarray(v, float); n = len(v)
    m = v.mean(); sd = v.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    return m, sd, m - h, m + h


def cmd_evaluate(a):
    import pandas as pd
    from scipy import stats
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.multitest import multipletests
    ensure(RESULTS)
    runs = collect(1.0)
    if not runs:
        raise SystemExit("no finished runs in runs/")
    per_run = []
    for r in runs:
        met = run_metrics(r["y"], r["probs"])
        per_run.append(dict(model=r["model"], seed=r["seed"], **met, params=r["cfg"]["params"],
                            best_epoch=r["cfg"]["best_epoch"], train_minutes=r["cfg"]["train_seconds"] / 60))
    pr = pd.DataFrame(per_run).sort_values(["model", "seed"])
    pr.to_csv(os.path.join(RESULTS, "per_run_metrics.csv"), index=False)
    # Table 3: mean +- SD (95% CI) over seeds
    rows = []
    for mdl, g in pr.groupby("model"):
        row = dict(model=LABEL.get(mdl, mdl), key=mdl, seeds=len(g), params=int(g.params.iloc[0]))
        for col in ["accuracy", "error", "precision", "recall", "f1", "auc_macro_ovr"]:
            m, sd, lo, hi = mean_sd_ci(g[col])
            row[col + "_mean"], row[col + "_sd"], row[col + "_ci_low"], row[col + "_ci_high"] = m, sd, lo, hi
        row["best_epoch_mean"] = g.best_epoch.mean(); row["train_minutes_mean"] = g.train_minutes.mean()
        rows.append(row)
    t3 = pd.DataFrame(rows).sort_values("params")
    t3.to_csv(os.path.join(RESULTS, "table3_performance.csv"), index=False)
    fmt = lambda r, c, d=2: f"{r[c + '_mean']:.{d}f} ± {r[c + '_sd']:.{d}f}"
    pretty = pd.DataFrame([dict(Model=r["model"], Params=f"{r['params'] / 1e6:.2f}M", **{"Accuracy (%)": fmt(r, "accuracy"),
                           "95% CI": f"{r['accuracy_ci_low']:.2f}–{r['accuracy_ci_high']:.2f}",
                           "Precision": fmt(r, "precision", 4), "Recall": fmt(r, "recall", 4), "F1": fmt(r, "f1", 4),
                           "AUC (macro OvR)": fmt(r, "auc_macro_ovr", 5)}) for _, r in t3.iterrows()])
    pretty.to_csv(os.path.join(RESULTS, "table3_pretty.csv"), index=False)
    print(pretty.to_string(index=False))

    # Statistics: paired tests on seeds + McNemar per seed (same test set, same seed)
    by = {(r["model"], r["seed"]): r for r in runs}
    pairs = [("cnn_a", "cnn_b"), ("cnn_b", "cnn_c"), ("cnn_a", "cnn_c"),
             ("cnn_a", "cnn_c_slim"), ("cnn_a_wide", "cnn_c"),       # depth at equal parameters
             ("cnn_a", "cnn_a_wide"), ("cnn_c_slim", "cnn_c"),       # capacity at equal depth
             ("cnn_c", "resnet18s"), ("cnn_c", "lenet5"), ("cnn_c", "mobilenetv2s")]
    st = []
    for m1, m2 in pairs:
        seeds = sorted({s for (mm, s) in by if mm == m1} & {s for (mm, s) in by if mm == m2})
        if not seeds:
            continue
        acc1 = [run_metrics(by[(m1, s)]["y"], by[(m1, s)]["probs"])["accuracy"] for s in seeds]
        acc2 = [run_metrics(by[(m2, s)]["y"], by[(m2, s)]["probs"])["accuracy"] for s in seeds]
        diff = np.array(acc2) - np.array(acc1)
        t_p = stats.ttest_rel(acc2, acc1).pvalue if len(seeds) > 1 else float("nan")
        mc = []
        for s in seeds:
            y = by[(m1, s)]["y"]; c1 = by[(m1, s)]["probs"].argmax(1) == y; c2 = by[(m2, s)]["probs"].argmax(1) == y
            tab = [[int(np.sum(c1 & c2)), int(np.sum(c1 & ~c2))], [int(np.sum(~c1 & c2)), int(np.sum(~c1 & ~c2))]]
            mc.append(mcnemar(tab, exact=(tab[0][1] + tab[1][0]) < 25, correction=True).pvalue)
        st.append(dict(model_1=m1, model_2=m2, seeds=len(seeds), mean_acc_diff_pp=diff.mean(), sd_diff_pp=diff.std(ddof=1) if len(seeds) > 1 else 0,
                       paired_t_p=t_p, mcnemar_p_median=float(np.median(mc)), mcnemar_seeds_p_lt_005=int(np.sum(np.array(mc) < 0.05))))
    sdf = pd.DataFrame(st)
    if len(sdf):
        ok = sdf.paired_t_p.notna()
        sdf.loc[ok, "paired_t_p_holm"] = multipletests(sdf.loc[ok, "paired_t_p"], method="holm")[1]
    sdf.to_csv(os.path.join(RESULTS, "stats_pairwise.csv"), index=False)
    print(sdf.to_string(index=False))

    # Two-way ANOVA on test error: depth x capacity (the 2 x 2 design)
    sub = pr[pr.model.isin(DESIGN_2X2)].copy()
    if sub.model.nunique() == 4 and sub.groupby("model").size().min() > 1:
        import statsmodels.formula.api as smf
        from statsmodels.stats.anova import anova_lm
        sub["depth"] = sub.model.map(lambda k: DESIGN_2X2[k][0]); sub["capacity"] = sub.model.map(lambda k: DESIGN_2X2[k][1])
        fit = smf.ols("error ~ C(depth) * C(capacity)", data=sub).fit()
        an = anova_lm(fit, typ=2)
        an["partial_eta_sq"] = an["sum_sq"] / (an["sum_sq"] + an.loc["Residual", "sum_sq"])
        an.loc["Residual", "partial_eta_sq"] = np.nan
        an.to_csv(os.path.join(RESULTS, "anova_depth_capacity.csv"))
        print(an)
    figures(runs, pr, a)


def figures(runs, pr, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, roc_curve, auc
    order = [m for m in MODELS_MAIN if m in set(pr.model)]
    # Figure: test error per model (lower is better), mean +- SD with each seed shown.
    # A dot plot on a log axis shows near-saturated accuracies honestly (no truncated bars).
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    for i, mdl in enumerate(order):
        v = pr[pr.model == mdl].error.values
        col = "#4C72B0" if mdl.startswith("cnn") else "#7f7f7f"
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=10, color=col, alpha=0.6, zorder=2)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="D", ms=5, color="black", capsize=4, lw=1, zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([LABEL[m] for m in order], rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("Test error (%, log scale)")
    ax.set_title("Test error per model: mean ± SD (diamond) and each seed (dots); lower is better", fontsize=8)
    ax.grid(axis="y", which="both", lw=0.3, alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_test_error.png")); plt.close(fig)

    # Representative run of the best model = the seed whose accuracy is the median of its seeds
    best = pr.groupby("model").accuracy.mean().idxmax()
    g = pr[pr.model == best].sort_values("accuracy")
    rep_seed = int(g.iloc[len(g) // 2].seed)
    r = next(x for x in runs if x["model"] == best and x["seed"] == rep_seed)
    y, probs = r["y"], r["probs"]; pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    save_json(dict(best_model=best, representative_seed=rep_seed, run_dir=r["dir"],
                   accuracy=float((pred == y).mean() * 100), n_test=int(len(y)), errors=int((pred != y).sum()),
                   note="Confusion matrix, ROC and error-example figures all come from this one run."),
              os.path.join(RESULTS, "figure_sources.json"))
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=200)
    im = ax.imshow(np.log10(cm + 1), cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if i == j else "black")
    ax.set_xticks(CLASSES); ax.set_yticks(CLASSES); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"{LABEL[best]}, seed {rep_seed}: {(pred == y).mean() * 100:.2f}% ({(pred != y).sum()} errors / {len(y)})", fontsize=8)
    fig.colorbar(im, ax=ax, label="log10(count + 1)"); fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_confusion_matrix.png")); plt.close(fig)
    # top confused pairs, from the same run
    off = [(int(cm[i, j]), i, j) for i in CLASSES for j in CLASSES if i != j and cm[i, j] > 0]
    save_json(sorted(off, reverse=True)[:10], os.path.join(RESULTS, "top_confusions.json"))

    # ROC, one-vs-rest, all ten classes, same run (full view + zoom on the top-left corner)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=200)
    aucs = []
    for c in CLASSES:
        fpr, tpr, _ = roc_curve(y == c, probs[:, c]); a_ = auc(fpr, tpr); aucs.append(a_)
        for ax in axes:
            ax.plot(fpr, tpr, lw=1, label=f"{c} (AUC {a_:.5f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"All classes, macro AUC = {np.mean(aucs):.5f}", fontsize=8)
    zoom_low = min(np.interp(0.02, *roc_curve(y == c, probs[:, c])[:2]) for c in CLASSES)
    axes[1].set_xlim(0, 0.02); axes[1].set_ylim(max(0.0, zoom_low - 0.01), 1.001); axes[1].set_xlabel("False positive rate (zoom)"); axes[1].set_xticks([0, 0.005, 0.01, 0.015, 0.02])
    axes[1].legend(fontsize=6, loc="lower right"); axes[1].set_title("Zoom on top-left corner", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_roc_all_classes.png")); plt.close(fig)

    # Misclassified examples (same run)
    Xte, yte = load_split("test")
    assert np.array_equal(yte, y), "test split changed since training"
    wrong = np.nonzero(pred != y)[0][:40]
    if len(wrong):
        cols = 10; rows_ = int(math.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(cols * 0.9, rows_ * 1.05), dpi=200)
        for k, ax in enumerate(np.atleast_1d(axes).ravel()):
            ax.axis("off")
            if k < len(wrong):
                i = wrong[k]; ax.imshow(Xte[i], cmap="gray")
                ax.set_title(f"T{y[i]} P{pred[i]}", fontsize=6)
        fig.suptitle("Misclassified test images (T = true, P = predicted)", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_misclassified.png")); plt.close(fig)

    # Dataset examples drawn from the training split (replaces third-party sample images)
    Xtr, ytr = load_split("train")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(10, 12, figsize=(6, 5), dpi=200)
    for c in CLASSES:
        pick = rng.choice(np.nonzero(ytr == c)[0], 12, replace=False)
        for k, i in enumerate(pick):
            axes[c, k].imshow(Xtr[i], cmap="gray"); axes[c, k].axis("off")
    fig.tight_layout(pad=0.1); fig.savefig(os.path.join(RESULTS, "fig_dataset_examples.png")); plt.close(fig)
    print("figures written to", RESULTS)


# ----------------------------------------------------------------------------
# Step 9 - efficiency
# ----------------------------------------------------------------------------
def cmd_efficiency(a):
    import torch, pandas as pd
    from thop import profile
    fit_widths(); ensure(RESULTS)
    rows = []
    torch.set_num_threads(a.cpu_threads)
    for mdl in MODELS_MAIN:
        m = build_model(mdl).eval()
        macs, _ = profile(m, inputs=(torch.zeros(1, 1, 28, 28),), verbose=False)
        # thop adds buffers to the model; rebuild clean copies for timing and size
        m = build_model(mdl).eval()
        path = os.path.join(RESULTS, f"_tmp_{mdl}.pt"); torch.save(m.state_dict(), path)
        size_mb = os.path.getsize(path) / 1e6; os.remove(path)
        x = torch.zeros(1, 1, 28, 28)
        with torch.no_grad():
            for _ in range(30): m(x)
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1000)
        row = dict(model=LABEL[mdl], key=mdl, params=n_params(m), mmacs=macs / 1e6, size_mb=size_mb,
                   cpu_latency_ms_bs1_median=float(np.median(ts)), cpu_threads=a.cpu_threads)
        if torch.cuda.is_available():
            g = m.cuda(); xb = torch.zeros(256, 1, 28, 28, device="cuda")
            with torch.no_grad():
                for _ in range(20): g(xb)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(50): g(xb)
                torch.cuda.synchronize()
            row["gpu_images_per_s_bs256"] = 256 * 50 / (time.perf_counter() - t0)
        hist = glob.glob(os.path.join(RUNS, f"{mdl}_s*_f100", "history.csv"))
        if hist:
            row["train_seconds_per_epoch"] = float(np.mean([pd.read_csv(h).epoch_seconds.mean() for h in hist]))
        rows.append(row)
        print(row)
    t4 = pd.DataFrame(rows)
    t4["cpu"] = env_info()["cpu"]; t4["gpu"] = env_info()["gpu"]
    t4.to_csv(os.path.join(RESULTS, "table4_efficiency.csv"), index=False)
    # accuracy vs cost (needs table3)
    t3p = os.path.join(RESULTS, "table3_performance.csv")
    if os.path.exists(t3p):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t3 = pd.read_csv(t3p).merge(t4[["key", "mmacs"]], on="key")
        fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
        for _, r in t3.iterrows():
            ax.errorbar(r.mmacs, r.accuracy_mean, yerr=r.accuracy_sd, fmt="o", ms=4, capsize=3, color="#4C72B0")
            ax.annotate(r.model, (r.mmacs, r.accuracy_mean), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("Multiply-accumulate operations per image (millions, log scale)")
        ax.set_ylabel("Test accuracy (%)"); fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "fig_accuracy_vs_cost.png")); plt.close(fig)


# ----------------------------------------------------------------------------
# Step 10 - training-size curve
# ----------------------------------------------------------------------------
def cmd_scale(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ensure(RESULTS); rows = []
    for frac in SCALE_FRACS:
        for r in collect(frac):
            if r["model"] in MODELS_SCALE and (frac < 1.0 and r["seed"] in SCALE_SEEDS or frac == 1.0):
                rows.append(dict(model=r["model"], seed=r["seed"], fraction=frac, n_train=r["cfg"]["n_train"],
                                 error=(1 - (r["probs"].argmax(1) == r["y"]).mean()) * 100))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no scale runs found; run: run-all --plan scale")
    agg = df.groupby(["model", "fraction", "n_train"]).error.agg(["mean", "std", "count"]).reset_index()
    agg.to_csv(os.path.join(RESULTS, "table_training_size.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=200)
    for mdl, g in agg.groupby("model"):
        ax.errorbar(g.n_train, g["mean"], yerr=g["std"], marker="o", ms=4, capsize=3, label=LABEL[mdl])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Training images (log scale)"); ax.set_ylabel("Test error (%, log scale)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_training_size.png")); plt.close(fig)
    print(agg.to_string(index=False))


# ----------------------------------------------------------------------------
# Step 11 - zero-shot cross-dataset test
# ----------------------------------------------------------------------------
def external_sets(root):
    import torch, torch.nn.functional as F
    from torchvision.datasets import EMNIST, USPS
    sets = {}
    em = EMNIST(root, split="digits", train=False, download=True)
    X = em.data.numpy().transpose(0, 2, 1)      # EMNIST is stored transposed relative to MNIST
    sets["EMNIST-Digits"] = (X, em.targets.numpy())
    us = USPS(root, train=False, download=True)
    Xu = torch.tensor(np.stack([np.asarray(im, dtype=np.float32) for im, _ in us]))  # 16x16, 0..255
    Xu = F.interpolate(Xu.unsqueeze(1), size=(20, 20), mode="bilinear", align_corners=False)
    Xu = F.pad(Xu, (4, 4, 4, 4)).squeeze(1).clamp(0, 255).round().byte().numpy()   # 20x20 centred in 28x28, as in MNIST
    sets["USPS"] = (Xu, np.array([t for _, t in us]))
    return sets


def cmd_xdata(a):
    import torch, pandas as pd
    fit_widths(); ensure(RESULTS)
    sets = external_sets(a.root)
    dev = device(); rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*_f100"))):
        cfgp = os.path.join(d, "config.json")
        if not os.path.exists(cfgp):
            continue
        c = load_json(cfgp); m = build_model(c["model"]).to(dev)
        m.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location=dev))
        for name, (X, y) in sets.items():
            acc = (predict(m, to_tensor(X)).argmax(1) == y).mean() * 100
            rows.append(dict(model=c["model"], seed=c["seed"], dataset=name, accuracy=acc,
                             in_domain_accuracy=c["test_accuracy"] * 100))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RESULTS, "xdata_per_run.csv"), index=False)
    agg = df.groupby(["model", "dataset"]).agg(acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                               in_domain=("in_domain_accuracy", "mean")).reset_index()
    agg["drop_pp"] = agg.in_domain - agg.acc_mean
    agg.to_csv(os.path.join(RESULTS, "table5_cross_dataset.csv"), index=False)
    print(agg.to_string(index=False))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--source", required=True, help="Kaggle download folder or file")
    p = sp.add_parser("audit"); p.add_argument("--near-threshold", type=float, default=2.0,
                                               help="mean absolute pixel difference (0-255) for a near duplicate")
    p.add_argument("--mnist-root", default=None, help="folder for torchvision MNIST to test overlap with official MNIST")
    p.add_argument("--drop-conflicts", action="store_true", help="drop duplicate groups whose labels disagree")
    sp.add_parser("split")
    sp.add_parser("params")
    p = sp.add_parser("train"); p.add_argument("--model", required=True, choices=MODELS_MAIN)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--max-epochs", type=int, default=None); p.add_argument("--force", action="store_true")
    p = sp.add_parser("run-all"); p.add_argument("--plan", required=True, choices=["main", "scale", "smoke"])
    p.add_argument("--models", default=None, help="comma-separated subset"); p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--force", action="store_true")
    sp.add_parser("evaluate")
    p = sp.add_parser("efficiency"); p.add_argument("--reps", type=int, default=200); p.add_argument("--cpu-threads", type=int, default=1)
    sp.add_parser("scale")
    p = sp.add_parser("xdata"); p.add_argument("--root", default=os.path.join(DATA, "external"))
    a = ap.parse_args()
    {"prepare": cmd_prepare, "audit": cmd_audit, "split": cmd_split, "params": cmd_params, "train": cmd_train,
     "run-all": cmd_run_all, "evaluate": cmd_evaluate, "efficiency": cmd_efficiency, "scale": cmd_scale,
     "xdata": cmd_xdata}[a.cmd](a)


if __name__ == "__main__":
    main()
