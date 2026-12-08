#!/usr/bin/env python3
"""Regenerate the class-level figures (confusion matrix, one-vs-rest ROC)
from saved test predictions.

Usage:
    python code/make_class_figures.py --run runs/cnn_c_s3_f1.0 --out results/paper
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing test_probs.npz")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--label", default=None, help="model name for titles, e.g. CNN-C")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.run, "config.json")))
    z = np.load(os.path.join(args.run, "test_probs.npz"))
    y, probs = z["y"], z["probs"]
    pred = probs.argmax(1)
    acc = (pred == y).mean() * 100
    errors = int((pred != y).sum())
    n = len(y)
    name = args.label or cfg["model"]
    seed = cfg["seed"]
    os.makedirs(args.out, exist_ok=True)
    stem = cfg["model"]

    # ---- confusion matrix ---------------------------------------------------
    cm = np.zeros((10, 10), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=200)
    im = ax.imshow(np.log10(cm + 1), cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() * 0.25 else "black")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_title(f"{name}, seed {seed}: {acc:.2f}% ({errors} errors / {n})", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("log10(count + 1)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fig_confusion_{stem}.png"))
    plt.close(fig)

    # ---- one-vs-rest ROC ----------------------------------------------------
    Y = label_binarize(y, classes=list(range(10)))
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=200)
    aucs = []
    for c in range(10):
        fpr, tpr, _ = roc_curve(Y[:, c], probs[:, c])
        a = auc(fpr, tpr)
        aucs.append(a)
        ax.plot(fpr, tpr, lw=0.9, label=f"{c} (AUC {a:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{name}, seed {seed}: one-vs-rest ROC", fontsize=8)
    ax.legend(fontsize=5.5, loc="lower right", ncol=2, frameon=False)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fig_roc_{stem}.png"))
    plt.close(fig)

    # ---- top confusions -----------------------------------------------------
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = []
    for idx in np.argsort(off, axis=None)[::-1][:12]:
        i, j = np.unravel_index(idx, off.shape)
        if off[i, j] == 0:
            break
        top.append({"true": int(i), "pred": int(j), "count": int(off[i, j])})
    with open(os.path.join(args.out, f"fig_{stem}_top_confusions.json"), "w") as f:
        json.dump(top, f, indent=2)

    print(f"{name} seed {seed}: accuracy {acc:.4f}%  errors {errors}/{n}")
    print(f"per-class AUC: min {min(aucs):.4f}  max {max(aucs):.4f}  macro {np.mean(aucs):.5f}")
    print("top confusions:", top[:6])


if __name__ == "__main__":
    main()
