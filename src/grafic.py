"""Confusion matrix | Classification report | Prediction for a test image

Run:  python3 src/grafic.py
      python3 src/grafic.py --image sources/asl_alphabet_test/asl_alphabet_test/A_test.jpg --limit 30000
Saves reports/grafic.png (use the same --seed/--val-frac/--limit as in train_model.py)
"""
from pathlib import Path

import torch

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import numpy as np

from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from transforms import DEFAULT_SOURCE, DEFAULT_MODEL, ROOT, build_loaders, evaluation_transform, get_device, load_trained_model


def find_image(name):
    hits = sorted((ROOT / "sources").rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under sources/")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_SOURCE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--image", default=None, help="default: A_test.jpg found under sources/")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    device = get_device()
    model, classes, size = load_trained_model(args.model, device)
    n = len(classes)

    # ---- validation predictions ----
    _, val_loader, _ = build_loaders(args.data, size, args.batch, args.workers,
                                     args.val_frac, args.seed, args.limit)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    labels = list(range(n))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)       # each row sums to 1 (= recall)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    # ---- single test image ----
    img_path = Path(args.image) if args.image else find_image("A_test.jpg")
    img = Image.open(img_path).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(evaluation_transform(size)(img).unsqueeze(0).to(device))[0], 0)
    top = torch.topk(probs, args.top)
    top_names = [classes[i] for i in top.indices.tolist()]
    top_vals = [v * 100 for v in top.values.tolist()]

    # ---- figure ----
    fig = plt.figure(figsize=(26, 11))
    gs = GridSpec(2, 3, width_ratios=[2.3, 1.1, 1.0], height_ratios=[1.1, 1], figure=fig,
                  wspace=0.28, hspace=0.25)

    # 1) confusion matrix (row-normalised)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels, classes, rotation=90, fontsize=8)
    ax.set_yticks(labels, classes, fontsize=8)
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("True letter")
    ax.set_title("Confusion matrix (share of each true letter)", fontweight="bold")
    for i in labels:
        for j in labels:
            if cm_pct[i, j] >= 0.10:
                ax.text(j, i, f"{cm_pct[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if cm_pct[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="fraction of true class")

    # 2) classification report as a heatmap table
    ax = fig.add_subplot(gs[:, 1])
    table = np.column_stack([p, r, f1])
    im2 = ax.imshow(table, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2], ["precision", "recall", "f1"], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(labels, [f"{c}  ({s})" for c, s in zip(classes, sup)], fontsize=8)
    for i in labels:
        for j in range(3):
            ax.text(j, i, f"{table[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Classification report (support in brackets)\naccuracy {acc * 100:.1f}%  |  "
                 f"macro f1 {f1.mean():.2f}", fontweight="bold", pad=34)

    # 3a) the test image
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(img_path.name, fontweight="bold")

    # 3b) its top predictions
    ax = fig.add_subplot(gs[1, 2])
    ypos = np.arange(len(top_names))[::-1]
    ax.barh(ypos, top_vals, color=["#2a7de1"] + ["#9bbbe8"] * (len(top_names) - 1))
    ax.set_yticks(ypos, top_names, fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_xlabel("confidence (%)")
    for y, v in zip(ypos, top_vals):
        ax.text(v + 1, y, f"{v:.1f}%", va="center")
    ax.set_title("Top predictions", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    out = ROOT / "reports" / "grafic.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()