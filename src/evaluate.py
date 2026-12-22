"""
Class report + confusion matrix
Run command: python3 src/evaluate.py   (the same args --seed/--val-frac/--limit as train_model.py)
"""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from transforms import DEFAULT_SOURCE, DEFAULT_MODEL, ROOT, build_loaders, get_device, load_trained_model


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--data", default=str(DEFAULT_SOURCE))
    argument_parser.add_argument("--model", default=str(DEFAULT_MODEL))
    argument_parser.add_argument("--batch", type=int, default=64)
    argument_parser.add_argument("--workers", type=int, default=4)
    argument_parser.add_argument("--val-frac", type=float, default=0.1)
    argument_parser.add_argument("--seed", type=int, default=42)
    argument_parser.add_argument("--limit", type=int, default=0)
    args = argument_parser.parse_args()

    device = get_device()
    model, classes, img_size = load_trained_model(args.model, device)
    _, val_loader, _ = build_loaders(args.data, img_size, args.batch, args.workers,
                                     args.val_frac, args.seed, args.limit)

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                   target_names=classes, digits=3, zero_division=0)
    print(report)
    (ROOT / "reports" / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(12, 12))
    # https://devblogs.dewiride.com/blog/how-to-plot-a-confusion-matrix-in-scikit-learn
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    print("saved reports/classification_report.txt and reports/confusion_matrix.png")


if __name__ == "__main__":
    main() 