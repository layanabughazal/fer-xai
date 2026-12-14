"""Evaluate best checkpoint on the held-out test folder.
python -m src.evaluate --data FER2013 --tag aug_weighted
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from .data import get_loaders, CLASSES
from .model import EmotionCNN
from .utils import device, predict, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013"); ap.add_argument("--tag", required=True)
    a = ap.parse_args(); dev = device(); out = os.path.join("runs", a.tag)
    _, _, te, _ = get_loaders(a.data, augment=False)
    model = EmotionCNN().to(dev); model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
    y, p, _ = predict(model, te, dev)
    s = summarize(y, p); print(s)
    rep = classification_report(y, p, target_names=CLASSES, digits=3, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, p, labels=list(range(7)))
    json.dump({"overall": s, "per_class": rep, "confusion_matrix": cm.tolist()},
              open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    open(os.path.join(out, "classification_report.txt"), "w").write(
        classification_report(y, p, target_names=CLASSES, digits=3, zero_division=0))
    print(open(os.path.join(out, "classification_report.txt")).read())

    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(7), CLASSES)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Test confusion matrix (row-normalised)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
