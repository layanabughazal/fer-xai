"""Final test evaluation of one or more runs (Milestone 3).

python -m src.final_eval --data FER2013 --tags aug_cw_ls resnet18 --plots aug_cw_ls resnet18

For every tag (writes runs/<tag>/final_metrics.json):
  * test accuracy / macro-F1 / per-class P,R,F1, with and without flip test-time augmentation (TTA)
  * calibration: NLL and ECE before and after temperature scaling (T is fitted on VALIDATION only)
For the --plots tag (writes runs/<tag>/final/):
  * reliability diagram, confidence histogram (correct vs wrong), confusion matrix,
    top confused pairs, and a grid of the most confident errors.
The test set is only used for reporting; T and every other choice come from validation.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .data import get_loaders, CLASSES
from .utils import device, load_run, logits_of


def fit_temperature(logits, y):
    """One scalar T minimising validation NLL (Guo et al. 2017).
    A fine grid search over T is used instead of an optimiser: it always gives a finite answer."""
    logits = logits.float()
    grid = torch.logspace(-1.5, 1.5, 301)  # T from about 0.03 to 32
    nll = torch.stack([F.cross_entropy(logits / t, y) for t in grid])
    return float(grid[int(torch.nan_to_num(nll, nan=float("inf")).argmin())])


def ece(probs, y, bins=15):
    conf, pred = probs.max(1); acc = (pred == y).float(); e = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return e


def metrics(logits, y, T=1.0):
    p = (logits / T).softmax(1); pred = p.argmax(1)
    yn, pn = y.numpy(), pred.numpy()
    return {"acc": float((pn == yn).mean()), "macro_f1": float(f1_score(yn, pn, average="macro")),
            "nll": float(F.cross_entropy(logits / T, y)), "ece": ece(p, y),
            "per_class": classification_report(yn, pn, target_names=CLASSES, output_dict=True, zero_division=0)}


def reliability(ax, probs, y, label, bins=10):
    conf, pred = probs.max(1); acc = (pred == y).float()
    edges = np.linspace(0, 1, bins + 1); xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            xs.append(conf[m].mean().item()); ys.append(acc[m].mean().item())
    ax.plot(xs, ys, "o-", label=label)


def plots(tag, val_logits, yv, test_logits, yt, T, X, out):
    os.makedirs(out, exist_ok=True)
    p0, p1 = test_logits.softmax(1), (test_logits / T).softmax(1)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    reliability(ax[0], p0, yt, f"raw (ECE {ece(p0, yt):.3f})"); reliability(ax[0], p1, yt, f"T={T:.2f} (ECE {ece(p1, yt):.3f})")
    ax[0].set_xlabel("confidence"); ax[0].set_ylabel("accuracy"); ax[0].set_title("Reliability (test)"); ax[0].legend(fontsize=7)
    conf, pred = p1.max(1); ok = pred == yt
    ax[1].hist(conf[ok].numpy(), bins=20, alpha=.6, label="correct", density=True)
    ax[1].hist(conf[~ok].numpy(), bins=20, alpha=.6, label="wrong", density=True)
    ax[1].set_xlabel("calibrated confidence"); ax[1].set_title("Confidence: correct vs wrong"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "calibration.png"), dpi=200); plt.close(fig)

    cm = confusion_matrix(yt.numpy(), pred.numpy(), labels=range(7)); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(7), CLASSES)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black", fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test confusion matrix ({tag})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=200); plt.close(fig)

    pairs = sorted(((cmn[i, j], CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(7) for j in range(7) if i != j), reverse=True)[:6]
    json.dump([{"true": a, "pred": b, "rate": float(r), "count": c} for r, a, b, c in pairs],
              open(os.path.join(out, "top_confusions.json"), "w"), indent=2)

    wrong = torch.where(~ok)[0]; order = wrong[conf[wrong].argsort(descending=True)][:14]
    fig, ax = plt.subplots(2, 7, figsize=(10, 4.2))
    for a, i in zip(ax.flat, order.tolist()):
        a.imshow(X[i, 0], cmap="gray"); a.axis("off")
        a.set_title(f"T:{CLASSES[yt[i]][:3]} P:{CLASSES[pred[i]][:3]}\n{conf[i]:.2f}", fontsize=7)
    for a in ax.flat[len(order):]: a.axis("off")
    fig.suptitle("Most confident test errors (label noise or real failure?)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "confident_errors.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013"); ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--plots", nargs="*", default=[], help="tags to draw calibration / error figures for")
    a = ap.parse_args(); dev = device()
    _, va, te, _ = get_loaders(a.data, augment=False)
    X = torch.cat([x for x, _ in te])
    for tag in a.tags:
        model, _ = load_run(tag, dev)
        lv, yv = logits_of(model, va, dev); lt, yt = logits_of(model, te, dev)
        ltt, _ = logits_of(model, te, dev, tta=True); lvt, _ = logits_of(model, va, dev, tta=True)
        T = fit_temperature(lv, yv)
        res = {"tag": tag, "temperature": T,
               "val": {k: v for k, v in metrics(lv, yv).items() if k != "per_class"},
               "val_tta": {k: v for k, v in metrics(lvt, yv).items() if k != "per_class"},
               "test": metrics(lt, yt), "test_tta": metrics(ltt, yt), "test_calibrated": metrics(lt, yt, T)}
        json.dump(res, open(os.path.join("runs", tag, "final_metrics.json"), "w"), indent=2)
        print(f"{tag}: test acc {res['test']['acc']:.4f} f1 {res['test']['macro_f1']:.4f} | TTA f1 {res['test_tta']['macro_f1']:.4f}"
              f" | ECE {res['test']['ece']:.3f} -> {res['test_calibrated']['ece']:.3f} (T={T:.2f})")
        if tag in a.plots:
            plots(tag, lv, yv, lt, yt, T, X, os.path.join("runs", tag, "final"))


if __name__ == "__main__":
    main()
