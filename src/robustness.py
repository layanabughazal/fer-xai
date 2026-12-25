"""Robustness tests on the test set, no training involved (Milestone 3).

python -m src.robustness --data FER2013 --tags resnet18 aug_cw_ls baseline_noaug --band-tags resnet18 aug_cw_ls

1) Photometric / quality shifts: brightness, contrast, Gaussian blur, Gaussian noise at several strengths
   -> runs/robustness.json, runs/robustness.png  (macro-F1 vs strength, one line per model)
2) Band occlusion (causal check of the Grad-CAM band analysis): fill the upper / middle / lower face band with
   the image mean and measure the change in per-class recall -> runs/<band-tag>/xai/band_occlusion.json/.png (each band tag)
"""
import argparse, json, os
import numpy as np
import torch
import torchvision.transforms.functional as TF
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score

from .data import get_loaders, CLASSES
from .utils import device, load_run

SHIFTS = {
    "brightness": ([-0.3, -0.15, 0.0, 0.15, 0.3], lambda x, v: (x + v).clamp(0, 1)),
    "contrast":   ([0.4, 0.6, 0.8, 1.0, 1.3], lambda x, v: ((x - x.mean((1, 2, 3), keepdim=True)) * v + x.mean((1, 2, 3), keepdim=True)).clamp(0, 1)),
    "blur_sigma": ([0.0, 0.5, 1.0, 1.5, 2.0], lambda x, v: x if v == 0 else TF.gaussian_blur(x, kernel_size=7, sigma=v)),
    "noise_std":  ([0.0, 0.03, 0.06, 0.1, 0.15], lambda x, v: (x + v * torch.randn_like(x)).clamp(0, 1)),
}
BANDS = {"upper": slice(0, 18), "middle": slice(18, 32), "lower": slice(32, 48)}


@torch.no_grad()
def predict_all(model, X, dev, fn=None, bs=512):
    P = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(dev); x = fn(x) if fn else x
        P.append(model(x).argmax(1).cpu())
    return torch.cat(P).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013"); ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--band-tags", nargs="+", required=True)
    a = ap.parse_args(); dev = device(); torch.manual_seed(0)
    _, _, te, _ = get_loaders(a.data, augment=False)
    X = torch.cat([x for x, _ in te]); Y = torch.cat([y for _, y in te]).numpy()

    res = {}
    for tag in a.tags:
        model, _ = load_run(tag, dev); res[tag] = {}
        for name, (levels, fn) in SHIFTS.items():
            res[tag][name] = []
            for v in levels:
                p = predict_all(model, X, dev, lambda x: fn(x, v))
                res[tag][name].append({"level": v, "acc": float((p == Y).mean()), "macro_f1": float(f1_score(Y, p, average="macro"))})
        print(tag, {k: [round(r["macro_f1"], 3) for r in v] for k, v in res[tag].items()})
    json.dump(res, open("runs/robustness.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 4, figsize=(12, 2.9))
    for k, name in enumerate(SHIFTS):
        for tag in a.tags:
            r = res[tag][name]; ax[k].plot([d["level"] for d in r], [d["macro_f1"] for d in r], "o-", label=tag)
        ax[k].set_title(name); ax[k].set_xlabel("strength"); ax[k].set_ylim(0, None)
    ax[0].set_ylabel("test macro-F1"); ax[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig("runs/robustness.png", dpi=200); plt.close(fig)

    # band occlusion (causal check) for each requested model
    for tag in a.band_tags:
        model, _ = load_run(tag, dev); base = predict_all(model, X, dev)
        rec0 = recall_score(Y, base, labels=range(7), average=None, zero_division=0)
        occ = {"clean_recall": dict(zip(CLASSES, map(float, rec0)))}
        mat = []
        for b, s in BANDS.items():
            def fn(x, s=s):
                x = x.clone(); x[:, :, s, :] = x.mean((1, 2, 3), keepdim=True).expand(-1, -1, s.stop - s.start, 48); return x
            rec = recall_score(Y, predict_all(model, X, dev, fn), labels=range(7), average=None, zero_division=0)
            occ[b] = dict(zip(CLASSES, map(float, rec - rec0))); mat.append(rec - rec0)
        out = os.path.join("runs", tag, "xai"); os.makedirs(out, exist_ok=True)
        json.dump(occ, open(os.path.join(out, "band_occlusion.json"), "w"), indent=2)
        mat = np.array(mat); lim = max(abs(mat).max(), 1e-3)
        fig, ax = plt.subplots(figsize=(6.4, 2.4)); im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim)
        ax.set_xticks(range(7), CLASSES, rotation=30, ha="right"); ax.set_yticks(range(3), [f"{b} masked" for b in BANDS])
        for i in range(3):
            for j in range(7): ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=7)
        ax.set_title("Change in per-class recall when a face band is masked"); fig.colorbar(im)
        fig.tight_layout(); fig.savefig(os.path.join(out, "band_occlusion.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
