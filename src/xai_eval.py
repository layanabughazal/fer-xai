"""Quantitative evaluation of the explanations of one model (Milestone 3).

python -m src.xai_eval --data FER2013 --tag resnet18

Compares three explanation variants on the test set:
  gradcam_b4   Grad-CAM on the last block (the Milestone 2 setting)
  gradcam_b3   Grad-CAM on the block before it (earlier features)
  gradcampp_b4 Grad-CAM++ on block 4
and a random baseline. Outputs (runs/<tag>/xai/):
  deletion_curves.png / .json  predicted-class probability as the top-k% pixels are removed (lower AUC = more faithful)
  band_attention.json          share of map mass in upper / middle / lower face bands, per class and method
  sanity.json                  model-randomisation test (Adebayo et al. 2018): Spearman rank correlation between maps of
                               the trained model and of a model with re-initialised weights (low = maps depend on learning)
  method_comparison.png        the three maps side by side for one correct example per class
"""
import argparse, copy, json, os, warnings
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from .data import get_loaders, CLASSES
from .gradcam import GradCAM
from .utils import device, load_run

METHODS = {"gradcam_b4": ("gradcam", "block4"), "gradcam_b3": ("gradcam", "block3"), "gradcampp_b4": ("gradcam++", "block4")}
BANDS = {"upper": slice(0, 18), "middle": slice(18, 32), "lower": slice(32, 48)}
FRACS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def maps(model, method, layer, X, dev, bs=256):
    cam = GradCAM(model, model.cam_layer(layer), method); C, P = [], []
    for i in range(0, len(X), bs):
        c, p, _ = cam(X[i:i + bs].to(dev).requires_grad_(False)); C.append(c.cpu()); P.append(p.cpu())
    cam.remove()
    return torch.cat(C), torch.cat(P)


@torch.no_grad()
def deletion_curve(model, X, C, P, dev, bs=256):
    """Mean probability of the originally predicted class after replacing the top-f fraction of map pixels with the image mean."""
    out = []
    for f in FRACS:
        k = int(f * 48 * 48); vals = []
        for i in range(0, len(X), bs):
            x, c, p = X[i:i + bs].to(dev), C[i:i + bs].to(dev), P[i:i + bs].to(dev)
            if k > 0:
                flat = c.flatten(1); m = torch.zeros_like(flat).scatter_(1, flat.topk(k, 1).indices, 1).view_as(c)[:, None].bool()
                x = torch.where(m, x.mean((1, 2, 3), keepdim=True).expand_as(x), x)
            vals.append(model(x).softmax(1).gather(1, p[:, None])[:, 0].cpu())
        out.append(float(torch.cat(vals).mean()))
    return out


_trapz = getattr(np, "trapezoid", None) or np.trapz


def auc(ys):
    return float(_trapz(ys, FRACS) / (FRACS[-1] - FRACS[0]))


def band_shares(C, Y, P):
    ok = Y == P; res = {}
    for c in range(7):
        sel = ok & (Y == c)
        if sel.sum() == 0: continue
        cm = C[sel]; tot = cm.sum((1, 2)) + 1e-8
        res[CLASSES[c]] = {b: float((cm[:, s].sum((1, 2)) / tot).mean()) for b, s in BANDS.items()}
    return res


def randomized(model, seed=0):
    torch.manual_seed(seed); m = copy.deepcopy(model)
    for mod in m.modules():
        if hasattr(mod, "reset_parameters"): mod.reset_parameters()
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013"); ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sanity", type=int, default=500)
    a = ap.parse_args(); dev = device()
    out = os.path.join("runs", a.tag, "xai"); os.makedirs(out, exist_ok=True)
    _, _, te, _ = get_loaders(a.data, augment=False)
    X = torch.cat([x for x, _ in te]); Y = torch.cat([y for _, y in te])
    model, _ = load_run(a.tag, dev)

    allmaps, curves, bands = {}, {}, {}
    for name, (method, layer) in METHODS.items():
        C, P = maps(model, method, layer, X, dev); allmaps[name] = C
        curves[name] = deletion_curve(model, X, C, P, dev); bands[name] = band_shares(C, Y, P)
        print(name, "deletion AUC", round(auc(curves[name]), 4))
    g = torch.Generator().manual_seed(0)
    curves["random"] = deletion_curve(model, X, torch.rand(X.shape[0], 48, 48, generator=g), P, dev)
    summary = {n: {"curve": c, "auc": auc(c)} for n, c in curves.items()}
    summary["fractions"] = FRACS
    json.dump(summary, open(os.path.join(out, "deletion_curves.json"), "w"), indent=2)
    json.dump(bands, open(os.path.join(out, "band_attention.json"), "w"), indent=2)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for n, c in curves.items():
        ax.plot(FRACS, c, "o-" if n != "random" else "k--", label=f"{n} (AUC {auc(c):.3f})")
    ax.set_xlabel("fraction of pixels removed (highest-ranked first)"); ax.set_ylabel("p(predicted class)")
    ax.set_title("Deletion curves on the test set"); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(out, "deletion_curves.png"), dpi=200); plt.close(fig)

    # sanity check: maps of the trained vs randomised model on n random test images (all classes mixed)
    warnings.filterwarnings("ignore")  # constant maps -> spearman NaN, counted as 0
    n = min(a.n_sanity, len(X)); rnd = randomized(model); san = {}
    sub = torch.from_numpy(np.random.RandomState(0).choice(len(X), n, replace=False))
    for name, (method, layer) in METHODS.items():
        Cr, _ = maps(rnd, method, layer, X[sub], dev)
        Ct = allmaps[name][sub]
        rho = [spearmanr(Ct[i].flatten(), Cr[i].flatten()).correlation for i in range(n)]
        rho = np.nan_to_num(np.array(rho))
        san[name] = {"mean_spearman_trained_vs_random": float(rho.mean()), "n": n}
    json.dump(san, open(os.path.join(out, "sanity.json"), "w"), indent=2); print("sanity", san)

    # side-by-side comparison, one correctly classified example per class
    _, P = maps(model, "gradcam", "block4", X, dev); ok = (P == Y)
    idx = [int(torch.where((ok if (ok & (Y == c)).any() else torch.ones_like(ok)) & (Y == c))[0][0]) for c in range(7)]  # fall back to a wrong one
    rows = ["image"] + list(METHODS)
    fig, ax = plt.subplots(len(rows), 7, figsize=(9, 1.45 * len(rows)))
    for j, i in enumerate(idx):
        for r, name in enumerate(rows):
            a_ = ax[r, j]; a_.imshow(X[i, 0], cmap="gray"); a_.axis("off")
            if name != "image": a_.imshow(allmaps[name][i], cmap="jet", alpha=.45)
            if r == 0: a_.set_title(CLASSES[Y[i]], fontsize=8)
    for r, name in enumerate(rows):
        ax[r, 0].text(-3, 24, name, fontsize=7, rotation=90, va="center", ha="right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "method_comparison.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
