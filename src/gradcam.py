"""Grad-CAM explanations + quantitative checks.
python -m src.gradcam --data FER2013 --tag aug_cw_ls
Outputs (runs/<tag>/gradcam/):
  examples_correct.png, examples_wrong.png   qualitative grids
  region_attention.csv/.png                  share of Grad-CAM mass per face band
  deletion_test.json                         faithfulness: remove top Grad-CAM pixels vs random pixels
  sanity_check.json                          model-randomisation sanity check (Adebayo et al., 2018)
  errors.json                                confidence and border attention: correct vs wrong
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import get_loaders, CLASSES
from .model import build_model
from .utils import device, set_seed, load_run


class GradCAM:
    """Grad-CAM (Selvaraju et al. 2017); with method="gradcam++" Grad-CAM++ (Chattopadhay et al. 2018).
    A forward hook stores the activations A^k, a tensor hook stores their gradients dy^c/dA^k."""

    def __init__(self, model, layer, method="gradcam"):
        self.model, self.method, self.acts, self.grads = model, method, None, None
        self.handle = layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o
        if o.requires_grad:  # skipped under torch.no_grad() (deletion test)
            o.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self.handle.remove()

    def __call__(self, x, target=None):
        """x: (B,1,48,48). Returns cam (B,48,48) in [0,1], predicted class, probabilities."""
        self.model.eval(); self.model.zero_grad()
        logits = self.model(x); probs = logits.softmax(1)
        pred = logits.argmax(1)
        idx = pred if target is None else target
        logits.gather(1, idx[:, None]).sum().backward()
        g, A = self.grads, self.acts
        if self.method == "gradcam++":
            g2, g3 = g ** 2, g ** 3
            denom = 2 * g2 + A.sum((2, 3), keepdim=True) * g3
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
        else:
            w = g.mean((2, 3), keepdim=True)                         # alpha_k: channel importance
        cam = F.relu((w * A).sum(1, keepdim=True))                    # weighted sum, keep positive evidence
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mx = cam.amax((1, 2), keepdim=True); cam = cam / (mx + 1e-8)  # scale each map to [0, 1]
        return cam.detach(), pred.detach(), probs.detach()


def collect(cam, loader, dev):
    X, Y, C, P, PR = [], [], [], [], []
    for x, y in loader:
        x = x.to(dev); c, p, pr = cam(x)
        X.append(x.cpu()); Y.append(y); C.append(c.cpu()); P.append(p.cpu()); PR.append(pr.cpu())
    return [torch.cat(t) for t in (X, Y, C, P, PR)]


def grid(X, Y, C, P, PR, idxs, title, path):
    n = len(idxs); fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 3.6), squeeze=False)
    for k, i in enumerate(idxs):
        img = X[i, 0].numpy()
        ax[0, k].imshow(img, cmap="gray"); ax[0, k].axis("off")
        ax[0, k].set_title(f"T:{CLASSES[Y[i]][:3]}\nP:{CLASSES[P[i]][:3]} {PR[i, P[i]]:.2f}", fontsize=7)
        ax[1, k].imshow(img, cmap="gray"); ax[1, k].imshow(C[i].numpy(), cmap="jet", alpha=0.45); ax[1, k].axis("off")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_regions(df, path):
    ax = df.set_index("class").drop(columns="n").plot(kind="bar", stacked=True, figsize=(7, 4.2), colormap="viridis")
    ax.set_ylabel("share of Grad-CAM mass"); ax.set_xlabel(""); ax.set_ylim(0, 1)
    ax.set_title("Attention by face region (correct test predictions)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, frameon=False)
    plt.xticks(rotation=30); plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()


def spearman_rows(a, b):
    """Spearman rank correlation between matching rows of a and b (N, D); ties get average ranks.
    NaN where a map is constant (e.g. an all-zero map from the random model)."""
    from scipy.stats import rankdata
    a, b = a.numpy(), b.numpy()
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1))
    r[(a.std(1) == 0) | (b.std(1) == 0)] = np.nan
    return torch.from_numpy(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013"); ap.add_argument("--tag", required=True)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--mask-fracs", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--sanity-n", type=int, default=1000, help="test images used for the randomisation check")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); dev = device(); set_seed(a.seed)
    out = os.path.join("runs", a.tag, "gradcam"); os.makedirs(out, exist_ok=True)
    _, _, te, _ = get_loaders(a.data, augment=False, seed=a.seed)
    model, cfg = load_run(a.tag, dev)
    cam = GradCAM(model, model.gradcam_layer)
    X, Y, C, P, PR = collect(cam, te, dev)
    ok = (Y == P)

    # 1) qualitative grids: correctly classified and misclassified, per true class
    rng = np.random.RandomState(a.seed)
    for name, mask in [("correct", ok), ("wrong", ~ok)]:
        idxs = []
        for c in range(7):
            pool = np.where((Y == c).numpy() & mask.numpy())[0]
            idxs += list(rng.choice(pool, min(a.per_class, len(pool)), replace=False))
        grid(X, Y, C, P, PR, idxs, f"Grad-CAM: {name} predictions (T=true, P=pred+confidence)",
             os.path.join(out, f"examples_{name}.png"))

    # 2) where does the model look? share of CAM mass in upper / middle / lower face bands (heuristic)
    bands = {"upper (brows/eyes)": slice(0, 18), "middle (nose/cheeks)": slice(18, 32), "lower (mouth/chin)": slice(32, 48)}
    rows = []
    for c in range(7):
        sel = (Y == c) & ok
        if sel.sum() == 0: continue
        cm = C[sel]; tot = cm.sum((1, 2)) + 1e-8
        rows.append({"class": CLASSES[c], "n": int(sel.sum()),
                     **{b: float((cm[:, s].sum((1, 2)) / tot).mean()) for b, s in bands.items()}})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "region_attention.csv"), index=False)
    plot_regions(df, os.path.join(out, "region_attention.png"))

    # 2b) errors: is the model less confident when wrong, and does it look at the border (hair/background) more?
    frame = torch.ones(48, 48, dtype=torch.bool); frame[6:42, 6:42] = False   # outer 6-pixel frame of the image
    conf = PR.gather(1, P[:, None])[:, 0]
    border = (C * frame).sum((1, 2)) / (C.sum((1, 2)) + 1e-8)
    err = {"n_correct": int(ok.sum()), "n_wrong": int((~ok).sum()),
           "mean_conf_correct": float(conf[ok].mean()), "mean_conf_wrong": float(conf[~ok].mean()),
           "share_wrong_below_0.5_conf": float((conf[~ok] < 0.5).float().mean()),
           "border_share_correct": float(border[ok].mean()), "border_share_wrong": float(border[~ok].mean()),
           "border_area_share": float(frame.float().mean())}
    json.dump(err, open(os.path.join(out, "errors.json"), "w"), indent=2); print("errors:", err)

    # 3) deletion test: mask the top-k% CAM pixels vs. the same number of random pixels.
    #    If the explanation is faithful, removing CAM pixels should drop confidence more than random removal.
    g = torch.Generator().manual_seed(a.seed)  # fixed random masks -> reproducible
    res = {}
    model.eval()
    for frac in a.mask_fracs:
        k = int(frac * 48 * 48); drop_cam, drop_rand = [], []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                x = X[i:i + 256].to(dev); c = C[i:i + 256].to(dev); p = P[i:i + 256].to(dev)
                base = model(x).softmax(1).gather(1, p[:, None])[:, 0]
                flat = c.flatten(1)
                m_cam = torch.zeros_like(flat).scatter_(1, flat.topk(k, dim=1).indices, 1).view_as(c)[:, None].bool()
                rnd = torch.rand(flat.shape, generator=g).to(dev)
                m_rand = torch.zeros_like(flat).scatter_(1, rnd.topk(k, dim=1).indices, 1).view_as(c)[:, None].bool()
                fill = x.mean((1, 2, 3), keepdim=True).expand_as(x)
                for m, store in [(m_cam, drop_cam), (m_rand, drop_rand)]:
                    after = model(torch.where(m, fill, x)).softmax(1).gather(1, p[:, None])[:, 0]
                    store.append((base - after).cpu())
        dc, dr = torch.cat(drop_cam), torch.cat(drop_rand)
        res[f"{frac:.1f}"] = {"mean_conf_drop_gradcam": float(dc.mean()), "mean_conf_drop_random": float(dr.mean()),
                              "frac_images_gradcam_drops_more": float((dc > dr).float().mean())}
    json.dump(res, open(os.path.join(out, "deletion_test.json"), "w"), indent=2); print("deletion:", res)

    # 4) sanity check (model randomisation): Grad-CAM from an untrained network with the same architecture,
    #    explaining the same classes. If maps from the trained and random model look alike, the method is
    #    showing image structure (edges) rather than what the model learned. Low rank correlation = pass.
    n = min(a.sanity_n, len(X))
    sub = torch.from_numpy(np.random.RandomState(a.seed).choice(len(X), n, replace=False))  # random mix of classes
    Xs, Ps, Cs = X[sub], P[sub], C[sub]
    rand_model = build_model(cfg.get("model", "cnn"), pretrained=False).to(dev)  # fresh random weights (seeded above)
    rcam = GradCAM(rand_model, rand_model.gradcam_layer)
    Cr = []
    for i in range(0, n, 128):
        c, _, _ = rcam(Xs[i:i + 128].to(dev), target=Ps[i:i + 128].to(dev)); Cr.append(c.cpu())
    Cr = torch.cat(Cr)
    r = spearman_rows(Cs.flatten(1), Cr.flatten(1))
    valid = ~torch.isnan(r)
    san = {"images": n, "valid_pairs": int(valid.sum()),
           "mean_spearman_trained_vs_random": float(r[valid].mean()) if valid.any() else None,
           "median_spearman_trained_vs_random": float(r[valid].median()) if valid.any() else None}
    json.dump(san, open(os.path.join(out, "sanity_check.json"), "w"), indent=2); print("sanity:", san)

    fig, ax = plt.subplots(2, 6, figsize=(9.6, 3.6))
    for k in range(6):
        ax[0, k].imshow(Xs[k, 0], cmap="gray"); ax[0, k].imshow(Cs[k], cmap="jet", alpha=0.45); ax[0, k].axis("off")
        ax[1, k].imshow(Xs[k, 0], cmap="gray"); ax[1, k].imshow(Cr[k], cmap="jet", alpha=0.45); ax[1, k].axis("off")
    ax[0, 0].set_title("trained model", fontsize=8, loc="left"); ax[1, 0].set_title("random weights", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "sanity_check.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
