"""Training pipeline.  Example:
python -m src.train --data FER2013 --tag aug_cw_ls --augment --class-weights --label-smoothing 0.1
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn

from .data import get_loaders, CLASSES
from .model import build_model
from .utils import set_seed, device, predict, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="FER2013")
    ap.add_argument("--tag", required=True, help="run name -> runs/<tag>/")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--class-weights", action="store_true", help="inverse-sqrt-frequency weights in the loss")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=10, help="early stopping on val macro-F1")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet18"], help="resnet18 = ImageNet-pretrained comparison")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed); dev = device()
    out = os.path.join("runs", a.tag); os.makedirs(out, exist_ok=True)

    tr, va, te, ytr = get_loaders(a.data, a.batch_size, a.augment, a.seed, a.workers)
    model = build_model(a.model, pretrained=not a.no_pretrained).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = dict(vars(a)); cfg["pretrained_loaded"] = bool(getattr(model, "pretrained_loaded", False)); cfg["n_params"] = n_params
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    print(f"device={dev} params={n_params:,} train={len(tr.dataset)} val={len(va.dataset)}")

    w = None
    if a.class_weights:
        counts = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
        w = (counts.sum() / (len(CLASSES) * counts)) ** 0.5
        w = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
        print("class weights:", dict(zip(CLASSES, w.cpu().numpy().round(2))))
    crit_train = nn.CrossEntropyLoss(weight=w, label_smoothing=a.label_smoothing)
    crit_eval = nn.CrossEntropyLoss()  # plain CE so val loss is comparable across runs

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(tr))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    log_path = os.path.join(out, "log.csv")
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "seconds"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best_f1, best, bad = -1.0, {}, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); model.train(); tl, tc, n = 0.0, 0, 0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                logits = model(x); loss = crit_train(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); n += len(y)
        yv, pv, vl = predict(model, va, dev, crit_eval); s = summarize(yv, pv)
        row = [ep, opt.param_groups[0]["lr"], tl / n, tc / n, vl, s["acc"], s["macro_f1"], time.time() - t0]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"ep {ep:02d} | train {tl/n:.3f}/{tc/n:.3f} | val {vl:.3f}/{s['acc']:.3f} f1 {s['macro_f1']:.3f}")
        if s["macro_f1"] > best_f1:
            best_f1, bad = s["macro_f1"], 0
            best = {"best_epoch": ep, "val_acc": s["acc"], "val_macro_f1": s["macro_f1"], "train_acc": tc / n,
                    "val_loss": vl}
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
    print(f"best val macro-F1 = {best_f1:.4f} at epoch {best['best_epoch']}")
    summary = {"tag": a.tag, "epochs_run": ep, "params": n_params, "train_size": len(tr.dataset),
               "val_size": len(va.dataset), **best,
               "class_weights": None if w is None else dict(zip(CLASSES, w.cpu().numpy().round(3).tolist()))}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
