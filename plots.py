"""Training curves from runs/*/log.csv.   python -m src.plots runs/aug_cw_ls [runs/baseline_noaug ...]"""
import sys, os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

for run in sys.argv[1:]:
    d = pd.read_csv(os.path.join(run, "log.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(d.epoch, d.train_loss, label="train (may include smoothing/weights)"); ax[0].plot(d.epoch, d.val_loss, label="val (plain CE)"); ax[0].set_title("Loss")
    ax[1].plot(d.epoch, d.train_acc, label="train"); ax[1].plot(d.epoch, d.val_acc, label="val"); ax[1].set_title("Accuracy")
    ax[2].plot(d.epoch, d.val_macro_f1, label="val macro-F1"); ax[2].plot(d.epoch, d.lr * 100, label="LR x100"); ax[2].set_title("Macro-F1 / LR")
    for x in ax: x.set_xlabel("epoch"); x.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(run, "training_curves.png"), dpi=200)

if len(sys.argv) > 2:  # comparison of val macro-F1 across runs
    plt.figure(figsize=(6, 4))
    for run in sys.argv[1:]:
        d = pd.read_csv(os.path.join(run, "log.csv")); plt.plot(d.epoch, d.val_macro_f1, label=os.path.basename(run))
    plt.xlabel("epoch"); plt.ylabel("val macro-F1"); plt.legend(); plt.tight_layout(); plt.savefig("runs/compare_val_f1.png", dpi=200)
