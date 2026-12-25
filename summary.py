"""Collect every run, group seeds, and pick the final model ON VALIDATION ONLY (Milestone 3).

python -m src.summary            -> runs/final_summary.json and runs/final_tag.txt
Seed repeats are named <config>_s<seed> (e.g. aug_cw_ls_s43); the seed-42 run keeps the plain name.
"""
import glob, json, os, re
import numpy as np
import pandas as pd


def group_of(tag):
    return re.sub(r"_s\d+$", "", tag)


def main():
    runs = {}
    for d in sorted(glob.glob("runs/*/log.csv")):
        tag = os.path.basename(os.path.dirname(d)); log = pd.read_csv(d)
        b = log.loc[log.val_macro_f1.idxmax()]
        cfg = json.load(open(os.path.join("runs", tag, "config.json")))
        r = {"group": group_of(tag), "seed": cfg.get("seed"), "model": cfg.get("model", "cnn"),
             "pretrained_loaded": cfg.get("pretrained_loaded"), "n_params": cfg.get("n_params"),
             "epochs_run": int(log.epoch.max()), "best_epoch": int(b.epoch),
             "val_acc": float(b.val_acc), "val_macro_f1": float(b.val_macro_f1),
             "train_acc_at_best": float(b.train_acc), "minutes": float(log.seconds.sum() / 60)}
        fm = os.path.join("runs", tag, "final_metrics.json")
        if os.path.exists(fm):
            m = json.load(open(fm))
            r.update(test_acc=m["test"]["acc"], test_macro_f1=m["test"]["macro_f1"],
                     test_tta_macro_f1=m["test_tta"]["macro_f1"], test_tta_acc=m["test_tta"]["acc"],
                     val_tta_macro_f1=m["val_tta"]["macro_f1"],
                     ece_raw=m["test"]["ece"], ece_cal=m["test_calibrated"]["ece"], temperature=m["temperature"])
        runs[tag] = r
    if not runs:
        raise SystemExit("no runs found")

    groups = {}
    for tag, r in runs.items():
        groups.setdefault(r["group"], []).append(r)
    agg = {}
    for g, rs in groups.items():
        agg[g] = {"n_seeds": len(rs)}
        for k in ["val_macro_f1", "val_acc", "test_acc", "test_macro_f1", "test_tta_macro_f1"]:
            v = [r[k] for r in rs if k in r]
            if v: agg[g][k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}

    # final model: our compact CNN, as in Milestone 2. Among the CNN set-ups trained with seed 42, the one with the
    # highest VALIDATION macro-F1 (the test set plays no part). Seed repeats only measure variation, and the
    # pretrained ResNet-18 is a comparison, so neither is a candidate.
    cands = [t for t, r in runs.items() if r["model"] == "cnn" and r["group"] == t]
    final = max(cands, key=lambda t: runs[t]["val_macro_f1"])
    use_tta = "val_tta_macro_f1" in runs[final] and runs[final]["val_tta_macro_f1"] > runs[final]["val_macro_f1"]
    json.dump({"runs": runs, "groups": agg, "final_tag": final, "final_uses_tta": use_tta},
              open("runs/final_summary.json", "w"), indent=2)
    open("runs/final_tag.txt", "w").write(final)
    print("final model (compact CNN, by val macro-F1):", final, "| TTA chosen on val:", use_tta)


if __name__ == "__main__":
    main()
