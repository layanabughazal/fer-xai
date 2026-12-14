"""Collect every number the interim report needs from runs/ and write
   runs/results.json (values for scripts/build_report.py) and a readable markdown summary (stdout).
   python -m src.results > runs/results.md

All analysis sentences are generated from the measured numbers with fixed rules, so the
report never states something the runs did not show (e.g. "reduced" only if the value went down).
"""
import json, os
import numpy as np
import pandas as pd

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]  # same order as data.py (no torch import needed)

TAGS = ["baseline_noaug", "aug", "aug_cw", "aug_cw_ls"]
NICE = {c: c.capitalize() for c in CLASSES}
R = "runs"


def load(*p):
    with open(os.path.join(R, *p)) as f:
        return json.load(f)


def pct(x):
    return f"{100 * x:.1f}"


def f3(x):
    return f"{x:.3f}"


def change(a, b):
    """a, b are numbers -> 'rose from 0.512 to 0.540' / 'fell from ...' / 'stayed at ...' (3 decimals)."""
    if f3(a) == f3(b):
        return f"stayed at {f3(a)}"
    return f"{'rose' if b > a else 'fell'} from {f3(a)} to {f3(b)}"


def main():
    S = {t: load(t, "summary.json") for t in TAGS}
    T = {t: load(t, "test_metrics.json") for t in TAGS}
    best = open(os.path.join(R, "best_run.txt")).read().strip()
    data = load("data_stats.json")
    dele = load(best, "gradcam", "deletion_test.json")
    san = load(best, "gradcam", "sanity_check.json")
    err = load(best, "gradcam", "errors.json")
    reg = pd.read_csv(os.path.join(R, best, "gradcam", "region_attention.csv"))
    v = {"BEST_RUN": best}

    # ---------------- ablation table ----------------
    for t in TAGS:
        k = t.upper()
        v[f"{k}_VAL_ACC"] = pct(S[t]["val_acc"]); v[f"{k}_VAL_F1"] = f3(S[t]["val_macro_f1"])
        v[f"{k}_TEST_ACC"] = pct(T[t]["overall"]["acc"]); v[f"{k}_TEST_F1"] = f3(T[t]["overall"]["macro_f1"])
        v[f"{k}_EPOCHS"] = f"{S[t]['best_epoch']} / {S[t]['epochs_run']}"
        v[f"{k}_GAP"] = pct(S[t]["train_acc"] - S[t]["val_acc"])

    # ---------------- per-class table (best run) + baseline recall ----------------
    pcb, pc0 = T[best]["per_class"], T["baseline_noaug"]["per_class"]
    for c in CLASSES:
        k = c.upper()
        v[f"PC_{k}_P"] = f3(pcb[c]["precision"]); v[f"PC_{k}_R"] = f3(pcb[c]["recall"])
        v[f"PC_{k}_F1"] = f3(pcb[c]["f1-score"]); v[f"PC_{k}_R0"] = f3(pc0[c]["recall"])

    # ---------------- Grad-CAM numbers ----------------
    for fr, d in dele.items():
        k = fr.replace(".", "")
        v[f"DEL_{k}_CAM"] = f3(d["mean_conf_drop_gradcam"]); v[f"DEL_{k}_RND"] = f3(d["mean_conf_drop_random"])
        v[f"DEL_{k}_SHARE"] = pct(d["frac_images_gradcam_drops_more"]) + "%"
    v["SANITY_MEAN"] = "n/a" if san["mean_spearman_trained_vs_random"] is None else f3(san["mean_spearman_trained_vs_random"])
    v["SANITY_MEDIAN"] = "n/a" if san["median_spearman_trained_vs_random"] is None else f3(san["median_spearman_trained_vs_random"])
    v["SANITY_N"] = str(san["valid_pairs"])

    # ---------------- analysis sentences (rule-based, from the numbers) ----------------
    b0, a1, cw, ls = (S[t] for t in TAGS)
    g0, g1 = b0["train_acc"] - b0["val_acc"], a1["train_acc"] - a1["val_acc"]
    gap1 = (f"With augmentation the gap was {pct(g1)} points" if g1 >= 0 else
            f"With augmentation, training accuracy was slightly below validation accuracy ({pct(g1)} points)")
    v["AN_AUG"] = (
        f"Without augmentation, training accuracy at the selected epoch was {pct(b0['train_acc'])}% against "
        f"{pct(b0['val_acc'])}% on validation, a gap of {pct(g0)} points. {gap1}; training accuracy is measured on "
        f"augmented images with dropout active, which are harder than the clean validation images. "
        f"Validation macro-F1 {change(b0['val_macro_f1'], a1['val_macro_f1'])}. "
        + (("Augmentation therefore reduced overfitting and improved validation macro-F1."
            if a1["val_macro_f1"] > b0["val_macro_f1"] else
            "Augmentation removed the overfitting gap, but on its own it did not improve macro-F1"
            + ("; the per-class results show why: without class weights the model stopped predicting the rare "
               "Disgust class." if T["aug"]["per_class"]["disgust"]["recall"] < 0.05 else "."))
           if g1 < g0 else "In our runs augmentation did not narrow the gap, so we cannot claim it reduced overfitting.")
    )

    ra, rc = T["aug"]["per_class"], T["aug_cw"]["per_class"]
    dd = rc["disgust"]["recall"] - ra["disgust"]["recall"]; df_ = rc["fear"]["recall"] - ra["fear"]["recall"]
    dh = rc["happy"]["precision"] - ra["happy"]["precision"]
    if dd > 0 and df_ > 0:
        verdict = "Both minority-class recalls improved"
    elif dd > 0 or df_ > 0:
        verdict = "Only one of the two minority classes improved"
    else:
        verdict = "Neither minority class improved"
    v["AN_CW"] = (
        f"Adding class weights (aug → aug_cw) changed test recall for Disgust from {f3(ra['disgust']['recall'])} to "
        f"{f3(rc['disgust']['recall'])} and for Fear from {f3(ra['fear']['recall'])} to {f3(rc['fear']['recall'])}, "
        f"while Happy precision went from {f3(ra['happy']['precision'])} to {f3(rc['happy']['precision'])}. "
        f"Test macro-F1 {change(T['aug']['overall']['macro_f1'], T['aug_cw']['overall']['macro_f1'])}. "
        f"{verdict}"
        + ("." if dh >= 0 else
           (", with only a small cost to Happy precision." if dh > -0.05 else
            f", at a cost of {abs(dh) * 100:.1f} points in Happy precision."))
    )

    d_ls = ls["val_macro_f1"] - cw["val_macro_f1"]
    v["AN_LS"] = (
        f"Label smoothing (aug_cw → aug_cw_ls) changed validation macro-F1 by {d_ls:+.3f}. "
        + ("This is within what a single seed can produce, so we do not claim an effect."
           if abs(d_ls) < 0.01 else
           ("This is a clear gain, consistent with label noise in FER2013." if d_ls > 0 else
            "Smoothing lowered the score in our runs, so we would not keep it on this evidence alone."))
    )

    cm = np.array(T[best]["confusion_matrix"], dtype=float); cmn = cm / cm.sum(1, keepdims=True)
    off = [(cmn[i, j], i, j) for i in range(7) for j in range(7) if i != j]
    top = sorted(off, reverse=True)[:3]
    v["AN_CONF"] = (
        f"On the test set the best run ({best}) reached {pct(T[best]['overall']['acc'])}% accuracy and "
        f"{f3(T[best]['overall']['macro_f1'])} macro-F1. The most frequent confusions were "
        + "; ".join(f"{NICE[CLASSES[i]]} predicted as {NICE[CLASSES[j]]} ({pct(x)}% of {NICE[CLASSES[i]]} images)"
                    for x, i, j in top)
        + f". The best-recognised class was {NICE[CLASSES[int(np.argmax(np.diag(cmn)))]]} "
          f"(recall {f3(np.max(np.diag(cmn)))}) and the hardest was {NICE[CLASSES[int(np.argmin(np.diag(cmn)))]]} "
          f"(recall {f3(np.min(np.diag(cmn)))})."
    )

    bands = [c for c in reg.columns if c not in ("class", "n")]
    dom = {r["class"]: max(bands, key=lambda b: r[b]) for _, r in reg.iterrows()}
    by_band = {b: [NICE[c] for c, d in dom.items() if d == b] for b in bands}
    expect = {"happy": "lower", "surprise": "lower", "angry": "upper", "fear": "upper"}
    match = [NICE[c] for c, e in expect.items() if c in dom and dom[c].startswith(e)]
    miss = [NICE[c] for c, e in expect.items() if c in dom and not dom[c].startswith(e)]
    if match and miss:
        exp_txt = f"This matches our expectation for {', '.join(match)}, but not for {', '.join(miss)}. "
    elif match:
        exp_txt = "This matches our expectation for all four classes we had one for. "
    else:
        exp_txt = ("This does not match our expectation that Happy and Surprise would focus on the mouth and Angry "
                   "and Fear on the eyes and brows. ")
    n_mid = sum(1 for d in dom.values() if d.startswith("middle"))
    mid_txt = ("For most classes the largest share is in the middle band. Because the Grad-CAM map is only 12 × 12, "
               "each highlighted area is large and usually centred on the face, covering the nose together with parts "
               "of the eyes and the mouth, so the middle band collects the most mass. " if n_mid >= 4 else "")
    v["AN_REGION"] = (
        "For correctly classified test images, the face region with the largest share of the heat map was: "
        + "; ".join(f"{b.split(' ')[0]} face for {', '.join(cs)}" for b, cs in by_band.items() if cs) + ". "
        + exp_txt + mid_txt
        + "The regions assume centred faces, so these are general trends, not exact locations; Figure 6 shows the "
          "full split for each class."
    )

    d2 = dele.get("0.2", next(iter(dele.values())))
    cam_, rnd_, sh = d2["mean_conf_drop_gradcam"], d2["mean_conf_drop_random"], d2["frac_images_gradcam_drops_more"]
    all_bigger = all(d["mean_conf_drop_gradcam"] > d["mean_conf_drop_random"] for d in dele.values())
    v["AN_DEL"] = (
        f"Removing the top 20% of Grad-CAM pixels lowered the predicted-class probability by {f3(cam_)} on average, "
        f"against {f3(rnd_)} for the same number of random pixels; the Grad-CAM mask caused the larger drop for "
        f"{pct(sh)}% of images. "
        + ("The Grad-CAM drop was larger at every masking level tested, so the maps point to pixels the model actually "
           "relies on." if all_bigger and sh > 0.5 else
           "The difference is not consistent across masking levels, so the maps should be read with caution as "
           "explanations of this model.")
    )

    m = san["mean_spearman_trained_vs_random"]
    if m is None:
        v["AN_SANITY"] = "The randomised model produced constant maps, so the rank correlation could not be computed."
    else:
        v["AN_SANITY"] = (
            f"In the model-randomisation check, maps from the trained network and from an untrained copy had a mean "
            f"Spearman rank correlation of {f3(m)} over {san['valid_pairs']} test images. "
            + ("This is low, so the explanations depend on what the model learned and not only on image edges: "
               "the check is passed." if m < 0.3 else
               "This is moderate: part of the map structure comes from the image itself, so we interpret the maps "
               "with care." if m < 0.6 else
               "This is high, meaning the maps look similar even without training; Grad-CAM fails this check for our "
               "model and its maps should not be trusted as explanations.")
        )

    cw_, cr_ = err["mean_conf_wrong"], err["mean_conf_correct"]
    bw, bc = err["border_share_wrong"], err["border_share_correct"]
    v["AN_WRONG"] = (
        f"The model was wrong on {err['n_wrong']:,} of {err['n_wrong'] + err['n_correct']:,} test images. "
        f"Its mean confidence was {f3(cw_)} on wrong predictions against {f3(cr_)} on correct ones"
        + (f", and {pct(err['share_wrong_below_0.5_conf'])}% of the errors had a confidence below 0.5, so the model is usually "
           f"less sure when it is wrong. " if cw_ < cr_ else ", so confidence alone does not reveal its errors. ")
        + f"The outer border of the image (hair, background, {pct(err['border_area_share'])}% of the pixels) received "
          f"{pct(bw)}% of the Grad-CAM mass on wrong predictions and {pct(bc)}% on correct ones"
        + (", so errors more often come with attention outside the face (Figure 5)." if bw > bc + 0.02 else
           ", so the errors are not explained by looking outside the face; they come mostly from faces whose expressions "
           "are genuinely similar (Figure 5).")
    )

    bests = [S[t]["best_epoch"] for t in TAGS]; runs_len = [S[t]["epochs_run"] for t in TAGS]
    if all(b >= r - 5 for b, r in zip(bests, runs_len)):
        v["AN_EPOCHS"] = (f"All four runs reached their best validation macro-F1 near the end of training "
                          f"(epochs {min(bests)}–{max(bests)} of {max(runs_len)}), when the one-cycle schedule lowers the learning "
                          f"rate. The curves in Figure 2 had not fully flattened, so a longer schedule may still help; "
                          f"we will test this in Milestone 3.")
    else:
        v["AN_EPOCHS"] = (f"The best validation epochs were {min(bests)}–{max(bests)}, and early stopping ended runs "
                          f"once macro-F1 stopped improving, so the selected models are not limited by the epoch budget.")

    v["DATA_TRAIN_CLEAN"] = f"{data['train_clean']:,}"
    json.dump(v, open(os.path.join(R, "results.json"), "w"), indent=2)

    # ---------------- readable markdown ----------------
    print(f"# Results summary (best run by validation macro-F1: **{best}**)\n")
    print("## Ablation\n| Run | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Best epoch / run | Train-val gap |\n|---|---|---|---|---|---|---|")
    for t in TAGS:
        k = t.upper()
        print(f"| {t} | {v[k+'_VAL_ACC']} | {v[k+'_VAL_F1']} | {v[k+'_TEST_ACC']} | {v[k+'_TEST_F1']} | {v[k+'_EPOCHS']} | {v[k+'_GAP']} |")
    print(f"\n## Per-class (test, {best}; R0 = recall of baseline_noaug)\n| Class | P | R | F1 | R0 |\n|---|---|---|---|---|")
    for c in CLASSES:
        k = c.upper(); print(f"| {NICE[c]} | {v['PC_'+k+'_P']} | {v['PC_'+k+'_R']} | {v['PC_'+k+'_F1']} | {v['PC_'+k+'_R0']} |")
    print("\n## Deletion test\n```\n" + json.dumps(dele, indent=2) + "\n```\n## Sanity check\n```\n" + json.dumps(san, indent=2) + "\n```")
    print("\n## Data cleaning\n```\n" + json.dumps(data, indent=2) + "\n```\n## Analysis sentences")
    for k in v:
        if k.startswith("AN_"):
            print(f"\n**{k}**: {v[k]}")


if __name__ == "__main__":
    main()
