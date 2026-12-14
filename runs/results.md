# Results summary (best run by validation macro-F1: **aug_cw_ls**)

## Ablation
| Run | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Best epoch / run | Train-val gap |
|---|---|---|---|---|---|---|
| baseline_noaug | 64.0 | 0.545 | 63.2 | 0.553 | 36 / 40 | 8.8 |
| aug | 64.0 | 0.520 | 63.1 | 0.517 | 37 / 40 | -1.8 |
| aug_cw | 62.6 | 0.551 | 62.2 | 0.567 | 39 / 40 | -2.1 |
| aug_cw_ls | 63.5 | 0.561 | 63.3 | 0.575 | 38 / 40 | -1.7 |

## Per-class (test, aug_cw_ls; R0 = recall of baseline_noaug)
| Class | P | R | F1 | R0 |
|---|---|---|---|---|
| Angry | 0.557 | 0.567 | 0.562 | 0.545 |
| Disgust | 0.354 | 0.468 | 0.403 | 0.126 |
| Fear | 0.504 | 0.237 | 0.323 | 0.304 |
| Happy | 0.858 | 0.859 | 0.858 | 0.875 |
| Neutral | 0.554 | 0.685 | 0.612 | 0.662 |
| Sad | 0.512 | 0.529 | 0.521 | 0.565 |
| Surprise | 0.685 | 0.812 | 0.743 | 0.742 |

## Deletion test
```
{
  "0.1": {
    "mean_conf_drop_gradcam": 0.21070736646652222,
    "mean_conf_drop_random": 0.15357965230941772,
    "frac_images_gradcam_drops_more": 0.61451655626297
  },
  "0.2": {
    "mean_conf_drop_gradcam": 0.3505914509296417,
    "mean_conf_drop_random": 0.22979313135147095,
    "frac_images_gradcam_drops_more": 0.723599910736084
  },
  "0.3": {
    "mean_conf_drop_gradcam": 0.41230854392051697,
    "mean_conf_drop_random": 0.2863718569278717,
    "frac_images_gradcam_drops_more": 0.7722206711769104
  }
}
```
## Sanity check
```
{
  "images": 1000,
  "valid_pairs": 865,
  "mean_spearman_trained_vs_random": 0.14853282912972415,
  "median_spearman_trained_vs_random": 0.11262994692604122
}
```

## Data cleaning
```
{
  "train_raw": 28709,
  "test_raw": 7178,
  "removed_from_train": {
    "leakage": 703,
    "blank": 1,
    "conflict": 73,
    "duplicate": 1021
  },
  "removed_total": 1798,
  "train_clean": 26911,
  "train_clean_per_class": [
    3776,
    350,
    3797,
    7030,
    4821,
    4677,
    2460
  ],
  "test_images_also_in_train": 568,
  "test_duplicate_copies": 86,
  "test_conflicting_label_groups": 4,
  "test_blank_images": 1
}
```
## Analysis sentences

**AN_AUG**: Without augmentation, training accuracy at the selected epoch was 72.8% against 64.0% on validation, a gap of 8.8 points. With augmentation, training accuracy was slightly below validation accuracy (-1.8 points); training accuracy is measured on augmented images with dropout active, which are harder than the clean validation images. Validation macro-F1 fell from 0.545 to 0.520. Augmentation removed the overfitting gap, but on its own it did not improve macro-F1; the per-class results show why: without class weights the model stopped predicting the rare Disgust class.

**AN_CW**: Adding class weights (aug → aug_cw) changed test recall for Disgust from 0.000 to 0.523 and for Fear from 0.233 to 0.211, while Happy precision went from 0.829 to 0.857. Test macro-F1 rose from 0.517 to 0.567. Only one of the two minority classes improved.

**AN_LS**: Label smoothing (aug_cw → aug_cw_ls) changed validation macro-F1 by +0.010. This is within what a single seed can produce, so we do not claim an effect.

**AN_CONF**: On the test set the best run (aug_cw_ls) reached 63.3% accuracy and 0.575 macro-F1. The most frequent confusions were Disgust predicted as Angry (29.7% of Disgust images); Fear predicted as Sad (26.0% of Fear images); Sad predicted as Neutral (22.7% of Sad images). The best-recognised class was Happy (recall 0.859) and the hardest was Fear (recall 0.237).

**AN_REGION**: For correctly classified test images, the face region with the largest share of the heat map was: middle face for Angry, Disgust, Fear, Happy, Sad, Surprise; lower face for Neutral. This does not match our expectation that Happy and Surprise would focus on the mouth and Angry and Fear on the eyes and brows. For most classes the largest share is in the middle band. Because the Grad-CAM map is only 12 × 12, each highlighted area is large and usually centred on the face, covering the nose together with parts of the eyes and the mouth, so the middle band collects the most mass. The regions assume centred faces, so these are general trends, not exact locations; Figure 6 shows the full split for each class.

**AN_DEL**: Removing the top 20% of Grad-CAM pixels lowered the predicted-class probability by 0.351 on average, against 0.230 for the same number of random pixels; the Grad-CAM mask caused the larger drop for 72.4% of images. The Grad-CAM drop was larger at every masking level tested, so the maps point to pixels the model actually relies on.

**AN_SANITY**: In the model-randomisation check, maps from the trained network and from an untrained copy had a mean Spearman rank correlation of 0.149 over 865 test images. This is low, so the explanations depend on what the model learned and not only on image edges: the check is passed.

**AN_WRONG**: The model was wrong on 2,637 of 7,178 test images. Its mean confidence was 0.450 on wrong predictions against 0.651 on correct ones, and 69.2% of the errors had a confidence below 0.5, so the model is usually less sure when it is wrong. The outer border of the image (hair, background, 43.8% of the pixels) received 19.3% of the Grad-CAM mass on wrong predictions and 18.1% on correct ones, so the errors are not explained by looking outside the face; they come mostly from faces whose expressions are genuinely similar (Figure 5).

**AN_EPOCHS**: All four runs reached their best validation macro-F1 near the end of training (epochs 36–39 of 40), when the one-cycle schedule lowers the learning rate. The curves in Figure 2 had not fully flattened, so a longer schedule may still help; we will test this in Milestone 3.
