# Explainable Facial Expression Recognition with CNN and Grad-CAM

**Course:** Computer Vision
**Instructor:** Dr. Tariq Bdeir
**Team:** Layan Abu Ghazal · Dana Shublaq · Layla

We train a convolutional neural network (CNN) in PyTorch to classify 48 × 48 grayscale faces from **FER2013** into seven expressions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise), and use **Grad-CAM** to show which parts of the face each prediction is based on. We also test whether these explanations can be trusted.

---

## Project status

| Milestone | Content | Status |
|---|---|---|
| 1 | Problem definition, dataset, preprocessing, splits | Done (`milestone1/`) |
| 2 | Model, training pipeline, Grad-CAM, interim report | Done (`src/`, `runs/`, `report/`) |
| 3 | Final evaluation, demo, final report and presentation | Upcoming |

---

## Results (Milestone 2)

Four models with the same network and seed; each run adds one change.

| Run | Augmentation | Class weights | Label smoothing | Test accuracy | Test macro-F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| `baseline_noaug` | – | – | – | 63.2% | 0.553 |
| `aug` | ✓ | – | – | 63.1% | 0.517 |
| `aug_cw` | ✓ | ✓ | – | 62.2% | 0.567 |
| **`aug_cw_ls`** (best) | ✓ | ✓ | ✓ | **63.3%** | **0.575** |

- Class weights raised the recall of the rarest class (Disgust) from 0.000 to 0.523.
- **Deletion test:** hiding the top 20% Grad-CAM pixels lowers the model's confidence by 0.351, against 0.230 for random pixels, so the heat maps point to pixels the model really uses.
- **Sanity check:** maps from the trained model and from an untrained copy have a rank correlation of only 0.149, so the explanations come from what the model learned.

All numbers, figures and training logs are in `runs/`; the full discussion is in `report/Milestone2_Interim_Report.pdf`.

---

## Data cleaning

FER2013 contains repeated and conflicting images. Before splitting, we removed **1,798** images from the training folder:

| Problem | Images removed |
|---|---:|
| Also in the test folder (data leakage) | 703 |
| Exact duplicates (extra copies) | 1,021 |
| Same image with different labels | 73 |
| Blank image | 1 |

The remaining 26,911 images are split 90/10 (stratified, seed 42) into **24,219 training** and **2,692 validation** images. The **7,178 test** images are kept unchanged and used only for the final evaluation.

---

## How to run

**Google Colab (recommended):** open `run_on_colab.ipynb`, choose *Runtime → Change runtime type → T4 GPU*, and run the cells in order (about 30–60 minutes).

**Locally:**
```bash
pip install -r requirements.txt
bash scripts/run_all.sh FER2013                    # train 4 models, evaluate, Grad-CAM, plots
python scripts/build_report.py --repo <repo URL>   # fill the report with the results
```
The dataset is expected as `FER2013/train/<class>/` and `FER2013/test/<class>/`.

---

## Repository structure

```
fer-xai/
├── milestone1/          Milestone 1 notebook (data exploration)
├── src/
│   ├── dedup.py         data cleaning (duplicates, leakage, conflicts)
│   ├── data.py          loading, split, augmentation
│   ├── model.py         the CNN (EmotionCNN)
│   ├── train.py         training loop, logs, early stopping
│   ├── evaluate.py      test metrics and confusion matrix
│   ├── gradcam.py       Grad-CAM and its checks
│   ├── pick_best.py     chooses the best run by validation macro-F1
│   ├── plots.py         training curves
│   └── results.py       collects all results
├── scripts/
│   ├── run_all.sh       runs the whole pipeline
│   └── build_report.py  fills the report
├── runs/                results, figures and training logs of each run
├── report/              interim report (PDF and Word)
└── run_on_colab.ipynb   one-click run on Google Colab
```

---

## Reproducibility

- Seed 42 for Python, NumPy and PyTorch, deterministic cuDNN and a seeded data loader, so the same run gives the same results.
- Every run saves its settings in `runs/<run>/config.json` and its training log in `log.csv` and `train_log.txt`.
- The test images are used only by `evaluate.py` and `gradcam.py`, never for training, tuning or early stopping.

## References

- Goodfellow, I. et al. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* (FER2013)
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Adebayo, J. et al. (2018). *Sanity Checks for Saliency Maps.* NeurIPS.
