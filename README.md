<div align="center">

# 🧠 Explainable Facial Expression Recognition
### CNN + Grad-CAM on FER2013

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013-6f42c1)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM-2ea44f)

**Computer Vision** · Dr. Tareq Bdeir

**Team:** Layan Abu Ghazal · Dana Shublaq · Layla

</div>

---

## 📌 About the project

We train a convolutional neural network (CNN) to recognise **seven facial expressions** (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) from 48 × 48 grayscale faces.
Then we use **Grad-CAM** to show *which part of the face* each prediction is based on, and we test whether these explanations can be trusted.

<div align="center">
<img src="runs/aug_cw_ls/gradcam/examples_correct.png" width="95%">
<br><sub>Grad-CAM on correctly classified test images (red = most important area)</sub>
</div>

---

## 🗺️ Project status

| Milestone | Content | Status |
|:---:|---|:---:|
| 1 | Problem definition, dataset, preprocessing, splits | ✅ Done |
| 2 | Model, training pipeline, Grad-CAM, interim report | ✅ Done |
| 3 | Final evaluation, demo, final report and presentation | ⏳ Upcoming |

---

## 📊 Results (Milestone 2)

Four models with the same network and seed. Each run adds **one** change.

| Run | Augmentation | Class weights | Label smoothing | Test accuracy | Test macro-F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| `baseline_noaug` | ❌ | ❌ | ❌ | 63.2% | 0.553 |
| `aug` | ✅ | ❌ | ❌ | 63.1% | 0.517 |
| `aug_cw` | ✅ | ✅ | ❌ | 62.2% | 0.567 |
| 🏆 **`aug_cw_ls`** | ✅ | ✅ | ✅ | **63.3%** | **0.575** |

> [!TIP]
> **Key findings**
> - ⚖️ **Class weights** raised the recall of the rarest class (Disgust) from **0.000** to **0.523**.
> - 🔍 **Deletion test:** hiding the top 20% Grad-CAM pixels lowers the model's confidence by **0.351**, against **0.230** for random pixels → the heat maps point to pixels the model really uses.
> - 🎲 **Sanity check:** maps of the trained model and of an untrained copy have a rank correlation of only **0.149** → the explanations come from what the model learned.

<div align="center">
<img src="runs/compare_val_f1.png" width="48%">
<img src="runs/aug_cw_ls/confusion_matrix.png" width="44%">
<br><sub>Left: validation macro-F1 of the four runs · Right: test confusion matrix of the best run</sub>
</div>

📄 The full analysis is in **`Milestone2_Interim_Report.pdf`**, and all numbers, figures and training logs are in **`runs/`**.

---

## 🧹 Data cleaning

FER2013 contains repeated and conflicting images, so before splitting we removed **1,798** images from the training folder:

| Problem | Removed |
|---|---:|
| 🔁 Also in the test folder (data leakage) | 703 |
| 📑 Exact duplicates (extra copies) | 1,021 |
| ⚠️ Same image with different labels | 73 |
| ⬜ Blank image | 1 |

| Split | Images |
|---|---:|
| Training | 24,219 |
| Validation | 2,692 |
| Test (unchanged) | 7,178 |

---

## 🚀 How to run

**Google Colab (recommended)**
1. Open `run_on_colab.ipynb` in Colab.
2. *Runtime → Change runtime type → **T4 GPU***.
3. Run the cells in order (about 30–60 minutes).

**Locally**
```bash
pip install -r requirements.txt
bash scripts/run_all.sh FER2013
```
The dataset is expected as `FER2013/train/<class>/` and `FER2013/test/<class>/`.

---

## 📁 Repository structure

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
│   └── results.py       collects all results into runs/results.md
├── scripts/
│   └── run_all.sh       runs the whole pipeline
├── runs/                results, figures and training logs of each run
├── run_on_colab.ipynb   one-click run on Google Colab
└── Milestone2_Interim_Report.pdf   interim report
```

---

## 🔁 Reproducibility

> [!NOTE]
> - Seed **42** for Python, NumPy and PyTorch, deterministic cuDNN and a seeded data loader → the same run gives the same results.
> - Every run saves its settings in `runs/<run>/config.json` and its training log in `log.csv` and `train_log.txt`.
> - The test images are used **only** for the final evaluation, never for training, tuning or early stopping.

---

## 📚 Reference

Goodfellow, I. et al. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* ICONIP. (FER2013 dataset)
