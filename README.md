<div align="center">

# 🧠 Explainable Facial Expression Recognition
### CNN + Grad-CAM on FER2013

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013-6f42c1)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM-2ea44f)

**Computer Vision** · Dr. Tariq Bdair

**Team:** Layan Abu Ghazal · Dana Shublaq · Layla

</div>

---

## 📌 About the project

We train a convolutional neural network (CNN) to recognise **seven facial expressions** (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) from 48 × 48 grayscale faces.
Then we use **Grad-CAM** to show *which part of the face* each prediction is based on, and we test whether these explanations can be trusted.

<div align="center">
<img src="runs/aug_cw_ls_e60/gradcam/examples_correct.png" width="95%">
<br><sub>Grad-CAM on correctly classified test images (red = most important area)</sub>
</div>

---

## 🗺️ Project status

| Milestone | Content | Status |
|:---:|---|:---:|
| 1 | Problem definition, dataset, preprocessing, splits | ✅ Done |
| 2 | Model, training pipeline, Grad-CAM, interim report | ✅ Done |
| 3 | Final evaluation, robustness, explainability checks, demo, final report | ✅ Done |

---

## 📊 Final results

Same network and seed for every CNN run; each run adds **one** change. The final model is chosen on **validation** macro-F1.

| Run | Augmentation | Class weights | Label smoothing | Epochs | Test accuracy | Test macro-F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline_noaug` | ❌ | ❌ | ❌ | 40 | 63.1% | 0.547 |
| `aug` | ✅ | ❌ | ❌ | 40 | 63.0% | 0.516 |
| `aug_cw` | ✅ | ✅ | ❌ | 40 | 62.2% | 0.566 |
| `aug_cw_ls` (3 seeds) | ✅ | ✅ | ✅ | 40 | 63.1% ± 0.4 | 0.574 ± 0.004 |
| 🏆 **`aug_cw_ls_e60`** | ✅ | ✅ | ✅ | **60** | **65.4%** | **0.605** |
| `resnet18` (comparison, 9.3× more parameters) | ✅ | ✅ | ✅ | 30 | 67.1% | 0.643 |

> [!TIP]
> **Key findings**
> - ⏱️ **Training longer** gave the biggest gain: +0.034 macro-F1, about nine times the seed standard deviation.
> - 🎯 **Calibration:** one temperature (T = 0.79) cuts the calibration error from 0.056 to 0.022.
> - 🌫️ **Robustness:** brightness and contrast cost at most 0.06 macro-F1; with noise (std 0.10) our CNN keeps 0.263 while the ResNet collapses to 0.066.

<div align="center">
<img src="runs/compare_val_f1.png" width="48%">
<img src="runs/aug_cw_ls_e60/final/confusion_matrix.png" width="44%">
<br><sub>Left: validation macro-F1 per run · Right: test confusion matrix of the final model</sub>
</div>

---

## 🔍 Explainability insights

| Explanation | Deletion AUC (lower = more faithful) | Sanity check (trained vs random model) |
|---|:---:|:---:|
| **Grad-CAM, last block** | **0.263** | ✅ passes (−0.21) |
| Grad-CAM++, last block | 0.265 | ❌ fails (0.69) |
| Grad-CAM, block 3 | 0.447 | – (worse than random pixels) |
| Random pixels | 0.351 | – |

- Grad-CAM on the last block is **faithful**: hiding its top 20% of pixels drops confidence by 0.365 vs 0.239 for random pixels.
- Grad-CAM++ looks similar but **fails the sanity check**, so we keep plain Grad-CAM.
- **Covering face regions** shows what the model needs: without the mouth, Happy recall falls by 0.71; without the eyes and brows, Disgust (−0.37), Fear (−0.23) and Sad (−0.21) suffer most.

<div align="center">
<img src="runs/aug_cw_ls_e60/xai/band_occlusion.png" width="70%">
</div>

---

## 🎬 Demo

A web app (photo upload or webcam) finds the face, predicts the expression and shows the Grad-CAM heat map. On Colab it gives a public link.

<div align="center">
<img src="runs/demo/demo_app.png" width="95%">
<br><sub>The web app on a new photo (not from FER2013): detected face, Grad-CAM, prediction.</sub>
<br><br>
<img src="runs/demo/demo_examples.png" width="95%">
<br><sub>Demo output on one test face per expression.</sub>
</div>

📄 Full reports: **`Milestone3_Final_Report.pdf`** and **`Milestone2_Interim_Report.pdf`** · Slides: **`Milestone3_Presentation.pdf`**. All numbers, figures and training logs are in **`runs/`**.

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
3. Run the cells in order: a 10-minute quick test, then the full run (about 1 hour 15 minutes), then the demo.

**Locally**
```bash
pip install -r requirements.txt
bash scripts/run_milestone3.sh FER2013     # train, evaluate, explain, robustness, demo examples
python -m src.demo_app                     # web demo (photo or webcam)
python -m src.predict --image face.jpg     # explain one image
```
The dataset is expected as `FER2013/train/<class>/` and `FER2013/test/<class>/`.

---

## 📁 Repository structure

```
fer-xai/
├── milestone1/            Milestone 1 notebook (data exploration)
├── src/
│   ├── dedup.py           data cleaning (duplicates, leakage, conflicts)
│   ├── data.py            loading, split, augmentation
│   ├── model.py           compact CNN (EmotionCNN) and pretrained ResNet-18
│   ├── train.py           training loop, logs, early stopping
│   ├── evaluate.py        test metrics and confusion matrix
│   ├── summary.py         collects all runs, picks our final CNN on validation
│   ├── final_eval.py      final test evaluation, calibration, test-time flip
│   ├── gradcam.py         Grad-CAM / Grad-CAM++ and example figures
│   ├── xai_eval.py        deletion curves, sanity check, layer comparison
│   ├── robustness.py      image changes and face-region masking
│   ├── predict.py         demo on one image (face detection + Grad-CAM)
│   ├── demo_app.py        web demo (upload a photo or use the webcam)
│   └── pick_best.py, plots.py   helpers
├── scripts/
│   ├── run_all.sh         Milestone 2 pipeline
│   └── run_milestone3.sh  Milestone 3 pipeline
├── runs/                  results, figures and training logs of each run
├── run_on_colab.ipynb     one-click run on Google Colab
├── Milestone2_Interim_Report.pdf
├── Milestone3_Final_Report.pdf
└── Milestone3_Presentation.pdf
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
