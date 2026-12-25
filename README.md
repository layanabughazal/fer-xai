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
