# Explainable FER on FER2013 — CNN + Grad-CAM (PyTorch)

Milestone 2 code. Dataset layout: `FER2013/{train,test}/<angry|disgust|fear|happy|neutral|sad|surprise>/*`.

## Easiest way: Google Colab
Open `run_on_colab.ipynb` in Colab (Runtime → Change runtime type → **T4 GPU**) and run the cells top to bottom.
It trains everything, fills the report and downloads the results.

## Manual run
    pip install -r requirements.txt
    bash scripts/run_all.sh FER2013                       # 4 training runs + evaluation + Grad-CAM + plots + runs/results.md
    python scripts/build_report.py --repo <repo URL>      # -> report/Milestone2_Interim_Report.docx

## Files
| File | Purpose |
|---|---|
| `src/dedup.py` | data cleaning: train/test leakage, blank images, conflicting labels, duplicates (MD5 hashes) |
| `src/data.py` | loading, cached arrays, cleaning, stratified 90/10 split (seed 42), augmentation |
| `src/model.py` | `EmotionCNN` (4 conv blocks, BN, dropout, GAP head) |
| `src/train.py` | AdamW + OneCycle LR, AMP, early stopping on val macro-F1, CSV logs, summary.json |
| `src/evaluate.py` | test accuracy, per-class P/R/F1, confusion matrix |
| `src/gradcam.py` | Grad-CAM, example grids, face-band attention, deletion test, randomisation sanity check |
| `src/pick_best.py` | best run by **validation** macro-F1 |
| `src/plots.py` | training curves / run comparison |
| `src/results.py` | collects all numbers + rule-based analysis sentences -> runs/results.json, results.md |
| `scripts/build_report.py` | fills the report template with the numbers and figures |

## Ablation (each run adds one change)
| Run | Augmentation | Class weights | Label smoothing |
|---|---|---|---|
| baseline_noaug | – | – | – |
| aug | ✓ | – | – |
| aug_cw | ✓ | ✓ | – |
| aug_cw_ls | ✓ | ✓ | 0.1 |

Reproducibility: seed 42 for Python/NumPy/PyTorch, deterministic cuDNN, seeded DataLoader; every run saves `config.json`.
The test folder is used only by `evaluate.py` and `gradcam.py`, never for training, tuning or early stopping.
