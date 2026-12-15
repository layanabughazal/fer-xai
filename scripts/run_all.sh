#!/usr/bin/env bash
# Full Milestone 2 pipeline. Run from the repo root:  bash scripts/run_all.sh FER2013
# 4 ablation runs (each adds ONE change) -> test evaluation -> Grad-CAM on the best run -> plots -> results.md
set -eo pipefail
DATA=${1:-FER2013}
W=${WORKERS:-2}
mkdir -p runs

train () {  # $1 = tag, rest = flags. Console output is also saved as the training log.
  mkdir -p runs/$1
  python -m src.train --data $DATA --tag "$@" --workers $W 2>&1 | tee runs/$1/train_log.txt
}
train baseline_noaug                                                  # 1. no augmentation, plain loss
train aug        --augment                                            # 2. + augmentation
train aug_cw     --augment --class-weights                            # 3. + class-weighted loss
train aug_cw_ls  --augment --class-weights --label-smoothing 0.1      # 4. + label smoothing

TAGS="baseline_noaug aug aug_cw aug_cw_ls"
for t in $TAGS; do python -m src.evaluate --data $DATA --tag $t; done

BEST=$(python -m src.pick_best $TAGS)          # chosen by VALIDATION macro-F1, never by test
echo "best run (validation macro-F1): $BEST"
echo $BEST > runs/best_run.txt
python -m src.gradcam --data $DATA --tag $BEST
python -m src.plots $(for t in $TAGS; do echo runs/$t; done)
python -m src.results > runs/results.md
echo "done -> runs/results.md"

