#!/usr/bin/env bash
# Milestone 3 pipeline. Run from the repo root:  bash scripts/run_milestone3.sh FER2013
#   SKIP_RESNET=1  skip the pretrained ResNet-18 comparison
#   EPOCHS=1       quick test of the whole pipeline only (do not report those numbers)
# Runs that already have runs/<tag>/best.pt are skipped, so the script can be restarted after a disconnect.
set -eo pipefail
DATA=${1:-FER2013}
W=${WORKERS:-2}
EP=${EPOCHS:+--epochs $EPOCHS}
mkdir -p runs

train () {  # $1 = tag, rest = flags; console output is saved as the training log
  local tag=$1; shift
  if [ -f runs/$tag/best.pt ]; then echo "skip $tag (already trained)"; return; fi
  mkdir -p runs/$tag
  python -m src.train --data $DATA --tag $tag --workers $W "$@" $EP 2>&1 | tee runs/$tag/train_log.txt
}

# 1) the Milestone 2 ablation (each run adds one change)
train baseline_noaug
train aug        --augment
train aug_cw     --augment --class-weights
train aug_cw_ls  --augment --class-weights --label-smoothing 0.1
# 2) two more seeds of the Milestone 2 configuration -> mean +- std
train aug_cw_ls_s43 --augment --class-weights --label-smoothing 0.1 --seed 43
train aug_cw_ls_s44 --augment --class-weights --label-smoothing 0.1 --seed 44
# 3) longer schedule (promised in the Milestone 2 report: the curves had not flattened at 40 epochs)
train aug_cw_ls_e60 --augment --class-weights --label-smoothing 0.1 --epochs 60 --patience 15
# 4) ImageNet-pretrained ResNet-18 for comparison
if [ -z "$SKIP_RESNET" ]; then
  train resnet18 --model resnet18 --augment --class-weights --label-smoothing 0.1 --lr 5e-4 --epochs 30
fi

# 5) choose models on VALIDATION only, then evaluate on test
ABL="baseline_noaug aug aug_cw aug_cw_ls"
for t in $ABL; do python -m src.evaluate --data $DATA --tag $t; done
python -m src.summary
FINAL=$(cat runs/final_tag.txt)                    # our CNN with the best validation macro-F1 (as in Milestone 2)
echo "final model: $FINAL"
TAGS=$(for d in runs/*/; do t=$(basename $d); [ -f runs/$t/best.pt ] && echo $t; done)
CMP=$([ -f runs/resnet18/best.pt ] && echo resnet18 || true)   # comparison model

python -m src.final_eval --data $DATA --tags $TAGS --plots $FINAL $CMP
python -m src.summary

# 6) explanations: Grad-CAM figures + quantitative checks, for our final model (and ResNet-18 for comparison)
for t in $FINAL $CMP; do
  python -m src.gradcam  --data $DATA --tag $t
  python -m src.xai_eval --data $DATA --tag $t
done

# 7) robustness to image changes + band occlusion
python -m src.robustness --data $DATA --tags $FINAL $CMP baseline_noaug --band-tags $FINAL $CMP

# 8) training curves and demo examples
python -m src.plots $(for t in baseline_noaug aug aug_cw aug_cw_ls aug_cw_ls_e60 resnet18; do [ -f runs/$t/log.csv ] && echo runs/$t; done)
python -m src.predict --examples $DATA
echo "done -> runs/final_summary.json"
