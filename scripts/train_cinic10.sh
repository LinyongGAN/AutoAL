#!/usr/bin/env bash
# Match distil_new/configs/config_cinic10_resnet_ahead.json.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 2000.
# The official valid/ split is the validation set and is not in the pool.
# ratio = 2000/90000. Strategy is LossPredictionLoss; no CIFAR batch augment.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name CINIC10 \
  --ALstrategy LossPredictionLoss \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.022222222222222223
