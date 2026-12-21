#!/usr/bin/env bash
# Match distil_new/configs/config_svhn_resnet_ahead.json.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 200.
# Pool after the 10% validation holdout is 65932; ratio = 200/65932.
# Active learning strategy: LossPredictionLoss.
# Student: SGD lr 0.01, batch 20, num_workers 8, same stop as distil_new.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy LossPredictionLoss \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.003033731268883851
