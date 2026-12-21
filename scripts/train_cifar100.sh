#!/usr/bin/env bash
# Match distil_new/configs/config_cifar100_resnet_ahead.json.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 2000.
# Active learning strategy: LossPredictionLoss.
# Student: SGD lr 0.01, batch 20, cosine schedule, same stop as distil_new.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy LossPredictionLoss \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.044444444444444446
