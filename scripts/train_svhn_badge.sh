#!/usr/bin/env bash
# BADGE baseline. Selection is query_strategies/badge_sampling.py, not AutoAL search.
# Student is the CIFAR ResNet-18 trained with cross-entropy, same schedule as distil_new.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 200.
# Pool after the 10% validation holdout is 65932; ratio = 200/65932.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy BadgeSampling \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.003033731268883851
