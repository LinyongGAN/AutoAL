#!/usr/bin/env bash
# BADGE baseline. Selection is query_strategies/badge_sampling.py, not AutoAL search.
# Student is the CIFAR ResNet-18 trained with cross-entropy, same schedule as distil_new.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 2000.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy BadgeSampling \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.044444444444444446
