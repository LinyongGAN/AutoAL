#!/usr/bin/env bash
# BADGE baseline. Selection is query_strategies/badge_sampling.py, not AutoAL search.
# Student is the CIFAR ResNet-18 trained with cross-entropy. No CIFAR batch augment.
# The official valid/ split is the validation set and is not in the pool.
# ratio = 2000/90000. rounds=7 means 6 acquisition rounds of 2000.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name CINIC10 \
  --ALstrategy BadgeSampling \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.022222222222222223
