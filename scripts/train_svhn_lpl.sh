#!/usr/bin/env bash
# LossPredictionLoss baseline. Selection is query_strategies/loss_prediction.py.
# Student is CIFAR10_Net_LPL + LossNet. SGD lr 0.01, batch 20, cosine schedule.
# Stops when training accuracy reaches 0.99, otherwise at most 299 epochs.
# 5 acquisition rounds of 200; logs accuracies 0..5. quota = 1000.
# Pool after the 10% validation holdout is 65932; ratio = 200/65932.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
cd "$(dirname "$0")/.."
for seed in 42 43 44 45 46 47 48 49 50 51; do
  python3 demo_final.py \
    --dataset_name SVHN \
    --ALstrategy LossPredictionLoss \
    --initseed 500 \
    --batch 200 \
    --quota 1000 \
    --iteration 1 \
    --seed "${seed}" \
    --ratio 0.003033731268883851
done
