#!/usr/bin/env bash
# LossPredictionLoss baseline. Selection is query_strategies/loss_prediction.py.
# Student is CIFAR10_Net_LPL + LossNet. SGD lr 0.01, batch 20, cosine schedule.
# No CIFAR batch augment. The official valid/ split is not in the pool.
# ratio = 2000/90000. 5 acquisition rounds of 2000; logs accuracies 0..5. quota = 10000.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
cd "$(dirname "$0")/.."
for seed in 42 43 44 45 46 47 48 49 50 51; do
  python3 demo_final.py \
    --dataset_name CINIC10 \
    --ALstrategy LossPredictionLoss \
    --initseed 5000 \
    --batch 2000 \
    --quota 10000 \
    --iteration 1 \
    --seed "${seed}" \
    --ratio 0.022222222222222223
done
