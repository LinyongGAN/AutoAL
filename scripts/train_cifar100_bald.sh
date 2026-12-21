#!/usr/bin/env bash
# BALDDropout baseline. Selection is query_strategies/bayesian_active_learning_disagreement_dropout.py.
# Student is DistilResNet18 with cross-entropy, same as BadgeSampling.
# Stops when training accuracy reaches 0.99, otherwise at most 299 epochs.
# 5 acquisition rounds of 2000; logs accuracies 0..5. quota = 10000.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
cd "$(dirname "$0")/.."
for seed in 42 43 44 45 46 47 48 49 50 51; do
  python3 demo_final.py \
    --dataset_name CIFAR100 \
    --ALstrategy BALDDropout \
    --initseed 5000 \
    --batch 2000 \
    --quota 10000 \
    --iteration 1 \
    --seed "${seed}" \
    --ratio 0.044444444444444446
done
