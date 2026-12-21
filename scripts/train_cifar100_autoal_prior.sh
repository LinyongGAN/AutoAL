#!/usr/bin/env bash
# AutoAL search without LossNet. Student is DistilResNet18 with cross-entropy.
# Stops when training accuracy reaches 0.99, otherwise at most 299 epochs.
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 2000.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL-prior \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 42 \
#   --ratio 0.044444444444444446

# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL-prior \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 43 \
#   --ratio 0.044444444444444446

# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL-prior \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 44 \
#   --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 45 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 46 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 47 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 48 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 49 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 50 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL-prior \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 51 \
  --ratio 0.044444444444444446
