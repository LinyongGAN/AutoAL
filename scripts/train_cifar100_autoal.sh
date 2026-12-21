#!/usr/bin/env bash
# Official AutoAL search. Student is LossPredictionLoss (CIFAR10_Net_LPL + LossNet).
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 2000.
# Student: SGD lr 0.01, batch 20, cosine schedule, same stop as distil_new.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 42 \
#   --ratio 0.044444444444444446

# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 43 \
#   --ratio 0.044444444444444446

# python3 demo_final.py \
#   --dataset_name CIFAR100 \
#   --ALstrategy AutoAL \
#   --initseed 5000 \
#   --batch 2000 \
#   --quota 12000 \
#   --iteration 1 \
#   --seed 44 \
#   --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 45 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 46 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 47 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 48 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 49 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 50 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 51 \
  --ratio 0.044444444444444446

python3 demo_final.py \
  --dataset_name CIFAR100 \
  --ALstrategy AutoAL \
  --initseed 5000 \
  --batch 2000 \
  --quota 12000 \
  --iteration 1 \
  --seed 52 \
  --ratio 0.044444444444444446