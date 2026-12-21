#!/usr/bin/env bash
# Official AutoAL search. Student is LossPredictionLoss (CIFAR10_Net_LPL + LossNet).
# rounds=7 logs accuracies 0..6, so there are 6 acquisition rounds of 200.
# Pool after the 10% validation holdout is 65932; ratio = 200/65932.
# Student: SGD lr 0.01, batch 20, num_workers 8, same stop as distil_new.
# CUDA_VISIBLE_DEVICES is left to the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 42 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 43 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 44 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 45 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 46 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 47 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 48 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 49 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 50 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 51 \
  --ratio 0.003033731268883851

python3 demo_final.py \
  --dataset_name SVHN \
  --ALstrategy AutoAL \
  --initseed 500 \
  --batch 200 \
  --quota 1200 \
  --iteration 1 \
  --seed 52 \
  --ratio 0.003033731268883851