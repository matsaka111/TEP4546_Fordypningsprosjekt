#!/bin/bash
# Weng et al. approach on our data: model B trained only at one fixed step (dt = 1.25e-6 s,
# a saved time in our grid), chained 800 times (= 1e-3 s), against our model B in one evaluation.
# Runs on the CPU, so it does not compete with the GPU runs.
echo "=== B fixed dt started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
  --fixed_dt 1.25e-6 --device cpu --threads 8 --run_name dt2_B_fixdt > logs/dt2_B_fixdt.txt 2>&1
echo "=== B fixed dt trained $(date), exit $? ==="
python rollout_test.py --runs dt2_B_fixdt,dt2_size_B_br5x512_tr3x128_p128 \
  --test_csv data/raw/Q_dt_test.csv --dt 1.2496e-6 --n_steps 800 --device cpu \
  --out results/diagnostics/rollout_fixdt > logs/rollout_fixdt.txt 2>&1
echo "=== rollout done $(date), exit $? ==="
