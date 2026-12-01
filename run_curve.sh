#!/bin/bash
# Learning curve for model B (branch 5x512, trunk 3x128, p 128): 25 % and 50 % of the
# training trajectories (100 % = run B). Waits until run_sizes.sh (E, F) has finished.
#   nohup bash run_curve.sh > logs/curve.txt 2>&1 &
while pgrep -f "bash run_sizes.sh" > /dev/null; do
  sleep 300
done
for frac in 0.25 0.5; do
  echo "=== B frac $frac started $(date) ==="
  python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
    --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
    --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
    --train_frac $frac --run_name dt2_curve_B_frac$frac > logs/dt2_curve_B_frac$frac.txt 2>&1
  echo "=== B frac $frac finished $(date), exit $? ==="
done