#!/bin/bash
# DeepONet size runs on the new Q_dt data, one after another on the GPU.
#   nohup bash run_sizes.sh > logs/sizes.txt 2>&1 &
# name  branch_layers branch_hidden trunk_layers trunk_hidden p
# done: A 3x256, B 5x512, C 5x512 + trunk 4x256 p256, D 6x1024 + trunk 4x256 p256
RUNS=(
  "E_br7x512_tr3x128_p128   7 512  3 128 128"
  "F_br5x768_tr3x128_p128   5 768  3 128 128"
)
for r in "${RUNS[@]}"; do
  set -- $r
  echo "=== $1 started $(date) ==="
  python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
    --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
    --branch_layers $2 --branch_hidden $3 --trunk_layers $4 --trunk_hidden $5 --p $6 \
    --run_name dt2_size_$1 > logs/dt2_size_$1.txt 2>&1
  echo "=== $1 finished $(date), exit $? ==="
done