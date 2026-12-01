#!/bin/bash
# Size study, next step in width: run G = branch 5x1024 (trunk 3x128, p 128), learning rate 3e-4
# (D with branch 6x1024 was unstable at 1e-3). About 11 M parameters.
# Waits until run_sizes.sh, run_curve.sh and run_physics.sh have finished.
#   nohup bash run_wide.sh > logs/wide.txt 2>&1 &
while pgrep -f "bash run_sizes.sh" > /dev/null || pgrep -f "bash run_curve.sh" > /dev/null \
      || pgrep -f "bash run_physics.sh" > /dev/null; do
  sleep 300
done
echo "=== G started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 1024 --trunk_layers 3 --trunk_hidden 128 --p 128 --lr 3e-4 \
  --run_name dt2_size_G_br5x1024_tr3x128_p128_lr3e-4 > logs/dt2_size_G_br5x1024_tr3x128_p128_lr3e-4.txt 2>&1
echo "=== G finished $(date), exit $? ==="