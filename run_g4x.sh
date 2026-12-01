#!/bin/bash
# Run G (branch 5x1024, trunk 3x128, p 128, lr 3e-4) on the 4x training data, same test set.
# Waits until the delta run (dt2_B_delta) has finished.
while pgrep -f "run_name dt2_B_delta" > /dev/null; do
  sleep 300
done
echo "=== G on 4x data started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt3_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 1024 --trunk_layers 3 --trunk_hidden 128 --p 128 --lr 3e-4 \
  --run_name dt3_G_4x > logs/dt3_G_4x.txt 2>&1
echo "=== G on 4x data finished $(date), exit $? ==="
