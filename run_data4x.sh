#!/bin/bash
# Model B (branch 5x512, trunk 3x128, p 128) on the 4x training data (Q_dt3_train.csv, 880k runs),
# same test set as before. Fourth point of the learning curve (25 %, 50 %, 100 %, 400 %).
# Waits until run_wide.sh (G) has finished.
#   nohup bash run_data4x.sh > logs/data4x.txt 2>&1 &
while pgrep -f "bash run_wide.sh" > /dev/null || pgrep -f "bash run_physics.sh" > /dev/null; do
  sleep 300
done
echo "=== B on 4x data started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt3_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
  --run_name dt3_B_4x > logs/dt3_B_4x.txt 2>&1
echo "=== B on 4x data finished $(date), exit $? ==="