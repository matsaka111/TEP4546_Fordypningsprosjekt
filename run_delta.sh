#!/bin/bash
# Model B (branch 5x512, trunk 3x128, p 128) predicting the change (--delta, tau = 1e-6 s),
# v2 data, so it compares directly with B. Waits until run_data4x.sh has finished.
#   nohup bash run_delta.sh > logs/delta.txt 2>&1 &
while pgrep -f "bash run_data4x.sh" > /dev/null; do
  sleep 300
done
echo "=== B delta started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
  --delta --tau 1e-6 --run_name dt2_B_delta > logs/dt2_B_delta.txt 2>&1
echo "=== B delta finished $(date), exit $? ==="