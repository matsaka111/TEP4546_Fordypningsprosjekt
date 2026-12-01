#!/bin/bash
# Model A (branch 3x256, trunk 3x128, p 128) on D1-D3 and D5, same test set.
# Waits until run_D123.sh (generation + B on D1-D3) has finished.
#   nohup bash run_D123_A.sh > logs/D123_A.txt 2>&1 &
while pgrep -f "bash run_D123.sh" > /dev/null; do
  sleep 300
done
for D in D1 D2 D3 D5; do
  if [ "$D" = "D5" ]; then CSV=data/raw/Q_dt3_train.csv; else CSV=data/raw/Q_${D}_train.csv; fi
  echo "=== A on $D started $(date) ==="
  python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
    --train_csv $CSV --test_csv data/raw/Q_dt_test.csv \
    --branch_layers 3 --branch_hidden 256 --trunk_layers 3 --trunk_hidden 128 --p 128 \
    --run_name data_${D}_A > logs/data_${D}_A.txt 2>&1
  echo "=== A on $D finished $(date), exit $? ==="
done
