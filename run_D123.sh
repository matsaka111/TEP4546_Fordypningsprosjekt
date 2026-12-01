#!/bin/bash
# Data set versions D1-D3 (data/generate_D123.py), then model B on each, same test set as D4/D5.
#   nohup bash run_D123.sh > logs/D123.txt 2>&1 &
echo "=== D1-D3 generation started $(date) ==="
(cd data && python generate_D123.py --workers 20)
echo "=== D1-D3 generation finished $(date), exit $? ==="
for D in D1 D2 D3; do
  echo "=== B on $D started $(date) ==="
  python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
    --train_csv data/raw/Q_${D}_train.csv --test_csv data/raw/Q_dt_test.csv \
    --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
    --run_name data_${D}_B > logs/data_${D}_B.txt 2>&1
  echo "=== B on $D finished $(date), exit $? ==="
done
