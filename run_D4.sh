#!/bin/bash
# New D4: 100k starting states, flame states only. Generated now (CPU), then models B and A
# trained on it once run_D123_A.sh (A on the old D5) has finished.
#   nohup bash run_D4.sh > logs/D4.txt 2>&1 &
echo "=== D4 generation started $(date) ==="
(cd data && python generate_D123.py --workers 20 --only D4)
echo "=== D4 generation finished $(date), exit $? ==="
while pgrep -f "bash run_D123_A.sh" > /dev/null; do
  sleep 300
done
for M in B A; do
  if [ "$M" = "B" ]; then L=5; W=512; else L=3; W=256; fi
  echo "=== $M on D4 started $(date) ==="
  python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
    --train_csv data/raw/Q_D4_train.csv --test_csv data/raw/Q_dt_test.csv \
    --branch_layers $L --branch_hidden $W --trunk_layers 3 --trunk_hidden 128 --p 128 \
    --run_name data_D4_${M} > logs/data_D4_${M}.txt 2>&1
  echo "=== $M on D4 finished $(date), exit $? ==="
done
