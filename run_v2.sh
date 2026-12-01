#!/bin/bash
# All runs for the report, with the same code version (phi not clipped, checked inside 0.04-5.88).
# Every run is named v2_*, so it can never be mixed up with the old runs.
#   nohup bash run_v2.sh > logs/v2.txt 2>&1 &
# Data: D1-D4 = Q_D1..Q_D4_train.csv, D5 = Q_D5_train.csv (old Q_dt_train), D6 = Q_D6_train.csv (old Q_dt3_train)
# Models: A = Goswami et al. (3x128 / 3x128, tanh, 10 trunk functions per output)
#         B = ours (5x512 / 3x128, p 128, ELU); C, E, F, G = size study (as before)
# Test during training: T3 (flame test set); full evaluation on T1-T3 with eval_testsets.py.
cd "$(dirname "$0")"
mvx() { if [ -e "$1" ] && [ ! -e "$2" ]; then mv "$1" "$2" && echo "renamed $1 -> $2"; fi; }
mvx data/raw/Q_dt_train.csv  data/raw/Q_D5_train.csv
mvx data/raw/Q_dt3_train.csv data/raw/Q_D6_train.csv

COMMON="--arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed --test_csv data/raw/Q_test_flame.csv"
A="--branch_layers 3 --branch_hidden 128 --trunk_layers 3 --trunk_hidden 128 --p 10 --activation tanh --trunk_per_output"
B="--branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128"
C="--branch_layers 5 --branch_hidden 512 --trunk_layers 4 --trunk_hidden 256 --p 256"
E="--branch_layers 7 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128"
F="--branch_layers 5 --branch_hidden 768 --trunk_layers 3 --trunk_hidden 128 --p 128"
G="--branch_layers 5 --branch_hidden 1024 --trunk_layers 3 --trunk_hidden 128 --p 128 --lr 3e-4"
PHYS="--lambda_element 0.57 --lambda_enthalpy 0.002 --lambda_entropy 0.017"

run() {   # run <name> <data set> <options...>
  name=$1; data=$2; shift 2
  if [ -e "results/global/$name/config.json" ] && grep -q '"reason"' "results/global/$name/config.json"; then
    echo "=== $name already done, skipped ==="; return
  fi
  echo "=== $name started $(date) ==="
  python train_global.py $COMMON --train_csv data/raw/Q_${data}_train.csv "$@" --run_name $name > logs/$name.txt 2>&1
  echo "=== $name finished $(date), exit $? ==="
}

# 1. baseline vs our model on D5
run v2_A_D5 D5 $A
run v2_B_D5 D5 $B
# 2. our model on the other data sets (D6 later, it takes ~2 days)
for D in D1 D2 D3 D4; do run v2_B_$D $D $B; done
# 3. learning curve: B on 25 % and 50 % of D5 (100 % = v2_B_D5)
run v2_B_D5_frac0.25 D5 $B --train_frac 0.25
run v2_B_D5_frac0.5  D5 $B --train_frac 0.5
# 4. physics losses
run v2_Bphys_D5 D5 $B $PHYS
# 5. size study on D5
run v2_C_D5 D5 $C
run v2_E_D5 D5 $E
run v2_F_D5 D5 $F
run v2_G_D5 D5 $G
# evaluation of everything so far on T1-T3
RUNS=$(ls -d results/global/v2_* 2>/dev/null | xargs -n1 basename | paste -sd, -)
echo "=== evaluation 1 started $(date) ==="
python eval_testsets.py --runs $RUNS --out results/diagnostics/eval_v2.csv > logs/eval_v2_1.txt 2>&1
echo "=== evaluation 1 finished $(date), exit $? ==="
# 6. the large data set (last: B ~2 days, G ~5.5 days)
run v2_B_D6 D6 $B
run v2_G_D6 D6 $G
RUNS=$(ls -d results/global/v2_* 2>/dev/null | xargs -n1 basename | paste -sd, -)
echo "=== evaluation 2 started $(date) ==="
python eval_testsets.py --runs $RUNS --out results/diagnostics/eval_v2.csv > logs/eval_v2_2.txt 2>&1
echo "=== evaluation 2 finished $(date), exit $? ==="
