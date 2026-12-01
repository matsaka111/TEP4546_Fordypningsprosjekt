#!/bin/bash
# 1. waits for A on the old D5 (run_D123_A.sh), 2. renames data and runs to the final names
# (old D4 -> D5, old D5 -> D6), 3. waits for the new D4 runs (run_D4.sh),
# 4. tests every finished model on all test sets.
#   nohup bash run_eval_all.sh > logs/eval_all.txt 2>&1 &
mvx() { if [ -e "$1" ] && [ ! -e "$2" ]; then mv "$1" "$2" && echo "renamed $1 -> $2"; else echo "skipped $1 -> $2"; fi; }
while pgrep -f "bash run_D123_A.sh" > /dev/null; do sleep 300; done
echo "=== renaming $(date) ==="
mvx data/raw/Q_dt_train.csv  data/raw/Q_D5_train.csv
mvx data/raw/Q_dt3_train.csv data/raw/Q_D6_train.csv
mvx results/global/data_D5_A                       results/global/data_D6_A     # A on the old D5 first
mvx results/global/dt2_size_A_br3x256_tr3x128_p128 results/global/data_D5_A
mvx results/global/dt2_size_B_br5x512_tr3x128_p128 results/global/data_D5_B
mvx results/global/dt2_size_G_br5x1024_tr3x128_p128_lr3e-4 results/global/data_D5_G
mvx results/global/dt3_B_4x                        results/global/data_D6_B
mvx results/global/dt3_G_4x                        results/global/data_D6_G
while pgrep -f "bash run_D4.sh" > /dev/null; do sleep 300; done
echo "=== evaluation started $(date) ==="
python eval_testsets.py --all
echo "=== evaluation finished $(date), exit $? ==="
