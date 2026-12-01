#!/bin/bash
# Model B (branch 5x512, trunk 3x128, p 128) with physics losses: element + enthalpy + entropy.
# Weights: lambda_t = 0.1 * L_data / L_t with B's final validation losses
# (L_data 1.3e-4, element 2.3e-5, enthalpy 6.4e-3, entropy 7.8e-4), so each term is ~10 % of the data loss.
# Waits until run_sizes.sh (E, F) and run_curve.sh (B 25 %, 50 %) have finished.
#   nohup bash run_physics.sh > logs/physics.txt 2>&1 &
while pgrep -f "bash run_sizes.sh" > /dev/null || pgrep -f "bash run_curve.sh" > /dev/null; do
  sleep 300
done
echo "=== B physics started $(date) ==="
python train_global.py --arch deeponet --n_bins 1 --converge --epochs 500 --tend fixed \
  --train_csv data/raw/Q_dt_train.csv --test_csv data/raw/Q_dt_test.csv \
  --branch_layers 5 --branch_hidden 512 --trunk_layers 3 --trunk_hidden 128 --p 128 \
  --lambda_element 0.57 --lambda_enthalpy 0.002 --lambda_entropy 0.017 \
  --run_name dt2_phys_B > logs/dt2_phys_B.txt 2>&1
echo "=== B physics finished $(date), exit $? ==="