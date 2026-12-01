"""
Steady 1D flames, every grid point is one state (T, Y): source of the flame starting states.

    python generate_P.py --workers 20

Premixed:      FreeFlame for each (phi, T_in).
Non-premixed:  CounterflowDiffusionFlame (CH4 vs air) for each (oxidizer mass flux, T_in).
Output: raw/flames_train3.csv (train flames) and raw/flames_test.csv (test flames, only made
if the file does not exist yet, so the test set stays the same). One row per grid point.
The train grid leaves out every phi, T_in and mass flux of the test flames.
The original reference distribution raw/flames_P.csv (32 flames) is not touched.
"""
import os
import time
import numpy as np
import pandas as pd
import cantera as ct
import sys
from multiprocessing import Pool

MECH = "gri30.yaml"
FUEL = "CH4"
OXIDIZER = "O2:1, N2:3.76"
P = ct.one_atm

# train flames: fine grids without the test values
PREMIXED_PHI = [phi for phi in np.round(np.arange(0.5, 1.701, 0.05), 2)
                if phi not in (0.55, 0.85, 1.15, 1.45)]                        # 21 values
PREMIXED_T_IN = [T for T in np.arange(300.0, 801.0, 50.0) if T not in (350.0, 650.0)]   # K, 9 values
COUNTERFLOW_MDOT_OX = [0.05, 0.06, 0.071, 0.085, 0.102, 0.122, 0.145, 0.174, 0.208, 0.297, 0.354,
                       0.423, 0.506, 0.604, 0.722, 1.031, 1.232, 1.472, 1.759, 2.101, 2.511, 3.0]
                                          # kg/m2/s, 24 log-spaced values 0.05-3.0 without the two next to 0.25 and 0.85
COUNTERFLOW_T_IN = [300.0, 350.0, 450.0, 500.0, 550.0, 650.0, 700.0]          # K, both inlets

# test flames: values in between, never used for training
TEST_PREMIXED_PHI = [0.55, 0.85, 1.15, 1.45]
TEST_PREMIXED_T_IN = [350.0, 650.0]
TEST_COUNTERFLOW_MDOT_OX = [0.25, 0.85]
TEST_COUNTERFLOW_T_IN = [400.0, 600.0]


def premixed_flame(phi, T_in):
    gas = ct.Solution(MECH)
    gas.TP = T_in, P
    gas.set_equivalence_ratio(phi, FUEL, OXIDIZER)
    f = ct.FreeFlame(gas, width=0.03)
    f.set_refine_criteria(ratio=3, slope=0.06, curve=0.12)
    f.solve(loglevel=0, auto=True)
    return f


def counterflow_flame(mdot_ox, T_in):
    gas = ct.Solution(MECH)
    gas.TP = T_in, P
    f = ct.CounterflowDiffusionFlame(gas, width=0.02)
    f.fuel_inlet.X, f.fuel_inlet.T = f"{FUEL}:1", T_in
    f.oxidizer_inlet.X, f.oxidizer_inlet.T = OXIDIZER, T_in
    # equal momentum flux rho*u^2 at both inlets
    rho_f = ct.Solution(MECH, transport_model=None)
    rho_f.TPX = T_in, P, f"{FUEL}:1"
    rho_o = ct.Solution(MECH, transport_model=None)
    rho_o.TPX = T_in, P, OXIDIZER
    f.oxidizer_inlet.mdot = mdot_ox
    f.fuel_inlet.mdot = mdot_ox * np.sqrt(rho_f.density / rho_o.density)
    f.set_refine_criteria(ratio=3, slope=0.1, curve=0.2)
    f.solve(loglevel=0, auto=True)
    return f


def flame_rows(f, flame_type, case_id, **params):
    df = pd.DataFrame(f.Y.T, columns=[f"Y_{s}" for s in f.gas.species_names])
    df.insert(0, "T", f.T)
    df.insert(0, "x", f.grid)
    for k, v in reversed(list(params.items())):
        df.insert(0, k, v)
    df.insert(0, "case_id", case_id)
    df.insert(0, "flame_type", flame_type)
    return df

TRAIN_CSV = "raw/flames_train3.csv"
TEST_CSV = "raw/flames_test.csv"
TEST_ID_OFFSET = 1000             # test flames get case_id 1000, 1001, ... (never the same as a train flame)


def make_cases(phis, T_ins, mdots, T_ins_cf):
    """List of (kind, parameters): every premixed (phi, T_in) and every counterflow (mdot, T_in)."""
    cases = [("premixed", dict(phi=float(phi), T_in=T)) for phi in phis for T in T_ins]
    cases += [("counterflow", dict(mdot_ox=m, T_in=T)) for m in mdots for T in T_ins_cf]
    return cases


def run_case(args):
    """Solve one flame. Returns (case_id, rows or None, message)."""
    case_id, kind, params = args
    t0 = time.time()
    try:
        f = premixed_flame(**params) if kind == "premixed" else counterflow_flame(**params)
    except ct.CanteraError as e:
        return case_id, None, f"{kind} {params}: FAILED ({str(e).splitlines()[0][:80]})"
    if f.T.max() < 1500:                          # extinguished counterflow flame
        return case_id, None, f"{kind} {params}: extinguished (T max {f.T.max():.0f} K), skipped"
    return case_id, flame_rows(f, kind, case_id, **params), \
        f"{kind} {params}: {len(f.grid)} points, T max {f.T.max():.0f} K ({time.time() - t0:.0f} s)"


def main():
    os.makedirs("raw", exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    sets = [("train", make_cases(PREMIXED_PHI, PREMIXED_T_IN, COUNTERFLOW_MDOT_OX, COUNTERFLOW_T_IN), 0, TRAIN_CSV),
            ("test", make_cases(TEST_PREMIXED_PHI, TEST_PREMIXED_T_IN, TEST_COUNTERFLOW_MDOT_OX,
                                TEST_COUNTERFLOW_T_IN), TEST_ID_OFFSET, TEST_CSV)]
    for label, cases, id0, out_csv in sets:
        if label == "test" and os.path.exists(out_csv):
            print(f"[test] {out_csv} exists, kept as it is (same test flames as before)", flush=True)
            continue
        jobs = [(id0 + i, kind, params) for i, (kind, params) in enumerate(cases)]
        parts = []
        with Pool(workers) as pool:
            for n, (case_id, rows, msg) in enumerate(pool.imap_unordered(run_case, jobs), 1):
                print(f"[{label}] {n}/{len(jobs)} {msg}", flush=True)
                if rows is not None:
                    parts.append(rows)
        out = pd.concat(parts, ignore_index=True).sort_values(["case_id", "x"])
        out.to_csv(out_csv, index=False)
        print(f"[{label}] saved {len(out)} states from {len(parts)} flames to {out_csv}", flush=True)

if __name__ == "__main__":
    main()