# generate_D123.py
#
# Regenerates the three early data set versions (D1, D2, D3) with today's pipeline, so they
# can be compared with D4 (Q_dt_train.csv) and D5 (Q_dt3_train.csv) on the same test set.
# Only the way the starting states are chosen differs between the versions:
#   D1: 0D, ALL species random: every Y_k log-uniform in [1e-10, 1], renormalized to sum 1,
#       T uniform in the valid range.
#   D2: 0D, only the reactants random: fresh CH4/air mixtures (O2:N2 = 1:3.76), phi uniform in the
#       valid range, T uniform in the valid range.
#   D4: 100 % flame states (as the flame part of D3), no 0D states
#   D3: 70 % flame states (the 114 training flames in raw/flames_train.csv, T * U(0.9, 1.1),
#       composition kept) + 30 % D2 states.
# Every starting state must lie in the valid range of GRI-Mech 3.0 (T 900-2800 K, phi 0.04-5.88).
# From each starting state: 0D constant-pressure adiabatic reactor from t = 0 to 1e-3 s, saved at
# t = 0 and 32 log-spaced times from 1e-9 to 1e-3 s (same as generate_Q.py).
# Each run gets a class, c = (T(1e-3) - T0) / (T_eq - T0):
#   1 no ignition (c < 0.05), 2 full (c > 0.95), 3 partial, 4 burnt/relaxing (T_eq - T0 < 20 K);
#   runs that fail or blow up are removed.
# Only training files are written: the test set stays raw/Q_dt_test.csv for every version.
#
#   python generate_D123.py --workers 20                (all three)
#   python generate_D123.py --workers 20 --only D1      (one of them)
# Output: raw/Q_D1_train.csv, raw/Q_D2_train.csv, raw/Q_D3_train.csv

import os
import sys
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cantera as ct
import warnings
warnings.filterwarnings("ignore", message=".*outside valid range.*")   # equilibrate above 3000 K

MECH = "gri30.yaml"
FUEL = "CH4"
OXIDIZER = "O2:1, N2:3.76"
P = 101325.0                    # Pa

T_VALID = (900.0, 2800.0)       # K
PHI_VALID = (0.04, 5.88)        # equivalence ratio from the element composition
Y_LOG_MIN = -10                 # D1: log10 of the smallest random mass fraction
N_STARTS = 100_000              # starting states per data set
FLAME_SHARE = 0.7               # D3: share of flame states
FLAMES_TRAIN_CSV = "raw/flames_train.csv"
T_PERTURB = 0.1                 # flame states: T = T_flame * uniform(0.9, 1.1)
OVERSAMPLE = {"D1": 2.2, "D2": 1.05, "D3": 1.05, "D4": 1.05}   # extra starting states: some runs fail or blow up
                                # (D1: about 40 %), the short runs stop once N_STARTS runs are kept
SEEDS = {"D1": 101, "D2": 102, "D3": 103, "D4": 104}

DT_MIN, DT_MAX, N_DT = 1e-9, 1e-3, 32
SHORT_TIMES = np.r_[0.0, np.logspace(np.log10(DT_MIN), np.log10(DT_MAX), N_DT)]
C_NONE, C_FULL = 0.05, 0.95
DT_EQ_MIN = 20.0                # K
T_SANE = (200.0, 4000.0)        # K, outside: blow-up (run removed)

GAS = ct.Solution(MECH)
SPECIES = GAS.species_names
Y_COLS = [f"Y_{s}" for s in SPECIES]


def phi_of(gas):
    return gas.equivalence_ratio()          # from the elements, works for any composition


def is_valid(gas):
    return T_VALID[0] <= gas.T <= T_VALID[1] and PHI_VALID[0] <= phi_of(gas) <= PHI_VALID[1]


# ---- starting states ------------------------------------------------------
def all_species_random(n, rng):
    """D1: every species log-uniform, renormalized; T uniform in the valid range."""
    out = []
    while len(out) < n:
        Y = 10.0 ** rng.uniform(Y_LOG_MIN, 0, len(SPECIES))
        T = rng.uniform(*T_VALID)
        GAS.TPY = T, P, Y / Y.sum()
        if is_valid(GAS):
            out.append((T, GAS.Y.copy(), "random_all"))
    return out


def reactants_random(n, rng):
    """D2: fresh CH4/air mixture, phi and T uniform in the valid range."""
    out = []
    while len(out) < n:
        T, phi = rng.uniform(*T_VALID), rng.uniform(*PHI_VALID)
        GAS.TP = T, P
        GAS.set_equivalence_ratio(phi, FUEL, OXIDIZER)
        if is_valid(GAS):
            out.append((T, GAS.Y.copy(), "fresh"))
    return out


def flame_states(n, rng):
    """Flame grid points with T * U(0.9, 1.1), composition kept, drawn at random until n are valid."""
    flames = pd.read_csv(FLAMES_TRAIN_CSV)
    T_f, Y_f = flames["T"].to_numpy(), flames[Y_COLS].to_numpy()
    out = []
    while len(out) < n:
        i = rng.integers(len(flames))
        T = T_f[i] * rng.uniform(1 - T_PERTURB, 1 + T_PERTURB)
        GAS.TPY = T, P, Y_f[i]
        if is_valid(GAS):
            out.append((T, GAS.Y.copy(), "flame"))
    return out


def starting_states(name):
    rng = np.random.default_rng(SEEDS[name])
    n = int(OVERSAMPLE[name] * N_STARTS)
    if name == "D1":
        return all_species_random(n, rng)
    if name == "D2":
        return reactants_random(n, rng)
    if name == "D4":
        return flame_states(n, rng)
    n_flame = int(round(FLAME_SHARE * n))
    states = flame_states(n_flame, rng) + reactants_random(n - n_flame, rng)
    return [states[i] for i in rng.permutation(len(states))]


# ---- short runs -------------------------------------------------------------
def _init_worker():
    global _gas
    _gas = ct.Solution(MECH)


def short_run(args):
    """Starting state -> T, Y at SHORT_TIMES, phi, class (None if the run fails or blows up)."""
    T0, Y0 = args
    gas = _gas
    try:
        gas.TPY = T0, P, Y0
        phi = phi_of(gas)
        gas.equilibrate("HP")
        T_eq = gas.T
        gas.TPY = T0, P, Y0
        net = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas, clone=False)])
        out = np.empty((len(SHORT_TIMES), 1 + gas.n_species))
        for i, t in enumerate(SHORT_TIMES):
            if t > 0:
                net.advance(t)
            out[i, 0], out[i, 1:] = gas.T, gas.Y
    except ct.CanteraError:
        return None
    if not (T_SANE[0] <= out[:, 0].min() and out[:, 0].max() <= T_SANE[1]):
        return None
    if T_eq - T0 < DT_EQ_MIN:
        cls = 4
    else:
        c = (out[-1, 0] - T0) / (T_eq - T0)
        cls = 1 if c < C_NONE else (2 if c > C_FULL else 3)
    return phi, T_eq, cls, out


def write_short_runs(path, states, workers):
    """Same columns as raw/Q_dt_train.csv; bin_idx = class of the run. Stops after N_STARTS kept runs."""
    n_fail, rows, header, j_out = 0, [], True, 0
    with Pool(workers, initializer=_init_worker) as pool:
        for j, res in enumerate(pool.imap(short_run, [(T, Y) for T, Y, _ in states], chunksize=64)):
            if res is None:
                n_fail += 1
            else:
                phi, T_eq, cls, out = res
                d = pd.DataFrame(out, columns=["T"] + Y_COLS)
                d.insert(0, "traj_idx", j_out)
                d.insert(1, "t", SHORT_TIMES)
                d.insert(3, "P", P)
                d.insert(4, "T0", states[j][0])
                d.insert(5, "phi", phi)
                d.insert(6, "t_ign", np.nan)
                d.insert(7, "ignited", cls in (2, 3))
                d.insert(8, "bin_idx", cls)
                d.insert(9, "T_eq", T_eq)
                d.insert(10, "source", states[j][2])
                rows.append(d)
                j_out += 1
            done = j_out == N_STARTS
            if (j + 1) % 5000 == 0 or j + 1 == len(states) or done:     # write in chunks, keeps memory low
                if rows:
                    pd.concat(rows).to_csv(path, mode="w" if header else "a", header=header, index=False)
                    header, rows = False, []
                print(f"  {j + 1} short runs done, {j_out} kept", flush=True)
            if done:
                break
    return j_out, n_fail


def main():
    os.makedirs("raw", exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    names = [sys.argv[sys.argv.index("--only") + 1]] if "--only" in sys.argv else ["D1", "D2", "D3"]
    for name in names:
        t_start = time.time()
        states = starting_states(name)
        src = pd.Series([s for _, _, s in states]).value_counts().to_dict()
        print(f"[{name}] {len(states)} starting states: {src}", flush=True)
        path = f"raw/Q_{name}_train.csv"
        n_ok, n_fail = write_short_runs(path, states, workers)
        cls = pd.read_csv(path, usecols=["traj_idx", "bin_idx"]).drop_duplicates("traj_idx")["bin_idx"]
        share = (cls.value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
        print(f"[{name}] saved {path}: {n_ok} runs, {n_fail} failed, classes [%] {share} "
              f"({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
