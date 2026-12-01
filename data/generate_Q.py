# generate_Q.py
#
# Training data for the chemistry step of CFD: state + dt -> state after dt.
# Starting states are collected from 1D flame solutions and from 0D simulations:
#   - 1D: every grid point of the premixed and counterflow flames (generate_P.py),
#     N_COPIES times, each copy with T perturbed by a random factor 0.9-1.1.
#   - 0D: random fresh mixtures (T0, phi), simulated from 0 to 0.5 s. From each
#     trajectory we take several states along the way (incl. t = 0), more of
#     them around ignition.
# Only starting states inside the valid range of GRI-Mech 3.0 are kept
# (T 900-2800 K, phi 0.04-5.88), then N_FLAME flame and N_0D 0D states are drawn.
# From each starting state we run a 0D reactor from t = 0 to 1e-3 s and save the
# state at t = 0 and at 32 log-spaced times from 1e-9 to 1e-3 s.
# Each run gets a class (what happens within 1e-3 s):
#   1 no ignition, 2 full ignition, 3 partial ignition, 4 already burnt / relaxing,
#   5 failed / blow-up (counted and removed).
# Train and test use different flames (generate_P.py) and seeds.
# Version 3 (4x data): only the training set is made, with a new seed and more flames;
# the test set raw/Q_dt_test.csv from the previous version is kept, so results stay comparable.
#
#     python generate_Q.py --workers 20   ->  raw/Q_dt3_train.csv

import os
import sys
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cantera as ct

MECH = "gri30.yaml"
FUEL = "CH4"
OXIDIZER = "O2:1, N2:3.76"
P = 101325.0                    # Pa
# valid range of GRI-Mech 3.0 (optimization targets): every starting state must lie inside
T_VALID = (900.0, 2800.0)        # K
PHI_VALID = (0.04, 5.88)         # equivalence ratio from the element composition

# 0D long runs (source of 0D starting states)
T0_RANGE = (900.0, 2000.0)       # K, fresh mixtures
PHI_RANGE = PHI_VALID
LONG_TIME = 0.5                  # s
N_LONG_TRAIN = 80000             # trajectories
N_LONG_TEST = 4000

# 1D flames (source of flame starting states)
FLAMES_TRAIN_CSV = "raw/flames_train3.csv"
FLAMES_TEST_CSV = "raw/flames_test.csv"
T_PERTURB = 0.1                  # T = T_flame * uniform(0.9, 1.1)
N_COPIES = 20                    # copies of every flame point (each with its own T perturbation)

# how many starting states
N_FLAME = {"train": 560000, "test": 14000}
N_0D = {"train": 320000, "test": 8000}

# short runs (the training data)
DT_MIN = 1e-9                    # s
DT_MAX = 1e-3                    # s
N_DT = 32                        # saved times between DT_MIN and DT_MAX
DTDT_THRESHOLD = 1e5             # K/s, ignition time from the scout pass

# classes of the short runs (c = (T_end - T0) / (T_eq - T0))
C_NONE = 0.05                    # c below: no ignition
C_FULL = 0.95                    # c above: full ignition, in between: partial
DT_EQ_MIN = 20.0                 # K, T_eq - T0 below: already burnt / relaxing
T_SANE = (200.0, 4000.0)         # K, outside: blow-up (run removed)

TRAIN_SEED = 4242                # version 2 used 42
TEST_SEED = 1337


# create the long run 0d runs and pick the potential starting states
def sample_fresh_mixtures(n, seed):
    rng = np.random.default_rng(seed)
    T0 = rng.uniform(*T0_RANGE, n)
    phi = rng.uniform(*PHI_RANGE, n)
    return T0, phi


def scout_ignition(gas, T0, Y0, end_time=LONG_TIME, n_steps=5000):
    """Time of the fastest temperature rise; nan if it is below DTDT_THRESHOLD."""
    gas.TPY = T0, P, Y0
    net = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas, clone=False)])
    t_prev, T_prev = 0.0, gas.T
    t_peak, max_dTdt = np.nan, 0.0
    for _ in range(n_steps):
        t = net.step()
        if t > t_prev and (gas.T - T_prev) / (t - t_prev) > max_dTdt:
            max_dTdt = (gas.T - T_prev) / (t - t_prev)
            t_peak = 0.5 * (t + t_prev)
        t_prev, T_prev = t, gas.T
        if t >= end_time:
            break
    return t_peak if max_dTdt > DTDT_THRESHOLD else np.nan


def pick_times(t_ign):
    """ t = 0 plus 14 times along the trajectory, more around ign"""
    if np.isnan(t_ign):
        return np.r_[0.0, np.logspace(-6, np.log10(LONG_TIME), 14)]
    lo, hi = 0.3 * t_ign, min(3 * t_ign, LONG_TIME)
    before = np.logspace(-6, np.log10(lo), 5, endpoint=False) if lo > 1e-6 else []
    around = np.linspace(lo, hi, 7)
    after = np.logspace(np.log10(hi), np.log10(LONG_TIME), 3)[1:]
    return np.unique(np.r_[0.0, before, around, after])    # no time twice: Cantera cannot advance to the time it is at


def long_run_states(gas, T0, phi):
    """Fresh mixture at T0, phi -> the states at pick_times()."""
    gas.TP = T0, P
    gas.set_equivalence_ratio(phi, FUEL, OXIDIZER)
    Y0 = gas.Y.copy()
    t_ign = scout_ignition(gas, T0, Y0)                   # nan if no ignition

    gas.TPY = T0, P, Y0
    net = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas, clone=False)])
    states = []
    for t in pick_times(t_ign):
        if t > 0:
            net.advance(t)
        states.append((t, gas.T, gas.Y.copy()))
    return t_ign, states
# ----------------------------------------------------------------------


# Generate the flame starting potential states and filter them to the valid range
Y_COLS = [f"Y_{s}" for s in ct.Solution(MECH).species_names]


def phi_of(Y):
    """Equivalence ratio of each composition, from its elements (also for burnt gas)."""
    gas = ct.Solution(MECH)
    phi = np.empty(len(Y))
    for i, y in enumerate(Y):
        gas.TPY = 1000.0, P, y               # T does not matter for phi
        phi[i] = gas.equivalence_ratio()
    return phi


def is_valid(T, phi):
    """Inside the GRI-Mech range in T and phi."""
    return (T >= T_VALID[0]) & (T <= T_VALID[1]) & (phi >= PHI_VALID[0]) & (phi <= PHI_VALID[1])


def flame_candidates(path, seed):
    """Every flame grid point N_COPIES times, each copy with its own T perturbation."""
    flames = pd.read_csv(path)
    Y = flames[Y_COLS].to_numpy()
    phi = phi_of(Y)                           # once per point: phi does not change with T
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(N_COPIES):
        T = flames["T"].to_numpy() * rng.uniform(1 - T_PERTURB, 1 + T_PERTURB, len(flames))
        parts.append(pd.DataFrame({"source": "flame", "id": flames["case_id"].to_numpy(), "T": T, "phi": phi}))
    meta = pd.concat(parts, ignore_index=True)
    return pd.concat([meta, pd.DataFrame(np.tile(Y, (N_COPIES, 1)), columns=Y_COLS)], axis=1)


def long_run_candidates(long_runs, phis):
    """All states taken along the 0D long runs (phi = phi of the run: a closed reactor keeps its elements)."""
    rows = [(traj, T, phi, Y) for traj, ((_, states), phi) in enumerate(zip(long_runs, phis))
            for _, T, Y in states]
    meta = pd.DataFrame({"source": "0D", "id": [r[0] for r in rows], "T": [r[1] for r in rows],
                         "phi": [r[2] for r in rows]})
    return pd.concat([meta, pd.DataFrame(np.array([r[3] for r in rows]), columns=Y_COLS)], axis=1)
# ----------------------------------------------------------------------

_gas = None


def _init_worker():
    global _gas
    _gas = ct.Solution(MECH)


def _long(args):
    T0, phi = args
    try:
        return long_run_states(_gas, T0, phi)
    except ct.CanteraError:
        return np.nan, []


# draw the starting states: keep the valid candidates, then draw n at random
def draw(cands, n, seed, label):
    """Keep the valid candidates, then draw n of them at random."""
    T, phi = cands["T"].to_numpy(), cands["phi"].to_numpy()
    ok = is_valid(T, phi)
    src = cands["source"].iloc[0]
    print(f"[{label}] {src}: {len(cands)} candidates, {ok.sum()} valid "
          f"(T out of range {(~is_valid(T, np.ones(len(T)))).sum()}, "
          f"phi out of range {(~is_valid(np.full(len(T), 1000.0), phi)).sum()})", flush=True)
    idx = np.flatnonzero(ok)
    if len(idx) < n:
        print(f"[{label}] {src}: only {len(idx)} valid, using all of them", flush=True)
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, min(n, len(idx)), replace=False)
    return cands.iloc[np.sort(pick)].reset_index(drop=True)
# ----------------------------------------------------------------------


# short 0D run from each starting state, and its class
SHORT_TIMES = np.r_[0.0, np.logspace(np.log10(DT_MIN), np.log10(DT_MAX), N_DT)]
CLASS_NAMES = {1: "no ignition", 2: "full ignition", 3: "partial ignition",
               4: "burnt / relaxing", 5: "failed / blow-up"}


def run_class(T0, T_end, T_eq):
    """Class of a run from its start, end and equilibrium temperature (see the header)."""
    if T_eq - T0 < DT_EQ_MIN:                     # nothing left to burn, or T0 above T_eq
        return 4
    c = (T_end - T0) / (T_eq - T0)                # progress towards equilibrium
    if c < C_NONE:
        return 1
    return 2 if c > C_FULL else 3


def short_run(gas, T, Y):
    """Starting state (T, Y) -> T and Y at SHORT_TIMES, phi, ignition time (nan if none), T_eq, class."""
    t_ign = scout_ignition(gas, T, Y, DT_MAX)
    gas.TPY = T, P, Y
    phi = gas.equivalence_ratio()                 # from the elements, also works for burnt states
    gas.equilibrate("HP")                         # adiabatic equilibrium at constant pressure
    T_eq = gas.T
    gas.TPY = T, P, Y
    net = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas, clone=False)])
    out = np.empty((len(SHORT_TIMES), 1 + gas.n_species))
    for i, t in enumerate(SHORT_TIMES):
        if t > 0:
            net.advance(t)
        out[i, 0] = gas.T
        out[i, 1:] = gas.Y
    if not np.isfinite(out).all() or out[:, 0].min() < T_SANE[0] or out[:, 0].max() > T_SANE[1]:
        return None                               # blow-up: class 5
    return t_ign, phi, T_eq, run_class(T, out[-1, 0], T_eq), out


def _short(args):
    T, Y = args
    try:
        return short_run(_gas, T, Y)
    except ct.CanteraError:
        return None                               # failed: class 5


def write_short_runs(path, starts, workers):
    """Same columns as the old Q files, one trajectory (traj_idx) per starting state.
    T0 = starting T, bin_idx = class of the run (so final_state_metric --by_bin reports per class)."""
    Y0 = starts[Y_COLS].to_numpy()
    counts = {k: 0 for k in CLASS_NAMES}
    rows, header = [], True
    with Pool(workers, initializer=_init_worker) as pool:
        for j, res in enumerate(pool.imap(_short, zip(starts["T"], Y0), chunksize=64)):
            if res is None:
                counts[5] += 1
            else:
                t_ign, phi, T_eq, cls, out = res
                counts[cls] += 1
                d = pd.DataFrame(out, columns=["T"] + Y_COLS)
                d.insert(0, "traj_idx", j)
                d.insert(1, "t", SHORT_TIMES)
                d.insert(3, "P", P)
                d.insert(4, "T0", starts["T"].iloc[j])
                d.insert(5, "phi", phi)
                d.insert(6, "t_ign", t_ign)
                d.insert(7, "ignited", cls in (2, 3))
                d.insert(8, "bin_idx", cls)
                d.insert(9, "T_eq", T_eq)
                d.insert(10, "source", starts["source"].iloc[j])
                d.insert(11, "source_id", starts["id"].iloc[j])
                rows.append(d)
            if (j + 1) % 5000 == 0 or j + 1 == len(starts):     # write in chunks, keeps memory low
                if rows:
                    pd.concat(rows).to_csv(path, mode="w" if header else "a", header=header, index=False)
                    header, rows = False, []
                print(f"  {j + 1}/{len(starts)} short runs done", flush=True)
    return counts
# ----------------------------------------------------------------------


def main():
    os.makedirs("raw", exist_ok=True)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    # only the training set: the test set of version 2 (raw/Q_dt_test.csv) is kept
    for label, n_long, flames_csv, seed in [("train", N_LONG_TRAIN, FLAMES_TRAIN_CSV, TRAIN_SEED)]:
        t_start = time.time()

        # 0D candidates: states along the long runs
        T0, phi = sample_fresh_mixtures(n_long, seed)
        long_runs = []
        with Pool(workers, initializer=_init_worker) as pool:
            for i, run in enumerate(pool.imap(_long, zip(T0, phi), chunksize=16)):
                long_runs.append(run)
                if (i + 1) % 1000 == 0:
                    print(f"[{label}] {i + 1}/{n_long} long runs done", flush=True)
        cands_0d = long_run_candidates(long_runs, phi)

        # flame candidates, then the valid starting states from both sources
        cands_flame = flame_candidates(flames_csv, seed)
        starts = pd.concat([draw(cands_flame, N_FLAME[label], seed, label),
                            draw(cands_0d, N_0D[label], seed, label)], ignore_index=True)
        print(f"[{label}] {len(starts)} starting states: "
              f"{starts['source'].value_counts().to_dict()}", flush=True)

        # short runs
        path = f"raw/Q_dt3_{label}.csv"
        counts = write_short_runs(path, starts, workers)
        print(f"[{label}] saved {path} ({time.time() - t_start:.0f} s). Classes:", flush=True)
        for k, name in CLASS_NAMES.items():
            print(f"    {k} {name:18s} {counts[k]:7d}  ({100 * counts[k] / len(starts):.1f} %)", flush=True)


if __name__ == "__main__":
    main()