# rollout_test.py
"""
Rollout test: the DeepONet used like in CFD, many chemistry steps of size dt in a row,
each step starting from its own previous prediction (no transport, so the worst case).

For each starting state (t = 0 rows of the test file, the same number per run class):
  Cantera:   0D reactor from the starting state, state after every dt.
  model:     Phi_{n+1} = model(Phi_n, dt), with T0 = T_n, Y0 = Y_n (as in the training data,
             where the starting state of a run is its input) and phi from the elements of Y_n.
  one-shot:  model(Phi_0, n*dt) in one evaluation, for comparison (only if n*dt <= 1e-3 s).

Reported at log-spaced step numbers (median over the states):
  dT        |T_model - T_Cantera|  [K]
  E_major   mean relative error of CO, CO2, H2O, O2, CH4 (Y_true > 1e-8)  [%]
  dZ        largest change of an element mass fraction from the starting state (should be 0)
  dh_K      enthalpy change from the starting state, as a temperature, |h - h0| / 1500 J/(kg K)  [K]  (should be 0)
  dsumY     |sum_k Y_k - 1|  (should be 0)

  python rollout_test.py --runs dt2_size_B_br5x512_tr3x128_p128,dt2_phys_B --device cpu --threads 16
  python rollout_test.py --runs dt2_phys_B --dt 1e-5 --n_steps 100
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import cantera as ct
from fordypning.deeponet import DeepONetCRK

p = argparse.ArgumentParser()
p.add_argument("--runs", required=True, help="comma-separated run names in results/global")
p.add_argument("--test_csv", default="data/raw/Q_dt_test.csv")
p.add_argument("--n_per_class", type=int, default=100, help="starting states per run class (classes 1-4)")
p.add_argument("--dt", type=float, default=1e-6, help="chemistry step [s]")
p.add_argument("--n_steps", type=int, default=1000)
p.add_argument("--workers", type=int, default=16, help="processes for the Cantera reference")
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=None)
p.add_argument("--out", default="results/diagnostics/rollout")
args = p.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

MECH = "gri30.yaml"
P = 101325.0
T_END = 1e-3                      # time normalization of the Q_dt models (--tend fixed)
CP_REF = 1500.0                   # J/(kg K), enthalpy change -> temperature
MAJOR = ["CO", "CO2", "H2O", "O2", "CH4"]
gas = ct.Solution(MECH)
species = gas.species_names
y_cols = [f"Y_{s}" for s in species]
W = gas.molecular_weights                                            # kg/kmol
n_ke = np.array([[gas.n_atoms(k, e) for e in gas.element_names] for k in range(gas.n_species)])
A_e = gas.atomic_weights
major_k = [species.index(s) for s in MAJOR]

# step numbers where the errors are reported
report = np.unique(np.round(np.logspace(0, np.log10(args.n_steps), 13)).astype(int))


# ---- starting states: t = 0 rows, the same number per class
parts = []
for ch in pd.read_csv(args.test_csv, usecols=["traj_idx", "t", "T", "bin_idx"] + y_cols, chunksize=2_000_000):
    parts.append(ch[ch["t"] == 0])
starts = pd.concat(parts)
rng = np.random.default_rng(0)
starts = pd.concat([g.iloc[rng.choice(len(g), min(args.n_per_class, len(g)), replace=False)]
                    for _, g in starts.groupby("bin_idx")], ignore_index=True)
T_start = starts["T"].to_numpy()
Y_start = starts[y_cols].to_numpy()
cls = starts["bin_idx"].to_numpy()
n = len(starts)
print(f"{n} starting states, classes {pd.Series(cls).value_counts().sort_index().to_dict()}; "
      f"{args.n_steps} steps of {args.dt:g} s = {args.n_steps * args.dt:g} s", flush=True)


# ---- Cantera reference: the state at every reported step
def cantera_run(i):
    g = ct.Solution(MECH)
    g.TPY = T_start[i], P, Y_start[i]
    net = ct.ReactorNet([ct.IdealGasConstPressureReactor(g, clone=False)])
    out = np.empty((len(report), 1 + g.n_species))
    for j, k in enumerate(report):
        net.advance(k * args.dt)
        out[j, 0], out[j, 1:] = g.T, g.Y
    return out


t0 = time.time()
with Pool(args.workers) as pool:
    ref = np.stack(pool.map(cantera_run, range(n)))                 # (n, n_report, 1 + K)
print(f"Cantera reference: {time.time() - t0:.0f} s", flush=True)


# ---- physics checks (raw Y, no renormalization)
def element_fractions(Y):                                            # (m, K) -> (m, n_elements)
    return (Y / W) @ n_ke * A_e


def enthalpy(T, Y):                                                  # J/kg, sum_k Y_k h_k(T)
    h = np.empty(len(T))
    for i in range(len(T)):
        gas.TP = T[i], P
        h_k = gas.standard_enthalpies_RT * ct.gas_constant * T[i] / W   # J/kg per species
        h[i] = Y[i] @ h_k
    return h


def phi_of(Y):                                                       # as in training: from the elements, clipped
    phi = np.empty(len(Y))
    for i in range(len(Y)):
        gas.TPY = 1000.0, P, Y[i]
        phi[i] = gas.equivalence_ratio()
    return np.clip(np.nan_to_num(phi, nan=8.0, posinf=8.0), 0.5, 8.0)


Z0 = element_fractions(Y_start)
h0 = enthalpy(T_start, Y_start)


def metrics(T, Y, k_rep):
    """Errors against Cantera at report index k_rep, and conservation errors; one value per state."""
    T_ref, Y_ref = ref[:, k_rep, 0], ref[:, k_rep, 1:]
    ok = Y_ref[:, major_k] > 1e-8
    e = np.abs(Y[:, major_k] - Y_ref[:, major_k]) / np.where(ok, Y_ref[:, major_k], 1.0)
    return {"dT": np.abs(T - T_ref),
            "E_major": 100 * (e * ok).sum(1) / np.maximum(ok.sum(1), 1),
            "dZ": np.abs(element_fractions(Y) - Z0).max(1),
            "dh_K": np.abs(enthalpy(T, Y) - h0) / CP_REF,
            "dsumY": np.abs(Y.sum(1) - 1.0)}


# ---- models
rows, per_class = [], []
tt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=args.device)
for run in args.runs.split(","):
    ck = torch.load(f"results/global/{run}/model_bin0.pt", map_location=args.device)
    model = DeepONetCRK(**ck["kwargs"]).to(args.device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    P_t, tend_t = tt(np.full(n, P)), tt(np.full(n, T_END))

    def predict(T0, Y0, dt):
        with torch.no_grad():
            T, Y, _ = model(tt(Y0), tt(T0), tt(phi_of(Y0)), P_t, tt(np.full(n, dt)), tend_t)
        return T.cpu().numpy().astype(np.float64), Y.cpu().numpy().astype(np.float64)

    t0 = time.time()
    T, Y = T_start.copy(), Y_start.copy()
    j = 0
    for step in range(1, args.n_steps + 1):
        T, Y = predict(T, Y, args.dt)
        if step == report[j]:
            m = metrics(T, Y, j)
            rows.append({"run": run, "mode": "rollout", "step": step, "time_s": step * args.dt,
                         **{k: np.median(v) for k, v in m.items()},
                         "dT_mean": m["dT"].mean(), "E_major_mean": m["E_major"].mean()})
            if step == args.n_steps:
                for c in np.unique(cls):
                    s = cls == c
                    per_class.append({"run": run, "mode": "rollout", "class": c,
                                      **{k: np.median(v[s]) for k, v in m.items()}})
            j += 1
    print(f"{run}: rollout {time.time() - t0:.0f} s", flush=True)

    # one evaluation over the whole time, for comparison
    if args.n_steps * args.dt <= T_END * (1 + 1e-9):
        T1, Y1 = predict(T_start, Y_start, args.n_steps * args.dt)
        m = metrics(T1, Y1, len(report) - 1)
        rows.append({"run": run, "mode": "one-shot", "step": args.n_steps, "time_s": args.n_steps * args.dt,
                     **{k: np.median(v) for k, v in m.items()},
                     "dT_mean": m["dT"].mean(), "E_major_mean": m["E_major"].mean()})
        for c in np.unique(cls):
            s = cls == c
            per_class.append({"run": run, "mode": "one-shot", "class": c,
                              **{k: np.median(v[s]) for k, v in m.items()}})

R = pd.DataFrame(rows)
C = pd.DataFrame(per_class)
pd.set_option("display.width", 220)
fmt = lambda x: f"{x:.3g}"
print(f"\n=== median over {n} states (dT, dh_K in K; E_major in %) ===")
print(R.to_string(index=False, float_format=fmt))
print(f"\n=== per class after {args.n_steps} steps (1 no ign., 2 full, 3 partial, 4 burnt/relaxing) ===")
print(C.to_string(index=False, float_format=fmt))
tag = f"_dt{args.dt:g}_n{args.n_steps}"
R.to_csv(args.out + tag + ".csv", index=False)
C.to_csv(args.out + tag + "_by_class.csv", index=False)
print(f"\nsaved {args.out + tag}.csv, {args.out + tag}_by_class.csv")