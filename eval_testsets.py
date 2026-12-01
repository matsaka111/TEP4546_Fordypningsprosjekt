# eval_testsets.py
#
# Tests saved DeepONet models on the test sets. Only reads the models; nothing in
# results/global/<run>/ is changed.
#
# Test sets (data/raw/):
#   random  Q_test_random.csv  10k runs, all species random (as D1)        -> T1
#   fresh   Q_test_fresh.csv   10k runs, fresh CH4/air mixtures (as D2)    -> T2
#   flame   Q_test_flame.csv   10k runs, states of the 12 test flames      -> T3
#   old     Q_dt_test.csv      22k runs, the original test set (14k flame + 8k 0D-run states)
#
# For every run of a test set the model predicts the state at all saved times
# (t = 0 is the exact starting state, as in train_global.py), directly from the starting state.
#
# Metrics at the final time (Delta t = 1e-3 s), per test run j:
#   E_j     = mean over T and the 11 tracked species (Y_true > 1e-8) of |pred - true| / true  [%]
#   E_all_j = the same over all 53 species (Y_true > 1e-8), without T                         [%]
#   eT_j    = |T_pred - T_true| / T_true                                                      [%]
#   dsumY_j = |sum_k Y_pred,k - 1|
#   dZ_j    = max over the elements C, H, O, N, Ar of |Z_e(Y_pred) - Z_e(Y_0)|
#   dh_j    = |h(T_pred, Y_pred) - h(T_0, Y_0)| / cp_ref  [K],  cp_ref = 1.5 kJ/(kg K)
# Entropy along the predicted trajectory (same definition as train_global.py):
#   s_viol_j   = share of the steps between consecutive saved times where s decreases by more
#                than S_TOL = 1e-5 kJ/(kg K)
#   s_viol_K_j = largest such decrease, as an equivalent temperature T * ds / cp_ref  [K]
# Reported per model, test set and class (all, 1 no ignition, 2 full, 3 partial, 4 burnt):
# the median of each quantity, and the share of runs with E > 10 %.
#
#   python eval_testsets.py --all                       every finished DeepONet run (see find_runs)
#   python eval_testsets.py --runs data_D5_B,data_D6_G  only these
# Output:
#   results/diagnostics/eval_all.csv                  one row per model x test set x class
#   results/diagnostics/eval_all/<run>__<test>.npz     per-run values (for the error distributions)

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import cantera as ct

from fordypning.deeponet import DeepONetCRK

p = argparse.ArgumentParser()
p.add_argument("--runs", default=None, help="comma-separated run names in results/global")
p.add_argument("--all", action="store_true", help="every finished DeepONet run, see find_runs()")
p.add_argument("--tests", default="random,fresh,flame,old")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out", default="results/diagnostics/eval_all.csv")
args = p.parse_args()

TEST_FILES = {"random": "data/raw/Q_test_random.csv", "fresh": "data/raw/Q_test_fresh.csv",
              "flame": "data/raw/Q_test_flame.csv", "old": "data/raw/Q_dt_test.csv"}
T_END = 1e-3
CP_REF = 1.5            # kJ/(kg K), as in train_global.py
S_TOL = 1e-5            # kJ/(kg K), as in train_global.py
R = 8.314462618         # kJ/(kmol K)
P_ATM = ct.one_atm
TRACKED = ["CO", "CH4", "O2", "C2H2", "H2O", "CO2", "CH2O", "H2O2", "OH", "C2H6", "NO"]

gas = ct.Solution("gri30.yaml")
species = gas.species_names
y_cols = [f"Y_{s}" for s in species]
tracked = [species.index(s) for s in TRACKED]
W = gas.molecular_weights                                        # kg/kmol
A_el = np.array([[gas.n_atoms(k, e) * gas.atomic_weight(e) / W[k] for e in gas.element_names]
                 for k in range(gas.n_species)])                 # Z = Y @ A_el
coeffs = np.array([gas.species(k).thermo.coeffs for k in range(gas.n_species)])   # NASA-7
T_mid, a_hi, a_lo = coeffs[:, 0], coeffs[:, 1:8], coeffs[:, 8:15]


def nasa(T):
    """Per state and species: h0/(R T) and s0/R from the NASA-7 polynomials."""
    T = T[:, None]
    a = np.where((T > T_mid)[..., None], a_hi, a_lo)              # (n, species, 7)
    h = (a[..., 0] + a[..., 1] * T / 2 + a[..., 2] * T**2 / 3 + a[..., 3] * T**3 / 4
         + a[..., 4] * T**4 / 5 + a[..., 5] / T)
    s = (a[..., 0] * np.log(T) + a[..., 1] * T + a[..., 2] * T**2 / 2 + a[..., 3] * T**3 / 3
         + a[..., 4] * T**4 / 4 + a[..., 6])
    return h, s


def enthalpy(T, Y):
    """Mixture specific enthalpy [kJ/kg]."""
    h, _ = nasa(T)
    return (Y / W * h).sum(1) * R * T


def entropy(T, Y, P):
    """Mixture specific entropy [kJ/(kg K)]; Y renormalized to sum 1 (as train_global.py)."""
    Y = np.clip(Y, 0.0, None)
    Y = Y / np.maximum(Y.sum(1, keepdims=True), 1e-12)
    _, s0 = nasa(T)
    n = Y / W
    X = n / n.sum(1, keepdims=True)
    return (n * (s0 - np.log(np.maximum(X, 1e-30) * (P[:, None] / P_ATM)))).sum(1) * R


def load_test(path):
    d = pd.read_csv(path).sort_values(["traj_idx", "t"], kind="stable")
    times = np.sort(d["t"].unique())
    n = d["traj_idx"].nunique()
    assert len(d) == n * len(times), f"{path}: not every run has the same saved times"
    first = d[d["t"] == 0]
    return {"times": times, "n": n,
            "T": d["T"].to_numpy().reshape(n, len(times)),
            "Y": d[y_cols].to_numpy().reshape(n, len(times), len(species)),
            "T0": first["T"].to_numpy(np.float32), "Y0": first[y_cols].to_numpy(np.float32),
            "phi": first["phi"].to_numpy(np.float32),             # as stored, same as train_global.py
            "P": first["P"].to_numpy(np.float32),
            "cls": first["bin_idx"].to_numpy().astype(int)}


def find_runs():
    """Finished DeepONet runs that predict any time up to 1e-3 s: one model (n_bins 1),
    --tend fixed, not --fixed_dt (that model only knows one step size)."""
    runs = []
    for d in sorted(Path("results/global").iterdir()):
        if not (d / "model_bin0.pt").exists() or not (d / "config.json").exists():
            continue
        cfg = json.load(open(d / "config.json"))
        a = cfg.get("args", {})
        finished = bool(cfg.get("stop")) or bool(cfg.get("eval_only"))   # stopped run: tested with --eval_only
        if a.get("arch") == "deeponet" and a.get("n_bins") == 1 and a.get("tend") == "fixed" \
                and not a.get("fixed_dt") and finished:
            runs.append(d.name)
    return runs


runs = find_runs() if args.all else args.runs.split(",")
print(f"{len(runs)} runs: {', '.join(runs)}", flush=True)
tests = {}
for name in args.tests.split(","):
    if Path(TEST_FILES[name]).exists():
        tests[name] = load_test(TEST_FILES[name])
        s = tests[name]
        s["h0"] = enthalpy(s["T0"].astype(float), s["Y0"].astype(float))
        s["Z0"] = s["Y0"].astype(float) @ A_el
        print(f"test set {name}: {s['n']} runs, {len(s['times'])} saved times", flush=True)
    else:
        print(f"test set {name}: {TEST_FILES[name]} not found, skipped", flush=True)

out_dir = Path(args.out).with_suffix("")
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for run in runs:
    ck = torch.load(f"results/global/{run}/model_bin0.pt", map_location=args.device)
    model = DeepONetCRK(**ck["kwargs"]).to(args.device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    g = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=args.device)
    for name, s in tests.items():
        n, nt = s["n"], len(s["times"])
        T_p = np.empty((n, nt))
        Y_p = np.empty((n, nt, len(species)))
        T_p[:, 0], Y_p[:, 0] = s["T0"], s["Y0"]                 # t = 0: the starting state itself
        with torch.no_grad():
            for it in range(1, nt):
                for i in range(0, n, 16384):
                    sl = slice(i, i + 16384)
                    m = len(s["T0"][sl])
                    Tb, Yb, _ = model(g(s["Y0"][sl]), g(s["T0"][sl]), g(s["phi"][sl]), g(s["P"][sl]),
                                      g(np.full(m, s["times"][it], np.float32)),
                                      g(np.full(m, T_END, np.float32)))
                    T_p[sl, it], Y_p[sl, it] = Tb.cpu().numpy(), Yb.cpu().numpy()
        # final state
        Tf, Yf, Tt, Yt = T_p[:, -1], Y_p[:, -1], s["T"][:, -1], s["Y"][:, -1]
        eT = np.abs(Tf - Tt) / Tt
        ok = Yt > 1e-8
        eY = np.where(ok, np.abs(Yf - Yt) / np.where(ok, Yt, 1.0), 0.0)
        E = 100 * (eT + eY[:, tracked].sum(1)) / (1 + ok[:, tracked].sum(1))
        E_all = 100 * eY.sum(1) / np.maximum(ok.sum(1), 1)
        dsumY = np.abs(Yf.sum(1) - 1.0)
        dZ = np.abs(Yf @ A_el - s["Z0"]).max(1)
        dh = np.abs(enthalpy(Tf, Yf) - s["h0"]) / CP_REF
        # entropy along the predicted trajectory
        sp = entropy(T_p.reshape(-1), Y_p.reshape(-1, len(species)),
                     np.repeat(s["P"].astype(float), nt)).reshape(n, nt)
        ds = np.diff(sp, axis=1)
        bad = ds < -S_TOL
        s_viol = bad.mean(1)
        s_viol_K = np.where(bad, -ds * T_p[:, 1:] / CP_REF, 0.0).max(1)
        np.savez_compressed(out_dir / f"{run}__{name}.npz", cls=s["cls"], E=E, E_all=E_all,
                            eT=100 * eT, eY_tracked=100 * eY[:, tracked], tracked=np.array(TRACKED),
                            dsumY=dsumY, dZ=dZ, dh_K=dh, s_viol=s_viol, s_viol_K=s_viol_K)
        for c in ["all", 1, 2, 3, 4]:
            m = np.ones(n, bool) if c == "all" else s["cls"] == c
            if m.sum() == 0:
                continue
            rows.append({"run": run, "test": name, "class": c, "n": int(m.sum()),
                         "E_median_%": np.median(E[m]), "share_E>10%": 100 * np.mean(E[m] > 10),
                         "eT_median_%": 100 * np.median(eT[m]), "E_all_median_%": np.median(E_all[m]),
                         "dsumY_median": np.median(dsumY[m]), "dZ_median": np.median(dZ[m]),
                         "dh_median_K": np.median(dh[m]), "s_viol_mean": s_viol[m].mean(),
                         "s_viol_K_median": np.median(s_viol_K[m])})
        print(f"{run} on {name}: median E {np.median(E):.2f} %", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)       # saved after every model

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
for col in ["E_median_%", "share_E>10%", "dh_median_K"]:
    print(f"\n=== {col}, all classes ===")
    print(df[df["class"] == "all"].pivot(index="run", columns="test", values=col).round(3).to_string())
print(f"\nsaved {args.out} and per-run values in {out_dir}/")
