# final_state_metric.py
"""
Final-state percentage errors, per test trajectory, at its last time point (0.5 s).

Per trajectory j:
  e_T  = 100 |T_pred - T_true| / T_true                                  [%]
  e_k  = 100 |Y_pred - Y_true| / Y_true  for the species of interest     [%]
         (SPECIES below; only where Y_true > --y_floor)
  E_j  = mean over {T} + tracked species (Y_true > --y_floor) + every other species
         with Y_true > --y_thr (N2, AR excluded) of the relative error    [%]

Test files: one or more CSVs (comma-separated). File number f gets trajectory ids
f * 10 000 000 + traj_idx, as in train_global.py, so each run's pred_test.npz matches.
Results are reported per test file.

  python final_state_metric.py                                  # the three runs on the new data
  python final_state_metric.py --plot                           # + distribution plots
  python final_state_metric.py --runs deeponet_predicted_b10_s2_conv --test_csv data/raw/Q_test.csv --by_bin
  python final_state_metric.py --worst 30                       # the 30 worst trajectories per run

Note: runs saved before 2026-10-11 store log10(Y) in pred_test.npz as float16 (up to ~1 %
error in Y for small Y). Re-test such runs with train_global.py --eval_only first.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import cantera as ct

LARGEST = ["CO", "CH4", "O2", "C2H2", "H2O", "CO2"]
TRACKED = ["CH2O", "H2O2", "OH", "C2H6", "NO"]
SPECIES = LARGEST + TRACKED            # species of interest (same as the validation metric)
EXCLUDE = ["N2", "AR"]
SOURCE_OFFSET = 10_000_000

p = argparse.ArgumentParser()
p.add_argument("--runs", default="deeponet_predicted_b10_s2_cl0.5_conv,crkpinn_predicted_b10_s2_cl0.5_conv,"
                                 "crkpinn_paper_predicted_b1_s2_cl0.5_conv")
p.add_argument("--results", default="results/global")
p.add_argument("--test_csv", default="data/raw/Q_test.csv,data/raw/Q_relaunch_test.csv,data/raw/Q_late_test.csv")
p.add_argument("--y_thr", type=float, default=1e-3, help="mass fraction threshold for 'large' species in E")
p.add_argument("--y_floor", type=float, default=1e-8, help="species only counted above this")
p.add_argument("--out", default="results/diagnostics/final_state_metric.csv")
p.add_argument("--by_bin", action="store_true", help="also report E per T0 bin")
p.add_argument("--worst", type=int, default=0, help="print the N trajectories with the largest E")
p.add_argument("--plot", action="store_true", help="distribution of the % errors, one figure per test file")
args = p.parse_args()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

species = ct.Solution("gri30.yaml").species_names
y_cols = [f"Y_{s}" for s in species]
files = args.test_csv.split(",")
file_names = [Path(f).stem for f in files]

# ---- truth at the last time point of each trajectory, all test files
print("loading test data (last time point per trajectory)...", flush=True)
truth_parts = []
for f, path in enumerate(files):
    parts = []
    for ch in pd.read_csv(path, usecols=["traj_idx", "bin_idx", "T0", "phi", "t_ign", "t", "T"] + y_cols,
                          chunksize=2_000_000):
        parts.append(ch.sort_values(["traj_idx", "t"]).groupby("traj_idx").tail(1))
    d = pd.concat(parts).sort_values(["traj_idx", "t"]).groupby("traj_idx").tail(1)
    d["source"] = f
    d["traj_idx"] = d["traj_idx"] + f * SOURCE_OFFSET
    truth_parts.append(d)
    print(f"  {path}: {len(d)} trajectories", flush=True)
truth = pd.concat(truth_parts).set_index("traj_idx")
T_true = truth["T"].to_numpy(np.float64)
Y_true = truth[y_cols].to_numpy(np.float64)
src = truth["source"].to_numpy()

# which species count in E
tracked_k = [species.index(s) for s in TRACKED]
other_k = [k for k, s in enumerate(species) if s not in TRACKED + EXCLUDE]
mask = np.zeros_like(Y_true, dtype=bool)
mask[:, tracked_k] = Y_true[:, tracked_k] > args.y_floor
mask[:, other_k] = Y_true[:, other_k] > args.y_thr

per_traj = {}      # run -> DataFrame (one row per trajectory): e_T, e_<species>, E
for run in args.runs.split(","):
    d = np.load(f"{args.results}/{run}/pred_test.npz")
    idx = d["traj_idx"]
    last = np.r_[idx[1:] != idx[:-1], True]
    order = pd.Index(idx[last]).get_indexer(truth.index)
    has = order >= 0                    # old runs only have the first test file
    T_pred = np.full(len(truth), np.nan)
    Y_pred = np.full_like(Y_true, np.nan)
    T_pred[has] = d["T_pred"][last][order[has]]
    Y_pred[has] = np.power(10.0, d["log10Y_pred"][last][order[has]].astype(np.float64))

    eY = np.abs(Y_pred - Y_true) / np.where(mask, Y_true, 1.0)
    eT = np.abs(T_pred - T_true) / T_true
    r = pd.DataFrame({"source": src, "bin": truth["bin_idx"].to_numpy(), "T0": truth["T0"].to_numpy(),
                      "phi": truth["phi"].to_numpy(), "t_ign": truth["t_ign"].to_numpy(),
                      "T_true": T_true, "T_pred": T_pred, "e_T": 100 * eT,
                      "E": 100 * (eT + (eY * mask).sum(1)) / (1 + mask.sum(1))}, index=truth.index)
    for s in SPECIES:
        k = species.index(s)
        ok = Y_true[:, k] > args.y_floor
        r[f"e_{s}"] = np.where(ok, 100 * np.abs(Y_pred[:, k] - Y_true[:, k]) / np.where(ok, Y_true[:, k], 1), np.nan)
    per_traj[run] = r[has]
    print(f"{run}: {has.sum()} of {len(truth)} test trajectories in pred_test.npz", flush=True)

pd.set_option("display.width", 250)
fmt = lambda x: f"{x:.3g}"
short = {run: run.replace("_predicted", "").replace("_s2_cl0.5_conv", "").replace("_s2_conv", " (old)")
         for run in per_traj}
VARS = ["T"] + SPECIES

# ---- median and mean % error per variable, per test file
rows = []
for run, r in per_traj.items():
    for f, name in enumerate(file_names):
        g = r[r["source"] == f]
        if len(g) == 0:
            continue
        for v in VARS + ["E"]:
            col = "E" if v == "E" else f"e_{v}"
            x = g[col].dropna()
            rows.append({"test": name, "run": short[run], "variable": v, "n": len(x),
                         "median_%": x.median(), "mean_%": x.mean(),
                         "share_>1%": 100 * (x > 1).mean(), "share_>10%": 100 * (x > 10).mean()})
S = pd.DataFrame(rows)
for name in file_names:
    g = S[S["test"] == name]
    if len(g) == 0:
        continue
    print(f"\n=== {name}: median % error at the final state (Y_true > {args.y_floor:g}) ===")
    print(g.pivot(index="variable", columns="run", values="median_%").loc[VARS + ["E"]].to_string(float_format=fmt))
    print(f"--- share of trajectories with error > 10 % ---")
    print(g.pivot(index="variable", columns="run", values="share_>10%").loc[VARS + ["E"]].to_string(float_format=fmt))
S.to_csv(args.out, index=False)
print(f"\nsaved {args.out}")

# ---- per T0 bin
if args.by_bin:
    B = []
    for run, r in per_traj.items():
        for (f, b), g in r.groupby(["source", "bin"]):
            B.append({"test": file_names[f], "run": short[run], "bin": b,
                      "T0_range_K": f"{g.T0.min():.0f}-{g.T0.max():.0f}", "n": len(g),
                      "E_median_%": g.E.median(), "E_mean_%": g.E.mean(),
                      "T_median_%": g.e_T.median(), "share_E_>10%": 100 * (g.E > 10).mean()})
    B = pd.DataFrame(B)
    print("\n=== E per T0 bin [%] ===")
    print(B.to_string(index=False, float_format=fmt))
    B.to_csv(args.out.replace(".csv", "_by_bin.csv"), index=False)

# ---- worst trajectories
if args.worst:
    for run, r in per_traj.items():
        w = r.sort_values("E", ascending=False).head(args.worst)
        w = w.assign(test=[file_names[f] for f in w["source"]])
        print(f"\n=== {short[run]}: {args.worst} worst trajectories ===")
        print(w[["test", "bin", "T0", "phi", "t_ign", "T_true", "T_pred", "E"]].to_string(float_format=fmt))

# ---- distribution plots: one ridgeline figure per test file, one row per variable
if args.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical slots 1-3
    edges = np.logspace(-4, 4, 81)                       # 1e-4 % ... 1e4 %
    x_mid = np.sqrt(edges[1:] * edges[:-1])
    for f, name in enumerate(file_names):
        fig, axes = plt.subplots(len(VARS), 1, figsize=(7, 0.8 * len(VARS) + 1.2), sharex=True,
                                 gridspec_kw={"hspace": 0.05})
        for ax, v in zip(axes, VARS):
            for c, (run, r) in enumerate(per_traj.items()):
                x = r.loc[r["source"] == f, f"e_{v}"].dropna().to_numpy()
                if len(x) == 0:
                    continue
                h = np.histogram(np.clip(x, edges[0], edges[-1]), edges)[0].astype(float)
                h /= max(h.max(), 1)                         # each curve scaled to its own maximum
                ax.fill_between(x_mid, h, color=COLORS[c % 3], alpha=0.35, lw=0,
                                label=short[run] if v == VARS[0] else None)
                ax.plot(x_mid, h, color=COLORS[c % 3], lw=1.2)
            ax.set_xscale("log")
            ax.set_yticks([])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(v, rotation=0, ha="right", va="center")
            for s_ in ["top", "right", "left"]:
                ax.spines[s_].set_visible(False)
            if ax is not axes[-1]:
                ax.tick_params(axis="x", which="both", bottom=False)
        axes[-1].tick_params(axis="x", which="minor", bottom=False)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=8)
        axes[0].set_title(name, loc="left", fontsize=11, pad=22)
        axes[-1].set_xlabel("final-state error per trajectory [%]")
        out = args.out.replace(".csv", f"_dist_{name}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out}")