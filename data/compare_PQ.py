"""
Compares the training data Q against the flame states P, per variable (T and log10 Y).

    python compare_PQ.py                  # 10k random Q trajectories
    python compare_PQ.py --n_traj 20000
    python compare_PQ.py --relaunch       # Q = sweep + relaunch, same share of trajectories from each
    python compare_PQ.py --relaunch --late --clusters 8

KL(P||Q) on histograms: large where flames have states that Q rarely has.
Output: raw/kl_PQ.csv and raw/ridgeline_PQ.png (suffix _relaunch / _late when those are added)

--clusters K: K-means on the states of Q (T and log10 Y, z-scored), then every P state is
assigned to its nearest cluster. Share of Q vs share of P per cluster shows which kinds of
states Q has too few of, looking at all variables at once.
Output: raw/clusters.csv (one row per cluster) and raw/kmeans.npz (to label states later).
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P_CSV = "raw/flames_P.csv"
Q_CSV = "raw/Q_train.csv"
RELAUNCH_CSV = "raw/Q_relaunch_train.csv"
LATE_CSV = "raw/Q_late_train.csv"

Y_CLAMP = 1e-10        # same clamp as in training
N_BINS = 50
EPS = 1e-6             # added to every Q bin so KL stays finite where Q has no states

p = argparse.ArgumentParser()
p.add_argument("--n_traj", type=int, default=10000)
p.add_argument("--n_plot", type=int, default=15, help="species in the ridgeline plot")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--relaunch", action="store_true", help="add the relaunch trajectories to Q")
p.add_argument("--late", action="store_true", help="add the late-ignition trajectories to Q")
p.add_argument("--clusters", type=int, default=0, help="number of K-means clusters (0 = no clustering)")
args = p.parse_args()
tag = ("_relaunch" if args.relaunch else "") + ("_late" if args.late else "")
OUT_CSV, OUT_PNG = f"raw/kl_PQ{tag}.csv", f"raw/ridgeline_PQ{tag}.png"

# ---- P ----
P = pd.read_csv(P_CSV)
y_cols = [c for c in P.columns if c.startswith("Y_")]
cols = ["T"] + y_cols
print(f"P: {len(P)} states")

# ---- Q: random subset of trajectories, read in chunks ----
rng = np.random.default_rng(args.seed)
keep = set(rng.choice(120000, args.n_traj, replace=False))
parts = []
for i, chunk in enumerate(pd.read_csv(Q_CSV, usecols=["traj_idx"] + cols, chunksize=1_000_000,
                                      dtype={c: np.float32 for c in cols})):
    parts.append(chunk[chunk["traj_idx"].isin(keep)])
    print(f"  read {(i + 1)} M rows", flush=True)
Q = pd.concat(parts, ignore_index=True)
print(f"Q sweep: {len(Q)} states from {Q['traj_idx'].nunique()} trajectories")

for flag, path, name in [(args.relaunch, RELAUNCH_CSV, "relaunch"), (args.late, LATE_CSV, "late")]:
    if flag:                          # same share of trajectories as from the sweep (n_traj / 120000)
        R = pd.read_csv(path, usecols=["traj_idx"] + cols, dtype={c: np.float32 for c in cols})
        ids = R["traj_idx"].unique()
        keep_r = rng.choice(ids, round(len(ids) * args.n_traj / 120000), replace=False)
        R = R[R["traj_idx"].isin(keep_r)]
        print(f"Q {name}: {len(R)} states from {len(keep_r)} trajectories")
        Q = pd.concat([Q, R], ignore_index=True)


def values(df, c):
    v = df[c].to_numpy(np.float64)
    return v if c == "T" else np.log10(np.maximum(v, Y_CLAMP))


# ---- KL per variable ----
rows = []
for c in cols:
    p_v, q_v = values(P, c), values(Q, c)
    lo, hi = min(p_v.min(), q_v.min()), max(p_v.max(), q_v.max())
    if hi - lo < 1e-12:                       # constant in both (e.g. species never above the clamp)
        rows.append((c, 0.0, 0.0))
        continue
    edges = np.linspace(lo, hi, N_BINS + 1)
    hp = np.histogram(p_v, edges)[0] / len(p_v)
    hq = np.histogram(q_v, edges)[0] / len(q_v)
    uncovered = hp[hq == 0].sum()             # share of P in bins where Q has nothing
    hq = (hq + EPS) / (1 + EPS * N_BINS)
    m = hp > 0
    kl = np.sum(hp[m] * np.log(hp[m] / hq[m]))
    rows.append((c, kl, uncovered))

res = pd.DataFrame(rows, columns=["variable", "KL_P_Q", "P_share_where_Q_empty"])
res = res.sort_values("KL_P_Q", ascending=False).reset_index(drop=True)
res.to_csv(OUT_CSV, index=False)
print(f"\nSaved {OUT_CSV}. Largest gaps:")
print(res.head(20).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---- ridgeline: T on top, then the species with the largest KL ----
species = [c for c in res["variable"] if c != "T"][: args.n_plot]
fig, axes = plt.subplots(len(species) + 1, 1, figsize=(7, 1.0 * (len(species) + 1) + 1),
                         gridspec_kw={"hspace": 0.1})
for ax, c in zip(axes, ["T"] + species):
    p_v, q_v = values(P, c), values(Q, c)
    edges = np.linspace(300, 3000, 80) if c == "T" else np.linspace(np.log10(Y_CLAMP), 0, 80)
    for v, color, lab in [(q_v, "tab:blue", "Q (0D" + tag.replace("_", " + ") + ")"), (p_v, "tab:red", "P (flames)")]:
        h = np.histogram(v, edges, density=True)[0]
        x = 0.5 * (edges[1:] + edges[:-1])
        top = h.max() if c == "T" else h[1:].max()      # ignore the spike at the clamp when scaling
        ax.fill_between(x, np.minimum(h / max(top, 1e-300), 1), color=color, alpha=0.4, label=lab)
    ax.set_yticks([])
    ax.set_ylabel(c.removeprefix("Y_"), rotation=0, ha="right", va="center")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    if c == "T":
        ax.set_xlabel("T [K]")
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    elif c != species[-1]:
        ax.set_xticklabels([])
    ax.set_xlim(edges[0], edges[-1])
axes[-1].set_xlabel("log10 Y")
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"Saved {OUT_PNG}")

# ---- K-means on the states of Q, P assigned to the nearest cluster ----
if args.clusters:
    from sklearn.cluster import MiniBatchKMeans
    XQ = np.column_stack([values(Q, c) for c in cols])
    XP = np.column_stack([values(P, c) for c in cols])
    mu, sd = XQ.mean(0), np.maximum(XQ.std(0), 0.1)        # std floor: species that barely vary
    km = MiniBatchKMeans(args.clusters, random_state=args.seed, batch_size=10000, n_init=3)
    lq = km.fit_predict((XQ - mu) / sd)
    lp = km.predict((XP - mu) / sd)

    rows = []
    for k in range(args.clusters):
        q, pk = lq == k, lp == k
        row = {"cluster": k, "n_Q": int(q.sum()), "Q_share_%": 100 * q.mean(), "P_share_%": 100 * pk.mean(),
               "P/Q": pk.mean() / max(q.mean(), 1e-12), "T_mean_K": XQ[q, 0].mean()}
        for sp in ["CH4", "O2", "OH", "CO", "CO2"]:      # median log10 Y, to see what kind of state it is
            row[f"log10_{sp}"] = np.median(XQ[q, cols.index(f"Y_{sp}")])
        rows.append(row)
    C = pd.DataFrame(rows).sort_values("P/Q", ascending=False)
    C.to_csv(f"raw/clusters{tag}.csv", index=False)
    np.savez(f"raw/kmeans{tag}.npz", centers=km.cluster_centers_, mu=mu, sd=sd, cols=np.array(cols))
    print(f"\nK-means, {args.clusters} clusters (P/Q > 1: Q has fewer of these states than the flames):")
    print(C.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"Saved raw/clusters{tag}.csv and raw/kmeans{tag}.npz")