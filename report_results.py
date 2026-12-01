import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV = "results/diagnostics/eval_v2.csv"
NPZ = "results/diagnostics/eval_v2/{run}__{test}.npz"
TESTS = {"T1": "random", "T2": "fresh", "T3": "flame"}

# column names in eval_v2.csv (only E_median_% is confirmed, fix the others if the script stops)
C = {
    "E": "E_median_%",
    "E>10": "E_gt10_%",
    "eT": "eT_median_%",
    "mass": "eps_mass_median",
    "element": "eps_element_median",
    "h [K]": "eps_h_median_K",
    "s viol [%]": "s_viol_%",
    "s max [K]": "s_max_K",
}

d = pd.read_csv(CSV)
d["class"] = d["class"].astype(str)
missing = [v for v in C.values() if v not in d.columns]
if missing:
    print("Not found:", missing)
    print("Columns:", list(d.columns))
    sys.exit()


def get(run, test, key, cls="all"):
    row = d[(d.run == run) & (d.test == TESTS[test]) & (d["class"] == cls)]
    return row[C[key]].iloc[0] if len(row) else np.nan


def table(title, runs, cols, cls="all"):
    t = pd.DataFrame({name: [get(r, test, key, cls) for r in runs.values()]
                      for name, (test, key) in cols.items()}, index=list(runs))
    print(f"\n=== {title} ===\n{t.round(2).to_string()}")


# 5.1 Baseline and our model: A vs B on D5
AB = {"A": "v2_A_D5", "B": "v2_B_D5"}
table("5.1 Baseline, trained on D5", AB, {
    "E T3": ("T3", "E"), "E>10 T3": ("T3", "E>10"), "eT T3": ("T3", "eT"),
    "E T2": ("T2", "E"), "E T1": ("T1", "E"), "h T3 [K]": ("T3", "h [K]")})

# 5.1.1 Error distribution: ridgeline of E on T3
fig, ax = plt.subplots(figsize=(5, 2.5))
bins = np.linspace(-3, 3, 80)
for i, (name, run) in enumerate(AB.items()):
    E = np.load(NPZ.format(run=run, test="flame"))["E"]
    E = E * get(run, "T3", "E") / np.median(E)  # same unit as the csv (%)
    h, _ = np.histogram(np.log10(E), bins=bins, density=True)
    x = 0.5 * (bins[1:] + bins[:-1])
    ax.fill_between(x, i, i + h / h.max() * 0.9, alpha=0.7)
    ax.text(bins[0], i + 0.2, name)
ax.set_yticks([])
ax.set_xlabel(r"$\log_{10} E$ [%]")
fig.tight_layout()
fig.savefig("ridge_E_T3.pdf")
print("\nSaved ridge_E_T3.pdf")
print("Keys in npz:", np.load(NPZ.format(run="v2_B_D5", test="flame")).files)

# 5.1.2 Error per run class on T3
for cls in sorted(set(d["class"]) - {"all"}):
    table(f"5.1.2 Class {cls}, T3", AB, {"E": ("T3", "E"), "E>10": ("T3", "E>10")}, cls)

# 5.2 Training data: B on D1-D6
table("5.2 Training data, model B", {f"D{i}": f"v2_B_D{i}" for i in range(1, 7)}, {
    "E T1": ("T1", "E"), "E T2": ("T2", "E"), "E T3": ("T3", "E"), "E>10 T3": ("T3", "E>10")})

# 5.2.1 Amount of training data, T3
T3 = {"E": ("T3", "E"), "E>10": ("T3", "E>10"), "eT": ("T3", "eT")}
table("5.2.1 Amount of data, T3", {
    "B 25 % D5": "v2_B_D5_frac0.25", "B 50 % D5": "v2_B_D5_frac0.5", "B D5": "v2_B_D5",
    "B D6": "v2_B_D6", "G D5": "v2_G_D5", "G D6": "v2_G_D6"}, T3)

# 5.3 Network size, D5, T3
table("5.3 Network size, D5, T3", {m: f"v2_{m}_D5" for m in "BCEFG"}, T3)

# 5.4 Physics, D5, T3
table("5.4 Physics, D5, T3", {"A": "v2_A_D5", "B": "v2_B_D5", "B + physics": "v2_Bphys_D5"},
      {k: ("T3", k) for k in ["E", "E>10", "mass", "element", "h [K]", "s viol [%]", "s max [K]"]})