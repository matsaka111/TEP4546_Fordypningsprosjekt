# generate_testsets.py
#
# Three new test sets of 10k runs each, one per kind of starting state, made exactly like the
# training data in generate_D123.py but with their own seeds:
#   random: all species random (as D1), only runs that do not blow up
#   fresh:  fresh CH4/air mixtures (as D2)
#   flame:  states of the 12 test flames (raw/flames_test.csv), T * U(0.9, 1.1), composition kept
# The 12 test flames are not among the training flames, so the flame test set is unseen.
#
#   cd data && python generate_testsets.py --workers 20
# Output: raw/Q_test_random.csv, raw/Q_test_fresh.csv, raw/Q_test_flame.csv

import sys
import time
import numpy as np
import pandas as pd
import generate_D123 as g

N_TEST = 10_000
SEEDS = {"random": 201, "fresh": 202, "flame": 203}
OVERSAMPLE = {"random": 2.2, "fresh": 1.05, "flame": 1.05}


def starting_states(name):
    rng = np.random.default_rng(SEEDS[name])
    n = int(OVERSAMPLE[name] * N_TEST)
    if name == "random":
        return g.all_species_random(n, rng)
    if name == "fresh":
        return g.reactants_random(n, rng)
    g.FLAMES_TRAIN_CSV = "raw/flames_test.csv"      # the 12 test flames
    return g.flame_states(n, rng)


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    g.N_STARTS = N_TEST                              # write_short_runs stops after this many kept runs
    for name in ["random", "fresh", "flame"]:
        t_start = time.time()
        states = starting_states(name)
        path = f"raw/Q_test_{name}.csv"
        n_ok, n_fail = g.write_short_runs(path, states, workers)
        cls = pd.read_csv(path, usecols=["traj_idx", "bin_idx"]).drop_duplicates("traj_idx")["bin_idx"]
        share = (cls.value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
        print(f"[{name}] saved {path}: {n_ok} runs, {n_fail} failed, classes [%] {share} "
              f"({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
