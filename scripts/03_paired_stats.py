"""Step 3 (CPU, ~7 min): paired bootstrap of seed-averaged predictions (300 resamples MILK10k, 150 HAM10000).

  python scripts/03_paired_stats.py --data data --out results
"""
import argparse, os, time
from itertools import product
import numpy as np, pandas as pd
from qda import SEEDS
from qda.metrics import paired_bootstrap as boot

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); QD = a.data
Yt = np.load(f"{QD}/effb3_features.npz")["test_idx_Y"]
Hy = np.load(f"{QD}/ham_features.npz")["y"]; K7 = sorted(set(Hy)); Hoh = np.eye(11)[Hy]
rng = np.random.default_rng(0)


def avg(kind, nq, nl, ham=False, monet=0):
    f = (lambda s: f"{QD}/ham_{kind}_{nq}_{nl}_{s}.npy") if ham else (lambda s: f"{QD}/pred_{kind}_{nq}_{nl}_{monet}_{s}.npy")
    return np.mean([np.load(f(s)) for s in SEEDS], 0)


rows, t0 = [], time.time()
for nq, nl in product([4, 6, 8, 10], [2, 5]):
    M = {k: avg(k, nq, nl) for k in ["quantum", "noent", "classical"]}
    H = {k: avg(k, nq, nl, ham=True) for k in ["quantum", "noent", "classical"]}
    for lab, (x, y) in {"quantum − classical": ("quantum", "classical"), "quantum − no-entanglement": ("quantum", "noent"),
                        "no-entanglement − classical": ("noent", "classical")}.items():
        d, lo, hi = boot(M[x], M[y], Yt, range(11), 300, rng); dh, loh, hih = boot(H[x], H[y], Hoh, K7, 150, rng)
        rows.append(dict(nq=nq, nl=nl, comparison=lab, MILK=round(d, 4), MILK_CI=f"[{lo:+.3f},{hi:+.3f}]",
                         MILK_sig="*" if lo > 0 or hi < 0 else "", HAM=round(dh, 4), HAM_CI=f"[{loh:+.3f},{hih:+.3f}]",
                         HAM_sig="*" if loh > 0 or hih < 0 else ""))
    print(f"done q{nq} L{nl} | {time.time() - t0:.0f}s", flush=True)
ST = pd.DataFrame(rows); ST.to_csv(f"{a.out}/paired_stats.csv", index=False)
pd.set_option("display.width", 220)
for lab in ST.comparison.unique():
    print(f"\n=== {lab} ===\n", ST[ST.comparison == lab].drop(columns="comparison").to_string(index=False))
if os.path.exists(f"{QD}/pred_quantum_10_5_1_42.npy"):
    d, lo, hi = boot(avg("quantum", 10, 5, monet=1), avg("classical", 10, 5, monet=1), Yt, range(11), 300, rng)
    print(f"\nWith MONET (10q, L5): quantum − classical {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
