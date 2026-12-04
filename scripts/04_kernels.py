"""Step 4 (CPU, ~5 min): quantum kernels on the five rare classes (few-shot) and geometric difference.

  python scripts/04_kernels.py --data data --out results
"""
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
_a = ap.parse_args()
import os, glob, json, time, shutil, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

QD = _a.data
OUT = os.path.join(_a.out, "kernels"); os.makedirs(OUT, exist_ok=True)
F, Hz = np.load(f"{QD}/effb3_features.npz"), np.load(f"{QD}/ham_features.npz")
print("MILK keys:", {k: F[k].shape for k in F.files}); print("HAM keys:", {k: Hz[k].shape for k in Hz.files})
def pick(split):
    ks = [k for k in F.files if split in k.lower()]
    X = [k for k in ks if k.endswith("_F")][0]
    Y = [k for k in ks if k.endswith("_Y")][0]
    return F[X].astype(np.float32), F[Y].astype(int)
Xtr, Ytr = pick("train"); Xva, Yva = pick("val"); Xte, Yte = pick("test")
Xh = Hz[[k for k in Hz.files if Hz[k].ndim == 2 and Hz[k].shape[1] > 11][0]].astype(np.float32); Hy = Hz["y"].astype(int)
print("train/val/test/HAM:", len(Xtr), len(Xva), len(Xte), len(Xh))

# ---- shared representation: standardised features -> 8-d PCA (fit on train only) ----
sc = StandardScaler().fit(Xtr); XA = sc.transform(np.vstack([Xtr, Xva, Xte, Xh])).astype(np.float32)
o = np.cumsum([0, len(Xtr), len(Xva), len(Xte), len(Xh)]); TR, VA, TE, HA = [np.arange(o[i], o[i + 1]) for i in range(4)]
NQ = 8; pca = PCA(NQ, random_state=0).fit(XA[TR]); Z = pca.transform(XA); Z = (Z / Z[TR].std(0)).astype(np.float32)

# ---- exact state-vector simulator (numpy) ----
Hm = np.array([[1, 1], [1, -1]], np.complex64) / np.sqrt(2)
def g1(psi, i, G):
    B = psi.shape[0]; p = np.moveaxis(psi, i + 1, 1); sh = p.shape
    return np.moveaxis(np.matmul(G, p.reshape(B, 2, -1)).reshape(sh), 1, i + 1)
def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2); G = np.zeros((len(t), 2, 2), np.complex64)
    G[:, 0, 0], G[:, 0, 1], G[:, 1, 0], G[:, 1, 1] = c, -s, s, c; return G
def rz(t):
    G = np.zeros((len(t), 2, 2), np.complex64); G[:, 0, 0], G[:, 1, 1] = np.exp(-0.5j * t), np.exp(0.5j * t); return G
def cnot(psi, c, t):
    psi = psi.copy(); idx = [slice(None)] * psi.ndim; idx[c + 1] = 1; idx = tuple(idx)
    psi[idx] = np.flip(psi[idx], axis=t + 1 if t < c else t).copy(); return psi
def encode(Zb, s, ent, reps=2):          # H layer, then 2 x [RY(s z_i) RZ(s z_i) on every qubit + ring of CNOTs]
    B, n = Zb.shape; psi = np.zeros((B,) + (2,) * n, np.complex64); psi[(slice(None),) + (0,) * n] = 1
    for i in range(n): psi = g1(psi, i, Hm)
    for _ in range(reps):
        for i in range(n): psi = g1(g1(psi, i, ry(s * Zb[:, i])), i, rz(s * Zb[:, i]))
        if ent:
            for i in range(n): psi = cnot(psi, i, (i + 1) % n)
    return psi
def pauli(psi):                           # one-qubit reduced density matrices -> <X>,<Y>,<Z> per qubit
    B, n = psi.shape[0], psi.ndim - 1; f = []
    for i in range(n):
        p = np.moveaxis(psi, i + 1, 1).reshape(B, 2, -1); a, b = p[:, 0], p[:, 1]; c = (a.conj() * b).sum(1)
        f += [2 * c.real, 2 * c.imag, (np.abs(a) ** 2 - np.abs(b) ** 2).sum(1)]
    return np.stack(f, 1).astype(np.float32)

def sqd(A, B): return np.clip((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0, None)
sub = np.random.default_rng(0).choice(TR, min(1000, len(TR)), replace=False)
def med(R): D = sqd(R[sub], R[sub]); return np.median(D[np.triu_indices(len(sub), 1)])

# ---- kernel families; each has 3 hyper-parameter options except the linear reference ----
OPT = {"Linear (full features)": [("lin", XA / np.sqrt(XA.shape[1]), None)],
       "Classical RBF (8-d)": [("rbf", Z, m / med(Z)) for m in (0.25, 1, 4)]}
for ent, tag in [(True, "entangled"), (False, "no entanglement")]:
    fid, pqk = [], []
    for s in (0.25, 0.5, 1.0):
        t0 = time.time(); P, Q = [], []
        for j in range(0, len(Z), 3000):
            psi = encode(Z[j:j + 3000], s, ent); P.append(psi.reshape(len(psi), -1)); Q.append(pauli(psi))
        P, Q = np.concatenate(P), np.concatenate(Q)
        assert np.allclose((np.abs(P[:50]) ** 2).sum(1), 1, atol=1e-4)
        fid.append(("fid", P, None)); pqk.append(("rbf", Q, 1 / med(Q)))
        print(f"encoded {tag:16s} bandwidth {s}: {time.time() - t0:.0f}s", flush=True)
    OPT[f"Quantum fidelity ({tag})"], OPT[f"Projected quantum ({tag})"] = fid, pqk

def K(opt, a, b):
    kind, R, g = opt
    if kind == "lin": return R[a] @ R[b].T
    if kind == "rbf": return np.exp(-g * sqd(R[a], R[b]))
    return np.abs(R[a] @ R[b].conj().T) ** 2

# ---- few-shot rare-class experiment (one-vs-rest SVM, bandwidth chosen on validation) ----
cnt = Ytr.sum(0); RARE = [int(c) for c in np.argsort(cnt)[:5]]
print("training count per class:", cnt.tolist(), "-> rare class indices:", RARE)
LOG = f"{OUT}/fewshot.jsonl"; done = set()
if os.path.exists(LOG): done = {(r["cls"], r["shot"], r["rep"], r["kernel"]) for r in map(json.loads, open(LOG))}
SHOTS = [5, 10, 25, 0]          # 0 = all available positives
t0 = time.time()
for c in RARE:
    pos_all, neg_all = TR[Ytr[:, c] == 1], TR[Ytr[:, c] == 0]
    yv, yt, yh = Yva[:, c], Yte[:, c], (Hy == c).astype(int); ham_ok = yh.sum() >= 5
    ev = [VA, TE] + ([HA] if ham_ok else [])
    for shot in SHOTS:
        if shot > len(pos_all): continue
        for rep in range(5):
            rng = np.random.default_rng(1000 * c + 10 * shot + rep)
            pos = pos_all if shot == 0 else rng.choice(pos_all, shot, replace=False)
            neg = rng.choice(neg_all, min(20 * len(pos), 2000), replace=False)
            tr = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            for name, opts in OPT.items():
                if (c, shot, rep, name) in done: continue
                res = []
                for op in opts:
                    clf = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(K(op, tr, tr), y)
                    res.append([clf.decision_function(K(op, e, tr)) for e in ev])
                vs = [roc_auc_score(yv, r[0]) if yv.sum() >= 2 else 0 for r in res]; b = res[int(np.argmax(vs))]
                row = dict(cls=c, shot=shot, rep=rep, kernel=name, n_pos=int(len(pos)), val=float(max(vs)),
                           test_AUROC=float(roc_auc_score(yt, b[1])), HAM_AUROC=float(roc_auc_score(yh, b[2])) if ham_ok else None)
                open(LOG, "a").write(json.dumps(row) + "\n")
        print(f"class {c} shot {shot or 'all'} done | {time.time() - t0:.0f}s", flush=True)

# ---- geometric difference g(K_classical || K_quantum), Huang et al. 2021 ----
def gd(KQ, KC, lam):
    N = len(KQ); KQ = KQ * N / np.trace(KQ); KC = KC * N / np.trace(KC)
    w, V = np.linalg.eigh(KQ); S = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    M = S @ np.linalg.solve(KC + lam * np.eye(N), S); return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))
gs = np.random.default_rng(1).choice(TR, min(600, len(TR)), replace=False)
KCs = [K(op, gs, gs) for op in OPT["Classical RBF (8-d)"]]
G = []
for lam in (1e-3, 1e-2, 1e-1):
    for name, opts in OPT.items():
        if name == "Classical RBF (8-d)": continue
        for j, op in enumerate(opts):
            G.append(dict(lam=lam, kernel=name, option=j, g=min(gd(K(op, gs, gs), KC, lam) for KC in KCs)))
    G.append(dict(lam=lam, kernel="(calibration) RBF γ×4 vs RBF γ×1", option=0, g=gd(KCs[2], KCs[1], lam)))
G = pd.DataFrame(G); G.to_csv(f"{OUT}/geometric_difference.csv", index=False)
print(f"\n=== geometric difference (min over classical RBF bandwidths); upper bound sqrt(N) = {np.sqrt(len(gs)):.1f} ===")
print(G.pivot_table(index=["kernel", "option"], columns="lam", values="g").round(2).to_string())

# ---- summary ----
R = pd.DataFrame(map(json.loads, open(LOG))); R["shot"] = R.shot.map(lambda s: "all" if s == 0 else str(s))
R.to_csv(f"{OUT}/fewshot.csv", index=False); cols = ["5", "10", "25", "all"]
pd.set_option("display.width", 220)
print("\n=== MILK10k test AUROC, mean over 5 rare classes x 5 repeats ===")
print(R.pivot_table(index="kernel", columns="shot", values="test_AUROC").reindex(columns=cols).round(3).to_string())
print("\n=== HAM10000 external AUROC (rare classes present in HAM) ===")
print(R.dropna(subset=["HAM_AUROC"]).pivot_table(index="kernel", columns="shot", values="HAM_AUROC").reindex(columns=cols).round(3).to_string())
print("\n=== per rare class, all positives, MILK10k test ===")
print(R[R.shot == "all"].pivot_table(index="kernel", columns="cls", values="test_AUROC").round(3).to_string())
print("\n=== paired vs classical RBF (Wilcoxon over class x repeat) ===")
base = R[R.kernel == "Classical RBF (8-d)"].set_index(["cls", "shot", "rep"])
for name in [k for k in OPT if "uantum" in k]:
    cur = R[R.kernel == name].set_index(["cls", "shot", "rep"])
    for col in ["test_AUROC", "HAM_AUROC"]:
        d = (cur[col] - base[col]).dropna()
        for sh in cols:
            dd = d[d.index.get_level_values("shot") == sh]
            if len(dd) == 0: continue
            p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
            print(f"{name:34s} {col[:4]} shot {sh:>3}: Δ={dd.mean():+.4f}  wins {int((dd > 0).sum())}/{len(dd)}  p={p:.3g}")