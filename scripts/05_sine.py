"""Step 5 (CPU, ~6 min): the unentangled circuit equals a sine unit; train circuit, sine unit and classical twin in one pipeline.

  python scripts/05_sine.py --data data --out results
"""
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
ap.add_argument("--device", default="cpu", help="cpu gives the published numbers; cuda uses different random streams")
_a = ap.parse_args()
import os, glob, time, json, shutil, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
QD = _a.data
OUT = os.path.join(_a.out, "sine"); os.makedirs(OUT, exist_ok=True)
F, Hz = np.load(f"{QD}/effb3_features.npz"), np.load(f"{QD}/ham_features.npz")

def pick(split):
    ks = [k for k in F.files if split in k.lower()]
    X = [k for k in ks if k.endswith("_F")][0]
    Y = [k for k in ks if k.endswith("_Y")][0]
    return F[X].astype(np.float32), F[Y].astype(int)
Xtr, Ytr = pick("train"); Xva, Yva = pick("val"); Xte, Yte = pick("test")
Xh = Hz[[k for k in Hz.files if Hz[k].ndim == 2 and Hz[k].shape[1] > 11][0]].astype(np.float32); Hy = Hz["y"].astype(int)
dev = _a.device
sc = StandardScaler().fit(Xtr); T = lambda a: torch.tensor(sc.transform(a), dtype=torch.float32, device=dev)
Xtr_t, Xva_t, Xte_t, Xh_t = map(T, [Xtr, Xva, Xte, Xh]); Ytr_t = torch.tensor(Ytr, dtype=torch.float32, device=dev)
K7 = sorted(set(Hy)); Hoh = np.eye(11)[Hy]; D = Xtr.shape[1]
def mauc(Y, P, ks=range(11)): return np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in ks if 0 < Y[:, k].sum() < len(Y)])

def rot(axis, a):                         # rotation of the Bloch vector produced by RX/RY/RZ(a)
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    M = {"x": [o, z, z, z, c, -s, z, s, c], "y": [c, z, s, z, o, z, -s, z, c], "z": [c, -s, z, s, c, z, z, z, o]}[axis]
    return torch.stack(M, -1).reshape(*a.shape, 3, 3)
class NoEnt(nn.Module):                   # exact simulation of the unentangled circuit: RY(pi q) -> nl x (RX RY RZ) -> H -> <Z>
    def __init__(s, nq, nl): super().__init__(); s.w = nn.Parameter(0.1 * torch.randn(nl, nq, 3))
    def forward(s, q):
        th = torch.pi * q; r = torch.stack([torch.sin(th), torch.zeros_like(th), torch.cos(th)], -1)
        for l in range(s.w.shape[0]):
            R = rot("z", s.w[l, :, 2]) @ rot("y", s.w[l, :, 1]) @ rot("x", s.w[l, :, 0])
            r = torch.einsum("qij,bqj->bqi", R, r)
        return r[..., 0]                  # H then <Z>  ==  <X> before H
class Sine(nn.Module):                    # a*sin(pi q) + b*cos(pi q): 2 parameters per unit, no circuit
    def __init__(s, nq, nl): super().__init__(); s.a = nn.Parameter(0.5 * torch.randn(nq)); s.b = nn.Parameter(0.5 * torch.randn(nq))
    def forward(s, q): th = torch.pi * q; return s.a * torch.sin(th) + s.b * torch.cos(th)
class MLP(nn.Module):                     # parameter-matched classical twin (same formula as the sweep)
    def __init__(s, nq, nl):
        super().__init__(); h = max(1, round((3 * nl * nq - nq) / (2 * nq + 1)))
        s.f = nn.Sequential(nn.Linear(nq, h), nn.Tanh(), nn.Linear(h, nq))
    def forward(s, q): return s.f(q)
class Net(nn.Module):
    def __init__(s, core, nq, nl): super().__init__(); s.inp = nn.Linear(D, nq); s.core = core(nq, nl); s.out = nn.Linear(nq, 11)
    def forward(s, x): return s.out(s.core(torch.tanh(s.inp(x))))

# 1) algebraic identity check: the unentangled circuit equals a*sin + b*cos exactly
m = NoEnt(6, 5); q = torch.rand(200, 6) * 2 - 1; M = torch.eye(3).repeat(6, 1, 1)
for l in range(5): M = rot("z", m.w[l, :, 2]) @ rot("y", m.w[l, :, 1]) @ rot("x", m.w[l, :, 0]) @ M
th = torch.pi * q
print("identity check, max |circuit - (a sin + b cos)| =", (m(q) - (M[:, 0, 0] * torch.sin(th) + M[:, 0, 2] * torch.cos(th))).abs().max().item())

# 2) train all three cores in the same pipeline
def run(core, nq, nl, seed, ep=40):
    torch.manual_seed(seed); np.random.seed(seed); net = Net(core, nq, nl).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss(); best, state, t0 = -1, None, time.time()
    for e in range(ep):
        net.train(); perm = torch.randperm(len(Xtr_t), device=dev)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; opt.zero_grad(); lossf(net(Xtr_t[b]), Ytr_t[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = mauc(Yva, torch.sigmoid(net(Xva_t)).cpu().numpy())
        if v > best: best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): pt, ph = [torch.sigmoid(net(x)).cpu().numpy() for x in (Xte_t, Xh_t)]
    return dict(val=best, test_AUROC=mauc(Yte, pt), HAM_AUROC=mauc(Hoh, ph, K7),
                core_params=sum(p.numel() for p in net.core.parameters()), sec=time.time() - t0)
LOG = f"{OUT}/sine.jsonl"; done = set()
if os.path.exists(LOG): done = {(r["core"], r["nq"], r["nl"], r["seed"]) for r in map(json.loads, open(LOG))}
CORES = {"no-entanglement circuit": NoEnt, "sine unit (2 params/qubit)": Sine, "classical MLP twin": MLP}
t0 = time.time()
for nq in [4, 6, 8, 10]:
    for nl in [2, 5]:
        for name, core in CORES.items():
            for seed in [42, 7, 123]:
                if (name, nq, nl, seed) in done: continue
                r = dict(core=name, nq=nq, nl=nl, seed=seed, **run(core, nq, nl, seed)); open(LOG, "a").write(json.dumps(r) + "\n")
        print(f"q{nq} L{nl} done | {time.time() - t0:.0f}s", flush=True)

R = pd.DataFrame(map(json.loads, open(LOG))); R.to_csv(f"{OUT}/sine.csv", index=False); pd.set_option("display.width", 220)
for col in ["test_AUROC", "HAM_AUROC"]:
    print(f"\n=== {col} (mean of 3 seeds) ===")
    print(R.pivot_table(index=["nq", "nl"], columns="core", values=col).round(4).to_string())
print("\n=== core parameters / seconds per run ===")
print(R.groupby(["core", "nq", "nl"])[["core_params", "sec"]].mean().round(1).unstack("core").to_string())
P = R.pivot_table(index=["nq", "nl", "seed"], columns="core", values=["test_AUROC", "HAM_AUROC"])
for col in ["test_AUROC", "HAM_AUROC"]:
    d1 = P[col]["no-entanglement circuit"] - P[col]["sine unit (2 params/qubit)"]; d2 = P[col]["sine unit (2 params/qubit)"] - P[col]["classical MLP twin"]
    print(f"{col}: circuit − sine  mean {d1.mean():+.4f} (sd {d1.std():.4f}) | sine − MLP mean {d2.mean():+.4f}, sine wins {int((d2 > 0).sum())}/{len(d2)}")