"""Step 2 (GPU recommended): train every core in the sweep and save per-run predictions.

Configurations: n_q in {4,6,8,10} x n_l in {2,5} x {quantum, noent, classical} x seeds {42,7,123},
plus the linear head, plus 10 qubits / 5 layers with the seven MONET concept scores.
Writes sweep.csv, pred_<kind>_<nq>_<nl>_<monet>_<seed>.npy and ham_<kind>_<nq>_<nl>_<seed>.npy.
Resumable: finished runs in sweep.csv are skipped.

  python scripts/02_sweep.py --data data --out data [--monet monet.npz]
"""
import argparse, os, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from qda import SEEDS
from qda.models import Head
from qda.metrics import mauc, fairness_gap

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="data")
ap.add_argument("--monet", default=None, help="npz with train_idx, val_idx, test_idx arrays of the 7 MONET scores")
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=128)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

Z = np.load(f"{a.data}/effb3_features.npz")
D = {p: {k: Z[f"{p}_{k}"] for k in ["F", "Y", "tone"]} for p in ["train_idx", "val_idx", "test_idx"]}
T = {p: (torch.tensor(D[p]["F"], device=dev), torch.tensor(D[p]["Y"], device=dev)) for p in D}
pos = T["train_idx"][1].sum(0); pw = ((len(T["train_idx"][1]) - pos) / pos.clamp(min=1)).clamp(max=10)
H = np.load(f"{a.data}/ham_features.npz"); HF = torch.tensor(H["F"], device=dev); Hy = H["y"]; K7 = sorted(set(Hy))
TM = None
if a.monet:
    M = np.load(a.monet); TM = {p: torch.tensor(M[p].astype(np.float32), device=dev) for p in D}
inp = lambda p, monet: torch.cat([T[p][0], TM[p]], 1) if monet else T[p][0]
auc7 = lambda P: np.mean([roc_auc_score(Hy == k, P[:, k]) for k in K7])


def run(kind, nq, nl, monet, seed):
    torch.manual_seed(seed); np.random.seed(seed); m = Head(kind, nq, nl, monet).to(dev)
    Xtr, Ytr, Xva, Xte = inp("train_idx", monet), T["train_idx"][1], inp("val_idx", monet), inp("test_idx", monet)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Xtr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * (n // a.batch)); best, bst = -1, None
    for _ in range(a.epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n - a.batch + 1, a.batch):
            b = perm[i:i + a.batch]
            loss = F.binary_cross_entropy_with_logits(m(Xtr[b]), Ytr[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad():
            v = mauc(D["val_idx"]["Y"], torch.sigmoid(m(Xva)).cpu().numpy())
        if v > best: best, bst = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); m.eval()
    with torch.no_grad():
        pt = torch.sigmoid(m(Xte)).cpu().numpy()
        ph = None if monet else torch.sigmoid(m(HF)).cpu().numpy()
    return best, pt, ph, sum(p.numel() for p in (m.core.parameters() if kind != "linear" else []))


CSV = f"{a.out}/sweep.csv"; done = set()
if os.path.exists(CSV):
    old = pd.read_csv(CSV); done = set(zip(old.kind, old.nq, old.nl, old.monet, old.seed))
CONFIGS = [(k, nq, nl, False) for nq in [4, 6, 8, 10] for nl in [2, 5] for k in ["quantum", "noent", "classical"]]
CONFIGS += [("linear", 0, 0, False)]
if TM is not None:
    CONFIGS += [(k, 10, 5, True) for k in ["quantum", "classical"]] + [("linear", 0, 0, True)]
Yt, tone = D["test_idx"]["Y"], D["test_idx"]["tone"]
for kind, nq, nl, monet in CONFIGS:
    for seed in SEEDS:
        if (kind, nq, nl, monet, seed) in done: continue
        t0 = time.time(); bv, pt, ph, ncore = run(kind, nq or 10, nl or 5, monet, seed)
        row = dict(kind=kind, nq=nq, nl=nl, monet=monet, seed=seed, core_params=ncore, val=bv,
                   test_AUROC=mauc(Yt, pt), fairness_gap=fairness_gap(Yt, pt, tone),
                   F1_05=f1_score(Yt, pt >= 0.5, average="macro", zero_division=0),
                   HAM_AUROC=auc7(ph) if ph is not None else np.nan, sec=time.time() - t0)
        pd.DataFrame([row]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
        np.save(f"{a.out}/pred_{kind}_{nq}_{nl}_{int(monet)}_{seed}.npy", pt)
        if ph is not None: np.save(f"{a.out}/ham_{kind}_{nq}_{nl}_{seed}.npy", ph)
        print(f"{kind:9s} q{nq:2d} L{nl} monet={int(monet)} s{seed:3d} | core {ncore:3d} | "
              f"test {row['test_AUROC']:.4f} | HAM {row['HAM_AUROC']:.4f} | {row['sec']:.0f}s", flush=True)
S = pd.read_csv(CSV)
print(S.groupby(["monet", "nq", "nl", "kind"])[["core_params", "test_AUROC", "HAM_AUROC", "sec"]].mean().round(4).to_string())
