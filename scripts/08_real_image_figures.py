"""Step 8 (GPU, needs MILK10k images and the fine-tuned checkpoint, about 6 min on a T4): real-image figures.

Writes to --out:
  FigOverview   design with real lesions and the four headline results
  FigGallery    one random dermoscopic test lesion per diagnosis, with each model's probability for it
  FigOcclusion  feature-map occlusion maps of the four heads on five lesions
  FigFlips      lesions where entanglement lowers or raises the correct-class probability most
  FigNeighbours nearest training images under the classical RBF and the quantum fidelity kernel
  real_image_numbers.json and two CSV files with every number shown

The four heads (10 qubits, 5 layers, seed 42) are retrained with the sweep recipe; their test macro AUROC is
checked against sweep.csv. Lesions are drawn at random (seed 2026), never hand-picked.

  python scripts/08_real_image_figures.py --data data --milk-images DIR --milk-csv rarederm_merged_df.csv \
      --split rarederm_split_rebuilt.json --checkpoint best_efficientnet_b3.pt --out figures
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from qda import CLASSES as CL, SEEDS
from qda.models import Head
from qda.metrics import mauc

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data", help="unpacked Zenodo archive (effb3_features.npz, sweep.csv, pred_*.npy)")
ap.add_argument("--milk-images", required=True, help="folder with <lesion_id>/<isic_id>.jpg")
ap.add_argument("--milk-csv", required=True, help="rarederm_merged_df.csv: one row per image")
ap.add_argument("--milk-meta", default=None, help="MILK10k_Training_Metadata.csv, only if --milk-csv lacks image_type")
ap.add_argument("--split", required=True, help="rarederm_split_rebuilt.json")
ap.add_argument("--checkpoint", required=True, help="fine-tuned EfficientNet-B3 (key 'model')")
ap.add_argument("--out", default="figures")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
W = 174 / 25.4
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
COL = {"Linear head": "#6b6b6b", "Classical twin": "#2a78d6", "Unentangled circuit": "#1baf7a", "Entangled circuit": "#eb6834"}
KIND = {"Linear head": "linear", "Classical twin": "classical", "Unentangled circuit": "noent", "Entangled circuit": "quantum"}
NUM = {}


def save(fig, name):
    fig.savefig(f"{a.out}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{a.out}/{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig); print("saved", name, flush=True)


def square(path, n=600):
    im = Image.open(path).convert("RGB"); s = min(im.size)
    return im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((n, n))


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


# ---------------- data, checkpoint and alignment check ----------------
df = pd.read_csv(a.milk_csv); sp = json.load(open(a.split))
if "image_type" not in df.columns:
    df = df.merge(pd.read_csv(a.milk_meta)[["isic_id", "image_type"]], on="isic_id", how="left")
df["path"] = [f"{a.milk_images}/{l}/{i}.jpg" for l, i in zip(df.lesion_id, df.isic_id)]
TE = df.iloc[np.array(sp["test_idx"])].reset_index(drop=True); TR = df.iloc[np.array(sp["train_idx"])].reset_index(drop=True)
Z = np.load(f"{a.data}/effb3_features.npz")
net = torchvision.models.efficientnet_b3(weights=None); net.classifier[1] = nn.Linear(1536, 11)
sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"]
net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}); net = net.eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_x(paths):
    X = np.stack([np.array(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)) for p in paths])
    return (torch.from_numpy(X).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


with torch.no_grad():
    f32 = net.avgpool(net.features(to_x(TE.path[:32]))).flatten(1).cpu().numpy()
NUM["feature_max_abs_diff_first32"] = float(np.abs(f32 - Z["test_idx_F"][:32]).max())
assert (TE[CL].values.astype(np.float32) == Z["test_idx_Y"]).all(), "labels do not match the archive"
assert NUM["feature_max_abs_diff_first32"] < 1e-3, "features do not match the archive: wrong checkpoint or images"
print("alignment with the archive: OK", NUM["feature_max_abs_diff_first32"], flush=True)

Y = TE[CL].values; derm = TE.image_type.str.contains("dermoscop", case=False).values
avg = lambda kind, nq, nl: np.mean([np.load(f"{a.data}/pred_{kind}_{nq}_{nl}_0_{s}.npy") for s in SEEDS], 0)
PR = {m: avg(k, 0, 0) if k == "linear" else avg(k, 10, 5) for m, k in KIND.items()}
rng = np.random.default_rng(2026); pick = {}
for c in CL:
    k = CL.index(c); cand = np.where(derm & (Y[:, k] == 1))[0]
    pick[c] = int(rng.choice(cand if len(cand) else np.where(Y[:, k] == 1)[0]))

# ---------------- FigGallery ----------------
rows = []
fig = plt.figure(figsize=(W, W * 1.16))
gs = fig.add_gridspec(6, 4, height_ratios=[3, 1.1] * 3, hspace=0.42, wspace=0.12)
for j, c in enumerate(CL):
    r, cc = divmod(j, 4); i = pick[c]; k = CL.index(c)
    axi = fig.add_subplot(gs[2 * r, cc]); axi.imshow(square(TE.path[i])); clean(axi)
    axi.set_title(f"({'abcdefghijk'[j]}) {c}", loc="left", fontsize=7.5, fontweight="bold", pad=2)
    axb = fig.add_subplot(gs[2 * r + 1, cc]); vals = [float(PR[m][i, k]) for m in PR]
    axb.barh(range(4), vals, color=list(COL.values()), height=0.78)
    for y, v in enumerate(vals):
        if v >= 0.6: axb.text(v - 0.02, y, f"{v:.2f}", va="center", ha="right", fontsize=6.2, color="white", fontweight="bold")
        else: axb.text(v + 0.02, y, f"{v:.2f}", va="center", ha="left", fontsize=6.2)
    axb.set_xlim(0, 1); axb.set_ylim(3.6, -0.6); axb.set_yticks([]); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"], fontsize=6)
    rows.append(dict(cls=c, isic_id=TE.isic_id[i], **{m: round(v, 4) for m, v in zip(PR, vals)}))
axl = fig.add_subplot(gs[4:, 3]); axl.axis("off")
for y, m in enumerate(COL):
    axl.add_patch(plt.Rectangle((0.02, 0.80 - y * 0.15), 0.12, 0.09, color=COL[m], transform=axl.transAxes))
    axl.text(0.18, 0.845 - y * 0.15, m, va="center", fontsize=7.5, transform=axl.transAxes)
axl.text(0.02, 0.12, "Bars: predicted probability\nof the correct diagnosis", fontsize=7, transform=axl.transAxes)
save(fig, "FigGallery"); pd.DataFrame(rows).to_csv(f"{a.out}/FigGallery.csv", index=False)

# ---------------- retrain the four heads (10 qubits, 5 layers, seed 42) ----------------
T = {p: (torch.tensor(Z[f"{p}_F"], device=dev), torch.tensor(Z[f"{p}_Y"], device=dev)) for p in ["train_idx", "val_idx", "test_idx"]}
pos = T["train_idx"][1].sum(0); pw = ((len(T["train_idx"][1]) - pos) / pos.clamp(min=1)).clamp(max=10)


def train(kind, nq=10, nl=5, seed=42, epochs=40, bs=128):
    torch.manual_seed(seed); np.random.seed(seed); m = Head(kind, nq, nl).to(dev)
    Xtr, Ytr = T["train_idx"]; n = len(Xtr)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (n // bs)); best, bst = -1, None
    for _ in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]; loss = F.binary_cross_entropy_with_logits(m(Xtr[b]), Ytr[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad(): v = mauc(Z["val_idx_Y"], torch.sigmoid(m(T["val_idx"][0])).cpu().numpy())
        if v > best: best, bst = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); m.eval(); return m


SW = pd.read_csv(f"{a.data}/sweep.csv"); SW["monet"] = SW.monet.astype(str).str.lower().eq("true"); sw = SW[~SW.monet]
HEADS = {}
for name, kind in KIND.items():
    t0 = time.time(); HEADS[name] = train(kind)
    with torch.no_grad(): got = mauc(Z["test_idx_Y"], torch.sigmoid(HEADS[name](T["test_idx"][0])).cpu().numpy())
    nq, nl = (0, 0) if kind == "linear" else (10, 5)
    ref = sw[(sw.kind == kind) & (sw.nq == nq) & (sw.nl == nl) & (sw.seed == 42)].test_AUROC.iloc[0]
    NUM[f"retrained_AUROC_{kind}"] = round(float(got), 4); NUM[f"archived_AUROC_{kind}"] = round(float(ref), 4)
    print(f"{name:20s} retrained {got:.4f} | archived {ref:.4f} | {time.time() - t0:.0f}s", flush=True)

# ---------------- FigOcclusion ----------------
def occl(head, x, k):
    """Drop in the true-class logit when one of the 49 feature-map locations is removed (exact for any head)."""
    with torch.no_grad():
        A = net.features(x); B, C, H, W_ = A.shape; S = A.sum((2, 3))
        L0 = head(S / (H * W_))[torch.arange(B), k]
        Fl = (S[:, None, :] - A.flatten(2).transpose(1, 2)) / (H * W_ - 1)
        Ll = head(Fl.reshape(-1, C)).reshape(B, H * W_, -1)[torch.arange(B), :, k]
        return (L0[:, None] - Ll).reshape(B, H, W_).cpu().numpy()


idx = np.random.default_rng(7).choice(np.where(derm)[0], 300, replace=False); kk = Y[idx].argmax(1)
raw = {m: [] for m in HEADS}
for s in range(0, 300, 25):
    x = to_x(TE.path[idx[s:s + 25]]); k = torch.tensor(kk[s:s + 25], device=dev)
    for m, h in HEADS.items(): raw[m].append(occl(h, x, k).reshape(len(x), -1))
raw = {m: np.concatenate(v) for m, v in raw.items()}
for a_, b_ in [("Classical twin", "Linear head"), ("Unentangled circuit", "Linear head"), ("Entangled circuit", "Linear head"),
               ("Entangled circuit", "Unentangled circuit"), ("Unentangled circuit", "Classical twin")]:
    r = np.array([np.corrcoef(raw[a_][i], raw[b_][i])[0, 1] if raw[a_][i].std() > 0 and raw[b_][i].std() > 0 else np.nan
                  for i in range(300)])
    NUM[f"occlusion_r[{a_} vs {b_}]"] = [round(float(np.nanmedian(r)), 3), round(float(np.nanpercentile(r, 25)), 3),
                                         round(float(np.nanpercentile(r, 75)), 3), int(np.isnan(r).sum())]
SHOW = ["MEL", "BCC", "DF", "VASC", "MAL_OTH"]
fig, ax = plt.subplots(len(SHOW), 5, figsize=(W, W * len(SHOW) / 5 * 1.12))
for r_, c in enumerate(SHOW):
    i = pick[c]; k = CL.index(c); x = to_x([TE.path[i]])
    base = np.array(Image.open(TE.path[i]).convert("RGB").resize((224, 224), Image.BILINEAR))
    ax[r_, 0].imshow(base); ax[r_, 0].set_ylabel(c, fontsize=7.5, fontweight="bold")
    for j, m in enumerate(HEADS, start=1):
        d = occl(HEADS[m], x, torch.tensor([k], device=dev))[0]
        up = F.interpolate(torch.tensor(d)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
        up = np.clip(up, 0, None) / max(up.max(), 1e-8)
        with torch.no_grad(): p = torch.sigmoid(HEADS[m](net.avgpool(net.features(x)).flatten(1)))[0, k].item()
        ax[r_, j].imshow(base); ax[r_, j].imshow(up, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax[r_, j].text(4, 218, f"p = {p:.2f}", color="white", fontsize=6.5, fontweight="bold",
                       bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.55))
    for j in range(5): clean(ax[r_, j])
    ax[r_, 0].set_ylabel(c, fontsize=7.5, fontweight="bold")
for j, t in enumerate(["Input\n(224 x 224)", "Linear\nhead", "Classical\ntwin", "Unentangled\ncircuit", "Entangled\ncircuit"]):
    ax[0, j].set_title(f"({'abcde'[j]}) {t}", fontsize=7, loc="left", fontweight="bold", pad=3)
plt.subplots_adjust(wspace=0.04, hspace=0.05); save(fig, "FigOcclusion")

# ---------------- FigFlips (10 qubits, 2 layers: largest entanglement effect) ----------------
PE, PN = avg("quantum", 10, 2), avg("noent", 10, 2)
di = np.where(derm)[0]; kd = Y[di].argmax(1); pe, pn = PE[di, kd], PN[di, kd]; delta = pe - pn
NUM.update(dermoscopic_lesions=int(len(di)), entanglement_lowers_gt_0p10=int((delta < -0.10).sum()),
           entanglement_raises_gt_0p10=int((delta > 0.10).sum()), mean_change_true_class=round(float(delta.mean()), 3),
           median_change_true_class=round(float(np.median(delta)), 3),
           mean_change_wrong_classes=round(float((PE[di] - PN[di])[Y[di] == 0].mean()), 3),
           derm_AUROC_unentangled=round(mauc(Y[di].astype(float), PN[di]), 4), derm_AUROC_entangled=round(mauc(Y[di].astype(float), PE[di]), 4))
lo4, hi4 = np.argsort(delta)[:4], np.argsort(delta)[::-1][:4]
fig, ax = plt.subplots(2, 4, figsize=(W, W * 0.64))
for r_, sel in enumerate([lo4, hi4]):
    for j, t in enumerate(sel):
        i = di[t]; a_ = ax[r_, j]; a_.imshow(square(TE.path[i], 500)); clean(a_)
        a_.set_xlabel(f"{CL[kd[t]]}\nUnentangled {pn[t]:.2f}\nEntangled {pe[t]:.2f}", fontsize=6.8, linespacing=1.15)
    ax[r_, 0].set_title(["(a) Largest decreases with entanglement", "(b) Largest increases with entanglement"][r_],
                        loc="left", fontsize=7.5, fontweight="bold", pad=3)
plt.subplots_adjust(wspace=0.06, hspace=0.42); save(fig, "FigFlips")
pd.DataFrame(dict(isic_id=TE.isic_id.values[di], cls=[CL[k] for k in kd], p_unentangled=pn.round(4), p_entangled=pe.round(4),
                  delta=delta.round(4))).sort_values("delta").to_csv(f"{a.out}/FigFlips.csv", index=False)

# ---------------- FigNeighbours (same encoding as scripts/04_kernels.py, bandwidth s = 0.5) ----------------
Xtr_, Xte_ = Z["train_idx_F"].astype(np.float32), Z["test_idx_F"].astype(np.float32)
sc = StandardScaler().fit(Xtr_); A_tr, A_te = sc.transform(Xtr_), sc.transform(Xte_)
pca = PCA(8, random_state=0).fit(A_tr); sd_ = pca.transform(A_tr).std(0)
Ztr, Zte = (pca.transform(A_tr) / sd_).astype(np.float32), (pca.transform(A_te) / sd_).astype(np.float32)
Hm = np.array([[1, 1], [1, -1]], np.complex64) / np.sqrt(2)


def g1(psi, i, G):
    B = psi.shape[0]; p = np.moveaxis(psi, i + 1, 1); sh = p.shape
    return np.moveaxis(np.matmul(G, p.reshape(B, 2, -1)).reshape(sh), 1, i + 1)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2); G = np.zeros((len(t), 2, 2), np.complex64)
    G[:, 0, 0], G[:, 0, 1], G[:, 1, 0], G[:, 1, 1] = c, -s, s, c; return G


def rz(t):
    G = np.zeros((len(t), 2, 2), np.complex64); G[:, 0, 0], G[:, 1, 1] = np.exp(-0.5j * t), np.exp(0.5j * t); return G


def cnot_np(psi, c, t):
    psi = psi.copy(); ix = [slice(None)] * psi.ndim; ix[c + 1] = 1; ix = tuple(ix)
    psi[ix] = np.flip(psi[ix], axis=t + 1 if t < c else t).copy(); return psi


def encode(Zb, s=0.5, ent=True, reps=2):
    B, n = Zb.shape; psi = np.zeros((B,) + (2,) * n, np.complex64); psi[(slice(None),) + (0,) * n] = 1
    for i in range(n): psi = g1(psi, i, Hm)
    for _ in range(reps):
        for i in range(n): psi = g1(g1(psi, i, ry(s * Zb[:, i])), i, rz(s * Zb[:, i]))
        if ent:
            for i in range(n): psi = cnot_np(psi, i, (i + 1) % n)
    return psi.reshape(B, -1)


Str, Ste = encode(Ztr), encode(Zte)
sqd = lambda A, B: np.clip((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0, None)
sub = np.random.default_rng(0).choice(len(Ztr), 1000, replace=False); Dm = sqd(Ztr[sub], Ztr[sub])
gam = 1 / np.median(Dm[np.triu_indices(1000, 1)])
K_rbf = lambda q: np.exp(-gam * sqd(Zte[q], Ztr))
K_fid = lambda q: np.abs(Ste[q].conj() @ Str.T) ** 2
q200 = np.random.default_rng(3).choice(np.where(derm)[0], 200, replace=False)
ov10 = np.array([len(set(np.argsort(-K_rbf([q])[0])[:10]) & set(np.argsort(-K_fid([q])[0])[:10])) for q in q200])
NUM.update(top10_overlap_mean=round(float(ov10.mean()), 2), top10_overlap_chance=round(100 / len(Ztr), 4),
           top10_overlap_at_least5_pct=round(float((ov10 >= 5).mean() * 100), 1))
Ytr_ = TR[CL].values
fig, ax = plt.subplots(4, 6, figsize=(W, W * 0.74))
for b, c in enumerate(["DF", "VASC"]):
    q = pick[c]; k = CL.index(c)
    NUM[f"shared_top5_{c}"] = len(set(np.argsort(-K_rbf([q])[0])[:5]) & set(np.argsort(-K_fid([q])[0])[:5]))
    for r2, (lab, Kf) in enumerate([("Classical RBF", K_rbf), ("Quantum fidelity", K_fid)]):
        rr = 2 * b + r2; nb = np.argsort(-Kf([q])[0])[:5]
        if r2 == 0:
            ax[rr, 0].imshow(square(TE.path[q], 300)); ax[rr, 0].set_title(f"({'ab'[b]}) Query: {c}", fontsize=7, loc="left", fontweight="bold", pad=2)
        else: ax[rr, 0].axis("off")
        clean(ax[rr, 0])
        for j, t in enumerate(nb, start=1):
            a2 = ax[rr, j]; a2.imshow(square(TR.path[t], 300)); a2.set_xticks([]); a2.set_yticks([])
            for s_ in a2.spines.values(): s_.set_visible(True); s_.set_linewidth(2.2); s_.set_color("#1baf7a" if Ytr_[t, k] == 1 else "#bbbbbb")
            a2.set_xlabel(CL[int(Ytr_[t].argmax())], fontsize=6.2, labelpad=1)
        ax[rr, 1].set_ylabel(lab, fontsize=6.8, fontweight="bold")
plt.subplots_adjust(wspace=0.05, hspace=0.35); save(fig, "FigNeighbours")

# ---------------- FigOverview ----------------
sel = lambda k: sw[(sw.kind == k) & (sw.nq == (0 if k == "linear" else 10)) & (sw.nl == (0 if k == "linear" else 5))]
acc = {n: sel(k).test_AUROC.mean() for n, k in KIND.items()}; sec = {n: sel(k).sec.mean() for n, k in KIND.items()}
LOW, HIGH, OVL = NUM["entanglement_lowers_gt_0p10"], NUM["entanglement_raises_gt_0p10"], NUM["top10_overlap_mean"]
fig = plt.figure(figsize=(W, W * 0.70))
top = fig.add_axes([0, 0.50, 1, 0.48]); top.axis("off"); top.set_xlim(0, 100); top.set_ylim(0, 50)
top.text(0, 49.5, "(a) Controlled design: only the small core between the features and the read-out changes", fontsize=7.5, fontweight="bold", va="top")
for j, c in enumerate(["MEL", "BCC", "DF", "VASC"]):
    ia = fig.add_axes([0.005 + (j % 2) * 0.105, 0.735 - (j // 2) * 0.205, 0.10, 0.19]); ia.imshow(square(TE.path[pick[c]], 300)); clean(ia)
    ia.text(6, 290, c, color="white", fontsize=6, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=0.55, pad=1))


def box(x, y, w, h, txt, fc):
    top.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555555", lw=0.8))
    top.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.8)


arrow = lambda x0, y0, x1, y1: top.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#333333"))
box(25, 22, 13, 10, "EfficientNet-B3\n(frozen)\n1,536 features", "#eeeeee"); arrow(22.5, 27, 24.6, 27)
box(43, 22, 12, 10, "Input network\n1536 > 64 > $n_q$\n($n_q \\leq 10$)", "white"); arrow(38.4, 27, 42.6, 27)
cores = [("Entangled circuit", "#fbe3d6", 38.5), ("Unentangled circuit", "#d6f2e6", 27), ("Classical twin (same size)", "#dbe8f8", 15.5)]
for t, fc_, y in cores: box(61, y - 4, 19, 8, t, fc_); arrow(55.4, 27, 60.6, y)
box(86, 23, 12, 8, "Linear read-out\n11 diagnoses", "white")
for _, _, y in cores: arrow(80.4, y, 85.6, 27)
box(48, 2, 50, 5.5, "Reference: linear head on all 1,536 features (no bottleneck, no core)", "#f2f2f2")
top.annotate("", (47.6, 4.75), (31.5, 21.6), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#333333", connectionstyle="angle,angleA=-90,angleB=180"))
names = list(acc); cols = [COL[n] for n in names]; short = ["Linear", "Twin", "Unent.", "Ent."]
b1 = fig.add_axes([0.06, 0.07, 0.18, 0.31]); b1.bar(range(4), [acc[n] for n in names], color=cols, width=0.7)
b1.set_ylim(0.75, 0.95); b1.set_xticks(range(4)); b1.set_xticklabels(short, fontsize=6.5); b1.set_ylabel("Macro AUROC (MILK10k test)", fontsize=6.5)
for i, n in enumerate(names): b1.text(i, acc[n] + 0.003, f"{acc[n]:.3f}", ha="center", fontsize=6)
b1.set_title("(b) Accuracy\n10 qubits, 5 layers", fontsize=7, loc="left", fontweight="bold")
b2 = fig.add_axes([0.32, 0.07, 0.18, 0.31]); b2.bar([0, 1], [LOW, HIGH], color=["#eb6834", "#1baf7a"], width=0.6)
b2.set_xticks([0, 1]); b2.set_xticklabels(["Lowered", "Raised"], fontsize=6.5); b2.set_ylim(0, max(LOW, HIGH) * 1.13)
for i, v in enumerate([LOW, HIGH]): b2.text(i, v + max(LOW, HIGH) * 0.015, str(v), ha="center", fontsize=6.5)
b2.set_ylabel("Dermoscopic test lesions", fontsize=6.5)
b2.set_title("(c) Entanglement and the\ncorrect-class probability", fontsize=7, loc="left", fontweight="bold")
b3 = fig.add_axes([0.58, 0.07, 0.18, 0.31]); b3.bar(range(4), [sec[n] for n in names], color=cols, width=0.7)
b3.set_xticks(range(4)); b3.set_xticklabels(short, fontsize=6.5); b3.set_ylabel("Training time per run (s)", fontsize=6.5)
for i, n in enumerate(names): b3.text(i, sec[n] + 3, f"{sec[n]:.0f}", ha="center", fontsize=6)
b3.set_title("(d) Cost\n10 qubits, 5 layers", fontsize=7, loc="left", fontweight="bold")
b4 = fig.add_axes([0.84, 0.07, 0.15, 0.31]); b4.bar([0], [OVL], color="#2a78d6", width=0.5)
b4.set_xlim(-0.6, 0.6); b4.set_ylim(0, 10); b4.set_xticks([0]); b4.set_xticklabels(["RBF vs\nquantum"], fontsize=6.5)
b4.text(0, OVL + 0.2, f"{OVL:.1f} / 10", ha="center", fontsize=6.5); b4.set_ylabel("Shared nearest neighbours", fontsize=6.5)
b4.set_title("(e) Kernels\ntop-10 overlap", fontsize=7, loc="left", fontweight="bold")
for b in (b1, b2, b3, b4): b.tick_params(axis="y", labelsize=6)
save(fig, "FigOverview")

json.dump(NUM, open(f"{a.out}/real_image_numbers.json", "w"), indent=1)
print(json.dumps(NUM, indent=1))
