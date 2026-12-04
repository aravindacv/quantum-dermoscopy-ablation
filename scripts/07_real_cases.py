"""Step 7 (CPU, needs MILK10k images): Fig. 8, one randomly drawn dermoscopic test lesion per class
(seed 2026, no hand-picking) and each model's probability for the true class.

  python scripts/07_real_cases.py --data data --milk MILK10_2024 --split split.json --out figures
"""
import argparse, os, glob, json, numpy as np, pandas as pd, matplotlib
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="figures")
ap.add_argument("--milk", required=True, help="MILK10k folder with MILK10k_Training_Metadata.csv, MILK10k_Training_GroundTruth.csv and images")
ap.add_argument("--split", required=True, help="split JSON with test_idx")
_a = ap.parse_args()
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
QD = _a.data; FIG = _a.out; os.makedirs(FIG, exist_ok=True)
MD = _a.milk
S = json.load(open(_a.split))
M = pd.read_csv(f"{MD}/MILK10k_Training_Metadata.csv"); G = pd.read_csv(f"{MD}/MILK10k_Training_GroundTruth.csv")
CL = list(G.columns[1:]); T = M.merge(G, on="lesion_id", how="left")
Yte = np.load(f"{QD}/effb3_features.npz")["test_idx_Y"]
te = T.iloc[S["test_idx"]].reset_index(drop=True)

# 1) alignment check: metadata row labels must equal the saved test labels
match = (te[CL].values.argmax(1) == Yte.argmax(1)).mean()
print(f"rows={len(te)}  label agreement with saved test_idx_Y = {match:.4f}")
assert match > 0.999, "Row order does not match the saved features — STOP and paste this output."

# 2) predictions on the test set (mean over seeds)
def load(pattern):
    fs = sorted(glob.glob(f"{QD}/{pattern}")); assert fs, pattern
    P = np.mean([np.load(f) for f in fs], 0); return 1 / (1 + np.exp(-P)) if (P.min() < 0 or P.max() > 1) else P
PR = {"Linear head": load("pred_linear_0_0_0_*.npy"), "Classical twin": load("pred_classical_10_5_0_*.npy"),
      "Unentangled circuit": load("pred_noent_10_5_0_*.npy"), "Entangled circuit": load("pred_quantum_10_5_0_*.npy")}
for k, v in PR.items(): print(f"{k:20s} shape {v.shape}")

# 3) one dermoscopic test lesion per class, chosen at random with a fixed seed (no hand-picking)
img_paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{MD}/**/*.jpg", recursive=True)}
derm = te.image_type.str.contains("dermoscop", case=False)
SHOW = ["MAL_OTH", "BEN_OTH", "VASC", "INF", "DF", "MEL"]; rng = np.random.default_rng(2026); picks = []
for c in SHOW:
    k = CL.index(c); cand = np.where(derm & (Yte[:, k] == 1) & te.isic_id.isin(img_paths))[0]
    if len(cand): picks.append((c, int(rng.choice(cand))))
print("picked test rows:", picks)

# 4) figure
COL = {"Linear head": "#6b6b6b", "Classical twin": "#2a78d6", "Unentangled circuit": "#1baf7a", "Entangled circuit": "#eb6834"}
n = len(picks); fig, ax = plt.subplots(2, n, figsize=(2.15 * n, 4.6), gridspec_kw={"height_ratios": [1.15, 1]})
rows = []
for j, (c, i) in enumerate(picks):
    k = CL.index(c); im = Image.open(img_paths[te.isic_id[i]]).convert("RGB"); im.thumbnail((600, 600))
    ax[0, j].imshow(im); ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
    for s in ax[0, j].spines.values(): s.set_visible(False)
    ax[0, j].set_title(f"{c}\n{te.isic_id[i]}", fontsize=8.5)
    vals = [PR[m][i, k] for m in COL]; rows.append(dict(cls=c, isic_id=te.isic_id[i], **{m: round(float(v), 3) for m, v in zip(COL, vals)}))
    a = ax[1, j]; a.barh(range(4), vals, color=list(COL.values()), height=0.62, edgecolor="white", linewidth=2)
    # for y, v in enumerate(vals): a.text(min(v + 0.03, 0.80), y, f"{v:.2f}", va="center", fontsize=7.5)
    for y, v in enumerate(vals):
        a.text(v - 0.03, y, f"{v:.2f}", va="center", ha="right", fontsize=7.5, color="white", weight="bold") if v > 0.8 else a.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=7.5)
    a.set_xlim(0, 1); a.invert_yaxis(); a.set_yticks(range(4)); a.set_yticklabels(list(COL) if j == 0 else [], fontsize=7.5)
    a.set_xticks([0, 0.5, 1]); a.tick_params(labelsize=7); a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="x", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    if j == n // 2: a.set_xlabel("Predicted probability of the true diagnosis", fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/Fig8.png", dpi=600, bbox_inches="tight"); fig.savefig(f"{FIG}/Fig8.pdf", bbox_inches="tight")
pd.DataFrame(rows).to_csv(f"{FIG}/Fig8_cases.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
print("saved Fig8")