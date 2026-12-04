"""Step 6 (CPU, <1 min): figures for the paper, without titles inside the artwork.

Panels are marked (a), (b), ...; width 174 mm; sans-serif lettering; PDF (vector) and 600 dpi PNG.

  python scripts/06_figures.py --data data --results results --out figures
"""
import argparse, os, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figures")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
SW = pd.read_csv(f"{a.data}/sweep.csv"); SW["monet"] = SW.monet.astype(str).str.lower().eq("true")
PS = pd.read_csv(f"{a.results}/paired_stats.csv")
FS = pd.read_csv(f"{a.results}/kernels/fewshot.csv"); GD = pd.read_csv(f"{a.results}/kernels/geometric_difference.csv")
SN = pd.read_csv(f"{a.results}/sine/sine.csv")

names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Arial", "Helvetica", "Liberation Sans"] if f in names), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})
W = 174 / 25.4                                   # full text width in inches
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6b6b6b"
KIND = {"quantum": ("Entangled circuit", ORANGE, "o", "-"), "noent": ("Circuit, no entanglement", AQUA, "s", "--"),
        "classical": ("Classical twin (matched parameters)", BLUE, "^", ":")}


def save(fig, name):
    fig.savefig(f"{a.out}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{a.out}/{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig); print("saved", name)


def letter(ax, s):
    ax.set_title(f"({s})", loc="left", fontweight="bold")


# Fig. 2: macro AUROC against circuit size
lin = SW[(SW.kind == "linear") & (~SW.monet)]
fig, ax = plt.subplots(2, 2, figsize=(W, 4.9), sharex=True, sharey="row")
for r, (col, lab) in enumerate([("test_AUROC", "MILK10k test"), ("HAM_AUROC", "HAM10000 external")]):
    for c, nl in enumerate([2, 5]):
        x = ax[r, c]
        for k, (name, colr, mk, ls) in KIND.items():
            g = SW[(SW.kind == k) & (SW.nl == nl) & (~SW.monet)].groupby("nq")[col].agg(["mean", "std"])
            x.errorbar(g.index, g["mean"], yerr=g["std"], color=colr, marker=mk, ls=ls, ms=5, lw=1.6, capsize=2.5, label=name)
        x.axhline(lin[col].mean(), color=GREY, ls="-.", lw=1.1, label="Linear head (no core)")
        letter(x, "abcd"[2 * r + c]); x.text(0.99, 0.03, f"{lab}, {nl} layers", transform=x.transAxes, ha="right", fontsize=7.5)
        x.set_xticks([4, 6, 8, 10])
        if c == 0: x.set_ylabel("Macro AUROC")
        if r == 1: x.set_xlabel("Number of qubits")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02)); fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "Fig2")

# Fig. 3: paired differences with 95% bootstrap intervals
ci = lambda s: tuple(map(float, re.findall(r"[-+]?\d*\.\d+", s)))
comps = [("quantum − no-entanglement", "Entangled − unentangled", ORANGE), ("quantum − classical", "Entangled − classical twin", BLUE),
         ("no-entanglement − classical", "Unentangled − classical twin", AQUA)]
fig, ax = plt.subplots(1, 3, figsize=(W, 3.4), sharey=True)
labels = [f"{q} qubits, {l} layers" for q in [4, 6, 8, 10] for l in [2, 5]]
for j0, (x, (cmp_, lab, colr)) in enumerate(zip(ax, comps)):
    d = PS[PS.comparison == cmp_].sort_values(["nq", "nl"]).reset_index(drop=True)
    for j, (ds, off, mk) in enumerate([("MILK", -0.15, "o"), ("HAM", 0.15, "D")]):
        cc = colr if j == 0 else GREY
        for i, row in d.iterrows():
            lo, hi = ci(row[f"{ds}_CI"]); sig = lo > 0 or hi < 0
            x.plot([lo, hi], [i + off, i + off], color=cc, lw=1.4)
            x.plot(row[ds], i + off, mk, ms=4.5, color=cc, mfc=cc if sig else "white", mew=1.2)
    x.axvline(0, color="#333333", lw=0.8); letter(x, "abc"[j0]); x.set_xlabel(f"{lab}\n(difference in macro AUROC)")
    x.set_yticks(range(len(labels))); x.set_yticklabels(labels); x.invert_yaxis(); x.xaxis.set_major_locator(plt.MaxNLocator(4))
fig.legend(handles=[Line2D([], [], marker="o", color="#333", lw=1.4, label="MILK10k test"),
                    Line2D([], [], marker="D", color=GREY, lw=1.4, label="HAM10000 external"),
                    Line2D([], [], marker="o", ls="", color="#333", mfc="white", label="95% interval includes 0 (open marker)")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "Fig3")

# Fig. 4: accuracy against cost
fig, x = plt.subplots(figsize=(W * 0.8, 3.3))
m = SW[~SW.monet].groupby(["kind", "nq", "nl"])[["test_AUROC", "sec"]].mean().reset_index()
for k, (name, colr, mk, _) in {**KIND, "linear": ("Linear head", GREY, "*", "")}.items():
    d = m[m.kind == k]
    x.scatter(d.sec, d.test_AUROC, s=40 if k != "linear" else 120, color=colr, marker=mk, edgecolor="white", linewidth=0.8, alpha=0.9, label=name, zorder=3)
x.set_xscale("log"); x.set_xlabel("Training time per run (s, logarithmic scale)"); x.set_ylabel("MILK10k test macro AUROC")
x.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); fig.tight_layout(); save(fig, "Fig4")

# Fig. 5: same function, different parameterisation
fig, ax = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
SPEC = [("no-entanglement circuit", 2, AQUA, "s", "-", "Unentangled circuit, 2 layers"),
        ("no-entanglement circuit", 5, AQUA, "s", "--", "Unentangled circuit, 5 layers"),
        ("sine unit (2 params/qubit)", 2, YELLOW, "D", "-", "Sine unit a sin(πq) + b cos(πq)"),
        ("classical MLP twin", 2, BLUE, "^", "-", "Classical twin, 2-layer budget"),
        ("classical MLP twin", 5, BLUE, "^", "--", "Classical twin, 5-layer budget")]
for j, (x, (col, lab)) in enumerate(zip(ax, [("test_AUROC", "MILK10k test"), ("HAM_AUROC", "HAM10000 external")])):
    for core, nl, c_, mk, ls, name in SPEC:
        s = SN[(SN.core == core) & (SN.nl == nl)].groupby("nq")[col].agg(["mean", "std"])
        x.errorbar(s.index, s["mean"], yerr=s["std"], color=c_, marker=mk, ls=ls, lw=1.6, ms=5, capsize=2.5, label=name)
    letter(x, "ab"[j]); x.text(0.99, 0.03, lab, transform=x.transAxes, ha="right", fontsize=7.5)
    x.set_xticks([4, 6, 8, 10]); x.set_xlabel("Number of qubits or units")
ax[0].set_ylabel("Macro AUROC"); h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04)); fig.tight_layout(rect=(0, 0.12, 1, 1)); save(fig, "Fig5")

# Fig. 6: few-shot kernels
KER = {"Classical RBF (8-d)": (BLUE, "^", "-"), "Linear (full features)": (GREY, "x", "--"),
       "Quantum fidelity (entangled)": (ORANGE, "o", "-"), "Quantum fidelity (no entanglement)": (AQUA, "s", "-"),
       "Projected quantum (entangled)": (YELLOW, "o", ":"), "Projected quantum (no entanglement)": (MAGENTA, "s", ":")}
FS["shot"] = FS.shot.astype(str); order = ["5", "10", "25", "all"]
fig, ax = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
for j, (x, (col, lab)) in enumerate(zip(ax, [("test_AUROC", "MILK10k test, five rare classes"), ("HAM_AUROC", "HAM10000 external, DF and VASC")])):
    for k, (colr, mk, ls) in KER.items():
        g = FS[FS.kernel == k].dropna(subset=[col]).groupby("shot")[col].mean().reindex(order)
        x.plot(range(4), g.values, color=colr, marker=mk, ls=ls, lw=1.6, ms=5, label=k)
    x.set_xticks(range(4)); x.set_xticklabels(order); x.set_xlabel("Positive training examples per rare class")
    letter(x, "ab"[j]); x.text(0.99, 0.03, lab, transform=x.transAxes, ha="right", fontsize=7.5)
ax[0].set_ylabel("One-vs-rest AUROC"); h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(rect=(0, 0.14, 1, 1)); save(fig, "Fig6")

# Fig. 7: geometric difference at lambda = 0.01
g = GD[GD.lam == 0.01].copy(); cal = float(g[g.kernel.str.startswith("(calibration)")].g.iloc[0])
g = g[~g.kernel.str.startswith("(calibration)")]
bw = {0: "0.25", 1: "0.5", 2: "1.0"}
g["label"] = [f"{k}, s = {bw[o]}" if "uantum" in k else k for k, o in zip(g.kernel, g.option)]
fig, x = plt.subplots(figsize=(W * 0.85, 3.5))
x.barh(range(len(g)), g.g, color=[KER.get(k, (GREY,))[0] for k in g.kernel], height=0.62, edgecolor="white", linewidth=1.5,
       hatch=["//" if "no entanglement" in k else "" for k in g.kernel])
x.axvline(cal, color="#333333", ls="--", lw=1, label=f"Two classical RBF kernels compared with each other (g = {cal:.1f})")
x.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17))
x.set_yticks(range(len(g))); x.set_yticklabels(g.label); x.invert_yaxis(); x.grid(axis="y", visible=False)
x.set_xlabel(r"Geometric difference $g(K_C \Vert K)$ at $\lambda = 0.01$")
for i, v in enumerate(g.g):
    x.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=7, zorder=4,
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
fig.tight_layout(); save(fig, "Fig7")
