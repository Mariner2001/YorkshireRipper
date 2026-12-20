"""Figures 1-4 of the paper, drawn from the tables written by case_study.py and
run_monte_carlo.py (run those first). Output: ../figures/figure{1,2,3,4}_*.pdf

Usage:  python make_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find geoprofile_common.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Ellipse
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.stats import chi2

from geoprofile_common import (F, G, X, HEATON, CLAYTON, TABLES, FIGURES, psi, psi_tau, rossmo_score,
                               cgt_rule_B)

FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "axes.titleweight": "normal", "axes.titlelocation": "left", "lines.linewidth": 1.5,
    "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
C_CGT, C_PROP, C_CEN, C_HARD = "#D55E00", "#0072B2", "#6B6B6B", "#CC79A7"
Q95 = chi2.ppf(0.95, 2)


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")


def ellipse_params(C):
    ev, V = np.linalg.eigh(C)
    return 2 * np.sqrt(Q95 * ev[1]), 2 * np.sqrt(Q95 * ev[0]), np.degrees(np.arctan2(V[1, 1], V[0, 1]))


est = pd.read_csv(TABLES / "case_study_estimates.csv").set_index("method")
sens = pd.read_csv(TABLES / "case_study_sensitivity_B.csv")
jk = pd.read_csv(TABLES / "case_study_jackknife.csv")
reg = pd.read_csv(TABLES / "case_study_regions.csv").set_index("region")
mc = pd.read_csv(TABLES / "monte_carlo_rmse.csv")
xy = lambda m: est.loc[m, ["x_km", "y_km"]].to_numpy(float)
zR2, zR1 = xy("CGT, B = 2 km, Euclidean"), xy("CGT, B = 1 km, Euclidean")
zP, cen = xy("Proposed (alpha = 8, beta = 3, B = 2)"), xy("Centroid")

# ------------------------------------------------------------------------- Figure 1
B_, tau = 2.0, 0.3
d = np.linspace(0, 8, 4001)
jump = (F + G) * B_ ** (-F - 1)
fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.plot(d, psi(d, B_), color=C_CGT, lw=1.6, label="CGT term $\\psi(d)$")
ax.plot(d, psi_tau(d, B_, tau), color=C_PROP, lw=1.6, ls="--", label="Smoothed $\\psi_\\tau(d)$, $\\tau=0.3$ km")
ax.axvline(B_, color="#6B6B6B", lw=0.8, ls=":")
ax.text(B_ + 0.1, 0.02, "$d = B$", color="#6B6B6B", fontsize=7)
ax.annotate(f"slope jump {jump:.2f} km$^{{-1}}$", xy=(B_ + 0.03, B_ ** -F), xytext=(3.1, 0.31), fontsize=7,
            arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.7))
ax.set_xlabel("Distance $d$ to the crime site (km)")
ax.set_ylabel("Score contribution")
ax.set_title("Smoothing removes the kink at $d=B$")
ax.set_xlim(0, 8); ax.set_ylim(0, 0.52)
ax.legend(loc="upper right", frameon=False, fontsize=7)
fig.savefig(FIGURES / "figure1_score_profile.pdf")
plt.close(fig)

# ------------------------------------------------------------------------- Figure 2
mx = np.arange(X[:, 0].min() - 5, X[:, 0].max() + 5 + 1e-9, 0.2)
my = np.arange(X[:, 1].min() - 5, X[:, 1].max() + 5 + 1e-9, 0.2)
MX, MY = np.meshgrid(mx, my)
S2 = rossmo_score(np.column_stack([MX.ravel(), MY.ravel()]), X, 2.0).reshape(MX.shape)
B_rule_euc, B_rule_man = cgt_rule_B(X, "euclid"), cgt_rule_B(X, "manhattan")
fig = plt.figure(figsize=(4.95, 3.4))
gs = GridSpec(2, 2, width_ratios=[1.62, 1.0], height_ratios=[1, 1], wspace=0.33, hspace=0.55, figure=fig)
ax, axb, axc = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
im = ax.pcolormesh(MX, MY, S2, cmap="Greys", shading="auto", vmin=0, vmax=S2.max() * 1.7, rasterized=True)
ax.scatter(X[:, 0], X[:, 1], s=10, color="#1b2a4a", zorder=3, label="Crime site")
ax.scatter(*HEATON, marker="*", s=70, color="black", zorder=5, label="Heaton (anchor)")
ax.scatter(*CLAYTON, marker="*", s=55, facecolor="white", edgecolor="black", lw=0.8, zorder=5, label="Clayton")
ax.scatter(*zR2, marker="X", s=45, color=C_CGT, edgecolor="white", lw=0.5, zorder=6, label="CGT, $B$ = 2 km")
ax.scatter(*zR1, marker="P", s=40, color=C_CGT, edgecolor="white", lw=0.5, zorder=6, label="CGT, $B$ = 1 km")
ax.scatter(*zP, marker="o", s=30, color=C_PROP, edgecolor="white", lw=0.5, zorder=6, label="Proposed")
ax.scatter(*cen, marker="s", s=26, color=C_CEN, edgecolor="white", lw=0.5, zorder=6, label="Centroid")
for txt, (tx, ty, ha) in {"Leeds": (11.0, 6.2, "left"), "Manchester": (-28.3, -41.6, "left"),
                          "Halifax": (-7.3, -13.4, "center"), "Huddersfield": (0.3, -17.8, "left")}.items():
    ax.text(tx, ty, txt, fontsize=7, color="#333333", ha=ha)
ax.set_aspect("equal"); ax.set_xlim(mx.min(), mx.max()); ax.set_ylim(my.min(), my.max())
ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
ax.set_title("CGT peak moves with $B$")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.66), frameon=False, fontsize=7, handletextpad=0.2,
          borderaxespad=0.2, labelspacing=0.3)
cax = ax.inset_axes([0.04, 0.9, 0.3, 0.025])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([]); cb.outline.set_linewidth(0.4)
cax.set_title("CGT score, $B$ = 2 km", fontsize=7, pad=2)
for bb in (B_rule_euc, B_rule_man):
    axb.axvline(bb, color="#9a9a9a", lw=0.7, ls=":"); axc.axvline(bb, ymax=0.42, color="#9a9a9a", lw=0.7, ls=":")
axb.plot(sens.B, sens.cgt_euc_errH, color=C_CGT, lw=1.3, marker="o", ms=2.5)
axb.plot(sens.B, sens.cgt_man_errH, color=C_CGT, lw=1.1, ls="--", marker="^", ms=2.5)
axb.plot(sens.B, sens.prop_errH, color=C_PROP, lw=1.3, marker="s", ms=2.3)
axb.axhline(np.linalg.norm(cen - HEATON), color=C_CEN, lw=1.1, ls="-.")
axb.set_ylabel("Error to Heaton (km)"); axb.set_xlim(0, 4.15); axb.set_ylim(0, 18)
axb.set_title("CGT error jumps at $B\\approx1.6$ km")
axc.plot(sens.B, sens.cgt_euc_HS, color=C_CGT, lw=1.3, marker="o", ms=2.5, label="CGT, Euclid.")
axc.plot(sens.B, sens.cgt_man_HS, color=C_CGT, lw=1.1, ls="--", marker="^", ms=2.5, label="CGT, Manh.")
axc.plot(sens.B, sens.prop_HS, color=C_PROP, lw=1.3, marker="s", ms=2.3, label="Proposed")
axc.axhline(est.loc["Centroid", "HS_pct"], color=C_CEN, lw=1.1, ls="-.", label="Centroid")
axc.plot([], [], color="#9a9a9a", lw=0.7, ls=":", label="CGT rule")
axc.set_xlabel("Buffer radius $B$ (km)"); axc.set_ylabel("Hit score (%)")
axc.set_xlim(0, 4.15); axc.set_ylim(0, 36)
axc.set_title("CGT hit score is better")
axc.legend(loc="upper left", frameon=False, fontsize=7, handlelength=1.8, labelspacing=0.12, borderaxespad=0.0)
for a_, L_ in zip((ax, axb, axc), "abc"):
    panel_letter(a_, L_)
fig.savefig(FIGURES / "figure2_case_study.pdf")
plt.close(fig)

# ------------------------------------------------------------------------- Figure 3
loo = lambda m: jk.loc[jk.method == m, ["x_km", "y_km"]].to_numpy(float)
JP, JR = loo("Proposed"), loo("CGT, B = 2 km")
r_model = reg.loc["model-based disc (Theorem 3)", "radius_km"]
cov = lambda r: np.array([[reg.loc[r, "cov_xx"], reg.loc[r, "cov_xy"]], [reg.loc[r, "cov_xy"], reg.loc[r, "cov_yy"]]])
wS, hS, aS = ellipse_params(cov("sandwich ellipse"))
wB, hB, aB = ellipse_params(cov("bootstrap ellipse (4,000 resamples)"))
inLeeds = np.linalg.norm(JR - zR2, axis=1) < 2.0
inBrad = np.linalg.norm(JR - HEATON, axis=1) < 6.0
pB = JR[inBrad].mean(0)
fig, ax = plt.subplots(figsize=(3.55, 2.75))
ax.scatter(X[:, 0], X[:, 1], s=10, color="#1b2a4a", zorder=3, label="Crime site")
ax.add_patch(Circle(zP, r_model, fill=False, ec=C_PROP, lw=1.1, ls="--", label="95% model-based"))
ax.add_patch(Ellipse(zP, wB, hB, angle=aB, fill=False, ec=C_PROP, lw=1.1, ls="-", label="95% bootstrap"))
ax.add_patch(Ellipse(zP, wS, hS, angle=aS, fill=False, ec=C_CEN, lw=1.0, ls="-.", label="95% sandwich"))
ax.scatter(JP[:, 0], JP[:, 1], s=14, facecolor="white", edgecolor=C_PROP, lw=0.8, zorder=4, label="Proposed, leave-one-out")
ax.scatter(JR[:, 0], JR[:, 1], s=16, marker="x", color=C_CGT, lw=0.9, zorder=4, label="CGT, leave-one-out")
ax.scatter(*zP, s=34, color=C_PROP, edgecolor="white", lw=0.5, zorder=6, label="Proposed")
ax.scatter(*zR2, marker="X", s=45, color=C_CGT, edgecolor="white", lw=0.5, zorder=6, label="CGT, $B$ = 2 km")
ax.scatter(*HEATON, marker="*", s=70, color="black", zorder=7, label="Heaton (anchor)")
ax.scatter(*CLAYTON, marker="*", s=55, facecolor="white", edgecolor="black", lw=0.8, zorder=7, label="Clayton")
ax.text(pB[0] + 0.3, pB[1] + 1.3, f"{int(inBrad.sum())}$\\times$", fontsize=7, color=C_CGT, ha="center")
ax.text(zR2[0] + 0.5, zR2[1] + 1.4, f"{int(inLeeds.sum())}$\\times$", fontsize=7, color=C_CGT, ha="center")
ax.set_aspect("equal"); ax.set_xlim(-22, 27); ax.set_ylim(-20, 11)
ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
ax.set_title("Proposed estimate is stable; CGT peak is not")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False, fontsize=7, handletextpad=0.3, labelspacing=0.35)
fig.savefig(FIGURES / "figure3_uncertainty_jackknife.pdf")
plt.close(fig)

# ------------------------------------------------------------------------- Figure 4
titles = {"A1": "A1: $B/\\alpha=0.25$", "A2": "A2: $B/\\alpha=1$", "K": "K: CGT-kernel data"}
fig, axes = plt.subplots(1, 3, figsize=(5.55, 2.55))
for ax_, sc in zip(axes, ["A1", "A2", "K"]):
    d_ = mc[mc.scenario == sc].sort_values("n")
    ax_.plot(d_.n, d_.rmse_soft, color=C_PROP, lw=1.2, marker="o", ms=2.8, label="Proposed")
    ax_.plot(d_.n, d_.rmse_cgt, color=C_CGT, lw=1.2, marker="s", ms=2.6, label="CGT")
    if sc != "K":
        ax_.plot(d_.n, d_.theory_soft, color=C_PROP, lw=0.9, ls=":", label="Proposed, asymptotic")
        ax_.plot(d_.n, d_.theory_cgt, color=C_CGT, lw=0.9, ls=":", label="CGT, asymptotic")
        ax_.plot(d_.n, d_.rmse_hard, color=C_HARD, lw=1.1, ls="--", marker="^", ms=2.8, label="Hard buffer")
    ax_.plot(d_.n, d_.rmse_cen, color=C_CEN, lw=1.0, ls="-.", marker="D", ms=2.2, label="Centroid")
    ax_.set_xscale("log"); ax_.set_yscale("log")
    ax_.set_title(titles[sc], fontsize=8)
    ax_.set_xlabel("Number of crimes $n$")
    ax_.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v):d}" if v < 1000 else f"{int(v / 1000)}k"))
    ax_.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax_.yaxis.set_minor_formatter(NullFormatter()); ax_.xaxis.set_minor_formatter(NullFormatter())
    ax_.margins(0.05)
axes[2].yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2]))
axes[0].set_ylabel("RMSE (km)")
for ax_, L_ in zip(axes, "abc"):
    panel_letter(ax_, L_, dx=-0.28)
h, l = axes[0].get_legend_handles_labels()
fig.subplots_adjust(wspace=0.42, bottom=0.36)
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.savefig(FIGURES / "figure4_monte_carlo.pdf")
plt.close(fig)
print("figures written to", FIGURES)
