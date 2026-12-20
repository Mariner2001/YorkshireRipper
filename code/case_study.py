"""Yorkshire Ripper case study (Section 5 of the paper).

Reproduces Table 3 (estimates, error distances, hit scores), the buffer-radius sensitivity
analysis and switch points (Section 5.3, Figure 2b-c), the leave-one-out (jackknife) analysis
(Section 5.4, Figure 3) and the 95% regions of Section 5.5 (Figure 3). Results are written
to ../tables/case_study_*.csv; the numbers quoted in the paper are printed.

Usage:  python case_study.py          (about 3-5 minutes; the bootstrap takes most of it)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find geoprofile_common.py

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats import chi2

from geoprofile_common import (NAMES, X, HEATON, CLAYTON, TABLES, rossmo_score, rossmo_argmax,
                               cgt_rule_B, energy, spatial_median, proposed, alpha_ml,
                               smoothed_score, hs_grid, hit_score, dist)

TABLES.mkdir(exist_ok=True)
Q95 = chi2.ppf(0.95, 2)
ALPHA, BETA, B0 = 8.0, 3.0, 2.0
err = lambda z, a: float(np.linalg.norm(np.asarray(z) - a))
Zg = hs_grid(X)                                      # 150 x 150 hit-score grid
cen = X.mean(0)

# ------------------------------------------------------------------------- Table 3
zP = proposed(X, ALPHA, BETA, B0)
zSM = spatial_median(X)
B_rule_man, B_rule_euc = cgt_rule_B(X, "manhattan"), cgt_rule_B(X, "euclid")
rows = []
for lab, B, met in [("CGT, B = 2 km, Euclidean", 2.0, "euclid"),
                    ("CGT, B = CGT rule, Manhattan", B_rule_man, "manhattan"),
                    ("CGT, B = CGT rule (Euclidean NN), Euclidean", B_rule_euc, "euclid"),
                    ("CGT, B = 1 km, Euclidean", 1.0, "euclid")]:
    z = rossmo_argmax(X, B, met)
    hs = hit_score(rossmo_score(Zg, X, B, met), rossmo_score(HEATON, X, B, met)[0])
    rows.append((lab, B, *z, err(z, HEATON), err(z, CLAYTON), hs))
rows.append(("Proposed (alpha = 8, beta = 3, B = 2)", B0, *zP, err(zP, HEATON), err(zP, CLAYTON),
             hit_score(-energy(Zg, X, ALPHA, BETA, B0), -energy(HEATON, X, ALPHA, BETA, B0)[0])))
rows.append(("Spatial median (beta = 0)", np.nan, *zSM, err(zSM, HEATON), err(zSM, CLAYTON),
             hit_score(-dist(Zg, X).sum(1), -dist(HEATON, X).sum())))
rows.append(("Centroid", np.nan, *cen, err(cen, HEATON), err(cen, CLAYTON),
             hit_score(-np.linalg.norm(Zg - cen, axis=1), -err(HEATON, cen))))
est = pd.DataFrame(rows, columns=["method", "B_km", "x_km", "y_km", "err_Heaton_km", "err_Clayton_km", "HS_pct"])
est.to_csv(TABLES / "case_study_estimates.csv", index=False)
pd.set_option("display.width", 200)
print(est.round(3).to_string(index=False))
print(f"CGT rule: B = {B_rule_man:.3f} km (Manhattan), {B_rule_euc:.3f} km (Euclidean NN distances)")
print(f"proposed - spatial median: {err(zP, zSM):.2e} km; nearest crime to the spatial median: "
      f"{dist(zSM, X).min():.3f} km ({NAMES[int(dist(zSM, X).argmin())]})")
ahat = alpha_ml(X, zP, B0)
print(f"alpha_hat (ML given the estimate, B = 2 km): {ahat:.3f} km")

# ------------------------------------------------------------------------- sensitivity to B
Bs = np.round(np.arange(0.25, 4.01, 0.25), 2)
sens = []
for B in Bs:
    zE, zM = rossmo_argmax(X, B, "euclid"), rossmo_argmax(X, B, "manhattan")
    zV = proposed(X, ALPHA, BETA, B, nstart=30)
    sens.append(dict(B=B, cgt_euc_x=zE[0], cgt_euc_y=zE[1], cgt_euc_errH=err(zE, HEATON),
                     cgt_euc_HS=hit_score(rossmo_score(Zg, X, B), rossmo_score(HEATON, X, B)[0]),
                     cgt_man_x=zM[0], cgt_man_y=zM[1], cgt_man_errH=err(zM, HEATON),
                     cgt_man_HS=hit_score(rossmo_score(Zg, X, B, "manhattan"), rossmo_score(HEATON, X, B, "manhattan")[0]),
                     prop_x=zV[0], prop_y=zV[1], prop_errH=err(zV, HEATON),
                     prop_HS=hit_score(-energy(Zg, X, ALPHA, BETA, B), -energy(HEATON, X, ALPHA, BETA, B)[0])))
sens = pd.DataFrame(sens)
sens.to_csv(TABLES / "case_study_sensitivity_B.csv", index=False)
print(sens[["B", "cgt_euc_x", "cgt_euc_y", "cgt_euc_errH", "cgt_euc_HS", "cgt_man_errH", "cgt_man_HS",
            "prop_errH", "prop_HS"]].round(2).to_string(index=False))


def local_max(score, B, start):
    r = minimize(lambda z: -score(z, B), start, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-13))
    return -r.fun


def switch_point(score, lo, hi):
    """B at which the Bradford and Leeds local maxima of a score have equal height."""
    gap = lambda B: local_max(score, B, np.array([0.8, 0.4])) - local_max(score, B, np.array([13.9, 3.2]))
    return brentq(gap, lo, hi, xtol=1e-4)


sw = {"CGT, Euclidean": switch_point(lambda z, B: rossmo_score(z, X, B)[0], 1.5, 1.75),
      "CGT, Manhattan": switch_point(lambda z, B: rossmo_score(z, X, B, "manhattan")[0], 1.5, 1.75),
      "Smoothed CGT, tau = 0.3 km": switch_point(lambda z, B: smoothed_score(z, X, B, 0.3)[0], 1.0, 1.5)}
pd.DataFrame({"score": list(sw), "switch_B_km": list(sw.values())}).to_csv(TABLES / "case_study_switch_points.csv", index=False)
print("switch points (Bradford -> Leeds):", {k: round(v, 3) for k, v in sw.items()})
B10 = np.percentile(np.linalg.norm(X - cen, axis=1), 10)
z10 = proposed(X, ALPHA, BETA, B10, nstart=30)
print(f"10th-percentile rule: B = {B10:.2f} km, error {err(z10, HEATON):.2f} km, HS "
      f"{hit_score(-energy(Zg, X, ALPHA, BETA, B10), -energy(HEATON, X, ALPHA, BETA, B10)[0]):.2f}%")

# ------------------------------------------------------------------------- jackknife
full = {"CGT, B = 2 km": rossmo_argmax(X, 2.0, step=0.1, topk=6),
        "CGT, B = 1 km": rossmo_argmax(X, 1.0, step=0.1, topk=6),
        "CGT, B = CGT rule (Manhattan)": rossmo_argmax(X, B_rule_man, "manhattan", step=0.1, topk=6),
        "Proposed": zP, "Centroid": cen}
jk = []
for i, nm in enumerate(NAMES):
    Xs = np.delete(X, i, 0)
    loo = {"CGT, B = 2 km": rossmo_argmax(Xs, 2.0, step=0.1, topk=6),
           "CGT, B = 1 km": rossmo_argmax(Xs, 1.0, step=0.1, topk=6),
           "CGT, B = CGT rule (Manhattan)": rossmo_argmax(Xs, cgt_rule_B(Xs, "manhattan"), "manhattan", step=0.1, topk=6),
           "Proposed": proposed(Xs, ALPHA, BETA, B0, nstart=10), "Centroid": Xs.mean(0)}
    for k, v in loo.items():
        jk.append(dict(omitted=nm, method=k, x_km=v[0], y_km=v[1], err_Heaton_km=err(v, HEATON),
                       shift_km=err(v, full[k])))
jk = pd.DataFrame(jk)
jk.to_csv(TABLES / "case_study_jackknife.csv", index=False)
for k in full:
    g = jk[jk.method == k]
    moved = g[g.shift_km > 0.05]
    print(f"{k:30s} LOO error {g.err_Heaton_km.min():5.2f}-{g.err_Heaton_km.max():5.2f} km, max shift "
          f"{g.shift_km.max():5.2f} km; moved by > 50 m when omitting: "
          + ", ".join(f"{o} ({e:.1f} km from Heaton)" for o, e in zip(moved.omitted, moved.err_Heaton_km)))

# ------------------------------------------------------------------------- 95% regions
n = len(X)
r_model = np.sqrt(2 * Q95) * (ahat + B0) / np.sqrt(n)
Rv = X - zP; r = np.linalg.norm(Rv, axis=1); U = Rv / r[:, None]
H = sum((np.eye(2) - np.outer(u, u)) / ri for u, ri in zip(U, r)) / n     # alpha cancels
S = sum(np.outer(u, u) for u in U) / n
Hi = np.linalg.inv(H)
C_sand = Hi @ S @ Hi / n
rng = np.random.default_rng(2026)
boot = np.empty((4000, 2))
for b in range(4000):
    Xb = X[rng.integers(0, n, n)]
    best = None
    for s0 in (spatial_median(Xb, tol=1e-10, it=20000), zP):
        rr = minimize(lambda z: energy(z, Xb, ALPHA, BETA, B0)[0], s0, method="Nelder-Mead",
                      options=dict(xatol=1e-7, fatol=1e-12, maxiter=4000))
        if best is None or rr.fun < best.fun:
            best = rr
    boot[b] = best.x
pd.DataFrame(boot, columns=["x_km", "y_km"]).to_csv(TABLES / "case_study_bootstrap.csv", index=False)
C_boot = np.cov(boot.T)
reg = [dict(region="model-based disc (Theorem 3)", alpha_hat=ahat, radius_km=r_model,
            radius_km_alpha8=np.sqrt(2 * Q95) * (ALPHA + B0) / np.sqrt(n),
            Heaton_inside=err(HEATON, zP) <= r_model, Clayton_inside=err(CLAYTON, zP) <= r_model)]
print(f"model-based 95% disc: radius {r_model:.2f} km (alpha_hat = {ahat:.2f}); {reg[0]['radius_km_alpha8']:.2f} km with alpha = 8")
for lab, Cm in [("sandwich ellipse", C_sand), ("bootstrap ellipse (4,000 resamples)", C_boot)]:
    ev = np.linalg.eigvalsh(Cm)[::-1]
    m2H = (HEATON - zP) @ np.linalg.solve(Cm, HEATON - zP)
    m2C = (CLAYTON - zP) @ np.linalg.solve(Cm, CLAYTON - zP)
    reg.append(dict(region=lab, semi_major_km=np.sqrt(Q95 * ev[0]), semi_minor_km=np.sqrt(Q95 * ev[1]),
                    cov_xx=Cm[0, 0], cov_xy=Cm[0, 1], cov_yy=Cm[1, 1], M2_Heaton=m2H, M2_Clayton=m2C,
                    Heaton_inside=m2H <= Q95, Clayton_inside=m2C <= Q95))
    print(f"{lab}: semi-axes {np.sqrt(Q95 * ev[0]):.2f} / {np.sqrt(Q95 * ev[1]):.2f} km; Heaton inside: {m2H <= Q95} "
          f"(M2 = {m2H:.2f}); Clayton inside: {m2C <= Q95} (M2 = {m2C:.2f})")
pd.DataFrame(reg).to_csv(TABLES / "case_study_regions.csv", index=False)
print("Heaton relative to the estimate (east, north):", np.round(HEATON - zP, 2))
