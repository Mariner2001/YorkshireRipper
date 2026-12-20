"""Shared functions for the paper

    "A regularised alternative to Rossmo's formula: asymptotic theory, comparison and an
     application to the Yorkshire Ripper case" (Journal of Geographical Systems, revision).

All distances are in km. The 13 murder sites and the two anchor points are read from
../data/crime_sites.csv and ../data/anchors.csv (local grid centred on Bradford city centre;
x = east, y = north), i.e. Table 2 of the paper.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

_sites = pd.read_csv(DATA / "crime_sites.csv")
_anchors = pd.read_csv(DATA / "anchors.csv").set_index("name")
NAMES = [v.split()[-1] for v in _sites["victim"]]          # surnames, in the order of Table 2
X = _sites[["x_km", "y_km"]].to_numpy(float)
HEATON = _anchors.loc["Heaton", ["x_km", "y_km"]].to_numpy(float)    # true anchor (benchmark)
CLAYTON = _anchors.loc["Clayton", ["x_km", "y_km"]].to_numpy(float)  # earlier residence
F = G = 1.2                                                           # CGT exponents


# ----------------------------------------------------------------------------------------------
# Rossmo's CGT score, equation (1) of the paper, with k = 1
# ----------------------------------------------------------------------------------------------
def psi(d, B, f=F, g=G):
    """Single-crime CGT score contribution psi(d)."""
    d = np.asarray(d, float)
    out = np.empty_like(d)
    far = d > B
    out[far] = d[far] ** (-f)
    out[~far] = B ** (g - f) * (2 * B - d[~far]) ** (-g)
    return out


def dist(Z, Xd, metric="euclid"):
    """Distances between candidate points Z (m x 2) and crime sites Xd (n x 2)."""
    return cdist(np.atleast_2d(Z), Xd, "euclidean" if metric == "euclid" else "cityblock")


def rossmo_score(Z, Xd, B, metric="euclid"):
    return psi(dist(Z, Xd, metric), B).sum(1)


def kink_vertices(Xd, B, metric="euclid"):
    """Points where the CGT score can have sharp local maxima that a grid misses: pairwise
    intersections of the buffer circles ||z - x_i|| = B (Euclidean), or of the edges of the
    buffer diamonds |dx| + |dy| = B and the lines x = x_i, y = y_i (Manhattan)."""
    P = []
    if metric == "euclid":
        for i, j in combinations(range(len(Xd)), 2):
            v = Xd[j] - Xd[i]
            d = np.hypot(*v)
            if 0 < d <= 2 * B:
                h, m, w = np.sqrt(B * B - d * d / 4), Xd[i] + v / 2, np.array([-v[1], v[0]]) / d
                P += [m + h * w, m - h * w]
    else:
        L = []
        for xi, yi in Xd:
            for s in (B, -B):
                L += [(1.0, 1.0, xi + yi + s), (1.0, -1.0, xi - yi + s)]
            L += [(1.0, 0.0, xi), (0.0, 1.0, yi)]
        L = np.array(L)
        for i, j in combinations(range(len(L)), 2):
            if abs(L[i, 0] * L[j, 1] - L[i, 1] * L[j, 0]) > 1e-12:
                P.append(np.linalg.solve(L[[i, j], :2], L[[i, j], 2]))
    return np.array(P).reshape(-1, 2)


def rossmo_argmax(Xd, B, metric="euclid", step=0.05, margin=5.0, topk=8, sep=0.5, nvert=15):
    """Maximiser of the CGT score over the bounding box of the sites enlarged by `margin`:
    grid scan, then Nelder-Mead refinement from the `topk` best grid points at least `sep` km
    apart and from the `nvert` best kink vertices (see kink_vertices), so that the result is
    not limited by the grid resolution."""
    gx = np.arange(Xd[:, 0].min() - margin, Xd[:, 0].max() + margin + 1e-9, step)
    gy = np.arange(Xd[:, 1].min() - margin, Xd[:, 1].max() + margin + 1e-9, step)
    GX, GY = np.meshgrid(gx, gy)
    Z = np.column_stack([GX.ravel(), GY.ravel()])
    s = np.concatenate([rossmo_score(Z[i:i + 200000], Xd, B, metric) for i in range(0, len(Z), 200000)])
    cands = []
    for i in np.argsort(-s):
        if all(np.linalg.norm(Z[i] - c) > sep for c in cands):
            cands.append(Z[i])
        if len(cands) >= topk:
            break
    fun = lambda z: -rossmo_score(z, Xd, B, metric)[0]
    best = None
    for c in cands:
        r = minimize(fun, c, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-13, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    V = kink_vertices(Xd, B, metric)
    V = V[(V[:, 0] >= gx[0]) & (V[:, 0] <= gx[-1]) & (V[:, 1] >= gy[0]) & (V[:, 1] <= gy[-1])]
    if len(V):
        sv = rossmo_score(V, Xd, B, metric)
        for k in np.argsort(-sv)[:nvert]:
            r = minimize(fun, V[k], method="Nelder-Mead",
                         options=dict(xatol=1e-9, fatol=1e-14, maxiter=4000,
                                      initial_simplex=V[k] + np.array([[0, 0], [1e-3, 0], [0, 1e-3]])))
            if r.fun < best.fun - 1e-12:
                best = r
    return best.x


def cgt_rule_B(Xd, metric="manhattan"):
    """CGT rule (Rossmo 1998, US Patent 5,781,704): B = half the mean nearest-neighbour
    distance between crime sites."""
    D = cdist(Xd, Xd, "euclidean" if metric == "euclid" else "cityblock")
    np.fill_diagonal(D, np.inf)
    return D.min(1).mean() / 2


# ----------------------------------------------------------------------------------------------
# Proposed soft-buffer estimator, equations (3)-(4)
# ----------------------------------------------------------------------------------------------
def energy(Z, Xd, alpha, beta, B):
    d = dist(Z, Xd)
    return (d / alpha + beta * np.clip(B - d, 0, None) ** 2).mean(1)


def spatial_median(Xd, tol=1e-12, it=100000):
    """Spatial median (beta = 0) by Weiszfeld's algorithm."""
    z = Xd.mean(0)
    for _ in range(it):
        d = np.maximum(np.sqrt(((Xd - z) ** 2).sum(1)), 1e-12)
        zn = (Xd / d[:, None]).sum(0) / (1 / d).sum()
        if np.linalg.norm(zn - z) < tol:
            return zn
        z = zn
    return z


def proposed(Xd, alpha=8.0, beta=3.0, B=2.0, nstart=50, seed=1):
    """Minimiser of the empirical energy (4) by multi-start Nelder-Mead (centroid, spatial
    median and `nstart` random points in the bounding box of the sites)."""
    rng = np.random.default_rng(seed)
    lo, hi = Xd.min(0), Xd.max(0)
    starts = [Xd.mean(0), spatial_median(Xd)] + [lo + rng.random(2) * (hi - lo) for _ in range(nstart)]
    fun = lambda z: energy(z, Xd, alpha, beta, B)[0]
    best = None
    for s in starts:
        r = minimize(fun, s, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-13, maxiter=5000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def alpha_ml(Xd, zhat, B):
    """ML estimate of alpha under model (2) given the anchor estimate and B (Section 2)."""
    rbar = np.sqrt(((Xd - zhat) ** 2).sum(1)).mean()
    return (rbar - 2 * B + np.sqrt(rbar ** 2 + 4 * rbar * B - 4 * B ** 2)) / 4


# ----------------------------------------------------------------------------------------------
# Smoothed CGT score, equation (5)
# ----------------------------------------------------------------------------------------------
def psi_tau(d, B, tau, f=F, g=G):
    d = np.asarray(d, float)
    sig = 1.0 / (1.0 + np.exp(-(d - B) / tau))
    dp = B + tau * np.logaddexp(0.0, (d - B) / tau)     # smooth max(d, B)
    dm = B - tau * np.logaddexp(0.0, (B - d) / tau)     # smooth min(d, B)
    return sig * dp ** (-f) + (1 - sig) * B ** (g - f) * (2 * B - dm) ** (-g)


def smoothed_score(Z, Xd, B, tau):
    return psi_tau(dist(Z, Xd), B, tau).sum(1)


# ----------------------------------------------------------------------------------------------
# Asymptotics under model (2): Theorem 3 and Proposition 4(iii)
# ----------------------------------------------------------------------------------------------
def model2_moments(alpha, B, k):
    """E[R^{-k}] for the radial density of model (2), p(r) proportional to r exp(-r/alpha), r > B."""
    Z = alpha * (alpha + B) * np.exp(-B / alpha)
    val, _ = integrate.quad(lambda r: r ** (1 - k) * np.exp(-r / alpha), B, np.inf, limit=500)
    return val / Z


def rossmo_asymptotics(alpha, B, f=F, g=G):
    """Return (h_R, regular part, kink part, gradient variance, V_R) of Proposition 4(iii)."""
    reg = 0.5 * f ** 2 * model2_moments(alpha, B, f + 2)
    sing = -(f + g) * B ** (-f) / (4 * alpha * (alpha + B))
    hR = reg + sing
    sig = 0.5 * f ** 2 * model2_moments(alpha, B, 2 * f + 2)
    return hR, reg, sing, sig, sig / hR ** 2


# ----------------------------------------------------------------------------------------------
# Hit-score percentage on the 150 x 150 grid (bounding box of the sites enlarged by 5 km)
# ----------------------------------------------------------------------------------------------
def hs_grid(Xd, margin=5.0, N=150):
    gx = np.linspace(Xd[:, 0].min() - margin, Xd[:, 0].max() + margin, N)
    gy = np.linspace(Xd[:, 1].min() - margin, Xd[:, 1].max() + margin, N)
    GX, GY = np.meshgrid(gx, gy)
    return np.column_stack([GX.ravel(), GY.ravel()])


def hit_score(priority_grid, priority_anchor):
    """Share (%) of grid cells whose priority is at least that of the anchor."""
    return 100.0 * np.mean(priority_grid >= priority_anchor)
