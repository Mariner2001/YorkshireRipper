"""Asymptotic comparison of the CGT and proposed estimators under model (2) (Section 3.4).

Reproduces Table 1 (h_R, asymptotic RMSEs and their ratio for f = g = 1.2), the location of
the maximiser of the population CGT score Q_R, the numerical check of the formula for h_R,
the Monte Carlo check at B/alpha = 0.05, the bound of Proposition 5 at B = 2 km, tau = 0.3 km
(Section 4), and the share of crimes inside the buffer in Monte Carlo scenario K (Section 6).
Writes ../tables/asymptotic_comparison_model2.csv and ../tables/asymptotic_maximiser_check.csv.

Usage:  python asymptotics.py          (a few minutes)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find geoprofile_common.py

import warnings

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy import integrate

from geoprofile_common import F, G, TABLES, psi, psi_tau, rossmo_asymptotics

warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)
TABLES.mkdir(exist_ok=True)

# ------------------------------------------------------------------------- Table 1
# With f = g the score is homogeneous under rescaling, so only B/alpha matters: alpha = 1.
rows = []
for b in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
    hR, reg, sing, sig, VR = rossmo_asymptotics(1.0, b)
    rows.append(dict(B_over_alpha=b, hR=hR, cgt_rmse_sqrtn_over_alpha=np.sqrt(2 * VR),
                     prop_rmse_sqrtn_over_alpha=2 * (1 + b), ratio=np.sqrt(2 * VR) / (2 * (1 + b))))
tab1 = pd.DataFrame(rows)
tab1.to_csv(TABLES / "asymptotic_comparison_model2.csv", index=False)
print(tab1.round(4).to_string(index=False))
print("(for B/alpha = 0.05 the CGT entries are not used: Q_R is not maximised at z*, see below)")


# ------------------------------------------------------------------------- Q_R along a ray
def q_accurate(s, alpha, B, nth=600):
    """Q_R at distance s from z* (rotational symmetry), by Gauss-Legendre quadrature in the
    angle and adaptive quadrature in r, split at the kinks of the integrand."""
    Zc = 2 * np.pi * alpha * (alpha + B) * np.exp(-B / alpha)
    xg, wg = leggauss(nth)
    th, wth = np.pi * (xg + 1), np.pi * wg
    total = 0.0
    for t, w in zip(th, wth):
        c = np.cos(t)

        def integrand(r):
            d = np.sqrt(s * s + r * r - 2 * s * r * c)
            return (d ** (-F) if d > B else B ** (G - F) * (2 * B - d) ** (-G)) * r * np.exp(-r / alpha) / Zc

        disc = B * B - (s * np.sin(t)) ** 2
        pts = [rk for rk in ((s * c - np.sqrt(disc), s * c + np.sqrt(disc)) if disc > 0 else ()) if rk > B]
        if s > 0 and s * c > B:
            pts.append(s * c)
        edges = [B] + sorted(pts) + [B + 60 * alpha]
        total += w * sum(integrate.quad(integrand, a, e, limit=300, epsabs=1e-13, epsrel=1e-11)[0]
                         for a, e in zip(edges[:-1], edges[1:]) if e > a)
    return total


def q_grid(svals, alpha, B, nr=2000, nth=720, rmax_mult=40):
    """Faster polar-grid evaluation of Q_R(s), used for the global check over large s."""
    u = np.linspace(0, 1, nr)
    rr = B + (rmax_mult * alpha) * u ** 2
    w_r = np.gradient(rr) * rr * np.exp(-rr / alpha) / (2 * np.pi * alpha * (alpha + B) * np.exp(-B / alpha))
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    out = []
    for s in svals:
        d = np.sqrt(s ** 2 + rr[:, None] ** 2 - 2 * s * rr[:, None] * np.cos(th[None, :]))
        out.append((psi(d, B) * w_r[:, None]).sum() * 2 * np.pi / nth)
    return np.array(out)


chk = []
for b in [0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.0]:
    # local check (accurate quadrature) for s <= 6B, global check (grid) for s up to 15 alpha
    s_loc = np.linspace(0.25 * b, 6 * b, 24)
    q0 = q_accurate(0.0, 1.0, b)
    ql = np.array([q_accurate(s, 1.0, b) for s in s_loc])
    s_glob = np.concatenate([[0.0], np.linspace(2 * b, 15.0, 80)])
    qg = q_grid(s_glob, 1.0, b)
    k = int(np.argmax(ql))
    chk.append(dict(B_over_alpha=b, max_rel_gain_local_pct=100 * (ql[k] - q0) / q0, at_s_over_B=s_loc[k] / b,
                    max_rel_gain_global_pct=100 * (qg[1:].max() - qg[0]) / qg[0],
                    hR_negative=rossmo_asymptotics(1.0, b)[0] < 0))
chk = pd.DataFrame(chk)
chk.to_csv(TABLES / "asymptotic_maximiser_check.csv", index=False)
print("\nLargest relative gain of Q_R(s) over Q_R(0) (negative: z* is the maximiser on the grid):")
print(chk.round(4).to_string(index=False))

b = 0.05
q0 = q_accurate(0.0, 1.0, b)
prof = {sb: 100 * (q_accurate(sb * b, 1.0, b) - q0) / q0 for sb in [1.8, 2.0, 2.2, 2.3, 2.4, 2.6, 2.8]}
print("B/alpha = 0.05, 100 (Q_R(s) - Q_R(0)) / Q_R(0) at s/B:", {k: round(v, 3) for k, v in prof.items()})

# Monte Carlo check of the sign at B/alpha = 0.05 (5 x 4e6 draws from model (2))
rng = np.random.default_rng(7)
diffs = []
for rep in range(5):
    N = 4_000_000
    m = rng.random(N) < b / (1 + b)
    t = np.where(m, rng.exponential(1.0, N), rng.exponential(1.0, N) + rng.exponential(1.0, N))
    rad, th = b + t, rng.uniform(0, 2 * np.pi, N)
    Xs = np.column_stack([rad * np.cos(th), rad * np.sin(th)])
    qz = psi(np.hypot(Xs[:, 0], Xs[:, 1]), b).mean()
    ring = np.mean([psi(np.hypot(Xs[:, 0] - 2.25 * b * np.cos(a), Xs[:, 1] - 2.25 * b * np.sin(a)), b).mean()
                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    diffs.append(100 * (ring - qz) / qz)
print(f"Monte Carlo (2e7 draws): Q_R on the circle s = 2.25 B exceeds Q_R(z*) by "
      f"{np.mean(diffs):.3f}% (s.e. {np.std(diffs, ddof=1) / np.sqrt(5):.3f}%)")


# ------------------------------------------------------------------------- check of h_R
def dpsi(d, B):
    d = np.asarray(d, float)
    return np.where(d > B, -F * np.maximum(d, B) ** (-F - 1), G * B ** (G - F) * (2 * B - np.minimum(d, B)) ** (-G - 1))


def radial_grad(s, alpha, B, nth=400):
    """d/ds of Q_R along a ray, splitting the r-integral at the kinks."""
    Zc = 2 * np.pi * alpha * (alpha + B) * np.exp(-B / alpha)
    xg, wg = leggauss(nth)
    total = 0.0
    for t, w in zip(np.pi * (xg + 1), np.pi * wg):
        c = np.cos(t)

        def integrand(r):
            d = np.sqrt(s * s + r * r - 2 * s * r * c)
            return dpsi(np.array([d]), B)[0] * (s - r * c) / d * r * np.exp(-r / alpha) / Zc

        disc = B * B - (s * np.sin(t)) ** 2
        pts = [rk for rk in ((s * c - np.sqrt(disc), s * c + np.sqrt(disc)) if disc > 0 else ()) if rk > B]
        edges = [B] + sorted(pts) + [B + 60 * alpha]
        total += w * sum(integrate.quad(integrand, a, e, limit=200, epsabs=1e-13, epsrel=1e-11)[0]
                         for a, e in zip(edges[:-1], edges[1:]))
    return total


hR = rossmo_asymptotics(2.0, 0.5)[0]
num = radial_grad(1e-3, 2.0, 0.5) / 1e-3
print(f"\nalpha = 2, B = 0.5: h_R formula {hR:.5f}; numerical Q_R'(s)/s at s = 0.001: {num:.5f} "
      f"(relative difference {100 * abs(num - hR) / abs(hR):.2f}%)")

# ------------------------------------------------------------------------- Proposition 5 at B = 2, tau = 0.3
B_, tau = 2.0, 0.3
dd = np.linspace(0, 30, 600001)
sup = np.abs(psi_tau(dd, B_, tau) - psi(dd, B_)).max()
bound = tau * max(F, G) * B_ ** (-F - 1) * (np.log(2) + np.exp(-1))
print(f"B = 2, tau = 0.3: sup|psi_tau - psi| = {sup:.4f} ({100 * sup / B_ ** -F:.0f}% of the peak {B_ ** -F:.3f}); "
      f"bound of Proposition 5(ii) = {bound:.4f}; slope jump of psi at d = B: {(F + G) * B_ ** (-F - 1):.3f} per km")

# ------------------------------------------------------------------------- scenario K
B_K, RMAX = 0.5, 8.0
dens = lambda r: r * psi(np.array([r]), B_K)[0]
p_in = integrate.quad(dens, 0, B_K)[0] / (integrate.quad(dens, 0, B_K)[0] + integrate.quad(dens, B_K, RMAX)[0])
print(f"scenario K (B = 0.5 km, disc of radius 8 km): share of crimes inside the buffer = {100 * p_in:.2f}%")
