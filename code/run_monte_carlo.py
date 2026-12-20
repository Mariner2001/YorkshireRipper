"""Monte Carlo study (Section 6 of the paper): driver for sim_geoprofile.c.

Compiles the C program, runs every configuration of the paper and summarises the raw output
into Table 4 (../tables/monte_carlo_rmse.csv, all sample sizes) and Table 5
(../tables/coverage_95.csv). Raw output (one row per replicate) goes to ../mc_raw/.

Scenarios (anchor z* = (0, 0), proposed estimator with beta = 5):
  A1: model (2) with alpha = 2 km, B = 0.5 km     seeds 2024 + n
  A2: model (2) with alpha = B = 1 km             seeds 3024 + n
  K : crime sites drawn from the CGT kernel (B = 0.5 km, disc of radius 8 km); alpha = 2 km
      is used by the proposed estimator           seeds 4024 + n
R = 1,000 replicates for n = 5, 10, 13, 20, 50, 100, 200, 500 (400 bootstrap refits at n = 13),
and R = 200 for n = 1000, 2000, 5000 in A1 and A2.

Usage:
  python run_monte_carlo.py              compile, run everything (about 16 minutes on 2 cores), summarise
  python run_monte_carlo.py --summarise  only summarise the raw files already in ../mc_raw/
  python run_monte_carlo.py --quick      short test run (R = 20, small n) in a temporary folder

Requires a C compiler (gcc; OpenMP is used if available).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # find geoprofile_common.py

import argparse
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import chi2

from geoprofile_common import ROOT, TABLES, rossmo_asymptotics

CODE = Path(__file__).resolve().parent
RAW = ROOT / "mc_raw"
SCEN = {"A1": ("A", 2.0, 0.5, 5.0, 2024), "A2": ("A", 1.0, 1.0, 5.0, 3024), "K": ("K", 2.0, 0.5, 5.0, 4024)}
NS_MAIN = [5, 10, 13, 20, 50, 100, 200, 500]
NS_EXT = [1000, 2000, 5000]
Q95 = chi2.ppf(0.95, 2)


def compile_sim(outdir):
    exe = Path(outdir) / "sim_geoprofile"
    base = ["gcc", "-O3", "-march=native", "-o", str(exe), str(CODE / "sim_geoprofile.c"), "-lm"]
    try:
        subprocess.run(base[:3] + ["-fopenmp"] + base[3:], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(base, check=True)          # without OpenMP
    return exe


def run_all(exe, rawdir, R_main=1000, R_ext=200, ns_main=NS_MAIN, ns_ext=NS_EXT, nboot13=400):
    rawdir.mkdir(parents=True, exist_ok=True)
    for name, (sc, a, b, beta, seed) in SCEN.items():
        for n in ns_main:
            out = rawdir / f"main_{name}_n{n}.csv"
            nboot = nboot13 if n == 13 else 0
            subprocess.run([str(exe), sc, str(a), str(b), str(beta), str(n), str(R_main), str(seed + n), str(nboot), str(out)], check=True)
            print(name, n, "done", flush=True)
        if sc == "A":
            for n in ns_ext:
                out = rawdir / f"ext_{name}_n{n}.csv"
                subprocess.run([str(exe), sc, str(a), str(b), str(beta), str(n), str(R_ext), str(seed + n), "0", str(out)], check=True)
                print(name, n, "done", flush=True)


def rmse_and_se(ex, ey):
    """RMSE of the Euclidean error and its Monte Carlo standard error (delta method)."""
    e2 = ex ** 2 + ey ** 2
    e2 = e2[np.isfinite(e2)]
    if len(e2) < 2:
        return np.nan, np.nan
    r = np.sqrt(e2.mean())
    return r, e2.std(ddof=1) / np.sqrt(len(e2)) / (2 * r)


def summarise(rawdir):
    est = {"soft": ("soft_x", "soft_y"), "smed": ("smed_x", "smed_y"), "cgt": ("ross_x", "ross_y"),
           "hard": ("hard_x", "hard_y"), "cen": ("cen_x", "cen_y")}
    rows, cov = [], []
    for name, (sc, a, b, beta, seed) in SCEN.items():
        files = [(n, rawdir / f"main_{name}_n{n}.csv") for n in NS_MAIN] + \
                [(n, rawdir / f"ext_{name}_n{n}.csv") for n in NS_EXT]
        for n, f in files:
            if not f.exists():
                continue
            d = pd.read_csv(f)
            row = dict(scenario=name, n=n, R=len(d))
            for lab, (cx, cy) in est.items():
                row[f"rmse_{lab}"], row[f"se_{lab}"] = rmse_and_se(d[cx].to_numpy(), d[cy].to_numpy())
            row["hard_ok"] = d["hard_ok"].mean()
            if sc == "A":
                row["theory_soft"] = 2 * (a + b) / np.sqrt(n)
                row["theory_cgt"] = np.sqrt(2 * rossmo_asymptotics(a, b)[4] / n)
                if f.name.startswith("main_"):
                    c = dict(scenario=name, n=n, cov_model_true=d["cov_model_true"].mean(),
                             cov_model_hat=d["cov_model_hat"].mean(),
                             cov_sandwich=np.mean(d["sand_stat"].to_numpy() <= Q95))
                    if d["boot_stat"].notna().any():
                        c["cov_boot_ellipse"] = np.mean(d["boot_stat"].to_numpy() <= Q95)
                        c["cov_boot_radial"] = d["boot_rad_cov"].mean()
                    cov.append(c)
            else:
                row["share_in_buffer"] = d["n_in_buffer"].mean() / n
            rows.append(row)
    keep = ["scenario", "n", "R", "rmse_soft", "se_soft", "theory_soft", "rmse_smed", "se_smed", "rmse_cgt",
            "se_cgt", "theory_cgt", "rmse_hard", "se_hard", "hard_ok", "rmse_cen", "se_cen"]
    mc = pd.DataFrame(rows)
    share_K = mc.loc[mc.scenario == "K", "share_in_buffer"].mean() if "share_in_buffer" in mc else np.nan
    mc = mc[[c for c in keep if c in mc.columns]]
    cov = pd.DataFrame(cov, columns=["scenario", "n", "cov_model_true", "cov_model_hat", "cov_sandwich",
                                     "cov_boot_ellipse", "cov_boot_radial"])
    return mc, cov, share_K


def report(mc, cov, share_K):
    pd.set_option("display.width", 220)
    print(mc.round(3).to_string(index=False))
    print(cov.round(3).to_string(index=False))
    rel = (mc[[c for c in mc if c.startswith("se_")]].to_numpy() /
           mc[[c.replace("se_", "rmse_") for c in mc if c.startswith("se_")]].to_numpy())
    print("largest relative MC standard error of an RMSE:",
          "; ".join(f"R = {R}: {np.nanmax(rel[mc.R.to_numpy() == R]):.3f}" for R in sorted(mc.R.unique(), reverse=True)))
    for name in ["A1", "A2"]:
        s = mc[mc.scenario == name].set_index("n")
        if 500 in s.index and 5000 in s.index:
            print(f"{name}: hard-buffer log-log slope 500 -> 5000: {np.log(s.rmse_hard[5000] / s.rmse_hard[500]) / np.log(10):.2f};"
                  f" CGT RMSE / asymptotic at n = 500, 1000, 2000, 5000: "
                  f"{np.round((s.rmse_cgt / s.theory_cgt).loc[[500, 1000, 2000, 5000]].to_numpy(), 2)};"
                  f" spatial median / asymptotic for n >= 200: {np.round((s.rmse_smed / s.theory_soft).loc[200:].to_numpy(), 3)};"
                  f" proposed / asymptotic at n = 500: {s.rmse_soft[500] / s.theory_soft[500]:.3f}")
    print("hard buffer: smallest share of feasible replicates (A1, A2):",
          round(mc.loc[mc.scenario != "K", "hard_ok"].min(), 3))
    print(f"scenario K: average share of crimes inside the buffer = {100 * share_K:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true", help="only summarise ../mc_raw/")
    ap.add_argument("--quick", action="store_true", help="short test run in a temporary folder")
    args = ap.parse_args()
    if args.quick:
        tmp = Path(tempfile.mkdtemp())
        exe = compile_sim(tmp)
        run_all(exe, tmp / "raw", R_main=20, R_ext=5, ns_main=[5, 13, 50], ns_ext=[1000], nboot13=20)
        report(*summarise(tmp / "raw"))
        shutil.rmtree(tmp)
        sys.exit(0)
    if not args.summarise:
        with tempfile.TemporaryDirectory() as tmp:
            run_all(compile_sim(tmp), RAW)
    mc, cov, share_K = summarise(RAW)
    TABLES.mkdir(exist_ok=True)
    mc.to_csv(TABLES / "monte_carlo_rmse.csv", index=False)
    cov.to_csv(TABLES / "coverage_95.csv", index=False)
    report(mc, cov, share_K)
