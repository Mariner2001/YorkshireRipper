# A regularised alternative to Rossmo's formula — code and data

Code, data and simulation output for the paper

> *A regularised alternative to Rossmo's formula: asymptotic theory, comparison and an
> application to the Yorkshire Ripper case* (revised version submitted to the *Journal of
> Geographical Systems*; first submitted as *Statistical foundations of Rossmo's formula with
> an application to the Yorkshire Ripper case*).

All distances are in km. Every script can be run from any folder; outputs are written to
`tables/` and `figures/` at the top of the repository.

## Contents

| Path | What it is | Paper |
|---|---|---|
| `data/crime_sites.csv` | The 13 confirmed murder sites of Peter Sutcliffe in a local grid centred on Bradford city centre (x = east, y = north) | Table 2 |
| `data/anchors.csv` | 6 Garden Lane, Heaton (benchmark anchor) and Tanton Crescent, Clayton (earlier residence) | Table 2 |
| `code/geoprofile_common.py` | Shared functions: Rossmo's CGT score and its maximiser, the CGT rule for B, the proposed soft-buffer estimator, the spatial median, the smoothed CGT score, the asymptotic quantities of Proposition 4, the hit score | Eqs. (1)–(5) |
| `code/case_study.py` | Yorkshire Ripper case study: estimates, error distances and hit scores; sensitivity to B and switch points; leave-one-out (jackknife) analysis; model-based, sandwich and bootstrap 95% regions | Section 5, Table 3 |
| `code/asymptotics.py` | Asymptotic comparison of the CGT and proposed estimators under model (2); maximiser of the population CGT score; numerical checks; bound of Proposition 5; share of crimes inside the buffer in scenario K | Section 3.4, Table 1, Section 4 |
| `code/sim_geoprofile.c` | Monte Carlo engine (C, OpenMP): samples crime sites and computes the five estimators and the coverage statistics for each replicate | Section 6 |
| `code/run_monte_carlo.py` | Driver: compiles and runs `sim_geoprofile.c` for every configuration of the paper and summarises the output | Tables 4 and 5 |
| `code/make_figures.py` | Figures 1–4 from the tables above | Figures 1–4 |
| `tables/` | Outputs of the scripts (CSV) | |
| `figures/` | Figures 1–4 (PDF) | |
| `mc_raw/` | Raw Monte Carlo output, one row per replicate (`main_*`: n = 5–500, 1,000 replicates; `ext_*`: n = 1,000–5,000, 200 replicates) | Section 6 |

## Requirements

Python 3.9 or later with `numpy`, `scipy`, `pandas` and `matplotlib`; a C compiler (`gcc`,
with OpenMP if available) for the Monte Carlo study.

```
pip install numpy scipy pandas matplotlib
```

## Reproducing the paper

```
cd code
python case_study.py          # Section 5 and Table 3 (about 1 minute)
python asymptotics.py         # Table 1 and the checks of Sections 3.4, 4 and 6 (1-2 minutes)
python run_monte_carlo.py --summarise   # Tables 4 and 5 from the raw output in mc_raw/ (seconds)
python make_figures.py        # Figures 1-4
```

To rerun the simulation itself (about 16 minutes on a 2-core machine), use
`python run_monte_carlo.py`, which compiles the C program, overwrites `mc_raw/` and recomputes
Tables 4 and 5; `python run_monte_carlo.py --quick` runs a short test in a temporary folder.
The seeds are fixed (scenario A1: 2024 + n, A2: 3024 + n, K: 4024 + n), so the output is
reproducible on the same platform.

## Notes

* The CGT estimate is the maximiser of Rossmo's score found by a grid scan refined by
  Nelder–Mead, including the intersections of the buffer circles (or, with Manhattan distance,
  of the edges of the diamond-shaped buffers), where the score can have sharp local maxima.
  With Manhattan distance and coordinates on a 0.1-km lattice the maximiser can be non-unique
  (exact ties); for the CGT-rule radius of the case study there are two tied maximisers
  0.14 km apart, both 16.2 km from Heaton.
* The hit-score percentage is the share of the cells of a 150 × 150 grid, spanning the bounding
  box of the crime sites enlarged by 5 km, whose priority is at least that of Heaton.
* The crime-site coordinates were derived by the author from publicly available sources cited
  in the paper (Table 2).
