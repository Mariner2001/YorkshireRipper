/* sim_geoprofile.c -- Monte Carlo study for the revised manuscript (Journal of Geographical Systems).
 *
 * Build:  gcc -O3 -march=native -fopenmp -o sim_geoprofile sim_geoprofile.c -lm
 * Usage:  ./sim_geoprofile SCEN ALPHA B BETA N R SEED NBOOT OUT.csv
 *   SCEN = A : crimes from model (2) of the paper (exponential decay outside a hard buffer B,
 *              scale ALPHA), anchor z* = (0,0); sampled exactly as R = B + T with
 *              T ~ Exp(ALPHA) w.p. B/(ALPHA+B) and T ~ Gamma(2, ALPHA) otherwise.
 *   SCEN = K : crimes drawn from Rossmo's CGT kernel psi (f = g = 1.2, buffer B) used as a
 *              radial density, truncated at RMAX = 8 km (crimes may fall inside the buffer).
 * Estimators (per replicate):
 *   centroid; spatial median (beta = 0, Weiszfeld); proposed soft-buffer M-estimator
 *   (ALPHA, BETA, B; Nelder-Mead from 5 starts); hard-buffer estimator (beta -> infinity by
 *   penalty continuation, SCEN A only); Rossmo CGT argmax (Euclidean, f = g = 1.2, buffer B;
 *   0.25-km grid scan of [-15,15]^2, 0.02-km scans of 3 x 3-km windows around the 3 best
 *   coarse local maxima, and Nelder-Mead refinement of the 5 best local maxima of each window).
 * Coverage of 95% regions for the proposed estimator: model-based circle with true ALPHA,
 *   with ALPHA estimated by maximum likelihood given the estimate, sandwich statistic, and
 *   (if NBOOT > 0) nonparametric bootstrap.
 * Output: one CSV row per replicate (estimates, feasibility of the hard-buffer estimate,
 *   coverage indicators, alpha_hat, sandwich and bootstrap statistics, crimes inside B).
 * Called by run_monte_carlo.py, which runs every configuration of the paper and
 *   summarises the output into Tables 4 and 5.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double ALPHA, BUF, BETA;
static const double RMAX = 8.0, F = 1.2, G = 1.2, L = 15.0, HC = 0.25;
static const double CHI2_95 = 5.991464547107979;
#define NCOL 20

typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnext(rng_t *r) {
  uint64_t *s = r->s; const uint64_t res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
  return res;
}
static inline double unif(rng_t *r) { return (rnext(r) >> 11) * 0x1.0p-53; }
static void rseed(rng_t *r, uint64_t seed) {
  for (int i = 0; i < 4; i++) {
    seed += 0x9e3779b97f4a7c15ULL; uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    r->s[i] = z ^ (z >> 31);
  }
}

static inline double psi(double d) {
  return d > BUF ? pow(d, -F) : pow(BUF, G - F) * pow(2.0 * BUF - d, -G);
}

/* lookup table of psi, used only for the coarse grid scan */
#define NPSI 2000001
static double *psitab, HPSI;
static const double DMAXP = 100.0;
static void init_psitab(void) {
  psitab = malloc(sizeof(double) * NPSI); HPSI = DMAXP / (NPSI - 1);
  for (int k = 0; k < NPSI; k++) psitab[k] = psi(k * HPSI);
}
static inline double psi_fast(double d) {
  if (d >= DMAXP) return pow(d, -F);
  double u = d / HPSI; int k = (int)u; double w = u - k;
  return psitab[k] * (1.0 - w) + psitab[k + 1] * w;
}

/* samplers */
static void sample_A(rng_t *r, int n, double *x, double *y) {
  double wexp = BUF / (ALPHA + BUF);
  for (int i = 0; i < n; i++) {
    double t = (unif(r) < wexp) ? -ALPHA * log(1.0 - unif(r))
                                : -ALPHA * (log(1.0 - unif(r)) + log(1.0 - unif(r)));
    double rad = BUF + t, th = 2.0 * M_PI * unif(r);
    x[i] = rad * cos(th); y[i] = rad * sin(th);
  }
}
#define NTAB 400001
static double *rtab, *ctab;
static void init_K(void) {
  rtab = malloc(sizeof(double) * NTAB); ctab = malloc(sizeof(double) * NTAB);
  for (int k = 0; k < NTAB; k++) rtab[k] = RMAX * k / (NTAB - 1.0);
  ctab[0] = 0.0;
  for (int k = 1; k < NTAB; k++) {
    double r0 = rtab[k - 1], r1 = rtab[k], rm = 0.5 * (r0 + r1);
    ctab[k] = ctab[k - 1] + (r1 - r0) / 6.0 * (psi(r0) * r0 + 4.0 * psi(rm) * rm + psi(r1) * r1);
  }
  double tot = ctab[NTAB - 1];
  for (int k = 0; k < NTAB; k++) ctab[k] /= tot;
}
static void sample_K(rng_t *r, int n, double *x, double *y) {
  for (int i = 0; i < n; i++) {
    double u = unif(r); int lo = 0, hi = NTAB - 1;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (ctab[mid] < u) lo = mid; else hi = mid; }
    double w = (u - ctab[lo]) / (ctab[hi] - ctab[lo] + 1e-300);
    double rad = rtab[lo] + w * (rtab[hi] - rtab[lo]), th = 2.0 * M_PI * unif(r);
    x[i] = rad * cos(th); y[i] = rad * sin(th);
  }
}

typedef struct { int n; const double *x, *y; double beta; } dat_t;
typedef double (*obj_t)(const dat_t *, const double *);

static double f_energy(const dat_t *D, const double *z) {      /* empirical energy (3) */
  double s = 0.0;
  for (int i = 0; i < D->n; i++) {
    double dx = D->x[i] - z[0], dy = D->y[i] - z[1], d = sqrt(dx * dx + dy * dy), v = BUF - d;
    s += d / ALPHA;
    if (v > 0.0) s += D->beta * v * v;
  }
  return s / D->n;
}
static double f_negrossmo(const dat_t *D, const double *z) {   /* minus Rossmo score (k = 1) */
  double s = 0.0;
  for (int i = 0; i < D->n; i++) {
    double dx = D->x[i] - z[0], dy = D->y[i] - z[1];
    s += psi(sqrt(dx * dx + dy * dy));
  }
  return -s;
}

static double nelder_mead(obj_t fn, const dat_t *D, double *z, double step, double xtol, int maxit) {
  double p[3][2] = {{z[0], z[1]}, {z[0] + step, z[1]}, {z[0], z[1] + step}}, fv[3];
  for (int k = 0; k < 3; k++) fv[k] = fn(D, p[k]);
  for (int it = 0; it < maxit; it++) {
    int b = 0, w = 0;
    for (int k = 1; k < 3; k++) { if (fv[k] < fv[b]) b = k; if (fv[k] > fv[w]) w = k; }
    if (b == w) w = (b + 1) % 3;
    int m = 3 - b - w;
    double sz = 0.0;
    for (int k = 0; k < 3; k++) {
      double dx = p[k][0] - p[b][0], dy = p[k][1] - p[b][1], dd = sqrt(dx * dx + dy * dy);
      if (dd > sz) sz = dd;
    }
    if (sz < xtol) break;
    double c0 = 0.5 * (p[b][0] + p[m][0]), c1 = 0.5 * (p[b][1] + p[m][1]);
    double xr[2] = {2.0 * c0 - p[w][0], 2.0 * c1 - p[w][1]}, fr = fn(D, xr);
    if (fr < fv[b]) {
      double xe[2] = {3.0 * c0 - 2.0 * p[w][0], 3.0 * c1 - 2.0 * p[w][1]}, fe = fn(D, xe);
      if (fe < fr) { p[w][0] = xe[0]; p[w][1] = xe[1]; fv[w] = fe; }
      else { p[w][0] = xr[0]; p[w][1] = xr[1]; fv[w] = fr; }
    } else if (fr < fv[m]) {
      p[w][0] = xr[0]; p[w][1] = xr[1]; fv[w] = fr;
    } else {
      double xc[2], fc;
      if (fr < fv[w]) {
        xc[0] = c0 + 0.5 * (xr[0] - c0); xc[1] = c1 + 0.5 * (xr[1] - c1); fc = fn(D, xc);
        if (fc <= fr) { p[w][0] = xc[0]; p[w][1] = xc[1]; fv[w] = fc; continue; }
      } else {
        xc[0] = c0 + 0.5 * (p[w][0] - c0); xc[1] = c1 + 0.5 * (p[w][1] - c1); fc = fn(D, xc);
        if (fc < fv[w]) { p[w][0] = xc[0]; p[w][1] = xc[1]; fv[w] = fc; continue; }
      }
      for (int k = 0; k < 3; k++) if (k != b) {
        p[k][0] = p[b][0] + 0.5 * (p[k][0] - p[b][0]); p[k][1] = p[b][1] + 0.5 * (p[k][1] - p[b][1]);
        fv[k] = fn(D, p[k]);
      }
    }
  }
  int b = 0; for (int k = 1; k < 3; k++) if (fv[k] < fv[b]) b = k;
  z[0] = p[b][0]; z[1] = p[b][1]; return fv[b];
}
static double nm_polished(obj_t fn, const dat_t *D, double *z, double step) {
  nelder_mead(fn, D, z, step, 1e-9, 20000);
  nelder_mead(fn, D, z, 1e-3, 1e-10, 20000);
  return nelder_mead(fn, D, z, 1e-5, 1e-11, 20000);
}

static void centroid(const dat_t *D, double *z) {
  z[0] = z[1] = 0.0;
  for (int i = 0; i < D->n; i++) { z[0] += D->x[i]; z[1] += D->y[i]; }
  z[0] /= D->n; z[1] /= D->n;
}
static void spatial_median(const dat_t *D, double *z) {
  centroid(D, z);
  for (int it = 0; it < 20000; it++) {
    double sw = 0.0, sx = 0.0, sy = 0.0;
    for (int i = 0; i < D->n; i++) {
      double dx = D->x[i] - z[0], dy = D->y[i] - z[1], d = sqrt(dx * dx + dy * dy);
      if (d < 1e-12) continue;
      sw += 1.0 / d; sx += D->x[i] / d; sy += D->y[i] / d;
    }
    double n0 = sx / sw, n1 = sy / sw, st = hypot(n0 - z[0], n1 - z[1]);
    z[0] = n0; z[1] = n1;
    if (st < 1e-12) break;
  }
}
static void soft_est(const dat_t *D, rng_t *r, const double *zs, const double *zc, double *zo) {
  double x0 = D->x[0], x1 = D->x[0], y0 = D->y[0], y1 = D->y[0];
  for (int i = 1; i < D->n; i++) {
    if (D->x[i] < x0) x0 = D->x[i];
    if (D->x[i] > x1) x1 = D->x[i];
    if (D->y[i] < y0) y0 = D->y[i];
    if (D->y[i] > y1) y1 = D->y[i];
  }
  double st[5][2] = {{zs[0], zs[1]}, {zc[0], zc[1]}, {0, 0}, {0, 0}, {0, 0}};
  for (int k = 2; k < 5; k++) { st[k][0] = x0 + unif(r) * (x1 - x0); st[k][1] = y0 + unif(r) * (y1 - y0); }
  double best = INFINITY;
  for (int k = 0; k < 5; k++) {
    double z[2] = {st[k][0], st[k][1]};
    double fz = nm_polished(f_energy, D, z, 0.25 * ALPHA);
    if (fz < best) { best = fz; zo[0] = z[0]; zo[1] = z[1]; }
  }
}
static int hard_est(const dat_t *D0, const double *z1, const double *z2, double *zo) {
  dat_t D = *D0; double bestobj = INFINITY; int ok = 0;
  const double *st[2] = {z1, z2};
  for (int s = 0; s < 2; s++) {
    double z[2] = {st[s][0], st[s][1]}, step = 0.02;
    for (double beta = 50.0; beta < 1e9; beta *= 10.0) {
      D.beta = beta;
      nelder_mead(f_energy, &D, z, step, 1e-12, 20000);
      step = fmax(step * 0.3, 1e-7);
    }
    double dmin = INFINITY, obj = 0.0;
    for (int i = 0; i < D.n; i++) {
      double dx = D.x[i] - z[0], dy = D.y[i] - z[1], d = sqrt(dx * dx + dy * dy);
      if (d < dmin) dmin = d;
      obj += d;
    }
    if (dmin >= BUF - 1e-6 && obj < bestobj) { bestobj = obj; zo[0] = z[0]; zo[1] = z[1]; ok = 1; }
  }
  if (!ok) { zo[0] = zo[1] = NAN; }
  return ok;
}
#define KTOP 5
#define NWIN 3
static const double HF = 0.02, WHALF = 1.5;   /* fine grid spacing and half-width of fine windows (km) */
/* keep the K largest local maxima of a grid; returns grid indices in ti (descending values in tv) */
static void top_local_max(const double *g, int nx, int ny, int K, double *tv, int *ti, int sep_cells) {
  for (int k = 0; k < K; k++) { tv[k] = -INFINITY; ti[k] = -1; }
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) {
    double v = g[i * ny + j]; int lm = 1;
    for (int a = -1; a <= 1 && lm; a++) for (int b = -1; b <= 1; b++) {
      if (!a && !b) continue;
      int ii = i + a, jj = j + b;
      if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
      if (g[ii * ny + jj] > v) { lm = 0; break; }
    }
    if (!lm || v <= tv[K - 1]) continue;
    int clash = -1;   /* enforce a minimum separation between retained maxima */
    for (int k = 0; k < K; k++) if (ti[k] >= 0 && abs(ti[k] / ny - i) <= sep_cells && abs(ti[k] % ny - j) <= sep_cells) { clash = k; break; }
    if (clash >= 0) { if (v <= tv[clash]) continue; for (int k = clash; k < K - 1; k++) { tv[k] = tv[k + 1]; ti[k] = ti[k + 1]; } tv[K - 1] = -INFINITY; ti[K - 1] = -1; }
    int pos = K - 1; while (pos > 0 && tv[pos - 1] < v) { tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--; }
    tv[pos] = v; ti[pos] = i * ny + j;
  }
}
static void rossmo_est(const dat_t *D, double *zo, double *g) {
  int NG = (int)lround(2.0 * L / HC) + 1;
  for (int i = 0; i < NG; i++) for (int j = 0; j < NG; j++) {
    double gx = -L + i * HC, gy = -L + j * HC, s = 0.0;
    for (int k = 0; k < D->n; k++) { double dx = D->x[k] - gx, dy = D->y[k] - gy; s += psi_fast(sqrt(dx * dx + dy * dy)); }
    g[i * NG + j] = s;
  }
  double cv[NWIN]; int ci[NWIN];
  top_local_max(g, NG, NG, NWIN, cv, ci, (int)lround(WHALF / HC));
  int NF = (int)lround(2.0 * WHALF / HF) + 1;
  double *gf = g + NG * NG;          /* fine-grid workspace follows the coarse grid */
  double cand[NWIN * KTOP][2]; int nc = 0;
  for (int w = 0; w < NWIN; w++) {
    if (ci[w] < 0) continue;
    double cx = -L + (ci[w] / NG) * HC, cy = -L + (ci[w] % NG) * HC;
    for (int i = 0; i < NF; i++) for (int j = 0; j < NF; j++) {
      double gx = cx - WHALF + i * HF, gy = cy - WHALF + j * HF, s = 0.0;
      for (int k = 0; k < D->n; k++) { double dx = D->x[k] - gx, dy = D->y[k] - gy; s += psi_fast(sqrt(dx * dx + dy * dy)); }
      gf[i * NF + j] = s;
    }
    double tv[KTOP]; int ti[KTOP];
    top_local_max(gf, NF, NF, KTOP, tv, ti, 2);
    for (int k = 0; k < KTOP; k++) if (ti[k] >= 0) { cand[nc][0] = cx - WHALF + (ti[k] / NF) * HF; cand[nc][1] = cy - WHALF + (ti[k] % NF) * HF; nc++; }
  }
  double best = INFINITY;
  for (int k = 0; k < nc; k++) {
    double z[2] = {cand[k][0], cand[k][1]};
    double fz = nm_polished(f_negrossmo, D, z, 0.01);
    if (fz < best) { best = fz; zo[0] = z[0]; zo[1] = z[1]; }
  }
}
/* coverage statistics for the proposed estimate zh (true anchor at the origin) */
static void coverage(const dat_t *D, const double *zh, double *out) {
  int n = D->n; double m = 0.0, H[3] = {0, 0, 0}, S[3] = {0, 0, 0};   /* (11,12,22) */
  for (int i = 0; i < n; i++) {
    double dx = D->x[i] - zh[0], dy = D->y[i] - zh[1], r = sqrt(dx * dx + dy * dy);
    double u0 = dx / r, u1 = dy / r; m += r;
    double gc = (r < BUF ? 2.0 * D->beta * (BUF - r) : 0.0) - 1.0 / ALPHA;
    S[0] += gc * gc * u0 * u0; S[1] += gc * gc * u0 * u1; S[2] += gc * gc * u1 * u1;
    double a1 = 1.0 / (ALPHA * r), a2 = 0.0;
    if (r < BUF) { a1 -= 2.0 * D->beta * (BUF - r) / r; a2 = 2.0 * D->beta; }
    H[0] += a1 * (1.0 - u0 * u0) + a2 * u0 * u0;
    H[1] += a1 * (-u0 * u1) + a2 * u0 * u1;
    H[2] += a1 * (1.0 - u1 * u1) + a2 * u1 * u1;
  }
  m /= n; for (int k = 0; k < 3; k++) { H[k] /= n; S[k] /= n; }
  double err = hypot(zh[0], zh[1]);
  out[0] = err <= sqrt(2.0 * CHI2_95) * (ALPHA + BUF) / sqrt((double)n);
  double ah = (m - 2.0 * BUF + sqrt(m * m + 4.0 * m * BUF - 4.0 * BUF * BUF)) / 4.0;
  out[1] = err <= sqrt(2.0 * CHI2_95) * (ah + BUF) / sqrt((double)n);
  out[2] = ah;
  /* sandwich statistic n e' H S^{-1} H e */
  double w0 = H[0] * zh[0] + H[1] * zh[1], w1 = H[1] * zh[0] + H[2] * zh[1];
  double det = S[0] * S[2] - S[1] * S[1];
  out[3] = det > 0 ? n * (S[2] * w0 * w0 - 2.0 * S[1] * w0 * w1 + S[0] * w1 * w1) / det : NAN;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
  if (argc != 10) { fprintf(stderr, "usage: %s SCEN ALPHA B BETA N R SEED NBOOT OUT\n", argv[0]); return 1; }
  char scen = argv[1][0]; ALPHA = atof(argv[2]); BUF = atof(argv[3]); BETA = atof(argv[4]);
  int n = atoi(argv[5]), R = atoi(argv[6]), nboot = atoi(argv[8]);
  uint64_t seed = strtoull(argv[7], NULL, 10);
  init_psitab(); if (scen == 'K') init_K();
  int NG = (int)lround(2.0 * L / HC) + 1;
  double *res = calloc((size_t)R * NCOL, sizeof(double));
#pragma omp parallel
  {
    double *x = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * n);
    double *xb = malloc(sizeof(double) * n), *yb = malloc(sizeof(double) * n);
    double *g = malloc(sizeof(double) * (NG * NG + (size_t)((int)lround(2.0 * WHALF / HF) + 1) * ((int)lround(2.0 * WHALF / HF) + 1))), *bz = malloc(sizeof(double) * 2 * (nboot + 1));
    double *bd = malloc(sizeof(double) * (nboot + 1));
#pragma omp for schedule(dynamic, 2)
    for (int rep = 0; rep < R; rep++) {
      rng_t r; rseed(&r, seed * 1000003ULL + (uint64_t)rep);
      if (scen == 'A') sample_A(&r, n, x, y); else sample_K(&r, n, x, y);
      if (getenv("SIM_DUMP") && rep < 5) {   /* optional: dump the first replicates for checking */
        char fn[1024]; snprintf(fn, sizeof fn, "%s.rep%d.xy", argv[9], rep);
        FILE *fd = fopen(fn, "w"); for (int i = 0; i < n; i++) fprintf(fd, "%.17g %.17g\n", x[i], y[i]); fclose(fd);
      }
      dat_t D = {n, x, y, BETA};
      double zc[2], zs[2], zp[2], zh[2] = {NAN, NAN}, zr[2] = {NAN, NAN}, cov[4];
      centroid(&D, zc); spatial_median(&D, zs); soft_est(&D, &r, zs, zc, zp);
      int hok = 0; if (scen == 'A') hok = hard_est(&D, zp, zs, zh);
      rossmo_est(&D, zr, g);
      coverage(&D, zp, cov);
      double bstat = NAN, brad = NAN;
      if (nboot > 0) {
        double mx = 0, my = 0;
        for (int b = 0; b < nboot; b++) {
          for (int i = 0; i < n; i++) { int k = (int)(unif(&r) * n); if (k >= n) k = n - 1; xb[i] = x[k]; yb[i] = y[k]; }
          dat_t Db = {n, xb, yb, BETA}; double zbs[2], z1[2] = {zp[0], zp[1]}, z2[2];
          spatial_median(&Db, zbs); z2[0] = zbs[0]; z2[1] = zbs[1];
          double f1 = nm_polished(f_energy, &Db, z1, 0.25 * ALPHA), f2 = nm_polished(f_energy, &Db, z2, 0.25 * ALPHA);
          double *zz = (f1 <= f2) ? z1 : z2;
          bz[2 * b] = zz[0]; bz[2 * b + 1] = zz[1]; mx += zz[0]; my += zz[1];
          bd[b] = hypot(zz[0] - zp[0], zz[1] - zp[1]);
        }
        mx /= nboot; my /= nboot;
        double c11 = 0, c12 = 0, c22 = 0;
        for (int b = 0; b < nboot; b++) {
          double a = bz[2 * b] - mx, c = bz[2 * b + 1] - my; c11 += a * a; c12 += a * c; c22 += c * c;
        }
        c11 /= (nboot - 1); c12 /= (nboot - 1); c22 /= (nboot - 1);
        double det = c11 * c22 - c12 * c12;
        bstat = det > 0 ? (c22 * zp[0] * zp[0] - 2 * c12 * zp[0] * zp[1] + c11 * zp[1] * zp[1]) / det : NAN;
        qsort(bd, nboot, sizeof(double), cmpd);
        double q95 = bd[(int)ceil(0.95 * nboot) - 1];
        brad = hypot(zp[0], zp[1]) <= q95;
      }
      int nin = 0; for (int i = 0; i < n; i++) if (hypot(x[i], y[i]) < BUF) nin++;
      double *o = res + (size_t)rep * NCOL;
      double vals[NCOL] = {rep, n, zc[0], zc[1], zs[0], zs[1], zp[0], zp[1], zh[0], zh[1], hok,
                           zr[0], zr[1], cov[0], cov[1], cov[2], cov[3], bstat, brad, nin};
      memcpy(o, vals, sizeof(vals));
    }
    free(x); free(y); free(xb); free(yb); free(g); free(bz); free(bd);
  }
  FILE *fo = fopen(argv[9], "w");
  fprintf(fo, "rep,n,cen_x,cen_y,smed_x,smed_y,soft_x,soft_y,hard_x,hard_y,hard_ok,ross_x,ross_y,"
              "cov_model_true,cov_model_hat,alpha_hat,sand_stat,boot_stat,boot_rad_cov,n_in_buffer\n");
  for (int rep = 0; rep < R; rep++) {
    double *o = res + (size_t)rep * NCOL;
    for (int k = 0; k < NCOL; k++) fprintf(fo, k ? ",%.10g" : "%.10g", o[k]);
    fprintf(fo, "\n");
  }
  fclose(fo); free(res);
  return 0;
}
