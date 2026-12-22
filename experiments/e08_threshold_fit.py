"""E08 (Direction A): critical perturbation scale sigma*(d) from the exact single-neuron alignment.

Two operational definitions (both deterministic, computed from the exact Fourier integral
GAL_out(sigma, d) of theory/threshold.md, Lemma 2):
  (rel)    sigma*_eps(d):  GAL_out(sigma,d) / GAL_out(0,d) = eps,          eps in {1/2, 1/10, 1/100}
  (budget) sigma*_K(d):    GAL_out(sigma,d) = d^{-K},                       K in {2, 3, 4}
(rel) is the scale at which the Rademacher advantage is lost by a fixed factor;
(budget) is the scale at which one-step learning needs more than ~d^{K+3} neurons (Thm 5).

Theory (threshold.md, Cor. 1):  -log GAL_out ~ (pi^2/4) sigma^2 d + log(2 pi d) for sigma -> 0, so
  (rel)    sigma*_eps ~ sqrt(4 log(1/eps)/pi^2) / sqrt(d)          -> alpha = 1/2 exactly
  (budget) sigma*_K   ~ sqrt(4 ((K-1) log d - log 2pi) / (pi^2 d))  -> alpha = 1/2 with sqrt(log d)
We fit three models to each family and compare residuals / AIC:
  M1: log s* = a - alpha log d (free alpha)     M2: s* = A d^{-1/2}     M3: s* = A sqrt(log d / d)
Output: results/processed/e08_threshold.csv, results/tables/e08_fits.csv
"""
import math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from pgal import exact as ex
from pgal.runner import ROOT

DS = [16, 32, 64, 128, 256, 512, 1024]
TARGETS = [("rel", 0.5), ("rel", 0.1), ("rel", 0.01), ("budget", 2.0), ("budget", 3.0), ("budget", 4.0)]


def solve(args):
    d, kind, par = args
    lg0 = math.log(float(ex.delta_relu_exact(d)) ** 2)
    tgt = lg0 + math.log(par) if kind == "rel" else -par * math.log(d)
    if tgt >= lg0:
        return dict(d=d, kind=kind, par=par, sigma=float("nan"), log_target=tgt, evals=0)
    n = [0]

    def g(ls):
        n[0] += 1
        return ex.gal_out_fourier(math.exp(ls), d, return_log=True) - tgt
    # bracket in log sigma around the small-sigma prediction
    guess = math.sqrt(max(4 * (lg0 - tgt) / (math.pi ** 2 * d), 1e-8))
    lo, hi = math.log(guess / 3), math.log(guess * 3)
    while g(lo) < 0:
        lo -= 1.0
    while g(hi) > 0:
        hi += 0.5
    ls = brentq(g, lo, hi, xtol=1e-5)
    return dict(d=d, kind=kind, par=par, sigma=math.exp(ls), log_target=tgt, evals=n[0],
                pred_small_sigma=guess)


def fits(df):
    rows = []
    for (kind, par), g in df.dropna().groupby(["kind", "par"]):
        d = g.d.values.astype(float); s = g.sigma.values
        y = np.log(s); X = np.log(d)
        k = len(d)
        # M1 free alpha
        A = np.vstack([np.ones(k), -X]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r1 = y - A @ coef; s1 = (r1 ** 2).sum()
        # standard error of alpha
        dof = k - 2; s2 = s1 / dof
        cov = s2 * np.linalg.inv(A.T @ A); se_alpha = math.sqrt(cov[1, 1])
        # M2, M3: one free constant
        out = dict(kind=kind, par=par, n_d=k, alpha=coef[1], alpha_se=se_alpha,
                   alpha_lo=coef[1] - 2.571 * se_alpha if dof == 5 else np.nan,
                   alpha_hi=coef[1] + 2.571 * se_alpha if dof == 5 else np.nan, rss_M1=s1)
        for nm, z in [("M2", -0.5 * X), ("M3", 0.5 * np.log(np.log(d)) - 0.5 * X)]:
            a = (y - z).mean(); r = y - z - a
            out[f"rss_{nm}"] = (r ** 2).sum(); out[f"const_{nm}"] = math.exp(a)
        for nm, p in [("M1", 2), ("M2", 1), ("M3", 1)]:
            out[f"aic_{nm}"] = k * math.log(out[f"rss_{nm}"] / k) + 2 * p
        # local slopes between consecutive d (effective exponent drift)
        out["local_alpha"] = ";".join("%.4f" % v for v in -np.diff(y) / np.diff(X))
        rows.append(out)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    jobs = [(d, k, p) for d in DS for k, p in TARGETS]
    jobs.sort(key=lambda j: -j[0])
    rows = []
    out = os.path.join(ROOT, "results", "processed", "e08_threshold.csv")
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 3) as exr:
        for r in exr.map(solve, jobs):
            rows.append(r); pd.DataFrame(rows).to_csv(out, index=False)
            print(r, flush=True)
    df = pd.DataFrame(rows).sort_values(["kind", "par", "d"])
    df.to_csv(out, index=False)
    F = fits(df)
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    F.to_csv(os.path.join(ROOT, "results", "tables", "e08_fits.csv"), index=False)
    pd.set_option("display.width", 250)
    print(F.round(4).to_string())
