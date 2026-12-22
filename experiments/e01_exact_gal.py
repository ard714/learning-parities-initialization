"""E01 (Directions A, E): exact single-neuron alignments GAL_out(sigma,d), GAL_hid(sigma,d)
from the Fourier integrals, rigorous bounds, Laplace collapse, and scaling-law fits.
Deterministic (no randomness).  Output: results/processed/e01_exact.csv"""
import math, os, time
import pandas as pd
from pgal import exact as ex
from pgal.runner import ROOT

DS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def sigmas_for(d):
    out = []
    for c in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        out.append(("c/sqrt(d)", c, c / math.sqrt(d)))
    for K in [0.25, 0.5, 1.0]:
        out.append(("sqrt(K log d/d)", K, math.sqrt(K * math.log(d) / d)))
    for c in [1.0, 4.0]:
        out.append(("c/d", c, c / d))
    for s in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
        out.append(("const", s, s))
    return out


if __name__ == "__main__":
    rows = []
    path = os.path.join(ROOT, "results", "processed", "e01_exact.csv")
    t0 = time.time()
    for d in DS:
        g0 = float(ex.delta_relu_exact(d)) ** 2
        rows.append(dict(d=d, family="rad", param=0, sigma=0.0, gal_out=g0, log_gal_out=math.log(g0),
                         lower=g0, upper=4 / math.pi ** 2, q=1.0, gal_hid=float(ex.chid_rad_exact(d)) ** 2,
                         F=ex.collapse_F(0.0)))
        for fam, p, s in sigmas_for(d):
            if fam == "const" and s >= 0.5 and d > 1024:
                continue                      # Gaussian-like regime: far below float range of interest
            lg = ex.gal_out_fourier(s, d, return_log=True)
            low = ex.gal_out_lower(s, d)
            qq = ex.q(s)
            up_log = 2 * math.log((s * s + 2) / math.pi) + (d - 2) * math.log(qq)
            try:
                gh = ex.gal_hid_fourier(s, d) if d <= 1024 else float("nan")
            except Exception:
                gh = float("nan")
            rows.append(dict(d=d, family=fam, param=p, sigma=s, gal_out=math.exp(lg), log_gal_out=lg,
                             lower=low, log_upper=up_log, q=qq, gal_hid=gh,
                             F=ex.collapse_F(s * math.sqrt(d)) if fam == "c/sqrt(d)" else float("nan")))
            print(f"[{time.time()-t0:6.0f}s] d={d} {fam} p={p} s={s:.4g} logGAL={lg:.3f} "
                  f"loglow={math.log(low) if low>0 else -1e9:.3f} logup={up_log:.3f} hid={gh:.3e}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    print("done", path)
