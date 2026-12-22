"""E02b (Direction A, Thm 5 setting): exact population one-step GD on the output layer.
Hidden w_i = r_i + g_i (unit lattice, no bias), n = 2 d^2 neurons, v_i = c_out(w_i) computed exactly
(Fourier integral; Rademacher via Delta).  Network N(x) = sum_i c_out(w_i) ReLU(w_i.x).
Reports test accuracy on 8192 fresh points, and the empirical margin SNR.  No SGD sampling noise.
Prediction (Thm 5 / Prop 7): accuracy depends on c = sigma sqrt(d) only (at n proportional to d^2)."""
import math, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pgal import exact as ex
from pgal.runner import ROOT

OUT = os.path.join(ROOT, "results", "processed", "e02b_exact_onestep.csv")


def one(args):
    d, fam, p, seed = args
    rng = np.random.default_rng(1000 * d + seed)
    n = 2 * d * d
    s = p / math.sqrt(d) if fam == "c" else (p if fam == "const" else None)
    R = rng.choice([-1.0, 1.0], size=(n, d))
    if fam == "gauss":
        A = rng.standard_normal((n, d))
        cvec = ex.c_out_neurons(A)
    elif s == 0:
        A = R
        cvec = np.prod(R, axis=1) * float(ex.delta_relu_exact(d))
    else:
        G = s * rng.standard_normal((n, d))
        A = R + G
        # c_out(r*(1+g')) = chi(r) c_out(1+g'),  g' = r*g
        cvec = np.prod(R, axis=1) * ex.c_out_neurons(1 + R * G)
    X = rng.choice([-1.0, 1.0], size=(8192, d))
    y = np.prod(X, axis=1)
    out = np.zeros(len(X))
    for i0 in range(0, n, 2048):
        out += np.maximum(X @ A[i0:i0 + 2048].T, 0) @ cvec[i0:i0 + 2048]
    marg = y * out
    return dict(d=d, family=fam, param=p, sigma=s if s is not None else float("nan"), seed=seed, n=n,
                acc=float((marg > 0).mean()), snr=float(marg.mean() / marg.std()),
                mean_c2=float((cvec ** 2).mean()))


if __name__ == "__main__":
    jobs = []
    for d in [16, 24, 32, 48]:
        for p in [0, 0.25, 0.5, 1.0, 1.5, 2.0]:
            for seed in [0, 1]:
                jobs.append((d, "c", p, seed))
        for p in [0.1, 0.2, 0.3]:
            for seed in [0, 1]:
                jobs.append((d, "const", p, seed))
        jobs.append((d, "gauss", 0, 0))
    for p in [0.5, 1.0]:
        jobs.append((64, "c", p, 0))
    jobs.append((64, "const", 0.2, 0)); jobs.append((64, "c", 0, 0))
    rows = []
    import pandas as pd
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 2) as exe:
        for r in exe.map(one, jobs):
            rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
