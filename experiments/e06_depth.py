"""E06 (Direction C: depth).
(a) Exact per-layer GAL at initialization (correlation loss, all 2^d inputs) for depth 2,3,4
    (hidden width 128 per layer, no bias, paper normalisation), d in {8,10,12,14,16},
    first-layer init in {rad, prad .1, prad .3, prad 1, gauss} x deeper-layer init in {rad, gauss}.
    12 init draws.  Tests Thm C1 (Gaussian first layer => exp small at every layer, any deeper init)
    and Conjecture C2 (rate governed by the first layer only).
(b) Training, d=32, hinge, SGD bs 64, lr .01, 40k steps, widths [256]*(L-1):
    depth in {2,3,4} x (first, deeper) in {(rad,rad),(rad,gauss),(gauss,rad),(gauss,gauss)},
    joint training; plus frozen-feature control (train output layer only) for depth 3.
Outputs: results/processed/e06a.csv, results/raw/e06b/*.json
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from pgal.runner import ROOT, run_grid

FIRST = {"rad": {"scheme": "prad", "sigma": 0.0}, "prad0.1": {"scheme": "prad", "sigma": 0.1},
         "prad0.3": {"scheme": "prad", "sigma": 0.3}, "prad1": {"scheme": "prad", "sigma": 1.0},
         "gauss": {"scheme": "gauss"}}
DEEP = {"rad": {"scheme": "prad", "sigma": 0.0}, "gauss": {"scheme": "gauss"}}


def job(args):
    d, depth, fn, dn = args
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    from pgal.models import MLP
    from pgal.data import all_cube, parity
    from pgal.alignment import gal_exact
    X = all_cube(d); y = parity(X)
    rows = []
    for seed in range(12):
        g = torch.Generator().manual_seed(seed)
        inits = [FIRST[fn]] + [DEEP[dn]] * (depth - 1)
        m = MLP(d, [128] * (depth - 1), init=inits, bias=False, gen=g)
        tot, by = gal_exact(m, X, y, "corr", by_layer=True)
        rows.append(dict(d=d, depth=depth, first=fn, deep=dn, seed=seed, total=tot, **by))
    return rows


if __name__ == "__main__":
    parts = sys.argv[1:] or ["a", "b"]
    if "a" in parts:
        jobs = [(d, L, fn, dn) for d in [8, 10, 12, 14, 16] for L in [2, 3, 4] for fn in FIRST for dn in DEEP
                if not (L == 2 and dn == "gauss")]   # depth 2: deeper = output layer only
        rows = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            for r in ex.map(job, jobs):
                rows += r
                pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "processed", "e06a.csv"), index=False)
                print(r[0]["d"], r[0]["depth"], r[0]["first"], r[0]["deep"], np.mean([q["total"] for q in r]), flush=True)
    if "b" in parts:
        cfgs = []
        for L in [2, 3, 4]:
            for fn, dn in [("rad", "rad"), ("rad", "gauss"), ("gauss", "rad"), ("gauss", "gauss")]:
                inits = [FIRST[fn]] + [DEEP[dn]] * (L - 1)
                for seed in range(3):
                    cfgs.append(dict(d=32, widths=[256] * (L - 1), init=inits, loss="hinge", lr=0.01, batch=64,
                                     steps=40000, eval_every=1000, seed=seed, tag=f"L{L}|{fn}|{dn}|all"))
        for fn, dn in [("rad", "gauss"), ("gauss", "gauss"), ("rad", "rad")]:
            inits = [FIRST[fn]] + [DEEP[dn]] * 2
            for seed in range(3):
                cfgs.append(dict(d=32, widths=[256, 256], init=inits, loss="hinge", lr=0.01, batch=64,
                                 steps=40000, eval_every=1000, seed=seed, train_layers="out",
                                 tag=f"L3|{fn}|{dn}|out"))
        run_grid("e06b", cfgs, workers=6)
