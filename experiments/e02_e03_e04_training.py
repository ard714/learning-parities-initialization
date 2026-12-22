"""Training experiments for Direction A (run sequentially, each on a 10-worker pool).

E02  theory-matched collapse test: 2-layer ReLU, no bias, hidden frozen, output layer zero-init,
     correlation loss, online SGD batch 1024, 3000 steps; width n = 2 d^2.
     Prediction (theory/threshold.md, Thm 5 + Prop 7): accuracy is a function of c = sigma*sqrt(d) only,
     roughly Phi( sqrt(2 n m /(d(1+s^2))) ),  m = GAL_out(sigma,d).
E03  practical: 2-layer MLP (512, bias), BOTH layers, hinge loss, SGD bs 64, lr 0.01, 40k steps,
     paper normalisation (all layers same scheme), sigma on c/sqrt(d) and constant grids.
E04  reproduction of paper Fig. 1 (online): 4-layer MLP 512-512-64, hinge, bs 64, lr 0.01, d=50, 60k steps.
"""
import math, os, sys
from pgal.runner import run_grid

SEEDS = [0, 1, 2]


def e02():
    cfgs = []
    for d in [16, 24, 32, 48]:
        n = 2 * d * d
        inits = [("c", c, c / math.sqrt(d)) for c in [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]] + \
                [("const", s, s) for s in [0.1, 0.2, 0.3]]
        for fam, p, s in inits:
            for seed in SEEDS:
                cfgs.append(dict(d=d, widths=[n], bias=False, normalize=False,
                                 init=[{"scheme": "prad", "sigma": s}, {"scheme": "zeros"}],
                                 loss="corr", lr=0.01, batch=1024, steps=3000, eval_every=250,
                                 train_layers="out", seed=seed, tag=f"{fam}:{p}"))
        for seed in SEEDS:
            cfgs.append(dict(d=d, widths=[n], bias=False, normalize=False,
                             init=[{"scheme": "gauss"}, {"scheme": "zeros"}],
                             loss="corr", lr=0.01, batch=1024, steps=3000, eval_every=250,
                             train_layers="out", seed=seed, tag="gauss"))
    return cfgs


def e03():
    cfgs = []
    for d in [32, 64, 128]:
        inits = [("c", c, c / math.sqrt(d)) for c in [0, 0.25, 0.5, 1.0, 2.0]] + \
                [("const", s, s) for s in [0.1, 0.2, 0.3]]
        for fam, p, s in inits:
            for seed in SEEDS + [3]:
                cfgs.append(dict(d=d, widths=[512], init={"scheme": "prad", "sigma": s}, loss="hinge",
                                 lr=0.01, batch=64, steps=40000, eval_every=1000, seed=seed, tag=f"{fam}:{p}"))
        for seed in SEEDS + [3]:
            cfgs.append(dict(d=d, widths=[512], init={"scheme": "gauss"}, loss="hinge",
                             lr=0.01, batch=64, steps=40000, eval_every=1000, seed=seed, tag="gauss"))
    return cfgs


def e03b():
    """Follow-up to E03 (added after observing c=1 > c=0 at d=64, p=2e-4 Welch, 4 seeds, 40k steps).
    H: small perturbations (sigma ~ 1/sqrt d) slow the early phase but do not plateau as early as exact
    Rademacher; the 40k-step comparison is horizon-dependent.  Longer horizon + finer c grid; width control."""
    cfgs, d = [], 64
    for c in [0, 0.5, 0.75, 1.0, 1.25, 1.5]:
        for seed in SEEDS:
            cfgs.append(dict(d=d, widths=[512], init={"scheme": "prad", "sigma": c / math.sqrt(d)}, loss="hinge",
                             lr=0.01, batch=64, steps=120000, eval_every=4000, seed=seed, tag=f"c:{c}|w512"))
    for c in [0, 1.0]:
        for seed in SEEDS[:2]:
            cfgs.append(dict(d=d, widths=[2048], init={"scheme": "prad", "sigma": c / math.sqrt(d)}, loss="hinge",
                             lr=0.01, batch=64, steps=120000, eval_every=4000, seed=seed, tag=f"c:{c}|w2048"))
    return cfgs


def e04():
    cfgs = []
    for s in [0.0, 0.1, 0.2, 0.3, 0.4]:
        for seed in SEEDS:
            cfgs.append(dict(d=50, widths=[512, 512, 64], init={"scheme": "prad", "sigma": s}, loss="hinge",
                             lr=0.01, batch=64, steps=60000, eval_every=2000, seed=seed, tag=f"sigma:{s}"))
    for seed in SEEDS:
        cfgs.append(dict(d=50, widths=[512, 512, 64], init={"scheme": "gauss"}, loss="hinge",
                         lr=0.01, batch=64, steps=60000, eval_every=2000, seed=seed, tag="gauss"))
    return cfgs


if __name__ == "__main__":
    which = sys.argv[1:] or ["e02", "e03", "e04"]
    for w in which:
        run_grid(w, globals()[w](), workers=int(os.environ.get("E_WORKERS", 10)))
