"""Training runs for Experiments 2 and 3. Name the parts to run, e.g.
    python experiments/e02_e03_e04_training.py e03 e03b

e02   Experiment 2(b): two layers, no biases, first layer frozen, output layer starting at 0,
      correlation loss, SGD with batches of 1024, 3000 steps, n = 2 d^2 neurons.
e03   Experiment 3: two layers, 512 neurons, biases, both layers trained, hinge loss,
      SGD with batches of 64, learning rate 0.01, 40k steps.
e03b  Experiment 3, longer runs at d = 64 (120k steps; 512 and 2048 neurons).
e04   Experiment 3, the paper's Figure 1 setting: 4 layers (512, 512, 64), d = 50, 60k steps.
"""
import math, sys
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
    """Added after e03 showed c = 1 beating c = 0 at d = 64: longer runs, a finer grid of c, and a wider
    network as a control."""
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
        run_grid(w, globals()[w]())
