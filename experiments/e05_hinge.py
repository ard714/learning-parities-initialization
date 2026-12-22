"""E05 (Direction B: hinge loss). Population GD over the whole cube, exact GAL tracked along the way.
(a) Junk flow (population GD on random labels): d=12, 2-layer width 256, no bias; losses {hinge, sq};
    output scale {1, 0.01}; inits {rad, prad .2, prad .5, prad 1, gauss}; 4 seeds; 3000 steps.
    (The correlation-loss junk flow is constant and needs no run.)
(b) True flow on the full parity: d in {10, 12, 14}; losses {corr, hinge, sq}; same inits; 3 seeds
    (d=14 reduced to rad / prad .5 / gauss, 1-2 seeds, for CPU budget); 10000 steps.
(c) SGD grid at d=32 (corr/hinge/sq x output-only/joint): defined below but NOT run in this project.
Each job is saved to results/raw/e05ab/<key>.json (resumable); combined files results/processed/e05a.json, e05b.json.
"""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import torch
from pgal.runner import ROOT, run_grid

INITS = [("rad", {"scheme": "prad", "sigma": 0.0}), ("prad0.2", {"scheme": "prad", "sigma": 0.2}),
         ("prad0.5", {"scheme": "prad", "sigma": 0.5}), ("prad1", {"scheme": "prad", "sigma": 1.0}),
         ("gauss", {"scheme": "gauss"})]
REC = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
REC_JUNK = [t for t in REC if t <= 3000] + [3000]
LR = 0.01   # < 2/lambda_max(sq Hessian) ~ 0.019 (top NTK eigenvalue ~54 at d=12, width 256); same for all losses


def job(args):
    part, d, init_name, init, loss, out_scale, seed, mode = args
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    from pgal.models import MLP
    from pgal.data import all_cube, parity
    from pgal.popgd import population_gd
    g = torch.Generator().manual_seed(seed)
    m = MLP(d, [256], init=[init, {"scheme": "gauss", "scale": out_scale}], bias=False, gen=g)
    X = all_cube(d); y = parity(X)
    lr = LR
    rec = REC_JUNK if mode == "junk" else REC
    tr = population_gd(m, X, y, loss, lr, rec[-1], rec, mode=mode)
    return dict(part=part, d=d, init=init_name, loss=loss, out_scale=out_scale, seed=seed, mode=mode,
                lr=lr, traj=tr)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["a", "b", "c"]
    workers = 6
    if "a" in parts or "b" in parts:
        jobs = []
        if "a" in parts:
            for nm, ini in INITS:
                for loss in ["hinge", "sq"]:
                    for osc in [1.0, 0.01]:
                        for seed in range(4):
                            jobs.append(("a", 12, nm, ini, loss, osc, seed, "junk"))
        if "b" in parts:
            # d=14 reduced (CPU budget: ~1.5 h/job): inits rad, prad0.5, gauss; seed 0 (+ any already finished)
            for d in [10, 12, 14]:
                for nm, ini in INITS:
                    if d == 14 and nm not in ("rad", "prad0.5", "gauss"):
                        continue
                    for loss in ["corr", "hinge", "sq"]:
                        for seed in range(3 if d < 14 else 1):
                            jobs.append(("b", d, nm, ini, loss, 1.0, seed, "true"))
            for loss in ["corr", "hinge"]:       # seed-1 runs finished before the cut; keep them
                jobs.append(("b", 14, "rad", INITS[0][1], loss, 1.0, 1, "true"))
        # resumable: one JSON per job in results/raw/e05ab/, combined files rebuilt at the end
        odir = os.path.join(ROOT, "results", "raw", "e05ab"); os.makedirs(odir, exist_ok=True)
        key = lambda j: "%s_d%d_%s_%s_os%g_s%d" % (j[0], j[1], j[2], j[4], j[5], j[6])
        todo = [j for j in jobs if not os.path.exists(os.path.join(odir, key(j) + ".json"))]
        todo.sort(key=lambda j: -j[1])          # largest d first (longest jobs)
        print("jobs", len(jobs), "todo", len(todo), flush=True)
        workers = int(os.environ.get("E05_WORKERS", workers))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(job, j): j for j in todo}
            from concurrent.futures import as_completed
            for f in as_completed(futs):
                r = f.result(); j = futs[f]
                with open(os.path.join(odir, key(j) + ".json"), "w") as fh:
                    json.dump(r, fh)
                print(r["part"], r["d"], r["init"], r["loss"], r["out_scale"], r["seed"],
                      "GAL0=%.3e GALT=%.3e accT=%.3f" % (r["traj"][0]["gal"], r["traj"][-1]["gal"], r["traj"][-1]["acc"]),
                      flush=True)
        res = {"a": [], "b": []}
        for j in jobs:
            fp = os.path.join(odir, key(j) + ".json")
            if os.path.exists(fp):
                with open(fp) as fh:
                    r = json.load(fh)
                res[r["part"]].append(r)
        for k in res:
            if res[k]:
                with open(os.path.join(ROOT, "results", "processed", f"e05{k}.json"), "w") as fh:
                    json.dump(res[k], fh)
    if "c" in parts:
        d = 32
        cfgs = []
        for nm, ini in [("rad", {"scheme": "prad", "sigma": 0.0}),
                        ("prad_c1", {"scheme": "prad", "sigma": 1 / math.sqrt(d)}),
                        ("gauss", {"scheme": "gauss"})]:
            for loss in ["corr", "hinge", "sq"]:
                for tl in ["out", "all"]:
                    for seed in range(3):
                        cfgs.append(dict(d=d, widths=[512], init=ini, loss=loss, lr=0.01, batch=64,
                                         steps=30000, eval_every=1000, train_layers=tl, seed=seed,
                                         tag=f"{nm}|{loss}|{tl}"))
        run_grid("e05c", cfgs, workers=workers)
