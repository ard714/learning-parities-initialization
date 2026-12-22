"""Runs a grid of training settings in parallel: each setting -> one JSON file in results/raw/<exp>/.

Usage from an experiment script:
    from pgal.runner import run_grid
    run_grid("exp_name", list_of_cfgs)
Settings whose JSON file already exists are skipped, so an interrupted script can be restarted.
A failed run is kept as <id>.json.error and tried again on the next start.
The number of parallel processes is the WORKERS environment variable (default: all CPU cores).
"""
from __future__ import annotations
import hashlib, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 1))


def cfg_id(cfg):
    s = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:12]


def write_json(path, obj, **kw):
    """Write to a temporary file, then rename: an interrupted write never leaves half a file at `path`."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, **kw)
    os.replace(tmp, path)


def _worker(args):
    _, cfg, path = args
    import torch
    torch.set_num_threads(1)
    from pgal.train import run
    try:
        res = run(cfg)
        res["status"] = "ok"
    except Exception as e:  # keep the failure on record, but not under the result name, so it is retried
        res = {"config": cfg, "status": "error", "error": repr(e), "trace": traceback.format_exc()}
        path += ".error"
    res["cfg_id"] = cfg_id(cfg)
    write_json(path, res, default=lambda o: o if not hasattr(o, "tolist") else o.tolist())
    return path, res.get("status"), res.get("final_acc"), res.get("wall")


def run_grid(exp, cfgs, workers=WORKERS):
    outdir = os.path.join(ROOT, "results", "raw", exp)
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    jobs = []
    for cfg in cfgs:
        p = os.path.join(outdir, cfg_id(cfg) + ".json")
        if not os.path.exists(p):
            jobs.append((exp, cfg, p))
    logf = open(os.path.join(ROOT, "logs", f"{exp}.log"), "a")
    logf.write(f"[{time.ctime()}] {exp}: {len(cfgs)} configs, {len(jobs)} to run\n"); logf.flush()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs)):
            p, st, acc, wall = fu.result()
            logf.write(f"[{time.time()-t0:8.0f}s] {i+1}/{len(jobs)} {st} acc={acc} wall={wall} {os.path.basename(p)}\n")
            logf.flush()
    logf.close()
    return outdir


def load(exp):
    outdir = os.path.join(ROOT, "results", "raw", exp)
    res = []
    for fn in sorted(os.listdir(outdir)):
        if fn.endswith(".json"):
            with open(os.path.join(outdir, fn)) as fh:
                res.append(json.load(fh))
    return res
