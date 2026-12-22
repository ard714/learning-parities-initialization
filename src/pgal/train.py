"""Online SGD training with metric logging.

Every run is fully specified by a config dict (saved with its results):
  d, widths, bias, init (dict or list), out_init, normalize, target (name, kw),
  loss, lr, batch, steps, train_layers ('all' | 'out' | list of 0-based layer indices),
  eval_every, test_size, seed, acc_thresholds.
"""
from __future__ import annotations
import math, time
import torch

from .data import sample_cube, make_target
from .models import MLP
from .losses import LOSSES


DEFAULTS = dict(widths=[512], bias=True, init={"scheme": "prad", "sigma": 0.0},
                out_init=None, normalize=True, target=("full_parity", {}), loss="hinge",
                lr=0.01, batch=64, steps=50000, train_layers="all",
                eval_every=1000, test_size=8192, seed=0, acc_thresholds=(0.6, 0.75, 0.95))


def build(cfg):
    g = torch.Generator().manual_seed(cfg["seed"])
    model = MLP(cfg["d"], cfg["widths"], init=cfg["init"], out_init=cfg["out_init"],
                bias=cfg["bias"], normalize=cfg["normalize"], gen=g)
    return model


def run(cfg_in: dict) -> dict:
    cfg = dict(DEFAULTS); cfg.update(cfg_in)
    torch.manual_seed(cfg["seed"])
    d = cfg["d"]
    model = build(cfg)
    init_params = [p.detach().clone() for p in model.parameters()]
    tname, tkw = cfg["target"]
    f = make_target(tname, d, **tkw)
    L = LOSSES[cfg["loss"]]
    # trainable layers
    if cfg["train_layers"] == "out":
        train_idx = [len(model.linears) - 1]
    elif cfg["train_layers"] == "all":
        train_idx = list(range(len(model.linears)))
    else:
        train_idx = list(cfg["train_layers"])
    for i, lin in enumerate(model.linears):
        for p in lin.parameters():
            p.requires_grad_(i in train_idx)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg["lr"])
    gdata = torch.Generator().manual_seed(10_000 + cfg["seed"])
    gtest = torch.Generator().manual_seed(20_000 + cfg["seed"])
    Xte = sample_cube(cfg["test_size"], d, gtest); yte = f(Xte)

    hist = {k: [] for k in ["step", "train_loss", "test_loss", "test_acc", "grad_norm", "dist_init",
                            "out_absmax", "time"]}
    first_hit = {str(t): None for t in cfg["acc_thresholds"]}
    t0 = time.time()
    run_loss, run_n, gn_acc = 0.0, 0, 0.0

    def evaluate(step):
        model.eval()
        with torch.no_grad():
            out = model(Xte)
            hist["test_loss"].append(float(L(out, yte)))
            acc = float(((out.sign() * yte) > 0).double().mean())
            hist["test_acc"].append(acc)
            hist["out_absmax"].append(float(out.abs().max()))
            dist = math.sqrt(sum(float(((p - p0) ** 2).sum()) for p, p0 in zip(model.parameters(), init_params)))
        hist["dist_init"].append(dist)
        hist["step"].append(step)
        hist["train_loss"].append(run_loss / max(run_n, 1))
        hist["grad_norm"].append(gn_acc / max(run_n, 1))
        hist["time"].append(time.time() - t0)
        for t in cfg["acc_thresholds"]:
            if first_hit[str(t)] is None and acc >= t:
                first_hit[str(t)] = step
        model.train()

    evaluate(0)
    for step in range(1, cfg["steps"] + 1):
        X = sample_cube(cfg["batch"], d, gdata)
        y = f(X)
        loss = L(model(X), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            gn = math.sqrt(sum(float((p.grad ** 2).sum()) for p in params))
        opt.step()
        run_loss += float(loss); run_n += 1; gn_acc += gn
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            evaluate(step)
            run_loss, run_n, gn_acc = 0.0, 0, 0.0
    out_cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    return {"config": out_cfg, "history": hist, "first_hit": first_hit,
            "final_acc": hist["test_acc"][-1], "best_acc": max(hist["test_acc"]),
            "wall": time.time() - t0}
