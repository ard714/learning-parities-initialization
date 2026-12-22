"""Online (noisy) SGD training with metric logging.

Every run is fully specified by a config dict (saved alongside results):
  d, widths, act, bias, init (dict or list), out_init, normalize, target (name, kw),
  loss, lr, batch, steps, train_layers ('all' | 'out' | list of layer indices 0-based),
  noise_tau, eval_every, test_size, gal_every, gal_batch, seed, acc_thresholds.
"""
from __future__ import annotations
import math, time, copy
import torch

from .data import sample_cube, make_target
from .models import MLP
from .losses import LOSSES
from .alignment import gal_split


DEFAULTS = dict(widths=[512], act="relu", bias=True, init={"scheme": "prad", "sigma": 0.0},
                out_init=None, normalize=True, target=("full_parity", {}), loss="hinge",
                lr=0.01, batch=64, steps=50000, train_layers="all", noise_tau=0.0,
                eval_every=1000, test_size=8192, gal_every=0, gal_batch=4096, seed=0,
                acc_thresholds=(0.6, 0.75, 0.95), early_stop_acc=None)


def build(cfg):
    g = torch.Generator().manual_seed(cfg["seed"])
    model = MLP(cfg["d"], cfg["widths"], act=cfg["act"], init=cfg["init"], out_init=cfg["out_init"],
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
    p_pos = float((yte > 0).double().mean())

    hist = {k: [] for k in ["step", "train_loss", "test_loss", "test_acc", "grad_norm", "dist_init",
                            "gal", "gal_by_layer", "out_absmax", "time"]}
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
        if cfg["gal_every"] and (step % cfg["gal_every"] == 0):
            # GAL at the current parameters (single draw; unbiased split-half estimate),
            # computed over ALL parameters (incl. frozen ones) with the same loss as training.
            m2 = copy.deepcopy(model)
            for p in m2.parameters():
                p.requires_grad_(True)
            gg = torch.Generator().manual_seed(30_000 + step)
            X1 = sample_cube(cfg["gal_batch"], d, gg); X2 = sample_cube(cfg["gal_batch"], d, gg)
            tot, by = gal_split(m2, X1, f(X1), X2, f(X2), cfg["loss"], p_pos=p_pos, by_layer=True)
            hist["gal"].append(tot); hist["gal_by_layer"].append(by)
        model.train()
        return acc

    evaluate(0)
    for step in range(1, cfg["steps"] + 1):
        X = sample_cube(cfg["batch"], d, gdata)
        y = f(X)
        loss = L(model(X), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            gn = math.sqrt(sum(float((p.grad ** 2).sum()) for p in params))
            if cfg["noise_tau"] > 0:
                for p in params:
                    p.grad.add_(cfg["noise_tau"] * torch.randn_like(p))
        opt.step()
        run_loss += float(loss); run_n += 1; gn_acc += gn
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            acc = evaluate(step)
            run_loss, run_n, gn_acc = 0.0, 0, 0.0
            if cfg["early_stop_acc"] is not None and acc >= cfg["early_stop_acc"]:
                break
    out_cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    return {"config": out_cfg, "history": hist, "first_hit": first_hit,
            "final_acc": hist["test_acc"][-1], "best_acc": max(hist["test_acc"]),
            "wall": time.time() - t0}
