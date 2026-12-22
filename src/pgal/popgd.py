"""Full-batch gradient descent over all 2^d inputs (small d), with exact GAL along the way.

mode='true' : theta <- theta - lr * Gamma_f(theta)   (training on the target)
mode='junk' : theta <- theta - lr * Gamma_r(theta)   (training on random labels: the paper's "junk flow")
At each record time: the exact ||Gamma_f - Gamma_r||^2 per layer, accuracy and output statistics.
"""
from __future__ import annotations
import torch
from .alignment import gal_vector, _group_by_layer
from .losses import LOSSES


def population_gd(model, X, y, loss, lr, steps, record, mode="true", p_pos=0.5):
    L = LOSSES[loss]
    params = list(model.parameters())
    record = set(record)
    out = []
    for t in range(steps + 1):
        if t in record:
            v = gal_vector(model, X, y, loss, p_pos)     # over ALL params
            by = _group_by_layer(model, v)
            with torch.no_grad():
                o = model(X)
                acc = float(((o.sign() * y) > 0).double().mean())
                frac_out = float((o.abs() >= 1).double().mean())
            out.append(dict(t=t, gal=sum(by.values()), by_layer=by, acc=acc, frac_outside_margin=frac_out,
                            out_rms=float(o.pow(2).mean().sqrt())))
        if t == steps:
            break
        o = model(X)
        if mode == "true":
            lossv = L(o, y)
            grads = torch.autograd.grad(lossv, params)
        else:
            gp = torch.autograd.grad(L(o, torch.ones_like(y)), params, retain_graph=True)
            gm = torch.autograd.grad(L(o, -torch.ones_like(y)), params)
            grads = [p_pos * a + (1 - p_pos) * b for a, b in zip(gp, gm)]
        with torch.no_grad():
            for p, g in zip(params, grads):
                p -= lr * g
    return out
