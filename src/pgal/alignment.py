"""Gradient alignment (GAL) and label-gradient alignment (LGA) estimators.

For a fixed parameter vector theta we compute
    D(theta) = Gamma_f(theta) - Gamma_r(theta),
    Gamma_f = E_x grad L(NN(x), f(x)),
    Gamma_r = E_x E_y grad L(NN(x), y),  y ~ Rad(1/2)  [paper, eq. (113)]
              (optionally y ~ +-1 with P(y=+1)=p, a marginal-matched baseline).
GAL_f = E_theta ||D(theta)||^2.  This module returns per-draw values; averaging over
initialization draws is done by the caller (see `gal_over_inits`).

If X is the whole cube, D is exact.  For sampled X the plug-in ||D_hat||^2 is biased
upward by tr Cov/N; we therefore provide the split-half estimator <D_1, D_2>, which is
unbiased for ||D||^2 given theta (it can be negative).
"""
from __future__ import annotations
import torch
from .losses import LOSSES


def _grad_vec(model, loss):
    params = [p for p in model.parameters() if p.requires_grad]
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, gs)]


def gal_vector(model, X, y, loss="corr", p_pos=0.5):
    """Return list (per parameter tensor) of D(theta) = Gamma_f - Gamma_r on sample X."""
    L = LOSSES[loss]
    out = model(X)
    gf = _grad_vec(model, L(out, y))
    out = model(X)
    gp = _grad_vec(model, L(out, torch.ones_like(y)))
    out = model(X)
    gm = _grad_vec(model, L(out, -torch.ones_like(y)))
    return [a - (p_pos * b + (1 - p_pos) * c) for a, b, c in zip(gf, gp, gm)]


def _group_by_layer(model, vecs):
    """Sum of squares grouped by Linear layer: returns dict L1..Lk -> float."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    res = {}
    for n, v in zip(names, vecs):
        layer = "L" + str(int(n.split(".")[1]) + 1)
        res[layer] = res.get(layer, 0.0) + float((v ** 2).sum())
    return res


def gal_exact(model, X, y, loss="corr", p_pos=0.5, by_layer=False):
    """||D(theta)||^2 with X the full cube (exact over x)."""
    v = gal_vector(model, X, y, loss, p_pos)
    tot = float(sum((a ** 2).sum() for a in v))
    return (tot, _group_by_layer(model, v)) if by_layer else tot


def gal_split(model, X1, y1, X2, y2, loss="corr", p_pos=0.5, by_layer=False):
    """Unbiased (given theta) split-half estimate <D_1, D_2> of ||D(theta)||^2."""
    v1 = gal_vector(model, X1, y1, loss, p_pos)
    v2 = gal_vector(model, X2, y2, loss, p_pos)
    tot = float(sum((a * b).sum() for a, b in zip(v1, v2)))
    if not by_layer:
        return tot
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    res = {}
    for n, a, b in zip(names, v1, v2):
        layer = "L" + str(int(n.split(".")[1]) + 1)
        res[layer] = res.get(layer, 0.0) + float((a * b).sum())
    return tot, res


def ntk_gram(model, X):
    """Empirical NTK Gram matrix K_ij = <grad NN(x_i), grad NN(x_j)> (small N only)."""
    params = [p for p in model.parameters() if p.requires_grad]
    rows = []
    for i in range(X.shape[0]):
        out = model(X[i:i + 1]).sum()
        g = torch.autograd.grad(out, params)
        rows.append(torch.cat([t.reshape(-1) for t in g]))
    J = torch.stack(rows)
    return J @ J.T


def lga(model, X, y):
    """Return dict with
    'lga_raw'   = y^T K y / N^2           (= ||E_x y grad NN||^2 = GAL_corr given theta)
    'kta'       = y^T K y / (||K||_F ||y||^2)                 (kernel-target alignment)
    'kta_c'     = centered KTA  (Cortes et al. 2012)          ("LGA" in the sense of [MNK+22]-style
                                                                 normalized alignment; see theory/gal_vs_lga.md)
    """
    K = ntk_gram(model, X).double()
    y = y.double()
    N = len(y)
    raw = float(y @ K @ y) / N ** 2
    kta = float(y @ K @ y) / (float(torch.linalg.norm(K)) * float(y @ y))
    H = torch.eye(N, dtype=K.dtype) - 1.0 / N
    Kc = H @ K @ H
    yc = y - y.mean()
    kta_c = float(yc @ Kc @ yc) / (float(torch.linalg.norm(Kc)) * float(yc @ yc) + 1e-300)
    return {"lga_raw": raw, "kta": kta, "kta_c": kta_c}
