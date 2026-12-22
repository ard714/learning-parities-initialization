"""Exact / semi-analytic quantities for a single neuron and the full parity.

Conventions (unit lattice): neuron weight a = r + g, r ~ Rad^d, g ~ N(0, sigma^2 I_d),
no bias, d even.  By sign symmetry we may take r = 1.
    c_out(a) = E_x[ chi(x) ReLU(a.x) ]               (output-layer gradient of the neuron)
    c_hid(a) = E_x[ chi(x) x_j 1(a.x > 0) ]          (hidden-layer gradient, coordinate j, up to v_i)
    GAL_out(sigma,d) = E_g c_out(1+g)^2 ,  GAL_hid(sigma,d) = E_g c_hid(1+g)^2 .
Fourier representation (theory/threshold.md, Thm 1):
    GAL_out = (1/4pi^2) iint M(w,w')^d / (w^2 w'^2) dw dw'
    GAL_hid = (1/4pi^2) iint M(w,w')^(d-1) N(w,w') / (w w') dw dw'
    M = (h(w-w') - h(w+w'))/2,  N = (h(w-w') + h(w+w'))/2,  h(t) = cos(t) exp(-sigma^2 t^2/2).
"""
from __future__ import annotations
import math
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize_scalar

# ----------------------------------------------------------------------------- basics

def h(t, s):
    return np.cos(t) * np.exp(-0.5 * s * s * t * t)


def eta(s: float) -> float:
    """eta(sigma) = -min_t cos(t) exp(-sigma^2 t^2/2)  (attained on the first negative lobe)."""
    if s == 0:
        return 1.0
    r = minimize_scalar(lambda t: h(t, s), bounds=(math.pi / 2, 3 * math.pi / 2), method="bounded",
                        options={"xatol": 1e-13})
    return float(-r.fun)


def tstar(s: float) -> float:
    if s == 0:
        return math.pi
    r = minimize_scalar(lambda t: h(t, s), bounds=(math.pi / 2, 3 * math.pi / 2), method="bounded",
                        options={"xatol": 1e-13})
    return float(r.x)


def q(s: float) -> float:
    """sup |M_sigma| = (1 + eta(sigma))/2."""
    return 0.5 * (1.0 + eta(s))


def eta_upper(s: float) -> float:
    """Rigorous bound eta <= exp(-pi^2 s^2 / (2 (1+s^2)))  (theory/threshold.md, Lemma 3)."""
    return math.exp(-math.pi ** 2 * s * s / (2 * (1 + s * s)))


def gal_out_upper(s: float, d: int) -> float:
    """Rigorous upper bound GAL_out <= (s^2+2)^2/pi^2 * q^(d-2)."""
    return (s * s + 2) ** 2 / math.pi ** 2 * q(s) ** (d - 2)

# ----------------------------------------------------------------------------- Delta (sigma = 0)

def delta_relu_exact(d: int, b: int = 0) -> Fraction:
    """Delta_{d,b,ReLU} = E_x[chi(x) ReLU(sum x + b)] exactly (rational), via k = #(-1)."""
    tot = Fraction(0)
    for k in range(d + 1):
        val = d - 2 * k + b
        if val > 0:
            tot += (-1) ** k * math.comb(d, k) * val
    return tot / 2 ** d


def delta_relu_lemma1(d: int, b: int) -> float:
    """Closed form of Lemma 1 (paper, eq. 37)."""
    c = math.ceil((d - b) / 2)
    def C(n, k):
        return math.comb(n, k) if 0 <= k <= n else 0
    return (-1) ** (d + c) / 2 ** d * ((d + b) * C(d - 2, c - 2) - (d - b) * C(d - 2, c - 1))


def chid_rad_exact(d: int) -> Fraction:
    """c_hid for Rademacher (r=1): E_x[chi_{[d]\\{j}}(x) 1(sum x > 0)], exactly."""
    # condition on x_j and k' = #(-1) among the other d-1 coords
    tot = Fraction(0)
    for xj in (1, -1):
        for k in range(d):
            s = (d - 1 - 2 * k) + xj
            if s > 0:
                tot += (-1) ** k * math.comb(d - 1, k)
    return tot / 2 ** d

# ----------------------------------------------------------------------------- Delta_sigma (mean)

def _gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _panels(lo, hi, width, order=8):
    n = max(1, int(math.ceil((hi - lo) / width)))
    edges = np.linspace(lo, hi, n + 1)
    x, w = _gl(order)
    a, b = edges[:-1, None], edges[1:, None]
    nodes = (0.5 * (b - a) * x[None, :] + 0.5 * (a + b)).ravel()
    wts = (0.5 * (b - a) * w[None, :]).ravel()
    return nodes, wts


def delta_sigma(s: float, d: int, W: float = 80.0) -> float:
    """|E_g c_out(1+g)| = (1/2pi) int sin(w)^d exp(-d s^2 w^2/2)/w^2 dw (d even; positive integrand)."""
    assert d % 2 == 0
    width = min(0.1, 1.0 / math.sqrt(d))
    w, wt = _panels(1e-9, W, width, 8)
    logf = d * np.log(np.abs(np.sin(w)) + 1e-300) - 0.5 * d * s * s * w * w - 2 * np.log(w)
    m = logf.max()
    val = np.sum(wt * np.exp(logf - m))
    return float(2 * val * math.exp(m) / (2 * math.pi))     # x2 for w<0

# ----------------------------------------------------------------------------- 2D integrals

def _uv_grid(d, s, V, width=None, order=8):
    if width is None:
        width = min(0.25, 1.5 / math.sqrt(d * (1 + s * s)))
    u, wu = _panels(0.0, V, width, order)
    # offset v-panels by a third of a panel so nodes never coincide with u-nodes
    v, wv = _panels(width / 3, V + width / 3, width, order)
    return u, wu, v, wv


def gal_out_fourier(s: float, d: int, V: float = 60.0, width=None, chunk=1500, return_log=False):
    """GAL_out(sigma,d) = (32/(4pi^2)) iint_{u,v>=0} M^d/(v^2-u^2)^2 du dv,
    computed as 2 * integral over {u<v} (integrand symmetric under u<->v), log-domain."""
    assert d % 2 == 0 and d >= 2
    u, wu, v, wv = _uv_grid(d, s, V, width)
    hu, hv = h(u, s), h(v, s)
    logs, vals = [], []
    for i0 in range(0, len(v), chunk):
        vv, hvv, wvv = v[i0:i0 + chunk], hv[i0:i0 + chunk], wv[i0:i0 + chunk]
        M = 0.5 * (hu[:, None] - hvv[None, :])
        den = (vv[None, :] ** 2 - u[:, None] ** 2) ** 2
        mask = u[:, None] < vv[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            lf = d * np.log(np.abs(M)) - np.log(den) + np.log(wu[:, None]) + np.log(wvv[None, :])
        lf = np.where(mask & np.isfinite(lf), lf, -np.inf)
        mx = lf.max()
        if np.isfinite(mx):
            logs.append(mx)
            vals.append(np.exp(lf - mx).sum())
    L = max(logs)
    tot = sum(vv * math.exp(ll - L) for vv, ll in zip(vals, logs))
    logres = L + math.log(tot) + math.log(2 * 32 / (4 * math.pi ** 2))
    return logres if return_log else math.exp(logres)


def gal_hid_fourier(s: float, d: int, V: float = 60.0, width=None, chunk=1500):
    """GAL_hid(sigma,d) = (16/(4pi^2)) iint_{0<=u<v} M^(d-1) N/(v^2-u^2) du dv  (signed integrand)."""
    assert d % 2 == 0 and d >= 2 and s > 0
    u, wu, v, wv = _uv_grid(d, s, V, width)
    hu, hv = h(u, s), h(v, s)
    tot = 0.0
    # scale by q^(d-1) to avoid underflow
    lq = (d - 1) * math.log(q(s))
    for i0 in range(0, len(v), chunk):
        vv, hvv, wvv = v[i0:i0 + chunk], hv[i0:i0 + chunk], wv[i0:i0 + chunk]
        M = 0.5 * (hu[:, None] - hvv[None, :])
        N = 0.5 * (hu[:, None] + hvv[None, :])
        den = vv[None, :] ** 2 - u[:, None] ** 2
        mask = u[:, None] < vv[None, :]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            lmag = (d - 1) * np.log(np.abs(M)) - lq
            f = np.sign(M) ** (d - 1) * np.exp(lmag) * N / den
        f = np.where(mask & np.isfinite(f), f, 0.0)
        tot += float((wu[:, None] * f * wvv[None, :]).sum())
    return tot * 16 / (4 * math.pi ** 2) * math.exp(lq)

# ----------------------------------------------------------------------------- asymptotics

def collapse_F(c: float, J: int = 60, K: int = 60) -> float:
    """Laplace prediction  lim_{d->inf} d * GAL_out(c/sqrt(d), d)  (heuristic, Prop. 7):
    F(c) = (64/pi^5) sum_{j>=0,k>=0} eps_k exp(-(pi^2 c^2/4)((2j+1)^2+4k^2)) / ((2j+1)^2-4k^2)^2,
    eps_0 = 1/2, eps_k = 1 (k>=1)."""
    tot = 0.0
    for j in range(J):
        for k in range(K):
            e = 0.5 if k == 0 else 1.0
            a = (2 * j + 1) ** 2
            tot += e * math.exp(-(math.pi ** 2 * c * c / 4) * (a + 4 * k * k)) / (a - 4 * k * k) ** 2
    return 64 / math.pi ** 5 * tot


def laplace_main_peak(s: float, d: int) -> float:
    """Single-peak Laplace approximation 32 q^(d+1) / (pi d sqrt(k0 k1) t*^4) (constant sigma)."""
    t = tstar(s)
    k0 = 1 + s * s
    eps = 1e-4
    k1 = (h(t + eps, s) - 2 * h(t, s) + h(t - eps, s)) / eps ** 2
    return 32 * q(s) ** (d + 1) / (math.pi * d * math.sqrt(k0 * k1) * t ** 4)


def c_out_neurons(A: np.ndarray, W: float = 40.0, chunk: int = 256) -> np.ndarray:
    """Exact c_out(a) = E_x[chi(x) ReLU(a.x)] for every row a of A (d even, no bias), via
    c = -(-1)^{d/2} (1/pi) int_0^inf prod_i sin(w a_i) / w^2 dw   (integrand even in w).
    Tail beyond W is neglected (valid when the rows are not exactly on the lattice; for the
    Rademacher lattice use delta_relu_exact).  Gauss-Legendre panels of width 0.5/sqrt(d)."""
    n, d = A.shape
    assert d % 2 == 0
    w, wt = _panels(1e-6, W, 0.5 / math.sqrt(d), 8)
    out = np.empty(n)
    for i0 in range(0, n, chunk):
        Ab = A[i0:i0 + chunk]
        P = np.ones((Ab.shape[0], len(w)))
        for j in range(d):
            P *= np.sin(np.outer(Ab[:, j], w))
        out[i0:i0 + chunk] = (P * (wt / w ** 2)[None, :]).sum(1)
    return -((-1) ** (d // 2)) * out / math.pi


def gal_out_lower(s: float, d: int) -> float:
    """Rigorous lower bound GAL_out >= Delta_sigma^2 (Jensen)."""
    return delta_sigma(s, d) ** 2
