"""Structured synthetic tasks for Direction D.  Inputs x in {-1,+1}^d, bits b = (1-x)/2.
Each factory returns (d, f) with f: X -> {-1,+1} (float tensor), and optionally a
`canon` function mapping each input to a symmetry-class id (for structure-preserving baselines).

Arithmetic (two k-bit operands a = b[:k], b = b[k:2k], little-endian):
  add_bit(k, j)   : j-th bit of a+b                 (j=k: carry-out, a comparison-like threshold)
  mul_bit(k, j)   : j-th bit of a*b
  add_mod3(k)     : (a+b) % 3 == 0
Graphs (undirected, V nodes, d = V(V-1)/2 edge bits):
  connected(V), path01(V), triangle(V), edge_parity(V) (= full parity of the edge bits)
Logic / syllogisms (directed "all X_i are X_j" relations among m categories, d = m(m-1) bits):
  syllogism(m): does "all X_0 are X_{m-1}" follow by transitivity (directed reachability 0 -> m-1)?
"""
from __future__ import annotations
import itertools
import torch


def _bits(X):
    return ((1 - X) / 2).round().long()


def _pm(cond):
    return torch.where(cond, 1.0, -1.0).to(torch.get_default_dtype())


def _int(B):
    w = (2 ** torch.arange(B.shape[1])).to(B.device)
    return (B * w).sum(1)


def add_bit(k, j):
    def f(X):
        B = _bits(X); a, b = _int(B[:, :k]), _int(B[:, k:2 * k])
        return _pm(((a + b) >> j) & 1 == 1)
    return 2 * k, f


def mul_bit(k, j):
    def f(X):
        B = _bits(X); a, b = _int(B[:, :k]), _int(B[:, k:2 * k])
        return _pm(((a * b) >> j) & 1 == 1)
    return 2 * k, f


def add_mod3(k):
    def f(X):
        B = _bits(X); a, b = _int(B[:, :k]), _int(B[:, k:2 * k])
        return _pm((a + b) % 3 == 0)
    return 2 * k, f


def _undirected_adj(X, V):
    B = _bits(X).to(torch.get_default_dtype())
    A = torch.zeros(X.shape[0], V, V, dtype=B.dtype)
    idx = list(itertools.combinations(range(V), 2))
    for e, (i, j) in enumerate(idx):
        A[:, i, j] = B[:, e]; A[:, j, i] = B[:, e]
    return A


def _reach(A):
    V = A.shape[1]
    R = torch.eye(V, dtype=A.dtype).expand_as(A) + A
    P = R.clone()
    for _ in range(V):
        P = (P @ R).clamp(max=1.0)
    return P


def connected(V):
    def f(X):
        return _pm((_reach(_undirected_adj(X, V)) > 0).all(dim=2).all(dim=1))
    return V * (V - 1) // 2, f


def path01(V):
    def f(X):
        return _pm(_reach(_undirected_adj(X, V))[:, 0, 1] > 0)
    return V * (V - 1) // 2, f


def triangle(V):
    def f(X):
        A = _undirected_adj(X, V)
        return _pm(torch.einsum("nii->n", A @ A @ A) > 0)
    return V * (V - 1) // 2, f


def edge_parity(V):
    return V * (V - 1) // 2, (lambda X: X.prod(1))


def syllogism(m):
    pairs = [(i, j) for i in range(m) for j in range(m) if i != j]
    def f(X):
        B = _bits(X).to(torch.get_default_dtype())
        A = torch.zeros(X.shape[0], m, m, dtype=B.dtype)
        for e, (i, j) in enumerate(pairs):
            A[:, i, j] = B[:, e]
        return _pm(_reach(A)[:, 0, m - 1] > 0)
    return m * (m - 1), f


def graph_canon(V):
    """Isomorphism-class id for every graph on V nodes (brute force over V! permutations)."""
    idx = list(itertools.combinations(range(V), 2))
    pos = {e: t for t, e in enumerate(idx)}
    perms = []
    for p in itertools.permutations(range(V)):
        perms.append([pos[tuple(sorted((p[i], p[j])))] for (i, j) in idx])
    perms = torch.tensor(perms)                     # (V!, E)

    def canon(X):
        B = _bits(X)                                # (N, E)
        E = B.shape[1]
        w = 2 ** torch.arange(E)
        codes = torch.stack([(B[:, perms[k]] * w).sum(1) for k in range(perms.shape[0])], 1)
        return codes.min(1).values
    return canon


REGISTRY = {
    "add_carry_7": lambda: add_bit(7, 7),
    "add_bit3_7": lambda: add_bit(7, 3),
    "mul_bit6_7": lambda: mul_bit(7, 6),
    "add_mod3_7": lambda: add_mod3(7),
    "connected_6": lambda: connected(6),
    "path01_6": lambda: path01(6),
    "triangle_6": lambda: triangle(6),
    "edge_parity_6": lambda: edge_parity(6),
    "syllogism_4": lambda: syllogism(4),
}
