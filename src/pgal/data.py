"""Data generation on the Boolean cube and target functions."""
from __future__ import annotations
import itertools
import torch


def sample_cube(n: int, d: int, gen: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """n i.i.d. uniform points of {-1,+1}^d (float32)."""
    return (torch.randint(0, 2, (n, d), generator=gen, device=device) * 2 - 1).to(torch.get_default_dtype())


def all_cube(d: int) -> torch.Tensor:
    """All 2^d points of {-1,+1}^d (rows), float32.  Only for d <= ~20."""
    if d > 22:
        raise ValueError("all_cube is exponential; d too large")
    return torch.tensor(list(itertools.product([1.0, -1.0], repeat=d)), dtype=torch.get_default_dtype())


def parity(X: torch.Tensor, S=None) -> torch.Tensor:
    """chi_S(x) = prod_{i in S} x_i ; S=None means the full parity."""
    if S is None:
        return X.prod(dim=1)
    return X[:, list(S)].prod(dim=1)


def make_target(name: str, d: int, **kw):
    """Return a callable X -> y in {-1,+1} (float) for named tasks.

    full_parity, almost_full (kw a), sparse (kw k), majority (d odd preferred),
    mod (kw m, r): +1 iff (#(-1) coordinates) = r mod m, else -1.
    """
    if name == "full_parity":
        return lambda X: parity(X)
    if name == "almost_full":
        a = kw.get("a", 1)
        return lambda X: parity(X, range(d - a))
    if name == "sparse":
        k = kw.get("k", 3)
        return lambda X: parity(X, range(k))
    if name == "majority":
        return lambda X: torch.where(X.sum(1) >= 0, 1.0, -1.0)
    if name == "mod":
        m, r = kw.get("m", 3), kw.get("r", 0)
        def f(X):
            k = ((1 - X) / 2).sum(1).round().long()
            return torch.where(k % m == r, 1.0, -1.0)
        return f
    if name == "random_fn":
        # a FIXED random function of the cube (lookup table), P(+1) = p; the 'no structure' control
        p, s = kw.get("p", 0.5), kw.get("seed", 12345)
        g = torch.Generator().manual_seed(s)
        table = torch.where(torch.rand(1 << d, generator=g) < p, 1.0, -1.0)
        w = 2 ** torch.arange(d)

        def f(X):
            idx = (((X < 0).long()) * w).sum(1)
            return table[idx].to(X.dtype)
        return f
    from .tasks import REGISTRY
    if name in REGISTRY:
        dd, f = REGISTRY[name]()
        if dd != d:
            raise ValueError(f"task {name} has input dimension {dd}, got d={d}")
        return f
    raise ValueError(name)
