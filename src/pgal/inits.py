"""Initialization schemes.

All schemes return a tensor of the requested shape.  With ``normalize=True`` the
entries are divided so that Var(entry) = 1/fan_in (the convention of App. E.1 of
the paper); otherwise the *unit-lattice* convention is used (Rademacher part = +-1),
which is the natural scale for the theory (ReLU is 1-homogeneous).

scheme names
------------
rad            : Rademacher
prad           : Rademacher + N(0, sigma^2)          (sigma-perturbed Rademacher)
gauss          : N(0, 1)
rad_unif       : Rademacher + Unif[-sqrt(3) sigma, sqrt(3) sigma]
sparse_rad     : Ber(1-s) * Rademacher                (param s)
disc12         : Unif{-2,-1,1,2}
odd13          : Unif{-3,-1,1,3}
zeros          : all zeros
"""
from __future__ import annotations
import math
import torch


def _var(scheme: str, sigma: float, s: float) -> float:
    return {
        "rad": 1.0,
        "prad": 1.0 + sigma ** 2,
        "gauss": 1.0,
        "rad_unif": 1.0 + sigma ** 2,
        "sparse_rad": 1.0 - s,
        "disc12": 2.5,
        "odd13": 5.0,
        "zeros": 1.0,
    }[scheme]


def sample_init(shape, scheme: str, sigma: float = 0.0, s: float = 0.0, fan_in: int | None = None,
                normalize: bool = True, gen: torch.Generator | None = None) -> torch.Tensor:
    shape = tuple(shape)
    if scheme == "zeros":
        return torch.zeros(shape)
    rad = torch.randint(0, 2, shape, generator=gen).to(torch.get_default_dtype()) * 2 - 1
    if scheme == "rad":
        w = rad
    elif scheme == "prad":
        w = rad + sigma * torch.randn(shape, generator=gen)
    elif scheme == "gauss":
        w = torch.randn(shape, generator=gen)
    elif scheme == "rad_unif":
        b = math.sqrt(3.0) * sigma
        w = rad + (torch.rand(shape, generator=gen) * 2 - 1) * b
    elif scheme == "sparse_rad":
        keep = (torch.rand(shape, generator=gen) >= s).to(torch.get_default_dtype())
        w = rad * keep
    elif scheme == "disc12":
        vals = torch.tensor([-2.0, -1.0, 1.0, 2.0])
        w = vals[torch.randint(0, 4, shape, generator=gen)]
    elif scheme == "odd13":
        vals = torch.tensor([-3.0, -1.0, 1.0, 3.0])
        w = vals[torch.randint(0, 4, shape, generator=gen)]
    else:
        raise ValueError(scheme)
    if normalize:
        if fan_in is None:
            raise ValueError("fan_in required when normalize=True")
        w = w / math.sqrt(fan_in * _var(scheme, sigma, s))
    return w
