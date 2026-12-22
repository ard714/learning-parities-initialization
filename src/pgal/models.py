"""Fully connected networks with per-layer initialization control."""
from __future__ import annotations
import torch
from torch import nn
from .inits import sample_init

ACTS = {
    "relu": nn.ReLU,
    "crelu": lambda: nn.Hardtanh(0.0, 1.0),     # clipped ReLU min(max(x,0),1)
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "abs": None,                                  # handled below
}


class Abs(nn.Module):
    def forward(self, x):
        return x.abs()


class MLP(nn.Module):
    """x -> L1 -> act -> ... -> Lk (linear output, scalar).

    widths: list of hidden widths, e.g. [512] (2-layer) or [512,512,64] (paper's 4-layer).
    init:   either a dict(scheme=..., sigma=..., s=...) applied to all layers, or a list
            of such dicts (one per Linear layer, including the output layer).
    out_init: optional dict overriding the output layer (e.g. {'scheme':'zeros'} or
            {'scheme':'gauss','scale':...}).
    bias:   whether Linear layers have biases (bias init uses the same scheme, fan_in of layer).
    normalize: 1/sqrt(fan_in) normalisation (paper App. E) vs unit-lattice weights.
    """

    def __init__(self, d, widths, act="relu", init=None, out_init=None, bias=True,
                 normalize=True, gen=None):
        super().__init__()
        dims = [d] + list(widths) + [1]
        self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=bias)
                                      for i in range(len(dims) - 1)])
        self.act = Abs() if act == "abs" else ACTS[act]()
        init = init or {"scheme": "gauss"}
        inits = init if isinstance(init, list) else [init] * len(self.linears)
        if out_init is not None:
            inits = list(inits[:-1]) + [out_init]
        with torch.no_grad():
            for lin, spec in zip(self.linears, inits):
                spec = dict(spec)
                scale = spec.pop("scale", 1.0)
                fan_in = lin.weight.shape[1]
                lin.weight.copy_(scale * sample_init(lin.weight.shape, fan_in=fan_in,
                                                     normalize=normalize, gen=gen, **spec))
                if lin.bias is not None:
                    lin.bias.copy_(scale * sample_init(lin.bias.shape, fan_in=fan_in,
                                                       normalize=normalize, gen=gen, **spec))

    def features(self, x):
        """List of post-activation hidden representations."""
        feats = []
        h = x
        for lin in self.linears[:-1]:
            h = self.act(lin(h))
            feats.append(h)
        return feats

    def forward(self, x):
        h = x
        for lin in self.linears[:-1]:
            h = self.act(lin(h))
        return self.linears[-1](h).squeeze(-1)

    def layer_params(self):
        """[(name, [params])] grouped by layer index."""
        return [(f"L{i+1}", [p for p in lin.parameters()]) for i, lin in enumerate(self.linears)]
