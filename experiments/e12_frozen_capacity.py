"""Experiment 7, control 2: how well can the best output layer on the frozen starting features fit
the full parity? This explains why training only the output layer (d = 32, 256 neurons, depth 3) stays at
chance even from Rademacher weights, while training all layers reaches 0.93.

The network is drawn as in Experiment 7 (biases, standard scaling). Its last hidden layer is computed on
60k random inputs (d = 32) or on all inputs (d = 14), the least-squares output layer (ridge 1e-6, relative)
is fitted to the parity, and the sign accuracy is measured on 20k new inputs (d = 32). In the least-squares
sense no trained output layer can do better. Widths 256 and 2048; depth 2 and 3; first layer Rademacher,
sigma = 1/sqrt(d) or Gaussian.
Output: results/tables/C2_frozen_capacity.csv
"""
import itertools, math, os
import pandas as pd, torch
from pgal.runner import ROOT
from pgal.models import MLP
from pgal.data import all_cube, parity

torch.set_default_dtype(torch.float64)
FIRST = {"rad": {"scheme": "prad", "sigma": 0.0}, "prad_c1": None, "gauss": {"scheme": "gauss"}}
rows = []
for d in [14, 32]:
    for (L, n), fn, seed in itertools.product([(2, 256), (3, 256), (2, 2048)], FIRST, range(3)):
        ini = FIRST[fn] or {"scheme": "prad", "sigma": 1 / math.sqrt(d)}
        g = torch.Generator().manual_seed(seed)
        m = MLP(d, [n] * (L - 1), init=[ini] + [{"scheme": "gauss"}] * (L - 1), bias=True, gen=g)
        if d == 14:
            X = all_cube(d); Xtr, Xte = X, X          # whole cube: fitting capacity on the population
        else:
            Xtr = torch.randint(0, 2, (60000, d), generator=g).double() * 2 - 1
            Xte = torch.randint(0, 2, (20000, d), generator=g).double() * 2 - 1
        with torch.no_grad():
            F = lambda X: torch.cat([m.features(X)[-1], torch.ones(len(X), 1)], 1)
            Ftr, Fte = F(Xtr), F(Xte)
            ytr, yte = parity(Xtr), parity(Xte)
            A = Ftr.T @ Ftr; lam = 1e-6 * A.diagonal().mean()
            beta = torch.linalg.solve(A + lam * torch.eye(len(A)), Ftr.T @ ytr)
            acc_tr = (torch.sign(Ftr @ beta) == ytr).double().mean().item()
            acc_te = (torch.sign(Fte @ beta) == yte).double().mean().item()
            rank = torch.linalg.matrix_rank(Ftr).item()
        rows.append(dict(d=d, depth=L, width=n, first=fn, seed=seed, n_train=len(Xtr), rank=rank,
                         acc_train=acc_tr, acc_test=acc_te))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "tables", "C2_frozen_capacity.csv"), index=False)
print(df.groupby(["d", "depth", "width", "first"])[["rank", "acc_train", "acc_test"]].mean().round(3).to_string())
