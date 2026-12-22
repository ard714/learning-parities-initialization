"""E12 (control for E06b 'out' runs): how well can ANY linear readout of the frozen initial features fit
the full parity?  Explains why output-layer-only training (E06b, d=32, width 256, depth 3) stays at chance
even from Rademacher init, while joint training reaches 0.93.

For the architecture of E06b (bias=True, paper normalisation) we draw the network, compute the last hidden
representation on N_train fresh uniform inputs, fit the least-squares readout (ridge 1e-6 relative) to the
parity labels, and report held-out sign accuracy.  This upper-bounds (in the L2 sense) what training the
output layer alone can reach.  Widths 256 and 2048; depth 2 and 3; first layer rad / prad c=1 / gauss.
Prediction from the one-step theory (E02b): acc ~ Phi(sqrt(n * m)) with m = O(1/d) per-neuron signal, i.e.
small for n=256, d=32.  Also d=14 (whole cube enumerated) for comparison with E07/E10.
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
