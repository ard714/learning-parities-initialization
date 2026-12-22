# Learning high-degree parities: experiments

This repository has the code for the seven experiments in my report on three questions left open by
Abbe, Cornacchia, Hązła and Kougang-Yombi, *Learning high-degree parities: the crucial role of the
initialization* (ICLR 2025, [arXiv:2412.04910](https://arxiv.org/abs/2412.04910)):

1. How much Gaussian noise can be added to ±1 (Rademacher) first-layer weights before learning fails?
2. Does the paper's negative result also hold for the hinge loss?
3. Does it hold for deeper networks?

The target is always the full parity of `d` input bits.

## Which script runs which experiment

Run every command from this folder (see Setup).

| Experiment | What it does | Command (`python experiments/...`) | CPU time |
|---|---|---|---|
| 1 | Exact output-layer GAL as the noise grows; critical noise level | `e01_exact_gal.py`, then `e08_threshold_fit.py` | under 1 h each |
| 2 | Accuracy when only the output layer is trained (one exact step; SGD) | `e02b_exact_onestep.py`, `e02_e03_e04_training.py e02` | hours |
| 3 | Both layers trained, hinge loss, SGD (2 layers; longer runs; the paper's 4-layer Figure 1) | `e02_e03_e04_training.py e03`, `... e03b`, `... e04` | about 1 day each |
| 4 | Training on random labels (hinge and squared loss) | `e05_hinge.py a` | hours |
| 5 | Training on the parity with three losses (full batch, `d` = 10 to 14) | `e05_hinge.py b` | about 1 day |
| 6 | Exact GAL at depth 2, 3 and 4 | `e06_depth.py a` | hours |
| 7 | Training deeper networks; best output layer on frozen features | `e06_depth.py b`, `e12_frozen_capacity.py` | hours |

`e05_hinge.py` with no argument also tries a part `c`, which I never ran, so always name the parts.
`e02b_exact_onestep.py` and `e08_threshold_fit.py` take an optional number of worker processes (default 2 and 3).

## Setup

```bash
python -m pip install -r requirements.txt   # CPU-only PyTorch is enough
export PYTHONPATH=src                       # PowerShell: $env:PYTHONPATH="src"
python experiments/e01_exact_gal.py
```

## What is where

- `src/pgal/`: the shared code (inputs and targets, initializations, networks, losses, exact gradient
  alignment, training loop, a small runner that runs a grid of settings in parallel).
- `experiments/`: one script per experiment, as in the table above.
- `results/`: created by the scripts. `results/raw/` gets one JSON file per training run with its full
  settings and history; `results/processed/` and `results/tables/` get the combined CSV files.
  Training runs that already have a JSON file are skipped, so an interrupted script can be restarted.

## Seeds

For a training run with seed `s`, the initialization uses seed `s`, the stream of training inputs
`10000 + s`, and the test set `20000 + s`. Every JSON file stores its seed and settings.

All results were produced on one laptop CPU (Windows 11, Python 3.13) with the versions in `requirements.txt`.
