"""pgal: parity / gradient-alignment research library.

Modules
-------
data       : Boolean-cube sampling and target functions (parities, mod-m, reasoning tasks)
inits      : initialization schemes (Rademacher, perturbed Rademacher, Gaussian, ...)
models     : MLPs with configurable depth / activation / per-layer initialization
losses     : correlation, hinge, squared, L1 (all mean-reduced)
alignment  : Monte-Carlo / exact-enumeration GAL and LGA estimators (autograd-based)
exact      : closed-form and Fourier-integral formulas (Delta, GAL_out, GAL_hid, q(sigma))
train      : online (noisy) SGD training loop with metric logging
stats      : statistics helpers (CIs, fits)
"""
