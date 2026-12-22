"""pgal: shared code for the parity experiments.

Modules
-------
data       : inputs on {-1,+1}^d and target functions
tasks      : other structured targets (arithmetic, graphs, syllogisms)
inits      : initialization schemes (Rademacher, perturbed Rademacher, Gaussian, ...)
models     : fully connected ReLU networks with per-layer initialization
losses     : correlation, hinge, squared, L1 (all mean-reduced)
alignment  : gradient alignment (GAL), exact over all inputs or estimated from samples
exact      : formulas and numerical integrals for one neuron (GAL_out, GAL_hid, bounds)
popgd      : full-batch gradient descent over all 2^d inputs, with exact GAL along the way
train      : SGD training loop with metric logging
runner     : runs a grid of training settings in parallel, one JSON file per run
"""
