# jax-nrsur7dq4-nn

JAX neural-network surrogate for the NRSur7dq4 precessing binary black hole waveform model.

This package provides a fast, GPU-accelerated waveform model that emulates
[NRSur7dq4](https://arxiv.org/abs/1905.09300) using trained neural networks.
It is designed for use with GPU-accelerated samplers such as
[Jim](https://github.com/kazewong/jim), but also runs efficiently on CPU.

## Features

- Full precessing waveform: orbital phase, quaternion frame, co-orbital modes (ℓ=2..4)
- `jax.jit` + `jax.vmap` compatible — batch 1000s of waveforms in a single GPU kernel
- Differentiable: gradients w.r.t. parameters via `jax.grad`
- ~5× faster than the original NRSur7dq4 per waveform on CPU; much faster batched on GPU

## Installation

```bash
pip install jax-nrsur7dq4-nn
# For GPU support:
pip install "jax-nrsur7dq4-nn[gpu]"
```

## Quick start

```python
import jax.numpy as jnp
import equinox as eqx
from jax_nrsur7dq4_nn import NRSur7dq4NNModel

# Load model (downloads weights on first run, caches in ~/.jax_nrsur7dq4_nn/)
model = NRSur7dq4NNModel()

# Single waveform: params = [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
params = jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2])
times  = jnp.linspace(-4300., 100., 4096)
hp, hc = model(times, params)

# JIT-compiled
jitted = eqx.filter_jit(model)
hp, hc = jitted(times, params)

# Batched over 1000 parameter samples (GPU-efficient)
params_batch = jnp.ones((1000, 7)).at[:, 0].set(2.0)
hp_batch, hc_batch = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(None, 0)))(
    times, params_batch
)
```

## Spins at a reference frequency

By default the spin parameters are defined at the start of the waveform.
To specify spins at a reference GW frequency (as is standard in parameter
estimation), use the reference-frequency solver:

```python
from jax_nrsur7dq4_nn import find_input_spins_at_fref_Hz

params, info = find_input_spins_at_fref_Hz(
    model,
    q=2.0,
    chiA_at_ref=[0.4, 0.1, 0.3],
    chiB_at_ref=[0.0, 0.0, 0.2],
    f_ref_Hz=20.0,         # reference GW frequency in Hz
    M_total_Msun=60.0,     # total mass in solar masses
)
hp, hc = model(times, params)
```

This solves for the model input spins such that the predicted spin
trajectories match the requested values at `f_ref`. Uses Newton's
method with JAX-computed Jacobians; typically converges in a few
iterations. Also available: `find_input_spins_at_fref` (geometric
units) and `find_input_spins_at_tref` (reference time).

## Parameter space

| Parameter | Range |
|-----------|-------|
| mass ratio q = m1/m2 | [1, 4] |
| χ_A (spin on larger BH) | each component ∈ [-0.8, 0.8] |
| χ_B (spin on smaller BH) | each component ∈ [-0.8, 0.8] |

## Citation

If you use this package, please cite [paper TBD] and the original NRSur7dq4 model:

```bibtex
@article{Varma:2019csw,
  author = {Varma, Vijay and others},
  title  = {Surrogate models for precessing binary black hole simulations
             with unequal masses},
  ...
}
```

## Acknowledgements

The cubic spline interpolation module is adapted from
[JaxNRSur](https://github.com/kazewong/JaxNRSur) (MIT licence).
