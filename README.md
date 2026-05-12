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
# For tests, notebooks, and development tools:
pip install "jax-nrsur7dq4-nn[dev]"
```

## Quick start

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
from jax_nrsur7dq4_nn import NRSur7dq4NNModel

# Load model (downloads weights on first run, caches in ~/.jax_nrsur7dq4_nn/)
# Returns waveform on a physical time grid in SI strain units.
model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)

# Single waveform: params = [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
params = jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2])
hp, hc = model(params)   # arrays on model.times_s grid (seconds)

# JIT-compiled
jitted = eqx.filter_jit(model)
hp, hc = jitted(params)

# Batched over 1000 parameter samples (GPU-efficient)
params_batch = jnp.ones((1000, 7)).at[:, 0].set(2.0)
hp_batch, hc_batch = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(0,)))(
    params_batch
)
```

The strain amplitude follows the gwsurrogate / LALSuite convention:
``amp = G M_total / (c² d_L) = M_total_Msun × MTSUN_SI × c / (dist_mpc × Mpc)``.

## One-shot helper and geometric-units interface

`generate_waveform` is a convenience function for one-off use (not JIT/vmap-able):

```python
from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric, generate_waveform

geo_model = NRSur7dq4NNModelGeometric()   # internal geometric units
params    = jnp.array([2.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.1])

times_s, hp, hc = generate_waveform(
    geo_model, params,
    M_total_Msun = 60.0,       # total mass [solar masses]
    dist_mpc     = 400.0,      # luminosity distance [Mpc]
    delta_t_s    = 1.0 / 4096, # sample spacing [seconds]
    f_low        = 20.0,       # start frequency [Hz]; None = full waveform
    inclination  = 0.0,
    phi_ref      = 0.0,
)
# times_s : numpy array of sample times in seconds (merger near t ≈ 0)
# hp, hc  : JAX arrays of physical strain (dimensionless SI)
```

For direct access in geometric units (time in M, dimensionless strain):

```python
import jax.numpy as jnp
from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

geo_model = NRSur7dq4NNModelGeometric()
MSUN_SEC  = 4.925491025543576e-06         # G M_sun / c^3 [seconds]
M_total   = 60.0
dt_M      = (1.0 / 4096) / (M_total * MSUN_SEC)
t_out_M   = jnp.arange(float(geo_model.t_native[0]), float(geo_model.t_native[-1]), dt_M)
hp_dim, hc_dim = geo_model(t_out_M, params)  # dimensionless strain
```

## Spins at a reference frequency

By default the spin parameters are defined at the start of the waveform.
To specify spins at a reference GW frequency (as is standard in parameter
estimation), use the reference-frequency solver:

```python
from jax_nrsur7dq4_nn import NRSur7dq4NNModel, find_input_spins_at_fref_Hz

model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)

params, info = find_input_spins_at_fref_Hz(
    model,
    q=2.0,
    chiA_at_ref=[0.4, 0.1, 0.3],
    chiB_at_ref=[0.0, 0.0, 0.2],
    f_ref_Hz=20.0,         # reference GW frequency in Hz
    M_total_Msun=60.0,     # total mass in solar masses
)
hp, hc = model(params)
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
