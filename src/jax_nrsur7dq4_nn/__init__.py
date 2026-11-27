"""
jax-nrsur7dq4-nn: JAX neural-network surrogate for NRSur7dq4.

Public API (core)
-----------------
NRSur7dq4NNModel
    Primary user-facing model.  Returns physical strain on a fixed physical
    time grid.  Fully jit- and vmap-compatible.
NRSur7dq4NNModelGeometric
    Low-level model in geometric units (time in M, dimensionless strain).
    Use when you need direct control over the time array.
generate_waveform
    One-shot convenience function returning (times_s, hp, hc) in physical
    SI units, with optional f_low truncation.
find_input_spins_at_fref / _at_fref_Hz / _at_tref
    Reference-frequency / reference-time spin solvers (pure JAX/Newton).
forward_remap_t0_to_fref_batch
    Batched spins-at-t[0] -> spins-at-f_ref remap using the NN trajectory.

The core imports with only the base dependencies (jax, equinox, h5py, lineax,
jaxtyping).  The bilby-based parameter-estimation application — including the
likelihood, waveform sources, and the gwsurrogate ODE-exact spin helpers
(``find_input_spins_gwsur``, ``forward_remap_t0_to_fref_gwsur_batch``) — lives
in the :mod:`jax_nrsur7dq4_nn.pe` subpackage and requires the ``[pe]`` extra.

Example
-------
>>> from jax_nrsur7dq4_nn import NRSur7dq4NNModel
>>> import jax.numpy as jnp
>>> model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)
>>> params = jnp.array([1.5, 0.1, 0., 0.3, -0.1, 0., 0.2])
>>> hp, hc = model(params)
"""

from jax_nrsur7dq4_nn.forward_remap import forward_remap_t0_to_fref_batch
from jax_nrsur7dq4_nn.fref import (
    find_input_spins_at_fref,
    find_input_spins_at_fref_Hz,
    find_input_spins_at_tref,
)
from jax_nrsur7dq4_nn.model import (
    NRSur7dq4NNModel,
    NRSur7dq4NNModelGeometric,
    generate_waveform,
)

__all__ = [
    "NRSur7dq4NNModel",
    "NRSur7dq4NNModelGeometric",
    "generate_waveform",
    "find_input_spins_at_fref",
    "find_input_spins_at_fref_Hz",
    "find_input_spins_at_tref",
    "forward_remap_t0_to_fref_batch",
]
__version__ = "0.2.0"
