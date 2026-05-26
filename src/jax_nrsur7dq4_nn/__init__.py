"""
jax-nrsur7dq4-nn: JAX neural-network surrogate for NRSur7dq4.

Public API
----------
NRSur7dq4NNModel
    Primary user-facing model.  Returns physical strain on a fixed physical
    time grid.  Fully jit- and vmap-compatible.
NRSur7dq4NNModelGeometric
    Low-level model in geometric units (time in M, dimensionless strain).
    Use when you need direct control over the time array.
generate_waveform
    One-shot convenience function returning (times_s, hp, hc) in physical
    SI units, with optional f_low truncation.

Example
-------
>>> from jax_nrsur7dq4_nn import NRSur7dq4NNModel
>>> import jax.numpy as jnp
>>> model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)
>>> params = jnp.array([1.5, 0.1, 0., 0.3, -0.1, 0., 0.2])
>>> hp, hc = model(params)
"""

from jax_nrsur7dq4_nn.bilby_likelihood import JAXGravitationalWaveTransient
from jax_nrsur7dq4_nn.bilby_source import (
    LazyDynSur,
    build_td_grid,
    init_process_gwsurrogate,
    lal_nrsur7dq4_td_frequency_domain,
    nrsur7dq4_nn_frequency_domain,
    set_process_dyn_sur,
)
from jax_nrsur7dq4_nn.forward_remap import (
    forward_remap_t0_to_fref_batch,
    forward_remap_t0_to_fref_gwsur_batch,
)
from jax_nrsur7dq4_nn.fref import (
    find_input_spins_at_fref,
    find_input_spins_at_fref_Hz,
    find_input_spins_at_tref,
    find_input_spins_gwsur,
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
    "find_input_spins_gwsur",
    "forward_remap_t0_to_fref_batch",
    "forward_remap_t0_to_fref_gwsur_batch",
    "JAXGravitationalWaveTransient",
    "nrsur7dq4_nn_frequency_domain",
    "lal_nrsur7dq4_td_frequency_domain",
    "build_td_grid",
    "set_process_dyn_sur",
    "init_process_gwsurrogate",
    "LazyDynSur",
]
__version__ = "0.1.0"
