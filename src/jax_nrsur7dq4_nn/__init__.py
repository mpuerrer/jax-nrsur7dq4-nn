"""
jax-nrsur7dq4-nn: JAX neural-network surrogate for NRSur7dq4.

Public API
----------
NRSur7dq4NNModel
    Top-level waveform model.  Load once, call repeatedly with jit/vmap.

Example
-------
>>> from jax_nrsur7dq4_nn import NRSur7dq4NNModel
>>> import jax.numpy as jnp
>>> model = NRSur7dq4NNModel()
>>> hp, hc = model(jnp.linspace(-4300., 100., 4096),
...               jnp.array([1.5, 0.1, 0., 0.3, -0.1, 0., 0.2]))
"""

from jax_nrsur7dq4_nn.fref import (
    find_input_spins_at_fref,
    find_input_spins_at_fref_Hz,
    find_input_spins_at_tref,
)
from jax_nrsur7dq4_nn.model import NRSur7dq4NNModel

__all__ = [
    "NRSur7dq4NNModel",
    "find_input_spins_at_fref",
    "find_input_spins_at_fref_Hz",
    "find_input_spins_at_tref",
]
__version__ = "0.1.0"
