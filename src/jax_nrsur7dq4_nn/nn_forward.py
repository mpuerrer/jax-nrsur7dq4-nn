"""
JAX forward passes for PieceMLP and TimeConditionedMLP (TCMLP).

Both functions are pure (no side effects, no Python control flow over
dynamic values) and suitable for jax.jit / jax.vmap.

Conventions
-----------
- All weight/bias arrays are float32 frozen equinox fields.
- params_norm : (7,) float32, normalised to [-1, 1].
- spin_traj   : (6, T) float32, chiA_copr(3,T) + chiB_copr(3,T) stacked.
- Output      : (n_channels, T) float32, de-standardised physical units.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


# ── Activation ───────────────────────────────────────────────────────────

def gelu(x: Array) -> Array:
    """GELU matching PyTorch F.gelu (erf-based exact formula)."""
    return x * 0.5 * (1.0 + jax.lax.erf(x / jnp.sqrt(2.0)))


# ── PieceMLP ──────────────────────────────────────────────────────────────

def piece_mlp_forward(
    params_norm: Float[Array, "7"],
    weights: list[Array],
    biases: list[Array],
    output_mean: Float[Array, "C T"],
    output_std: Float[Array, "C T"],
    n_channels: int,
    n_time: int,
) -> Float[Array, "C T"]:
    """Single-sample PieceMLP forward pass.

    Architecture: [Linear → GELU] × n_hidden, then Linear (no activation).

    Parameters
    ----------
    params_norm : (7,) normalised parameters in [-1, 1].
    weights     : list of (out, in) float32 arrays, length n_hidden+1.
    biases      : list of (out,) float32 arrays.
    output_mean : (n_channels, n_time) de-standardisation mean.
    output_std  : (n_channels, n_time) de-standardisation std.

    Returns
    -------
    (n_channels, n_time) float32 de-standardised output.
    """
    h = params_norm
    for W, b in zip(weights[:-1], biases[:-1]):
        h = gelu(h @ W.T + b)
    h = h @ weights[-1].T + biases[-1]
    h = h * output_std.reshape(-1) + output_mean.reshape(-1)
    return h.reshape(n_channels, n_time)


# ── TimeConditionedMLP ────────────────────────────────────────────────────

def tcmlp_forward(
    params_norm: Float[Array, "7"],
    spin_traj: Float[Array, "6 T"] | None,
    weights: list[Array],
    biases: list[Array],
    pe_cache: Float[Array, "T PE"],
    output_mean: Float[Array, "C T"],
    output_std: Float[Array, "C T"],
    n_channels: int,
    n_time: int,
    n_residual_blocks: int,
    n_leftover_layers: int,
) -> Float[Array, "C T"]:
    """Single-sample TCMLP forward pass.

    The time grid is pre-encoded as ``pe_cache`` (T, 1+2*n_pe_freqs),
    loaded from the HDF5 as a frozen array.

    Residual block structure (when n_residual_blocks > 0):
        layer 0               : input projection
        layers 1..2*B         : B residual pairs (pre-act: GELU→L→GELU→L + skip)
        layers 2*B+1..2*B+N   : N plain pre-activation layers
        layer -1              : output projection (GELU→Linear)

    Parameters
    ----------
    params_norm        : (7,) normalised parameters.
    spin_traj          : (6, T) spin trajectories, or None.
    pe_cache           : (T, PE_dim) precomputed positional encoding.
    n_residual_blocks  : number of residual pairs (B).
    n_leftover_layers  : plain pre-activation layers after residual blocks (N).

    Returns
    -------
    (n_channels, T) float32 de-standardised output.
    """
    T = n_time

    # Expand params across time: (7,) → (T, 7)
    params_exp = jnp.broadcast_to(params_norm[None, :], (T, params_norm.shape[0]))

    if spin_traj is not None:
        # (6, T) → (T, 6)
        spin_exp = spin_traj.T
        x = jnp.concatenate([params_exp, spin_exp, pe_cache], axis=-1)  # (T, D)
    else:
        x = jnp.concatenate([params_exp, pe_cache], axis=-1)            # (T, D)

    # Input projection (no activation before first layer)
    x = x @ weights[0].T + biases[0]

    # Residual blocks: x = x + L2(GELU(L1(GELU(x))))
    for i in range(n_residual_blocks):
        la_w, la_b = weights[1 + 2 * i], biases[1 + 2 * i]
        lb_w, lb_b = weights[2 + 2 * i], biases[2 + 2 * i]
        h = gelu(x) @ la_w.T + la_b
        h = gelu(h) @ lb_w.T + lb_b
        x = x + h

    # Plain pre-activation layers
    offset = 1 + 2 * n_residual_blocks
    for i in range(n_leftover_layers):
        x = gelu(x) @ weights[offset + i].T + biases[offset + i]

    # Output projection: GELU → Linear
    x = gelu(x) @ weights[-1].T + biases[-1]

    # (T, C) → (C, T), then de-standardise
    x = x.T
    return x * output_std + output_mean
