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

from typing import Any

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


# ── Stacked PieceMLP bank ───────────────────────────────────────────────────

def stacked_piece_mlp_forward(
    params_norm: Float[Array, "7"],
    weights: list[Array],
    biases: list[Array],
    output_mean: Float[Array, "M C T"],
    output_std: Float[Array, "M C T"],
    n_channels: int,
    n_time: int,
    compute_dtype: Any = None,
) -> Float[Array, "M C T"]:
    """Forward pass for a *bank* of identically-shaped PieceMLP pieces.

    Mathematically identical to calling :func:`piece_mlp_forward` once per
    piece, but every layer is a single batched matmul over a leading model
    axis ``M`` instead of ``M`` separate tall-skinny GEMMs.  This is the JAX
    analogue of the PyTorch "model bank": stacking same-architecture pieces
    raises GPU occupancy (see ``docs/gpu_batch_roofline_analysis.md``).

    All pieces share the single ``params_norm`` input.

    Parameters
    ----------
    params_norm : (7,) normalised parameters in [-1, 1], broadcast to all M pieces.
    weights     : list of (M, out, in) float32 arrays, length n_hidden+1.
    biases      : list of (M, out)     float32 arrays.
    output_mean : (M, n_channels, n_time) de-standardisation mean.
    output_std  : (M, n_channels, n_time) de-standardisation std.
    compute_dtype : matmul operand dtype, or None (default) to keep float32
        operands (the GEMMs then run at whatever ``jax_default_matmul_precision``
        selects — TF32 tensor cores on Ampere/Ada by default).  Pass
        ``jnp.bfloat16`` to cast operands to bf16 and engage the bf16 tensor
        cores: ~1.2–1.7× faster on the mode banks but injects ~1e-2 relative
        error, so it is opt-in and only appropriate for terminal-output pieces
        (the co-orbital modes), never for pieces that feed the phase chain.
        Bias add, GELU, and de-standardisation always run in float32.

    Returns
    -------
    (M, n_channels, n_time) float32 de-standardised output, in bank order.
    """
    M = weights[0].shape[0]

    def matmul(W, h):
        # h[m,o] = sum_i W[m,o,i] h[m,i]   (per-model GEMM, batched over M)
        if compute_dtype is not None:
            return jnp.einsum(
                "moi,mi->mo", W.astype(compute_dtype), h.astype(compute_dtype)
            ).astype(jnp.float32)
        return jnp.einsum("moi,mi->mo", W, h)

    # Broadcast the shared input to every model: (7,) → (M, 7)
    h = jnp.broadcast_to(params_norm[None, :], (M, params_norm.shape[0]))
    for W, b in zip(weights[:-1], biases[:-1]):
        h = gelu(matmul(W, h) + b)
    h = matmul(weights[-1], h) + biases[-1]
    # De-standardise per model: (M, C*T)
    h = h * output_std.reshape(M, -1) + output_mean.reshape(M, -1)
    return h.reshape(M, n_channels, n_time)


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
    compute_dtype: Any = None,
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
    compute_dtype      : matmul operand dtype, or None (default) to keep float32
        operands (TF32 tensor cores via ``jax_default_matmul_precision``).  Pass
        ``jnp.bfloat16`` to run the linear layers on bf16 tensor cores.  Unlike
        the co-orbital modes, the omega output is *integrated* into orbital
        phase and drives the Wigner-D ``e^{-imφ}`` factors, so reduced precision
        here can accumulate a coherent phase bias — use with care and check the
        waveform mismatch.  Bias add, GELU, the residual skip, and
        de-standardisation always run in float32.

    Returns
    -------
    (n_channels, T) float32 de-standardised output.
    """
    T = n_time

    def linear(x, W, b):
        # x @ W.T + b, optionally with reduced-precision operands.
        if compute_dtype is not None:
            y = (x.astype(compute_dtype) @ W.T.astype(compute_dtype)).astype(jnp.float32)
        else:
            y = x @ W.T
        return y + b

    # Expand params across time: (7,) → (T, 7)
    params_exp = jnp.broadcast_to(params_norm[None, :], (T, params_norm.shape[0]))

    if spin_traj is not None:
        # (6, T) → (T, 6)
        spin_exp = spin_traj.T
        x = jnp.concatenate([params_exp, spin_exp, pe_cache], axis=-1)  # (T, D)
    else:
        x = jnp.concatenate([params_exp, pe_cache], axis=-1)            # (T, D)

    # Input projection (no activation before first layer)
    x = linear(x, weights[0], biases[0])

    # Residual blocks: x = x + L2(GELU(L1(GELU(x))))
    for i in range(n_residual_blocks):
        la_w, la_b = weights[1 + 2 * i], biases[1 + 2 * i]
        lb_w, lb_b = weights[2 + 2 * i], biases[2 + 2 * i]
        h = linear(gelu(x), la_w, la_b)
        h = linear(gelu(h), lb_w, lb_b)
        x = x + h

    # Plain pre-activation layers
    offset = 1 + 2 * n_residual_blocks
    for i in range(n_leftover_layers):
        x = linear(gelu(x), weights[offset + i], biases[offset + i])

    # Output projection: GELU → Linear
    x = linear(gelu(x), weights[-1], biases[-1])

    # (T, C) → (C, T), then de-standardise
    x = x.T
    return x * output_std + output_mean
