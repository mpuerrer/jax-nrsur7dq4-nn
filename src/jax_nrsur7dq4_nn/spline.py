"""
JAX cubic spline interpolation.

Adapted from JaxNRSur (https://github.com/kazewong/JaxNRSur, MIT licence).
Original author: Kaze Wong.  Modified to remove equinox dependency and
add multi-channel batch support.

Used here only for output interpolation: mapping from the 230-point native
NRSur7dq4 time grid to a user-requested uniform grid.  Not used for ODE
integration (the NN model has no ODE step).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float


@jax.jit
def _build_spline_coeffs(
    x: Float[Array, " N"],
    y: Float[Array, " N"],
) -> Float[Array, " N"]:
    """Compute natural cubic spline coefficients for y = f(x).

    Returns the second-derivative (sigma) vector of length N used in the
    standard cubic spline evaluation formula.  Natural boundary conditions
    (sigma[0] = sigma[-1] = 0) are imposed.

    Follows https://en.wikiversity.org/wiki/Cubic_Spline_Interpolation.
    """
    N = x.shape[0]
    diff = jnp.diff(x)                         # (N-1,)
    h0 = diff[:-1]                             # (N-2,)
    h1 = diff[1:]                              # (N-2,)

    # Second divided differences for the RHS
    d0 = (y[1:-1] - y[:-2]) / h0
    d1 = (y[2:]   - y[1:-1]) / h1
    rhs_mid = 6.0 * (d1 - d0) / (h0 + h1)    # (N-2,)
    rhs = jnp.concatenate([jnp.zeros(1), rhs_mid, jnp.zeros(1)])

    # Tridiagonal system: diag=2 for interior, 1 at boundaries
    diag      = jnp.concatenate([jnp.ones(1), 2.0 * jnp.ones(N - 2), jnp.ones(1)])
    lower_w   = diff[:-1] / (diff[:-1] + diff[1:])   # (N-2,)
    upper_w   = diff[1:]  / (diff[:-1] + diff[1:])   # (N-2,)
    lower_diag = jnp.concatenate([lower_w, jnp.ones(1)])
    upper_diag = jnp.concatenate([jnp.ones(1), upper_w])

    operator = lx.TridiagonalLinearOperator(diag, lower_diag, upper_diag)
    return lx.linear_solve(operator, rhs).value


def _eval_spline(
    x_query: Float[Array, " M"],
    x_grid: Float[Array, " N"],
    y_grid: Float[Array, " N"],
    coeffs: Float[Array, " N"],
) -> Float[Array, " M"]:
    """Evaluate a precomputed cubic spline at x_query points."""
    diff = jnp.diff(x_grid)                   # (N-1,)
    # Clip to valid interval indices
    idx = jnp.clip(jnp.digitize(x_query, x_grid), 1, x_grid.shape[0] - 1)
    h   = diff[idx - 1]
    xl  = x_grid[idx - 1]
    xr  = x_grid[idx]
    yl  = y_grid[idx - 1]
    yr  = y_grid[idx]
    cl  = coeffs[idx - 1]
    cr  = coeffs[idx]
    dx_l = xr - x_query
    dx_r = x_query - xl
    return (
        cl * dx_l ** 3 / (6.0 * h)
        + cr * dx_r ** 3 / (6.0 * h)
        + (yl - cl * h ** 2 / 6.0) * dx_l / h
        + (yr - cr * h ** 2 / 6.0) * dx_r / h
    )


def interpolate_to_grid(
    t_out: Float[Array, " M"],
    t_native: Float[Array, " N"],
    y_native: Float[Array, "... N"],
) -> Float[Array, "... M"]:
    """Interpolate one or more time series from the native grid to t_out.

    Parameters
    ----------
    t_out    : (M,) target time points (must lie within t_native range).
    t_native : (N,) source time grid (sorted, non-uniform OK).
    y_native : (..., N) one or more time series on the native grid.

    Returns
    -------
    (..., M) interpolated values.
    """
    # Flatten leading dims, interpolate each channel, restore shape
    shape = y_native.shape
    y_flat = y_native.reshape(-1, shape[-1])   # (K, N)

    def _interp_one(y: Float[Array, " N"]) -> Float[Array, " M"]:
        c = _build_spline_coeffs(t_native, y)
        return _eval_spline(t_out, t_native, y, c)

    y_out = jax.vmap(_interp_one)(y_flat)      # (K, M)
    return y_out.reshape(shape[:-1] + (t_out.shape[0],))
