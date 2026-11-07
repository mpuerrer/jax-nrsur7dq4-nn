"""
JAX cubic spline interpolation.

Adapted from JaxNRSur (https://github.com/kazewong/JaxNRSur, MIT licence).
Original author: Kaze Wong.  Modified to remove equinox dependency and
add multi-channel batch support.

Two interfaces:

* :func:`interpolate_to_grid` / :func:`_build_spline_coeffs` / :func:`_eval_spline`:
  general natural cubic spline on any (possibly traced) grid, one tridiagonal
  solve per channel.  Used for point evaluations of smooth native-grid series
  (e.g. the orbital phase at ``t_ref``).
* :func:`natural_spline_sigma_operator` + :func:`spline_eval_weights` +
  :func:`interpolate_channels`: many channels on the *fixed* native grid.  The
  second derivatives come from one precomputed (N, N) operator (a matmul, no
  runtime solve -- tridiagonal solves are latency-bound on GPUs) and the
  evaluation index/weights are shared across channels.  Used for the output
  interpolation in ``NRSur7dq4NNModelGeometric.__call__``.

Only smooth series should be interpolated from the 230-point native grid (~9
nodes per orbit, spacing up to ~37 M): the strain itself gets only ~4.5 samples
per cycle for m = 2 and ~2.2 for m = 4, and a cubic spline of it is wrong by
several per cent.  Not used for ODE integration (the NN
model has no ODE step).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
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
    # Boundary rows are sigma_0 = 0 and sigma_{N-1} = 0 (natural spline): the
    # off-diagonal entries in rows 0 and N-1 must vanish.
    lower_diag = jnp.concatenate([lower_w, jnp.zeros(1)])
    upper_diag = jnp.concatenate([jnp.zeros(1), upper_w])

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


# ── Multi-channel spline on a fixed grid ──────────────────────────────────

def natural_spline_sigma_operator(x: np.ndarray) -> np.ndarray:
    """Matrix ``K`` with ``sigma = K @ y`` for the natural cubic spline on grid ``x``.

    ``sigma`` are the second derivatives at the nodes (the coefficients of
    :func:`_build_spline_coeffs`).  Computed once in float64 NumPy for a fixed,
    concrete grid; applying it is a matmul, so many channels need no solve.

    Parameters
    ----------
    x : (N,) strictly increasing node times.

    Returns
    -------
    (N, N) float64 array.
    """
    x = np.asarray(x, dtype=np.float64)
    n, h = len(x), np.diff(x)
    A = np.zeros((n, n))
    R = np.zeros((n, n))
    A[0, 0] = A[-1, -1] = 1.0                     # sigma_0 = sigma_{N-1} = 0
    i = np.arange(1, n - 1)
    A[i, i - 1], A[i, i], A[i, i + 1] = h[:-1], 2.0 * (h[:-1] + h[1:]), h[1:]
    R[i, i - 1], R[i, i], R[i, i + 1] = 6.0 / h[:-1], -6.0 / h[:-1] - 6.0 / h[1:], 6.0 / h[1:]
    return np.linalg.solve(A, R)


def spline_eval_weights(
    x_query: Float[Array, " M"],
    x_grid: Float[Array, " N"],
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Interval indices and weights for evaluating splines on ``x_grid`` at ``x_query``.

    Any cubic spline with node values ``y`` and second derivatives ``sigma``
    evaluates as ``a*y[il] + b*y[ir] + c*sigma[il] + d*sigma[ir]``; the indices
    and weights depend only on the grids, so they are shared by all channels.
    Queries outside ``x_grid`` extrapolate the end intervals' cubics, as
    :func:`_eval_spline` does.

    Returns
    -------
    il, ir : (M,) int arrays, left/right node of each query's interval.
    a, b, c, d : (M,) float64 weights.
    """
    n = x_grid.shape[0]
    ir = jnp.clip(jnp.searchsorted(x_grid, x_query, side="right"), 1, n - 1)
    il = ir - 1
    h = x_grid[ir] - x_grid[il]
    dl = x_grid[ir] - x_query
    dr = x_query - x_grid[il]
    a = dl / h
    b = dr / h
    c = (dl ** 3 / h - dl * h) / 6.0
    d = (dr ** 3 / h - dr * h) / 6.0
    return il, ir, a, b, c, d


def interpolate_channels(
    y: Float[Array, "C N"],
    sigma_operator: Float[Array, "N N"],
    weights: tuple[Array, Array, Array, Array, Array, Array],
) -> Float[Array, "C M"]:
    """Natural cubic spline of ``C`` channels from the fixed grid to the query points.

    Parameters
    ----------
    y : (C, N) channel values on the grid used to build ``sigma_operator``.
    sigma_operator : (N, N) from :func:`natural_spline_sigma_operator`.
    weights : output of :func:`spline_eval_weights` for the same grid.

    Returns
    -------
    (C, M) interpolated values; identical (up to round-off) to
    :func:`interpolate_to_grid` channel by channel.
    """
    il, ir, a, b, c, d = weights
    sigma = y @ sigma_operator.T                  # (C, N)
    return a * y[:, il] + b * y[:, ir] + c * sigma[:, il] + d * sigma[:, ir]
