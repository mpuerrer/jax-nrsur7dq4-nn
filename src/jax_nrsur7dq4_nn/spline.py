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

from typing import NamedTuple

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from jax_nrsur7dq4_nn.precision import real_dtype


class SplineFactor(NamedTuple):
    """Grid-only precomputation for the cubic-spline coefficient solve.

    The spline system ``A @ sigma = rhs(x, y)`` has a matrix ``A`` that depends
    on the abscissa *x* alone -- never on *y* -- so for a model with a fixed
    time grid it can be inverted once, at load time, in NumPy float64.
    Evaluating a spline is then one dense matvec instead of a tridiagonal
    linear solve.

    Why bother, given that LAPACK's ``dgtsv`` on a 230-point tridiagonal is
    already fast?  Two reasons, neither of them CPU speed (measured: the full
    forward pass is unchanged):

    * Portability.  ``lx.linear_solve`` lowers to a ``lapack_dgtsv_ffi``
      custom call *plus two Python host callbacks* (lineax's non-finite-input
      guard and its result check) that run on every forward pass.  An
      accelerator backend has to round-trip to the host for those, and
      jax-mps rejects them outright (``EmitPythonCallback not supported``).
      With the factor, the whole jitted ``__call__`` lowers to plain
      StableHLO.
    * float32 accuracy.  ``h`` is differenced once in float64 here instead of
      by ``jnp.diff`` of a float32 grid whose times are O(4300) while its
      spacings are O(2) -- which alone costs 7.9e-6 relative in ``h``, 66x
      float32 eps, and dominates the float32 spline error.

    Why a dense inverse rather than a stored LU or a Thomas sweep: ``N = 230``,
    so ``A^-1`` is 207 KiB at float32 and the matvec is 2*230**2 = 106 kFLOP
    per channel -- 0.02% of the model's ~1.14 GFLOP forward pass -- in
    exchange for a single fully-parallel ``dot_general`` with no sequential
    recurrence.  ``phase_matrix`` is the direct precedent: a (230, 230)
    grid-only dense operator already on the hot path.

    Fields
    ------
    h     : (N-1,) grid spacings ``diff(x)``, differenced in float64.
    a_inv : (N, N) inverse of the spline second-derivative matrix.
    """

    h: Array
    a_inv: Array

    @classmethod
    def from_grid(cls, x, dtype=None) -> SplineFactor:
        """Build the factor for grid *x* in NumPy float64, then cast to *dtype*.

        *x* should be the highest-precision copy of the grid available (e.g.
        the raw float64 array from the HDF5), independent of whether JAX x64
        is enabled.  *dtype* defaults to :func:`~jax_nrsur7dq4_nn.precision.
        real_dtype`.
        """
        x64 = np.asarray(x, dtype=np.float64)
        n = x64.shape[0]
        h64 = np.diff(x64)
        h0, h1 = h64[:-1], h64[1:]

        # The same matrix _build_spline_coeffs hands to lineax, built densely.
        a = np.zeros((n, n), dtype=np.float64)
        a[0, 0] = a[0, 1] = 1.0
        a[n - 1, n - 1] = a[n - 1, n - 2] = 1.0
        i = np.arange(1, n - 1)
        a[i, i - 1] = h0 / (h0 + h1)
        a[i, i] = 2.0
        a[i, i + 1] = h1 / (h0 + h1)

        # A is irreducible and diagonally dominant (interior rows: 2 against
        # mu + lambda == 1 exactly; the two boundary rows hold with equality),
        # hence nonsingular.  On the 230-point native grid cond_2(A) = 5.27 and
        # |A^-1|_inf = 2.37, so an error in the RHS is amplified by at most
        # ~2.4 -- there is no cancellation to worry about in the matvec.
        a_inv = np.linalg.solve(a, np.eye(n, dtype=np.float64))

        if dtype is None:
            dtype = real_dtype()
        # The far corners of A^-1 decay to ~1e-131 (off-diagonal decay ~0.267
        # per step), below float32's smallest normal.  Flush them so a float32
        # factor holds exact zeros rather than subnormals, whose handling is
        # backend-dependent.  A no-op at float64.
        a_inv[np.abs(a_inv) < np.finfo(dtype).tiny] = 0.0
        return cls(h=jnp.asarray(h64, dtype=dtype),
                   a_inv=jnp.asarray(a_inv, dtype=dtype))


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

    Generic path, for an abscissa that varies from call to call (``fref``
    splines t(omega), whose grid depends on the parameters).  When the
    abscissa is fixed -- the model's native time grid -- prefer
    :func:`_apply_spline_factor` with a :class:`SplineFactor`, which is
    numerically equivalent and lowers without a ``custom_call``.
    """
    N = x.shape[0]
    diff = jnp.diff(x)                         # (N-1,)
    h0 = diff[:-1]                             # (N-2,)
    h1 = diff[1:]                              # (N-2,)

    # Second divided differences for the RHS
    d0 = (y[1:-1] - y[:-2]) / h0
    d1 = (y[2:]   - y[1:-1]) / h1
    rhs_mid = 6.0 * (d1 - d0) / (h0 + h1)    # (N-2,)
    # Build the system in the dtype of the DATA.  Bare jnp.zeros(1)/jnp.ones(1)
    # take the default float dtype, which would promote the whole tridiagonal
    # system to float64 whenever jax_enable_x64 is on -- silently making this
    # function's working precision a property of a global flag rather than of
    # its arguments.
    dt = jnp.result_type(x, y)
    zero = jnp.zeros(1, dtype=dt)
    one = jnp.ones(1, dtype=dt)
    rhs = jnp.concatenate([zero, rhs_mid.astype(dt), zero])

    # Tridiagonal system: diag=2 for interior, 1 at boundaries
    diag      = jnp.concatenate([one, jnp.full(N - 2, 2.0, dtype=dt), one])
    lower_w   = diff[:-1] / (diff[:-1] + diff[1:])   # (N-2,)
    upper_w   = diff[1:]  / (diff[:-1] + diff[1:])   # (N-2,)
    lower_diag = jnp.concatenate([lower_w.astype(dt), one])
    upper_diag = jnp.concatenate([one, upper_w.astype(dt)])

    operator = lx.TridiagonalLinearOperator(diag, lower_diag, upper_diag)
    return lx.linear_solve(operator, rhs).value


def _spline_rhs(
    h: Float[Array, " N-1"],
    y: Float[Array, "... N"],
) -> Float[Array, "... N"]:
    """Right-hand side of the spline system, for spacings ``h = diff(x)``.

    Algebraically identical to the ``rhs`` built inside
    :func:`_build_spline_coeffs`, and evaluated in the same order, so for an
    equal *h* the float64 result is bit-for-bit the same.  Kept in the
    divided-difference form ``6*(d1-d0)/(h0+h1)`` rather than pre-contracted
    into per-point weights on purpose: the two-stage form cancels against
    ``y'`` rather than ``y``, which for a monotone series like orbphase
    (hundreds of radians) is ~400x less cancellation at float32.
    """
    h0, h1 = h[:-1], h[1:]
    d0 = (y[..., 1:-1] - y[..., :-2]) / h0
    d1 = (y[..., 2:] - y[..., 1:-1]) / h1
    rhs_mid = 6.0 * (d1 - d0) / (h0 + h1)
    zero = jnp.zeros(y.shape[:-1] + (1,), rhs_mid.dtype)
    return jnp.concatenate([zero, rhs_mid, zero], axis=-1)


def _apply_spline_factor(
    factor: SplineFactor,
    y: Float[Array, "... N"],
) -> Float[Array, "... N"]:
    """Spline coefficients for *y* on the grid *factor* was built from.

    Fast-path equivalent of ``_build_spline_coeffs(x, y)``: one dense matvec
    against the precomputed ``A^-1`` in place of the tridiagonal solve.
    Batches over any leading axes of *y*, so several channels are a single
    ``(K, N) @ (N, N)`` matmul.
    """
    return _spline_rhs(factor.h, y) @ factor.a_inv.T


def _eval_spline(
    x_query: Float[Array, " M"],
    x_grid: Float[Array, " N"],
    y_grid: Float[Array, " N"],
    coeffs: Float[Array, " N"],
    h_grid: Float[Array, " N-1"] | None = None,
) -> Float[Array, " M"]:
    """Evaluate a precomputed cubic spline at x_query points.

    *h_grid* optionally supplies precomputed ``diff(x_grid)``; see
    :meth:`SplineFactor.from_grid` for why a float64-differenced *h* is more
    accurate than ``jnp.diff`` of a float32 grid.
    """
    diff = jnp.diff(x_grid) if h_grid is None else h_grid   # (N-1,)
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
    factor: SplineFactor | None = None,
) -> Float[Array, "... M"]:
    """Interpolate one or more time series from the native grid to t_out.

    Parameters
    ----------
    t_out    : (M,) target time points (must lie within t_native range).
    t_native : (N,) source time grid (sorted, non-uniform OK).
    y_native : (..., N) one or more time series on the native grid.
    factor   : optional :class:`SplineFactor` precomputed for *t_native*.
               When given, the per-channel tridiagonal solve is replaced by a
               single matvec against the precomputed inverse.  It is the
               caller's responsibility that the factor was built from
               *t_native*; nothing checks it (a value check is impossible
               under jit).

    Returns
    -------
    (..., M) interpolated values.
    """
    # Flatten leading dims, interpolate each channel, restore shape
    shape = y_native.shape
    y_flat = y_native.reshape(-1, shape[-1])   # (K, N)

    if factor is None:
        c_flat = jax.vmap(lambda y: _build_spline_coeffs(t_native, y))(y_flat)
        h = None
    else:
        # All K channels in one matmul; no per-channel linear solve.
        c_flat = _apply_spline_factor(factor, y_flat)
        h = factor.h

    y_out = jax.vmap(
        lambda y, c: _eval_spline(t_out, t_native, y, c, h_grid=h)
    )(y_flat, c_flat)                          # (K, M)
    return y_out.reshape(shape[:-1] + (t_out.shape[0],))
