"""The precomputed spline factor must reproduce the lineax tridiagonal solve."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from jax_nrsur7dq4_nn.spline import (
    SplineFactor,
    _apply_spline_factor,
    _build_spline_coeffs,
    interpolate_to_grid,
)

PARAMS = jnp.array([2.0, 0.2, -0.3, 0.1, 0.4, 0.0, -0.2])


@pytest.fixture(scope="module")
def series(model):
    """One oscillatory and one monotone series on the native grid."""
    d = model.get_modes(PARAMS)
    return {
        "sine": jnp.sin(model.t_native / 137.0),
        "orbphase": d["orbphase"].astype(model.t_native.dtype),
        "h_plus": jnp.real(d["h_inertial"][2]).astype(model.t_native.dtype),
    }


def test_factor_matches_lineax(model, series):
    factor = SplineFactor.from_grid(np.asarray(model.t_native))
    for name, y in series.items():
        a = _apply_spline_factor(factor, y)
        b = _build_spline_coeffs(model.t_native, y)
        scale = float(jnp.max(jnp.abs(b)))
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-12 * scale, name


def test_factor_batches_channels(model, series):
    factor = SplineFactor.from_grid(np.asarray(model.t_native))
    stacked = jnp.stack([series["sine"], series["h_plus"]])
    batched = _apply_spline_factor(factor, stacked)
    for i, y in enumerate((series["sine"], series["h_plus"])):
        one = _apply_spline_factor(factor, y)
        # Same arithmetic, but XLA is free to pick a different reduction order
        # for the batched matmul, so compare at round-off rather than bitwise.
        scale = float(jnp.max(jnp.abs(one)))
        assert float(jnp.max(jnp.abs(batched[i] - one))) <= 1e-12 * scale


def test_interpolate_to_grid_factor_is_optional(model, series):
    """Passing the factor must not change the interpolated output."""
    t_out = jnp.linspace(
        float(model.t_native[0]), float(model.t_native[-1]), 1001,
        dtype=model.t_native.dtype,
    )
    y = jnp.stack([series["sine"], series["h_plus"]])
    without = interpolate_to_grid(t_out, model.t_native, y)
    with_factor = interpolate_to_grid(
        t_out, model.t_native, y, SplineFactor.from_grid(np.asarray(model.t_native))
    )
    scale = float(jnp.max(jnp.abs(without)))
    assert float(jnp.max(jnp.abs(without - with_factor))) <= 1e-12 * scale


def test_factor_dtype_is_explicit(model):
    """from_grid honours an explicit dtype and never returns subnormals."""
    f32 = SplineFactor.from_grid(np.asarray(model.t_native), dtype=jnp.float32)
    assert f32.a_inv.dtype == jnp.float32 and f32.h.dtype == jnp.float32
    a = np.asarray(f32.a_inv)
    assert not np.any((a != 0) & (np.abs(a) < np.finfo(np.float32).tiny))


def test_model_carries_factor_for_t_native(model):
    n = model.t_native.shape[0]
    assert model.spline_factor.h.shape == (n - 1,)
    assert model.spline_factor.a_inv.shape == (n, n)
    # Built from the float64 HDF5 grid, so it agrees with the model's own grid.
    np.testing.assert_allclose(
        np.asarray(model.spline_factor.h),
        np.diff(np.asarray(model.t_native, dtype=np.float64)),
        rtol=1e-6,
    )
