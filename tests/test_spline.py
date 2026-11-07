"""Natural cubic spline: end conditions and the fixed-grid multi-channel path.

``model.__call__`` interpolates the smooth waveform pieces (the m' strain
components and the orbital phase) with :func:`interpolate_channels`, whose
second derivatives come from a precomputed operator instead of a runtime
tridiagonal solve.  These tests pin it to the generic spline and both to
SciPy's natural cubic spline (which also guards the boundary rows: the generic
solver once imposed sigma_0 = -sigma_1 instead of sigma_0 = 0).
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jax_nrsur7dq4_nn.spline import (
    _build_spline_coeffs,
    interpolate_channels,
    interpolate_to_grid,
    natural_spline_sigma_operator,
    spline_eval_weights,
)

scipy_interp = pytest.importorskip("scipy.interpolate")


def _grid(rng, n=40):
    return np.sort(np.r_[0.0, rng.uniform(0.0, 10.0, n - 2), 10.0])


def test_natural_end_conditions_match_scipy():
    rng = np.random.default_rng(0)
    x = _grid(rng)
    y = np.sin(x) + 0.1 * x ** 2
    cs = scipy_interp.CubicSpline(x, y, bc_type="natural")
    sigma = np.asarray(_build_spline_coeffs(jnp.asarray(x), jnp.asarray(y)))
    assert abs(sigma[0]) < 1e-12 and abs(sigma[-1]) < 1e-12
    np.testing.assert_allclose(sigma, cs(x, 2), atol=1e-10)
    xq = np.linspace(0.0, 10.0, 997)
    out = np.asarray(interpolate_to_grid(jnp.asarray(xq), jnp.asarray(x), jnp.asarray(y)[None]))
    np.testing.assert_allclose(out[0], cs(xq), atol=1e-10)


def test_sigma_operator_and_channels_match_generic_spline():
    rng = np.random.default_rng(1)
    x = _grid(rng, 60)
    Y = rng.normal(size=(5, x.size)).cumsum(axis=1)
    K = natural_spline_sigma_operator(x)
    for y in Y:
        sigma = np.asarray(_build_spline_coeffs(jnp.asarray(x), jnp.asarray(y)))
        np.testing.assert_allclose(K @ y, sigma, atol=1e-9)
    xq = jnp.asarray(np.linspace(-0.5, 10.5, 1500))  # incl. extrapolation at both ends
    w = spline_eval_weights(xq, jnp.asarray(x))
    got = np.asarray(interpolate_channels(jnp.asarray(Y), jnp.asarray(K), w))
    ref = np.asarray(interpolate_to_grid(xq, jnp.asarray(x), jnp.asarray(Y)))
    np.testing.assert_allclose(got, ref, atol=1e-9)


def test_interpolate_channels_exact_on_nodes_and_vmappable():
    rng = np.random.default_rng(2)
    x = jnp.asarray(_grid(rng, 30))
    K = jnp.asarray(natural_spline_sigma_operator(np.asarray(x)))
    Yb = jnp.asarray(rng.normal(size=(4, 3, x.size)))  # batch of 4, 3 channels each

    def f(Y):
        return interpolate_channels(Y, K, spline_eval_weights(x, x))

    out = jax.jit(jax.vmap(f))(Yb)
    np.testing.assert_allclose(np.asarray(out), np.asarray(Yb), atol=1e-12)
