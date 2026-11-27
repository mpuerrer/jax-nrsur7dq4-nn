"""Tests for spin-norm projection of the predicted spin trajectories.

NRSur7dq4's dynamics conserve each spin magnitude exactly, so the model
rescales the spin networks' output to the input magnitude at every node
(``project_spin_norm``, on by default). These tests lock in:

  1. ``|chiA(t)| = |chiA_in|`` and ``|chiB(t)| = |chiB_in|`` at every node, from
     both ``get_dynamics`` and ``get_modes`` (the two code paths that produce
     spins), under ``jit`` and ``vmap``.
  2. The projection changes only the norm: directions equal the raw network
     output's, and switching it off returns exactly that raw output.
  3. A zero input spin gives an exactly zero trajectory, and gradients stay
     finite there.
  4. The switch is functional: the original model is unchanged, and the
     physical-units wrapper forwards it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_nrsur7dq4_nn.nn_forward import piece_mlp_forward


def _rand_params(rng):
    q = float(rng.uniform(1.0, 4.0))
    a = rng.normal(size=3)
    b = rng.normal(size=3)
    a *= rng.uniform(0.05, 0.8) / np.linalg.norm(a)
    b *= rng.uniform(0.05, 0.8) / np.linalg.norm(b)
    return jnp.array([q, *a, *b])


def _raw_spins(model, p):
    """The spin networks' output with no projection, straight from the weights."""
    p64 = p.astype(jnp.float64)
    pn = (2.0 * (p64 - model.param_min) / (model.param_max - model.param_min) - 1.0).astype(jnp.float32)
    out = []
    for w in (model.chiA, model.chiB):
        out.append(piece_mlp_forward(pn, w.weights, w.biases, w.output_mean,
                                     w.output_std, w.n_channels, w.n_time))
    return out


def _unit(x):
    """Unit vectors along axis 0 of a (3, T) trajectory."""
    x = np.asarray(x)
    return x / np.linalg.norm(x, axis=0)


@pytest.fixture(scope="module")
def params():
    rng = np.random.default_rng(7)
    return jnp.stack([_rand_params(rng) for _ in range(6)])


def test_default_is_on(model):
    assert model.project_spin_norm is True


@pytest.mark.parametrize("method", ["get_dynamics", "get_modes"])
def test_norm_equals_input_magnitude(model, params, method):
    f = jax.jit(jax.vmap(lambda p: getattr(model, method)(p)))
    d = f(params)
    for key, sl in (("chiA", slice(1, 4)), ("chiB", slice(4, 7))):
        norm = np.linalg.norm(np.asarray(d[key], dtype=np.float64), axis=1)   # (B, T)
        target = np.linalg.norm(np.asarray(params[:, sl]), axis=1)[:, None]
        np.testing.assert_allclose(norm, np.broadcast_to(target, norm.shape), rtol=1e-6)


def test_direction_unchanged_and_off_is_raw(model, params):
    off = model.with_spin_norm_projection(False)
    for p in params:
        raw_a, raw_b = _raw_spins(model, p)
        d_on, d_off = model.get_dynamics(p), off.get_dynamics(p)
        for raw, on, o in ((raw_a, d_on["chiA"], d_off["chiA"]),
                           (raw_b, d_on["chiB"], d_off["chiB"])):
            np.testing.assert_array_equal(np.asarray(o), np.asarray(raw))
            np.testing.assert_allclose(_unit(on), _unit(raw), atol=1e-6)


def test_projection_changes_the_waveform(model, params):
    """The projected spins condition omega, so omega and the phase change."""
    off = model.with_spin_norm_projection(False)
    p = params[0]
    om_on = np.asarray(model.get_dynamics(p)["omega"])
    om_off = np.asarray(off.get_dynamics(p)["omega"])
    assert not np.array_equal(om_on, om_off)
    np.testing.assert_allclose(om_on, om_off, rtol=5e-2)


def test_switch_is_functional(model):
    off = model.with_spin_norm_projection(False)
    assert off.project_spin_norm is False
    assert model.project_spin_norm is True
    assert off.with_spin_norm_projection(True).project_spin_norm is True


def test_zero_spin_gives_zero_trajectory(model):
    p = jnp.array([2.0, 0.0, 0.0, 0.0, 0.3, -0.2, 0.4])
    d = model.get_dynamics(p)
    assert np.all(np.asarray(d["chiA"]) == 0.0)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(d["chiB"], dtype=np.float64), axis=0),
        np.linalg.norm([0.3, -0.2, 0.4]), rtol=1e-6,
    )


@pytest.mark.parametrize("p", [
    [2.0, 0.0, 0.0, 0.0, 0.3, -0.2, 0.4],     # one spin exactly zero
    [1.5, 0.1, -0.3, 0.5, 0.2, 0.2, -0.6],    # generic
])
def test_gradient_finite(model, p):
    g = jax.grad(lambda x: jnp.sum(model.get_dynamics(x)["omega"].astype(jnp.float64)))(
        jnp.asarray(p, dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(g)))


def test_physical_wrapper_forwards_switch(model):
    from jax_nrsur7dq4_nn import NRSur7dq4NNModel
    phys = NRSur7dq4NNModel(60.0, 400.0, geometric_model=model)
    off = phys.with_spin_norm_projection(False)
    assert off._inner.project_spin_norm is False
    assert phys._inner.project_spin_norm is True
