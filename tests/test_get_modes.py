"""Tests for the get_modes / _inertial_modes convenience API.

These lock in the two guarantees of the mode-exposure refactor:

  1. Exposing the modes did not change the waveform: the strain reconstructed
     from ``get_modes()["h_inertial"]`` (via the same Ylm projection +
     interpolation as ``__call__``) is bit-identical to ``__call__``.
  2. The exposed pieces are exactly the values used internally: ``orbphase`` /
     ``omega`` / ``chiA`` / ``chiB`` match ``get_dynamics``, and ``quat`` is the
     unit quaternion the Wigner-D rotation actually uses.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from jax_nrsur7dq4_nn.assembly import assemble_strain, normalize_quat
from jax_nrsur7dq4_nn.harmonics import ylm_vector
from jax_nrsur7dq4_nn.nn_forward import piece_mlp_forward
from jax_nrsur7dq4_nn.spline import interpolate_to_grid


def _rand_params(rng):
    q = float(rng.uniform(1.0, 4.0))
    a = rng.uniform(-0.8, 0.8, 3)
    b = rng.uniform(-0.8, 0.8, 3)
    a *= min(1.0, 0.8 / np.linalg.norm(a))
    b *= min(1.0, 0.8 / np.linalg.norm(b))
    return jnp.array([q, *a, *b])


def _reconstruct_strain(model, d, inclination, phi_ref):
    """Steps 8-9 of __call__, applied to exposed inertial modes, on the native grid."""
    ylm = ylm_vector(model.mode_list, inclination, jnp.pi / 2 - phi_ref)
    hp_nat, hc_nat = assemble_strain(d["h_inertial"], ylm)
    h_both = jnp.stack([hp_nat, hc_nat], axis=0)
    h_out = interpolate_to_grid(
        model.t_native.astype(jnp.float64),
        model.t_native,
        h_both.astype(jnp.float64),
    )
    return h_out[0].astype(jnp.float32), h_out[1].astype(jnp.float32)


def test_get_modes_shapes_and_keys(model):
    d = model.get_modes(jnp.array([2.0, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2]))
    T = model.t_native.shape[0]
    assert set(d) == {"t_native", "chiA", "chiB", "omega", "orbphase",
                      "quat", "h_coorb", "h_inertial"}
    assert d["h_inertial"].shape == (21, T)
    assert d["h_coorb"].shape == (21, T)
    assert d["quat"].shape == (4, T)
    assert d["orbphase"].shape == (T,)
    assert d["h_inertial"].dtype == jnp.complex64
    assert np.isfinite(np.asarray(d["h_inertial"]).view(np.float32)).all()


@pytest.mark.parametrize("t_ref,anchor", [(None, False), (-100.0, False), (-100.0, True)])
def test_get_modes_reconstructs_call(model, t_ref, anchor):
    rng = np.random.default_rng(0)
    for _ in range(4):
        p = _rand_params(rng)
        incl = float(rng.uniform(0, np.pi))
        phi = float(rng.uniform(0, 2 * np.pi))
        d = model.get_modes(p, t_ref=t_ref, anchor_frame_at_tref=anchor)
        hp_rec, hc_rec = _reconstruct_strain(model, d, incl, phi)
        hp_call, hc_call = model(model.t_native, p, incl, phi,
                                 t_ref=t_ref, anchor_frame_at_tref=anchor)
        assert jnp.array_equal(hp_rec, hp_call)
        assert jnp.array_equal(hc_rec, hc_call)


def test_get_modes_matches_get_dynamics(model):
    rng = np.random.default_rng(2)
    for _ in range(4):
        p = _rand_params(rng)
        d = model.get_modes(p)
        dd = model.get_dynamics(p)
        for k in ("t_native", "chiA", "chiB", "omega", "orbphase"):
            assert jnp.array_equal(d[k], dd[k]), k


def test_get_modes_quat_is_unit_and_internal(model):
    """quat is unit-norm and bit-identical to the quaternion rotate_modes uses."""
    rng = np.random.default_rng(1)
    for _ in range(4):
        p = _rand_params(rng)
        d = model.get_modes(p)
        qn = np.asarray(jnp.linalg.norm(d["quat"], axis=0))
        assert np.allclose(qn, 1.0, atol=1e-5)
        # Reproduce the raw NN quaternion and confirm exposed == normalize_quat(raw),
        # which is exactly the normalisation applied inside the Wigner-D rotation.
        pn = (
            2.0 * (p.astype(jnp.float64) - model.param_min)
            / (model.param_max - model.param_min) - 1.0
        ).astype(jnp.float32)
        raw = piece_mlp_forward(
            pn, model.quat.weights, model.quat.biases,
            model.quat.output_mean, model.quat.output_std,
            model.quat.n_channels, model.quat.n_time,
        )
        assert jnp.array_equal(d["quat"], normalize_quat(raw))


def test_physical_get_modes_delegates(model):
    from jax_nrsur7dq4_nn import NRSur7dq4NNModel
    phys = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0, geometric_model=model)
    p = _rand_params(np.random.default_rng(3))
    d = phys.get_modes(p)
    dg = model.get_modes(p)
    assert set(d) == set(dg)
    for k in d:
        assert jnp.array_equal(d[k], dg[k]), k
