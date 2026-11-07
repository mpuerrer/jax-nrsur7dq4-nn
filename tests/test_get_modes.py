"""Tests for the get_modes / _inertial_modes convenience API.

These lock in the guarantees of the mode-exposure API:

  1. ``get_modes`` and ``__call__`` describe the same waveform: on the native
     nodes the strain projected from ``get_modes()["h_inertial"]`` equals
     ``__call__``, and on a fine grid ``__call__`` equals rotating the
     interpolated smooth pieces (``h_coorb``, ``quat``, ``orbphase``) there --
     the brute-force form of the m' assembly ``__call__`` uses.
  2. The exposed pieces are exactly the values used internally: ``orbphase`` /
     ``omega`` / ``chiA`` / ``chiB`` match ``get_dynamics``, and ``quat`` is the
     unit quaternion the Wigner-D rotation actually uses.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from jax_nrsur7dq4_nn.assembly import assemble_strain, normalize_quat, rotate_modes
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


def _node_strain(model, d, inclination, phi_ref):
    """Strain projected from the exposed inertial modes on the native nodes."""
    ylm = ylm_vector(model.mode_list, inclination, jnp.pi / 2 - phi_ref)
    return assemble_strain(d["h_inertial"], ylm)


def _fine_grid_rotation(model, p, t_ref, anchor, t_out, inclination, phi_ref):
    """Brute-force reference: spline the smooth pieces to t_out, rotate there."""
    # _pieces carries the float64 orbital phase __call__ uses (get_modes rounds
    # it to float32); the other pieces equal get_modes'.
    pc = model._pieces(p, t_ref=t_ref, anchor_frame_at_tref=anchor)
    t_nat = model.t_native
    t64 = jnp.asarray(t_out, jnp.float64)
    interp = lambda y: interpolate_to_grid(t64, t_nat, y.astype(jnp.float64))  # noqa: E731
    h_c = pc["h_coorb"]
    h_cf = (interp(h_c.real) + 1j * interp(h_c.imag)).astype(jnp.complex64)
    q_f = interp(normalize_quat(pc["quat_raw"]))
    ph_f = interp(pc["orbphase64"][None, :])[0]
    h_in = rotate_modes(h_cf, q_f, ph_f, model.wigner_ell2, model.wigner_ell3, model.wigner_ell4)
    ylm = ylm_vector(model.mode_list, inclination, jnp.pi / 2 - phi_ref)
    return assemble_strain(h_in, ylm)


def _rel_err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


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
def test_get_modes_reconstructs_call_on_nodes(model, t_ref, anchor):
    """On the native nodes the splines are exact, so __call__ equals the strain
    projected from h_inertial.  The tolerance covers get_modes' float32 orbital
    phase (round-off ~1e-5 rad at phi ~ 300 rad) and its complex64 rotation."""
    rng = np.random.default_rng(0)
    for _ in range(4):
        p = _rand_params(rng)
        incl = float(rng.uniform(0, np.pi))
        phi = float(rng.uniform(0, 2 * np.pi))
        d = model.get_modes(p, t_ref=t_ref, anchor_frame_at_tref=anchor)
        hp_rec, hc_rec = _node_strain(model, d, incl, phi)
        hp_call, hc_call = model(model.t_native, p, incl, phi,
                                 t_ref=t_ref, anchor_frame_at_tref=anchor)
        assert _rel_err(hp_call, hp_rec) < 1e-4
        assert _rel_err(hc_call, hc_rec) < 1e-4


@pytest.mark.parametrize("t_ref,anchor", [(None, False), (-100.0, True)])
def test_call_matches_fine_grid_rotation(model, t_ref, anchor):
    """Off the nodes, the m' assembly in __call__ agrees with rotating the
    interpolated smooth pieces on the fine grid.

    Both interpolate smooth functions, but different ones (a spline of
    Y D(q) h_coorb versus D of a spline of q), so they agree to interpolation
    error rather than round-off: ~1e-6 of the peak amplitude in the inspiral,
    up to ~1e-3 in the ringdown (fast frame rotation, 2 M node spacing), and a
    mismatch of 1e-10 to 1e-8 -- far below the network's own error.  Splining
    the strain itself instead gives errors of several per cent near merger.
    """
    t_out = np.linspace(-4299.0, 99.0, 6001)
    inspiral = t_out < -200.0
    rng = np.random.default_rng(3)
    for _ in range(3):
        p = _rand_params(rng)
        incl = float(rng.uniform(0, np.pi))
        phi = float(rng.uniform(0, 2 * np.pi))
        hp_ref, hc_ref = _fine_grid_rotation(model, p, t_ref, anchor, t_out, incl, phi)
        hp_call, hc_call = model(jnp.asarray(t_out), p, incl, phi,
                                 t_ref=t_ref, anchor_frame_at_tref=anchor)
        a = np.asarray(hp_call, np.float64) - 1j * np.asarray(hc_call, np.float64)
        b = np.asarray(hp_ref, np.float64) - 1j * np.asarray(hc_ref, np.float64)
        peak = np.max(np.abs(b))
        mismatch = 1.0 - abs(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
        assert mismatch < 1e-7
        assert np.max(np.abs(a - b)[inspiral]) < 1e-4 * peak
        assert np.max(np.abs(a - b)) < 5e-3 * peak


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
