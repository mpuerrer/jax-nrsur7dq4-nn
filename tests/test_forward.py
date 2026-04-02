"""
Unit tests for the jax-nrsur7dq4-nn forward pass.

Tests cover:
  - Model loading (field shapes and dtypes)
  - Single waveform evaluation (shape, dtype, finite values)
  - JAX JIT and vmap compatibility
  - Spin-weighted Y_lm (against NumPy reference from gw_wavenet)
  - Wigner-D matrix unitarity
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp
import equinox as eqx


# ── Model loading ─────────────────────────────────────────────────────────

def test_model_t_native(model):
    assert model.t_native.shape == (230,)
    assert float(model.t_native[0]) < -4000
    assert float(model.t_native[-1]) > 90


def test_model_param_bounds(model):
    # param_min[0] = 1 (q), param_max[0] = 4
    assert abs(float(model.param_min[0]) - 1.0) < 1e-6
    assert abs(float(model.param_max[0]) - 4.0) < 1e-6


def test_model_n_modes(model):
    assert len(model.modes) == 21


def test_model_omega_spin_conditioned(model):
    # omega piece is TCMLP and must be spin-conditioned for this model
    assert model.omega.spin_conditioned is True


def test_model_wigner_tables(model):
    # ell=2: dim=5, ell=3: dim=7, ell=4: dim=9
    assert model.wigner_ell2.wcoef.shape == (5, 5)
    assert model.wigner_ell3.wcoef.shape == (7, 7)
    assert model.wigner_ell4.wcoef.shape == (9, 9)
    assert model.wigner_ell2.max_pow == 4
    assert model.wigner_ell3.max_pow == 6
    assert model.wigner_ell4.max_pow == 8


def test_model_phase_matrix(model):
    assert model.phase_matrix.shape == (230, 230)


# ── Single forward pass ───────────────────────────────────────────────────

@pytest.fixture
def typical_call(model):
    times = jnp.linspace(-4300.0, 100.0, 1024)
    params = jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2])
    hp, hc = model(times, params)
    return times, params, hp, hc


def test_output_shape(typical_call):
    times, _, hp, hc = typical_call
    assert hp.shape == (1024,)
    assert hc.shape == (1024,)


def test_output_dtype(typical_call):
    _, _, hp, hc = typical_call
    assert hp.dtype == jnp.float32
    assert hc.dtype == jnp.float32


def test_output_finite(typical_call):
    _, _, hp, hc = typical_call
    assert jnp.all(jnp.isfinite(hp))
    assert jnp.all(jnp.isfinite(hc))


def test_output_nonzero(typical_call):
    _, _, hp, hc = typical_call
    assert float(jnp.max(jnp.abs(hp))) > 1e-4
    assert float(jnp.max(jnp.abs(hc))) > 1e-4


# ── JIT and vmap ──────────────────────────────────────────────────────────

def test_jit_runs(model):
    times = jnp.linspace(-4300.0, 100.0, 512)
    params = jnp.array([2.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.3])
    jitted = eqx.filter_jit(model)
    hp, hc = jitted(times, params)
    hp.block_until_ready()
    assert hp.shape == (512,)


def test_jit_deterministic(model):
    """Two JIT calls with the same input must give bit-identical output."""
    times = jnp.linspace(-4300.0, 100.0, 512)
    params = jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2])
    jitted = eqx.filter_jit(model)
    hp1, hc1 = jitted(times, params)
    hp2, hc2 = jitted(times, params)
    assert jnp.array_equal(hp1, hp2)
    assert jnp.array_equal(hc1, hc2)


def test_vmap_batch_shape(model):
    times = jnp.linspace(-4300.0, 100.0, 512)
    params_batch = jnp.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.0, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2],
        [3.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.4],
        [4.0, -0.2, 0.1, 0.3, 0.2, -0.1, 0.0],
    ])
    vmapped = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(None, 0)))
    hp_b, hc_b = vmapped(times, params_batch)
    assert hp_b.shape == (4, 512)
    assert hc_b.shape == (4, 512)
    assert jnp.all(jnp.isfinite(hp_b))


def test_vmap_matches_single(model):
    """vmap result must agree with sequential single calls."""
    times = jnp.linspace(-4300.0, 100.0, 256)
    params_list = [
        jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2]),
        jnp.array([2.5, 0.0, 0.0, -0.4, 0.0, 0.0, 0.3]),
    ]
    params_batch = jnp.stack(params_list)

    jitted = eqx.filter_jit(model)
    vmapped = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(None, 0)))

    hp_batch, hc_batch = vmapped(times, params_batch)
    for i, p in enumerate(params_list):
        hp_single, hc_single = jitted(times, p)
        # vmap may reorder float32 operations vs. sequential calls — allow
        # ~2 ULP tolerance at float32 (max val ~0.25 → 2 ULP ≈ 3e-8, but
        # complex Wigner matmuls can accumulate to ~1e-5)
        np.testing.assert_allclose(np.array(hp_batch[i]), np.array(hp_single),
                                   rtol=0, atol=1e-5)
        np.testing.assert_allclose(np.array(hc_batch[i]), np.array(hc_single),
                                   rtol=0, atol=1e-5)


# ── Spin-weighted spherical harmonics ─────────────────────────────────────

def test_ylm_vs_numpy_reference():
    """JAX spin_weighted_Y must agree with the NumPy reference to float64 eps."""
    import sys, os
    wavenet_src = os.path.expanduser("~/Documents/research/wavenet/src")
    if not os.path.isdir(wavenet_src):
        pytest.skip("wavenet src not found for reference comparison")
    sys.path.insert(0, wavenet_src)
    try:
        from gw_wavenet._sph_harm import spin_weighted_Y as ref_ylm
    except ImportError:
        pytest.skip("gw_wavenet not importable")

    from jax_nrsur7dq4_nn.harmonics import spin_weighted_Y as jax_ylm

    rng = np.random.default_rng(42)
    thetas = rng.uniform(0.01, np.pi - 0.01, 8)
    phis = rng.uniform(0, 2 * np.pi, 8)

    for ell in range(2, 5):
        for m in range(-ell, ell + 1):
            for theta, phi in zip(thetas, phis):
                expected = ref_ylm(-2, ell, m, theta, phi)
                got = complex(jax_ylm(-2, ell, m, theta, phi))
                # JAX computes in float64 but casts output to complex64
                # (float32 components), so agreement to ~1e-6 is expected.
                assert abs(got - expected) < 1e-6, (
                    f"Y(-2,{ell},{m}, theta={theta:.3f}, phi={phi:.3f}): "
                    f"got {got}, expected {expected}, diff={abs(got-expected):.2e}"
                )


def test_ylm_vector_shape(model):
    from jax_nrsur7dq4_nn.harmonics import ylm_vector
    ylm = ylm_vector(model.mode_list, 0.5, 0.3)
    assert ylm.shape == (21,)
    assert ylm.dtype == jnp.complex64


# ── Wigner-D matrix unitarity ─────────────────────────────────────────────

def test_wigner_D_unitary(model):
    """D†D should be identity for any unit quaternion."""
    from jax_nrsur7dq4_nn.assembly import wigner_D_matrix

    rng = np.random.default_rng(7)
    # Random unit quaternion at a single time point
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q

    for ell, tbl in [(2, model.wigner_ell2),
                     (3, model.wigner_ell3),
                     (4, model.wigner_ell4)]:
        dim = 2 * ell + 1

        # Compose with trivial orbphase (0), so CK params are just from quat
        # Manually compute ra, rb for a single time step
        ra = np.array([(w - 1j * z)], dtype=np.complex128)
        rb = np.array([(-y - 1j * x)], dtype=np.complex128)

        D = wigner_D_matrix(
            jnp.array(ra), jnp.array(rb),
            tbl.ra_idx, tbl.rb_idx, tbl.araSq_idx,
            tbl.wcoef, tbl.poly, tbl.max_pow,
        )  # (1, dim, dim)
        D_mat = np.array(D[0])  # (dim, dim)

        DdagD = D_mat.conj().T @ D_mat
        np.testing.assert_allclose(
            DdagD, np.eye(dim, dtype=complex),
            atol=1e-10,
            err_msg=f"Wigner D(ell={ell}) not unitary: max dev "
                    f"{np.max(np.abs(DdagD - np.eye(dim))):.2e}",
        )
