"""
Regression test for the identity-rotor NaN.

An exactly-identity rotor ``q = (1, 0, 0, 0)`` with ``orbphase = 0`` yields
Cayley-Klein parameters ``ra = 1``, ``rb = 0``.  At the identity rotor the
rotation is a no-op, so the Wigner-D matrix must be the identity and
``rotate_modes`` must return its input unchanged.  That is the physics these
tests protect.

Two distinct bugs have broken it.  Both came from the same source: the raw
Boyle formula uses *negative* powers of ``rb``, paired with compensating
``|rb|^2`` factors that vanish at the same rate.

* ``rb = 0`` exactly gave ``1/0`` (a complex NaN), and ``nan * 0`` destroyed
  the whole rotation (30 / 63 / 108 NaNs for ell = 2 / 3 / 4).  That was
  patched by defining ``rb^-k := 0`` at ``rb = 0``.
* The patch could not fire for ``rb`` merely *tiny*: at the |rb| ~ 2e-9 a
  near-aligned-spin binary actually produces, ``rb^-8 ~ 1e69`` overflows
  float32 while the compensating factor ``~5e-139`` underflows it, and
  ``inf * 0`` is NaN again.  ``wigner_D_matrix`` now evaluates the formula in
  a rearranged, non-negative-exponent form in which neither factor exists, so
  there is nothing left to cancel and nothing left to guard.

The near-identity rotor is not an exotic edge case: ``_shift_quat_to_tref``
manufactures one on purpose (it anchors ``q(t_ref) = identity``), and an
aligned-spin binary is within 2e-9 of one for its whole inspiral.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jax_nrsur7dq4_nn.assembly import (
    _cayley_klein,
    _nonneg_power_stack,
    rotate_modes,
    wigner_D_matrix,
)


def _identity_quat(T: int) -> jnp.ndarray:
    return jnp.zeros((4, T)).at[0].set(1.0)


def test_power_stack_zero_is_finite():
    """Powers of an exactly-zero Cayley-Klein parameter are finite, not NaN.

    Replaces an earlier version of this test that asserted the *negative*
    power rows of ``_power_stack`` were exactly zero at z = 0.  Those rows no
    longer exist: the Wigner-D formula is evaluated with non-negative
    exponents only, so there is no ``1/z`` to guard.  What the old test was
    really protecting -- identity rotor gives a finite identity matrix -- is
    asserted directly by ``test_wigner_D_identity_rotor`` below, and now holds
    by construction rather than by a ``jnp.where`` that a merely-tiny z could
    slip past.
    """
    stack = np.asarray(_nonneg_power_stack(jnp.zeros(1, dtype=jnp.complex64), 4))
    assert np.isfinite(stack).all()
    # k = 0 is 1 (empty product), k = 1..4 are 0^k = 0.
    assert stack[0] == 1.0
    np.testing.assert_array_equal(stack[1:].ravel(), np.zeros(4))


def test_cayley_klein_identity():
    ra, rb = _cayley_klein(_identity_quat(3), jnp.zeros(3))
    np.testing.assert_allclose(np.asarray(ra), 1.0)
    np.testing.assert_allclose(np.asarray(rb), 0.0)


def test_wigner_D_identity_rotor(model):
    """Wigner-D of the identity rotor is finite and equals the identity."""
    ra, rb = _cayley_klein(_identity_quat(1), jnp.zeros(1))
    for ell, tbl in (
        (2, model.wigner_ell2),
        (3, model.wigner_ell3),
        (4, model.wigner_ell4),
    ):
        D = np.asarray(
            wigner_D_matrix(
                ra, rb,
                tbl.ra_idx, tbl.ra_conj_idx, tbl.rb_idx, tbl.rb_conj_idx,
                tbl.wcoef, tbl.poly, tbl.max_pow,
            )
        )[0]
        assert np.isfinite(D).all(), f"ell={ell}: Wigner-D has non-finite entries"
        np.testing.assert_allclose(
            D, np.eye(2 * ell + 1, dtype=D.dtype), atol=1e-6,
            err_msg=f"ell={ell}: identity rotor did not give the identity matrix",
        )


def test_rotate_modes_identity_is_noop(model):
    """Rotating co-orbital modes by the identity rotor returns them unchanged."""
    T = 5
    rng = np.random.default_rng(0)
    h_coorb = jnp.asarray(
        rng.normal(size=(21, T)) + 1j * rng.normal(size=(21, T)),
        dtype=jnp.complex64,
    )
    h_rot = rotate_modes(
        h_coorb, _identity_quat(T), jnp.zeros(T),
        model.wigner_ell2, model.wigner_ell3, model.wigner_ell4,
    )
    h_rot = np.asarray(h_rot)
    assert np.isfinite(h_rot).all()
    np.testing.assert_allclose(h_rot, np.asarray(h_coorb), atol=1e-6)


def test_rotate_modes_identity_grad_is_finite(model):
    """Gradient through the identity-rotor rotation is finite (grad-safe fix)."""
    T = 3
    h_coorb = jnp.ones((21, T), dtype=jnp.complex64)

    def loss(quat):
        h_rot = rotate_modes(
            h_coorb, quat, jnp.zeros(T),
            model.wigner_ell2, model.wigner_ell3, model.wigner_ell4,
        )
        return jnp.sum(jnp.abs(h_rot) ** 2)

    g = np.asarray(jax.grad(loss)(_identity_quat(T)))
    assert np.isfinite(g).all()
