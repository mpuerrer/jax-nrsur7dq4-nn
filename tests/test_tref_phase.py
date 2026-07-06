"""
Tests for the t_ref phase convention.

Checks that passing ``t_ref`` to the model shifts ``orbphase`` so that
``orbphase(t_ref) = 0``, matching NRSur7dq4's ``dynamics_sur(t_ref=...)``
convention.  A scalar shift δ in orbphase enters the Wigner-D rotation
as ``e^{-imδ}`` per mode m — so the effect on the strain is not a global
phase rotation for a generic inclination, but it *is* a global phase for
a face-on (iota=0) configuration where only m=±2 survive.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax.numpy as jnp

from jax_nrsur7dq4_nn.fref import _omega_to_tref


# ── Shared fixtures and constants ─────────────────────────────────────────

PARAMS_PREC = jnp.array([2.0, 0.4, 0.1, 0.3, 0.0, -0.1, 0.2])
PARAMS_ALIGNED = jnp.array([1.5, 0.0, 0.0, 0.5, 0.0, 0.0, -0.3])
TIMES = jnp.linspace(-4299.0, 100.0, 4096)


# ── (1) Zero-at-tref invariant ───────────────────────────────────────────

class TestZeroAtTref:
    """Shifted orbphase evaluated at t_ref must be ≈ 0."""

    @pytest.mark.parametrize("idx", [40, 100, 150])
    def test_at_grid_point(self, model, idx):
        dyn0 = model.get_dynamics(PARAMS_PREC)
        t_ref = float(dyn0["t_native"][idx])

        dyn = model.get_dynamics(PARAMS_PREC, t_ref=t_ref)
        # Spline-interpolate the shifted orbphase at t_ref
        from jax_nrsur7dq4_nn.spline import _build_spline_coeffs, _eval_spline
        c = _build_spline_coeffs(
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64),
        )
        val = _eval_spline(
            jnp.atleast_1d(jnp.float64(t_ref)),
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64), c,
        )[0]
        assert abs(float(val)) < 1e-5, (
            f"orbphase(t_ref)={float(val):.3e}, expected ~0"
        )

    def test_between_grid_points(self, model):
        """t_ref not on a native-grid point — still zero after shift."""
        dyn0 = model.get_dynamics(PARAMS_ALIGNED)
        t_ref = float(0.5 * (dyn0["t_native"][100] + dyn0["t_native"][101]))

        dyn = model.get_dynamics(PARAMS_ALIGNED, t_ref=t_ref)
        from jax_nrsur7dq4_nn.spline import _build_spline_coeffs, _eval_spline
        c = _build_spline_coeffs(
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64),
        )
        val = _eval_spline(
            jnp.atleast_1d(jnp.float64(t_ref)),
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64), c,
        )[0]
        assert abs(float(val)) < 1e-5


# ── (2) Back-compat ───────────────────────────────────────────────────────

class TestBackCompat:
    """t_ref=None must reproduce the pre-fix output (bit-compatible)."""

    def test_dynamics_identical(self, model):
        dyn_old = model.get_dynamics(PARAMS_PREC)
        dyn_new = model.get_dynamics(PARAMS_PREC, t_ref=None)
        np.testing.assert_array_equal(
            np.array(dyn_old["orbphase"]), np.array(dyn_new["orbphase"]),
        )

    def test_waveform_identical(self, model):
        hp0, hc0 = model(TIMES, PARAMS_PREC, inclination=0.5, phi_ref=0.1)
        hp1, hc1 = model(
            TIMES, PARAMS_PREC, inclination=0.5, phi_ref=0.1, t_ref=None,
        )
        np.testing.assert_array_equal(np.array(hp0), np.array(hp1))
        np.testing.assert_array_equal(np.array(hc0), np.array(hc1))

    def test_tref_at_t0_matches_none(self, model):
        """t_ref = t_native[0] should give ~the same result as t_ref=None
        (orbphase is already 0 there, so the shift is ~0 up to spline
        round-off near the boundary)."""
        t0 = float(model.t_native[0])
        hp_none, hc_none = model(TIMES, PARAMS_PREC, inclination=0.5, phi_ref=0.1)
        hp_t0, hc_t0 = model(
            TIMES, PARAMS_PREC, inclination=0.5, phi_ref=0.1, t_ref=t0,
        )
        rel = float(
            np.sqrt(np.sum((np.array(hp_none) - np.array(hp_t0)) ** 2
                           + (np.array(hc_none) - np.array(hc_t0)) ** 2))
            / np.sqrt(np.sum(np.array(hp_none) ** 2 + np.array(hc_none) ** 2))
        )
        assert rel < 1e-5, f"relative diff = {rel:.3e}"


# ── (3) Face-on mode-rotation consistency ────────────────────────────────

class TestFaceOnRotation:
    """At iota=0 only m=-2 contributes to h_total = hp - i*hc (since
    d^ℓ_{m,-2}(0) = δ_{m,-2}).  Shifting orbphase by δ rotates h_{ℓm} by
    e^{-imδ}, so h_{2,-2} → h_{2,-2} * e^{+2iδ}, hence h_total → h_total *
    e^{+2iδ} and h_nn = hp + i*hc = conj(h_total) → h_nn * e^{-2iδ}.
    Therefore angle(<h_nn(t_ref=None), h_nn(t_ref=t)>) = -2δ where
    δ = orbphase(t) in the None-shifted frame."""

    def test_rotation_matches_2delta(self, model):
        dyn = model.get_dynamics(PARAMS_ALIGNED)
        t_ref = float(dyn["t_native"][120])

        # Compute the predicted shift δ
        from jax_nrsur7dq4_nn.spline import _build_spline_coeffs, _eval_spline
        c = _build_spline_coeffs(
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64),
        )
        delta = float(_eval_spline(
            jnp.atleast_1d(jnp.float64(t_ref)),
            dyn["t_native"], dyn["orbphase"].astype(jnp.float64), c,
        )[0])

        hp0, hc0 = model(TIMES, PARAMS_ALIGNED, inclination=0.0, phi_ref=0.0)
        hp1, hc1 = model(
            TIMES, PARAMS_ALIGNED, inclination=0.0, phi_ref=0.0, t_ref=t_ref,
        )

        h0 = np.array(hp0, dtype=np.float64) + 1j * np.array(hc0, dtype=np.float64)
        h1 = np.array(hp1, dtype=np.float64) + 1j * np.array(hc1, dtype=np.float64)

        # Measure the actual rotation angle (use mid-inspiral to avoid
        # the zero-amplitude tails)
        mid = slice(1000, 3000)
        measured = float(np.angle(np.vdot(h0[mid], h1[mid])))
        expected = -2.0 * delta

        # Wrap to [-pi, pi] for comparison
        diff = np.angle(np.exp(1j * (measured - expected)))
        assert abs(diff) < 1e-3, (
            f"measured rotation = {measured:.4f} rad, "
            f"expected 2δ = {expected:.4f} rad, diff = {diff:.3e}"
        )


# ── (4) gwsurrogate agreement at a shared t_ref ──────────────────────────

class TestGwsAgreement:
    """When gwsurrogate is called with f_ref != None, JAX NN with matching
    t_ref must agree to the NN training-residual level, much better than
    the ~0.6 rad offset seen without the fix."""

    @pytest.mark.parametrize(
        "q,chiA,chiB",
        [
            (1.5, np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, -0.2])),
            (2.0, np.array([0.1, -0.1, 0.2]), np.array([-0.1, 0.1, -0.2])),
        ],
        ids=["aligned_q1p5", "precessing_q2p0"],
    )
    def test_phase_offset_small(self, model, gws_sur, q, chiA, chiB):
        params = jnp.array([q, *chiA, *chiB])

        # Pick omega_ref in the inspiral and convert to t_ref via JAX's
        # own omega(t).  Any small mismatch between JAX's and gwsurrogate's
        # omega only enters as a tiny residual δ-shift, which is bounded
        # by the NN training error.
        dyn = model.get_dynamics(params)
        idx_ref = 100
        omega_ref = float(dyn["omega"][idx_ref])
        t_ref_M = float(_omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref))

        # gwsurrogate dimensionless call (M=1) so f_ref is in 1/M units:
        # omega_ref = pi * f_ref  →  f_ref = omega_ref / pi.
        f_ref_geom = omega_ref / np.pi
        times = np.linspace(-4299.0, 100.0, 4096)
        t_gws, h_gws_complex, _ = gws_sur(
            q, chiA, chiB,
            f_low=0.0, f_ref=float(f_ref_geom),
            times=times,
            units="dimensionless",
            inclination=np.pi / 4, phi_ref=0.2,
        )
        hp_gws = h_gws_complex.real.astype(np.float64)
        hc_gws = -h_gws_complex.imag.astype(np.float64)

        t_jax = jnp.array(times)
        hp_nn, hc_nn = model(
            t_jax, params,
            inclination=np.pi / 4, phi_ref=0.2, t_ref=t_ref_M,
        )
        hp_nn = np.array(hp_nn, dtype=np.float64)
        hc_nn = np.array(hc_nn, dtype=np.float64)

        h_nn = hp_nn + 1j * hc_nn
        h_gws = hp_gws + 1j * hc_gws
        inner = np.vdot(h_gws, h_nn)
        dphi = float(np.angle(inner))
        norm_nn = float(np.vdot(h_nn, h_nn).real)
        norm_gws = float(np.vdot(h_gws, h_gws).real)
        match = float(np.abs(inner) / np.sqrt(norm_nn * norm_gws))
        mismatch = 1.0 - match

        print(
            f"\n  q={q}: |Δφ|={abs(dphi):.4f} rad, "
            f"match={match:.6f}, mismatch={mismatch:.3e}"
        )

        # Pre-fix the offset was ~0.6 rad.  Target: small enough that the
        # mode-dependent shift is resolved.  The residual is dominated by
        # the NN training error δφ(q,χ) (~0.001-0.01 rad).  Leave some
        # headroom to cover the small JAX-vs-gws omega(t) mismatch.
        assert abs(dphi) < 0.05, (
            f"|Δφ|={abs(dphi):.3f} rad too large — fix may not be working"
        )
        assert mismatch < 0.01
