"""
Tests for reference-frequency / reference-time spin solver.

Covers:
  - get_dynamics() output shapes and sanity
  - Round-trip consistency: extract spins at t_ref/f_ref, solve back, recover params.
    Spins at the reference are LAL-frame (co-orbital) components, the
    convention of gwsurrogate's f_ref interface.
  - Waveform consistency: waveforms from original and recovered params must match
  - Hz convenience wrapper
  - Error handling for out-of-range inputs
"""

import numpy as np
import pytest

import jax.numpy as jnp

from jax_nrsur7dq4_nn.fref import (
    find_input_spins_at_fref,
    find_input_spins_at_fref_Hz,
    find_input_spins_at_tref,
    _coorb_spins_at_time,
    _omega_to_tref,
    MTSUN_SI,
)
from jax_nrsur7dq4_nn.nrsur_tref import tref_nrsur


def _lal_spins(model, dyn, t_ref):
    """LAL-frame (co-orbital) spins at t_ref from network dynamics."""
    chi6 = _coorb_spins_at_time(model, dyn, jnp.asarray(t_ref, dtype=jnp.float64))
    return chi6[:3].astype(jnp.float32), chi6[3:].astype(jnp.float32)


# ── Test parameters ──────────────────────────────────────────────────────

# Precessing binary
PARAMS_PREC = jnp.array([2.0, 0.4, 0.1, 0.3, 0.0, -0.1, 0.2])
Q_PREC = 2.0

# Nearly aligned spin (small precession)
PARAMS_ALIGNED = jnp.array([1.5, 0.0, 0.0, 0.5, 0.0, 0.0, -0.3])
Q_ALIGNED = 1.5

TIMES = jnp.linspace(-4300.0, 100.0, 4096)


# ── get_dynamics tests ───────────────────────────────────────────────────

class TestGetDynamics:
    def test_output_shapes(self, model):
        dyn = model.get_dynamics(PARAMS_PREC)
        assert dyn["t_native"].shape == (230,)
        assert dyn["chiA"].shape == (3, 230)
        assert dyn["chiB"].shape == (3, 230)
        assert dyn["omega"].shape == (230,)
        assert dyn["orbphase"].shape == (230,)

    def test_omega_positive(self, model):
        dyn = model.get_dynamics(PARAMS_PREC)
        # Omega should be positive throughout (orbital frequency)
        assert float(jnp.min(dyn["omega"])) > 0.0

    def test_omega_increasing_trend_inspiral(self, model):
        """For precessing systems, omega has small oscillations from precession
        but the overall trend must be increasing during inspiral."""
        dyn = model.get_dynamics(PARAMS_PREC)
        omega = dyn["omega"]
        # Compare early vs mid vs late inspiral (coarse check)
        assert float(omega[50]) < float(omega[100]) < float(omega[150])

    def test_omega_increasing_trend_aligned(self, model):
        """For aligned spins, omega should also have an increasing inspiral trend."""
        dyn = model.get_dynamics(PARAMS_ALIGNED)
        omega = dyn["omega"]
        assert float(omega[50]) < float(omega[100]) < float(omega[150])

    def test_orbphase_monotonic(self, model):
        dyn = model.get_dynamics(PARAMS_PREC)
        diffs = jnp.diff(dyn["orbphase"])
        # orbphase should be monotonically increasing (positive omega)
        assert float(jnp.min(diffs)) > 0

    def test_t_native_matches_model(self, model):
        dyn = model.get_dynamics(PARAMS_PREC)
        assert jnp.allclose(dyn["t_native"], model.t_native)

    def test_finite_values(self, model):
        dyn = model.get_dynamics(PARAMS_PREC)
        for key in ("chiA", "chiB", "omega", "orbphase"):
            assert jnp.all(jnp.isfinite(dyn[key])), f"{key} has non-finite values"


# ── omega_to_tref tests ─────────────────────────────────────────────────

class TestOmegaToTref:
    def test_round_trip_grid_point(self, model):
        """Inverting omega at a grid point should recover that time."""
        dyn = model.get_dynamics(PARAMS_PREC)
        idx = 100  # a point in the inspiral
        omega_val = float(dyn["omega"][idx])
        t_recovered = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_val)
        t_expected = float(dyn["t_native"][idx])
        assert abs(float(t_recovered) - t_expected) < 0.5, (
            f"Expected t={t_expected:.1f}, got {float(t_recovered):.1f}"
        )

    def test_monotonic_inversion(self, model):
        """Higher omega_ref should give later t_ref."""
        dyn = model.get_dynamics(PARAMS_PREC)
        omega_low = float(dyn["omega"][50])
        omega_high = float(dyn["omega"][150])
        t_low = float(_omega_to_tref(dyn["t_native"], dyn["omega"], omega_low))
        t_high = float(_omega_to_tref(dyn["t_native"], dyn["omega"], omega_high))
        assert t_low < t_high


# ── Round-trip tests (t_ref) ─────────────────────────────────────────────

class TestFindInputSpinsAtTref:
    def test_round_trip_precessing(self, model):
        """Extract spins at t_ref, solve back — should recover original params."""
        dyn = model.get_dynamics(PARAMS_PREC)

        # Pick a reference time in the inspiral
        t_ref = float(dyn["t_native"][100])
        chiA_ref, chiB_ref = _lal_spins(model, dyn, jnp.float64(t_ref))

        params_recovered, info = find_input_spins_at_tref(
            model, Q_PREC, chiA_ref, chiB_ref, t_ref, verbose=False,
        )

        assert info["converged"], f"Did not converge: {info}"
        np.testing.assert_allclose(
            np.array(params_recovered), np.array(PARAMS_PREC),
            atol=1e-5, rtol=1e-4,
        )

    def test_round_trip_aligned(self, model):
        """Aligned-spin case: spins barely evolve, should converge fast."""
        dyn = model.get_dynamics(PARAMS_ALIGNED)
        t_ref = float(dyn["t_native"][80])
        chiA_ref, chiB_ref = _lal_spins(model, dyn, jnp.float64(t_ref))

        params_recovered, info = find_input_spins_at_tref(
            model, Q_ALIGNED, chiA_ref, chiB_ref, t_ref, verbose=False,
        )

        assert info["converged"]
        assert info["n_iter"] <= 10, "Aligned-spin case should converge quickly"
        np.testing.assert_allclose(
            np.array(params_recovered), np.array(PARAMS_ALIGNED),
            atol=1e-4,
        )

    def test_convergence_iterations(self, model):
        """Precessing case should converge within a reasonable number of iterations."""
        dyn = model.get_dynamics(PARAMS_PREC)
        t_ref = float(dyn["t_native"][120])
        chiA_ref, chiB_ref = _lal_spins(model, dyn, jnp.float64(t_ref))

        _, info = find_input_spins_at_tref(
            model, Q_PREC, chiA_ref, chiB_ref, t_ref, verbose=False,
        )

        assert info["converged"]
        assert info["n_iter"] <= 15, f"Too many iterations: {info['n_iter']}"


# ── Round-trip tests (f_ref) ─────────────────────────────────────────────

class TestFindInputSpinsAtFref:
    def test_round_trip_precessing(self, model):
        """Extract spins at omega_ref, solve back via f_ref."""
        dyn = model.get_dynamics(PARAMS_PREC)

        # Pick an omega in the inspiral and convert to f_ref
        idx = 100
        omega_ref = float(dyn["omega"][idx])
        f_ref = omega_ref / jnp.pi

        # Get the spins at that frequency
        t_ref = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref)
        chiA_ref, chiB_ref = _lal_spins(model, dyn, t_ref)

        params_recovered, info = find_input_spins_at_fref(
            model, Q_PREC, chiA_ref, chiB_ref, float(f_ref), verbose=False,
            t_ref_strategy="candidate",
        )

        assert info["converged"], f"Did not converge: {info}"
        np.testing.assert_allclose(
            np.array(params_recovered), np.array(PARAMS_PREC),
            atol=1e-4, rtol=1e-3,
        )

    def test_waveform_consistency(self, model):
        """Waveform from recovered params should match original."""
        dyn = model.get_dynamics(PARAMS_PREC)
        omega_ref = float(dyn["omega"][100])
        f_ref = omega_ref / jnp.pi

        t_ref = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref)
        chiA_ref, chiB_ref = _lal_spins(model, dyn, t_ref)

        params_recovered, info = find_input_spins_at_fref(
            model, Q_PREC, chiA_ref, chiB_ref, float(f_ref),
            t_ref_strategy="candidate",
        )
        assert info["converged"]

        # Generate waveforms with both parameter sets
        hp0, hc0 = model(TIMES, PARAMS_PREC, inclination=0.5, phi_ref=0.1)
        hp1, hc1 = model(TIMES, params_recovered, inclination=0.5, phi_ref=0.1)

        # Compute relative difference
        norm0 = float(jnp.sum(hp0**2 + hc0**2))
        diff = float(jnp.sum((hp0 - hp1)**2 + (hc0 - hc1)**2))
        rel_err = diff / norm0

        assert rel_err < 1e-6, f"Relative waveform error = {rel_err:.2e}"

    def test_reference_strategy_uses_nrsur_rule(self, model):
        """The default strategy takes t_ref from NRSur7dq4's own rule,
        evaluated with the requested spins at the reference, exactly as
        gwsurrogate and LAL do (not from the network's omega crossing)."""
        dyn = model.get_dynamics(PARAMS_PREC)
        omega_ref = float(dyn["omega"][100])
        f_ref = omega_ref / jnp.pi
        t_cross = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref)
        chiA_ref, chiB_ref = _lal_spins(model, dyn, t_cross)

        _, info = find_input_spins_at_fref(
            model, Q_PREC, chiA_ref, chiB_ref, float(f_ref),
        )
        t_expected = float(tref_nrsur(Q_PREC, np.asarray(chiA_ref, float),
                                      np.asarray(chiB_ref, float), omega_ref))
        assert info["t_ref_strategy"] == "reference"
        assert info["t_ref_interpolation"] == "nrsur7dq4_rule"
        assert abs(info["t_ref"] - t_expected) < 1e-10

    def test_reference_rule_matches_gwsurrogate(self, model, gws_sur):
        dyn_sur = gws_sur._sur_dimless.dynamics_sur
        chiA = np.array([0.4, 0.1, 0.3])
        chiB = np.array([0.0, -0.1, 0.2])
        omega_ref = 0.03
        _, info = find_input_spins_at_fref(model, Q_PREC, chiA, chiB, omega_ref / np.pi)
        t_gws = dyn_sur._get_t_from_omega(omega_ref, Q_PREC, chiA.astype(np.float32).astype(float),
                                          chiB.astype(np.float32).astype(float), 0.0, None)
        assert abs(info["t_ref"] - t_gws) < 1e-8


# ── Hz wrapper test ──────────────────────────────────────────────────────

class TestFindInputSpinsAtFrefHz:
    def test_unit_conversion_consistency(self, model):
        """Hz wrapper should give same result as geometric-units version."""
        dyn = model.get_dynamics(PARAMS_PREC)
        omega_ref = float(dyn["omega"][100])
        f_ref_geom = omega_ref / jnp.pi

        t_ref = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref)
        chiA_ref, chiB_ref = _lal_spins(model, dyn, t_ref)

        # Convert f_ref_geom to Hz for a given total mass
        M_total = 60.0  # solar masses
        f_ref_Hz = float(f_ref_geom) / (M_total * MTSUN_SI)

        params_Hz, info_Hz = find_input_spins_at_fref_Hz(
            model, Q_PREC, chiA_ref, chiB_ref, f_ref_Hz, M_total,
        )
        params_geom, info_geom = find_input_spins_at_fref(
            model, Q_PREC, chiA_ref, chiB_ref, float(f_ref_geom),
        )

        assert info_Hz["converged"]
        assert info_geom["converged"]
        np.testing.assert_allclose(
            np.array(params_Hz), np.array(params_geom), atol=1e-6,
        )
        assert "f_ref_Hz" in info_Hz
        assert "M_total_Msun" in info_Hz


class TestZeroSpin:
    """A spin that is exactly zero at the reference stays exactly zero.

    Spin-norm projection maps a zero input spin to a zero trajectory with zero
    derivative, so the Newton Jacobian is singular there; the solvers must
    still return (no NaN from a singular solve) and keep that spin at zero.
    """

    @pytest.mark.parametrize("chiA,chiB", [
        ([0.5, 0.2, 0.1], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.3, -0.2, 0.1]),
        ([0.0, 0.0, 0.4], [0.0, 0.0, 0.0]),
    ])
    def test_fref_Hz(self, model, chiA, chiB):
        params, info = find_input_spins_at_fref_Hz(
            model, 2.0, jnp.asarray(chiA), jnp.asarray(chiB),
            f_ref_Hz=20.0, M_total_Msun=60.0)
        p = np.asarray(params, dtype=np.float64)
        assert info["converged"]
        assert np.all(np.isfinite(p))
        for got, want in ((p[1:4], chiA), (p[4:7], chiB)):
            if not np.any(want):
                assert np.all(got == 0.0)
            else:
                assert abs(np.linalg.norm(got) - np.linalg.norm(want)) < 1e-4

    def test_tref(self, model):
        params, info = find_input_spins_at_tref(
            model, 2.0, jnp.asarray([0.5, 0.2, 0.1]), jnp.zeros(3), t_ref=-3000.0)
        p = np.asarray(params, dtype=np.float64)
        assert info["converged"]
        assert np.all(p[4:7] == 0.0)


class TestPhysicalModel:
    def test_readme_fref_example(self, h5_path):
        """The README example: physical-units model, Hz solver, anchored call."""
        from jax_nrsur7dq4_nn import NRSur7dq4NNModel

        model = NRSur7dq4NNModel(h5path=h5_path, M_total_Msun=60.0, dist_mpc=400.0)
        params, info = find_input_spins_at_fref_Hz(
            model, q=2.0, chiA_at_ref=[0.4, 0.1, 0.3], chiB_at_ref=[0.0, 0.0, 0.2],
            f_ref_Hz=20.0, M_total_Msun=60.0,
        )
        assert info["converged"]
        hp, hc = model(params, t_ref=info["t_ref"], anchor_frame_at_tref=True)
        assert np.all(np.isfinite(np.asarray(hp))) and np.all(np.isfinite(np.asarray(hc)))


# ── Error handling tests ─────────────────────────────────────────────────

class TestErrorHandling:
    def test_q_out_of_range(self, model):
        with pytest.raises(ValueError, match="Mass ratio"):
            find_input_spins_at_tref(
                model, 5.0, [0.1, 0, 0], [0, 0, 0], -2000.0,
            )

    def test_spin_out_of_range(self, model):
        with pytest.raises(ValueError, match="chiA"):
            find_input_spins_at_tref(
                model, 2.0, [0.9, 0, 0], [0, 0, 0], -2000.0,
            )

    def test_tref_out_of_range(self, model):
        with pytest.raises(ValueError, match="outside"):
            find_input_spins_at_tref(
                model, 2.0, [0.1, 0, 0], [0, 0, 0], -10000.0,
            )

    def test_fref_too_high(self, model):
        with pytest.raises(ValueError, match="exceeds"):
            find_input_spins_at_fref(
                model, 2.0, [0.1, 0, 0], [0, 0, 0], 1.0,
            )

    def test_fref_near_merger_rejected(self, model):
        """A frequency just above the safety cutoff should be rejected."""
        from jax_nrsur7dq4_nn.fref import _safe_inspiral_range
        dyn = model.get_dynamics(PARAMS_PREC)
        _, omega_max_safe = _safe_inspiral_range(dyn["omega"])
        # Request slightly above the safe cap
        f_above = (omega_max_safe * 1.05) / jnp.pi
        with pytest.raises(ValueError, match="safe inspiral cutoff"):
            find_input_spins_at_fref(
                model, Q_PREC, [0.1, 0, 0], [0, 0, 0], float(f_above),
            )

    def test_fref_too_low(self, model):
        with pytest.raises(ValueError, match="below"):
            find_input_spins_at_fref(
                model, 2.0, [0.1, 0, 0], [0, 0, 0], 1e-6,
            )
