"""
Reference-epoch conventions against gwsurrogate/LAL NRSur7dq4.

Covers the fixes for the parameter-dependent reference-phase offset:

  (1) NRSur7dq4's reference-time rule (frozen-spin node-fit crossing), ported
      to JAX: parity with gwsurrogate, jit/vmap/grad, domain checks.
  (2) The t_ref re-anchoring is the exact gauge transformation
      q' = (q_ref R_z(delta))^-1 q R_z(delta), phi' = phi - delta.
  (3) Both spin backends (gwsurrogate ODE and Newton) return the co-orbital
      (LAL-frame) t[0] spins and, with the anchoring, reproduce
      gwsurrogate(f_ref) at the network's accuracy without phase maximisation.
  (4) Posterior forward remap, both backends: LAL-frame spins at t_ref.
  (5) Remap round trip on detector strain (phase and psi conventions).
  (6) Likelihood fallback t_ref for t[0] parameter arrays.

Background: wavenet docs/v2_reference_epoch_guide (Secs. 4-5).
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jax_nrsur7dq4_nn.constants import MTSUN_SI
from jax_nrsur7dq4_nn.nrsur_tref import (
    check_omega_ref, omega_frozen_nodes, tref_nrsur,
)

OMEGA_REF = 0.022
M_SUN = OMEGA_REF / (np.pi * 20.0 * MTSUN_SI)      # 20 Hz at omega_ref
TIMES = np.arange(-4200.0, 90.0, 0.5)
PRECESSING = {
    "mild_q1p5": (1.5, np.array([0.3, 0.1, 0.2]), np.array([0.0, -0.1, 0.1])),
    "strong_q3p5": (3.5, np.array([0.7, 0.0, 0.3]), np.array([-0.1, 0.0, 0.2])),
    "inplane_q4": (4.0, np.array([0.8, 0.0, 0.0]), np.array([0.0, 0.8, 0.0])),
}


def _random_configs(n, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.uniform(1.0, 4.0, n)

    def spins():
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v * (0.8 * rng.uniform(0, 1, n) ** (1 / 3))[:, None]

    return q, spins(), spins()


def _np_rotate_spin(v, phase):
    c, s = np.cos(phase), np.sin(phase)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c, v[2]])


def _true_t0_spins(dyn_sur, q, chiA, chiB, omega_ref=OMEGA_REF):
    """Co-orbital t[0] spins of the system with LAL spins (chiA, chiB) at omega_ref."""
    t_ref = dyn_sur._get_t_from_omega(omega_ref, q, chiA, chiB, 0.0, None)
    _, ph, a, b, _ = dyn_sur(q, chiA, chiB, t_ref=t_ref)
    return t_ref, np.concatenate([[q], _np_rotate_spin(a[0], ph[0]),
                                  _np_rotate_spin(b[0], ph[0])])


def _mismatch(h1, h2, phase_opt=True):
    ov = np.vdot(h1, h2)
    ov = abs(ov) if phase_opt else ov.real
    return 1.0 - ov / np.sqrt(np.vdot(h1, h1).real * np.vdot(h2, h2).real)


@pytest.fixture(scope="module")
def dyn_sur(gws_sur):
    return gws_sur._sur_dimless.dynamics_sur


# ── (1) the reference-time rule ───────────────────────────────────────────

class TestTrefRule:
    @pytest.mark.parametrize("omega_ref", [0.022, 0.03, 0.045, 0.08])
    def test_parity_with_gwsurrogate(self, dyn_sur, omega_ref):
        q, A, B = _random_configs(400, seed=int(omega_ref * 1000))
        f = jax.jit(jax.vmap(tref_nrsur, in_axes=(0, 0, 0, None)))
        t_jax = np.asarray(f(jnp.asarray(q), jnp.asarray(A), jnp.asarray(B), omega_ref))
        t_gws = np.array([dyn_sur._get_t_from_omega(omega_ref, q[k], A[k], B[k], 0.0, None)
                          for k in range(len(q))])
        assert np.max(np.abs(t_jax - t_gws)) < 1e-9

    def test_frozen_nodes_match_gwsurrogate(self, dyn_sur):
        q, A, B = 2.7, np.array([0.3, -0.4, 0.2]), np.array([-0.5, 0.1, 0.4])
        y0 = np.concatenate([[1, 0, 0, 0, 0.0], A, B])
        full = [i for i in range(len(dyn_sur.t)) if i not in (1, 3, 5)]
        w_gws = np.array([dyn_sur.get_omega(i, q, y0) for i in full])
        assert np.max(np.abs(np.asarray(omega_frozen_nodes(q, A, B)) - w_gws)) < 1e-14

    def test_differentiable(self):
        g = jax.grad(tref_nrsur, argnums=(0, 1))(2.0, jnp.array([0.3, 0.1, 0.2]),
                                                  jnp.array([0.0, 0.1, -0.2]), 0.03)
        assert np.isfinite(float(g[0])) and np.all(np.isfinite(np.asarray(g[1])))

    def test_domain_checks(self):
        with pytest.raises(ValueError, match="below"):
            check_omega_ref(2.0, [0.1, 0, 0], [0, 0, 0], 0.01)
        with pytest.raises(ValueError, match="too large"):
            check_omega_ref(2.0, [0.1, 0, 0], [0, 0, 0], 0.25)
        check_omega_ref(2.0, [0.1, 0, 0], [0, 0, 0], 0.03)


# ── (2) the re-anchoring is the exact gauge transformation ────────────────

class TestReanchoring:
    def test_identity_at_tref_and_total_rotation(self):
        from jax_nrsur7dq4_nn.model import _quat_mul, _shift_quat_to_tref

        t = jnp.linspace(-4000.0, 0.0, 230)
        ang = 0.3 * jnp.sin(t / 900.0)
        axis = jnp.array([0.6, -0.3, 0.74]) / jnp.linalg.norm(jnp.array([0.6, -0.3, 0.74]))
        quat = jnp.stack([jnp.cos(ang / 2), *(axis[:, None] * jnp.sin(ang / 2))])
        phi = 0.02 * (t - t[0])
        t_ref, idx = float(t[120]), 120
        delta = phi[idx]
        q_new = _shift_quat_to_tref(quat, t, t_ref, delta)

        np.testing.assert_allclose(np.abs(np.asarray(q_new[:, idx])), [1, 0, 0, 0], atol=1e-10)

        def rz(a):
            return jnp.stack([jnp.cos(a / 2), 0 * a, 0 * a, jnp.sin(a / 2)])

        q_ref = quat[:, idx]
        const = _quat_mul(rz(-delta), jnp.array([q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]]))
        lhs = _quat_mul(q_new, rz(phi - delta))
        rhs = _quat_mul(const[:, None], _quat_mul(quat, rz(phi)))
        sign = jnp.sign(jnp.sum(lhs * rhs, axis=0))
        np.testing.assert_allclose(np.asarray(lhs), np.asarray(sign * rhs), atol=1e-10)


# ── (3) spin backends + anchoring vs gwsurrogate(f_ref) ───────────────────

class TestFrefConvention:
    @pytest.mark.parametrize("case", list(PRECESSING))
    def test_gwsur_backend_returns_coorbital_t0_spins(self, dyn_sur, case):
        from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import find_input_spins_gwsur

        q, A, B = PRECESSING[case]
        t_ref, s_true = _true_t0_spins(dyn_sur, q, A, B)
        params, info = find_input_spins_gwsur(dyn_sur, q, A, B, 20.0, M_SUN)
        assert abs(info["t_ref"] - t_ref) < 1e-9
        np.testing.assert_allclose(params, s_true, atol=1e-12)

    @pytest.mark.parametrize("backend", ["gwsurrogate", "newton"])
    @pytest.mark.parametrize("case", list(PRECESSING))
    def test_waveform_matches_gws_without_phase_maximisation(
            self, model, gws_sur, dyn_sur, backend, case):
        from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref
        from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import find_input_spins_gwsur

        q, A, B = PRECESSING[case]
        _, s_true = _true_t0_spins(dyn_sur, q, A, B)
        if backend == "gwsurrogate":
            params, info = find_input_spins_gwsur(dyn_sur, q, A, B, 20.0, M_SUN)
        else:
            params, info = find_input_spins_at_fref(model, q, A, B, OMEGA_REF / np.pi)

        iota = np.pi / 3
        h_gws = np.asarray(gws_sur(q, A, B, f_low=0.0, f_ref=OMEGA_REF / np.pi, times=TIMES,
                                   inclination=iota, phi_ref=0.0, units="dimensionless")[1])
        hp, hc = model(jnp.asarray(TIMES), jnp.asarray(params, dtype=jnp.float64), iota, 0.0,
                       t_ref=jnp.float64(info["t_ref"]), anchor_frame_at_tref=True)
        h_nn = np.asarray(hp) - 1j * np.asarray(hc)
        # the network's own accuracy for this system (t[0] gauge, correct spins)
        h_gws0 = np.asarray(gws_sur(q, s_true[1:4], s_true[4:], f_low=0.0, times=TIMES,
                                    inclination=iota, phi_ref=0.0, units="dimensionless")[1])
        hp0, hc0 = model(jnp.asarray(TIMES), jnp.asarray(s_true), iota, 0.0)
        floor = _mismatch(h_gws0, np.asarray(hp0) - 1j * np.asarray(hc0))

        mm_fixed = _mismatch(h_gws, h_nn, phase_opt=False)
        print(f"\n  {case} {backend}: fixed-phase mismatch {mm_fixed:.2e} (floor {floor:.2e})")
        # The f_ref paths add a small residual of their own (spin inversion,
        # t_ref, anchoring; up to ~9e-5 here, e.g. Newton on strong_q3p5).  It
        # used to be hidden under a floor inflated to ~1.5e-4 by splining the
        # strain from the native grid; with the m' assembly the floor is the
        # network's own error (1e-6 - 5e-5), so the residual needs its own
        # allowance.  Before the reference-epoch fix these paths were at 1e-2.
        assert mm_fixed < 3 * floor + 1e-4


# ── (4) posterior forward remap ───────────────────────────────────────────

class TestForwardRemap:
    @pytest.mark.parametrize("backend,tol_deg", [("gwsurrogate", 0.6), ("nn", 4.0)])
    def test_lal_frame_spins_at_tref(self, model, dyn_sur, backend, tol_deg):
        from jax_nrsur7dq4_nn.forward_remap import forward_remap_t0_to_fref_batch
        from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import forward_remap_t0_to_fref_gwsur_batch

        for case, (q, A, B) in PRECESSING.items():
            _, s_true = _true_t0_spins(dyn_sur, q, A, B)
            if backend == "gwsurrogate":
                out = forward_remap_t0_to_fref_gwsur_batch(dyn_sur, s_true[None],
                                                           np.array([M_SUN]), 20.0)
            else:
                out = forward_remap_t0_to_fref_batch(model, s_true[None], np.array([M_SUN]), 20.0)
            assert bool(np.asarray(out["in_range"])[0])
            for got, want in ((out["chiA_at_fref"][0], A), (out["chiB_at_fref"][0], B)):
                got = np.asarray(got, float)
                cosang = np.dot(got, want) / (np.linalg.norm(got) * np.linalg.norm(want))
                assert np.degrees(np.arccos(np.clip(cosang, -1, 1))) < tol_deg, (case, got, want)


# ── (5) remap round trip on detector strain ───────────────────────────────

class TestRemapRoundTrip:
    def test_detector_strain_without_phase_maximisation(self, gws_sur, dyn_sur):
        bilby = pytest.importorskip("bilby")
        lalsim = pytest.importorskip("lalsimulation")
        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        from jax_nrsur7dq4_nn.pe.scripts.remap_posterior_t0_to_fref import orientation_at_tref
        from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import forward_remap_t0_to_fref_gwsur_batch

        msun_kg = 1.988409870698051e30
        ifo = bilby.gw.detector.get_empty_interferometer("H1")
        ra, dec, gps = 1.2, -0.4, 1126259462.4
        p = dict(mass_1=71 * 3.5 / 4.5, mass_2=71 / 4.5, a_1=0.76, a_2=0.22, tilt_1=1.17,
                 tilt_2=0.5, phi_12=2.0, phi_jl=1.0, theta_jn=1.0, phase=0.4, psi=0.3)
        M = p["mass_1"] + p["mass_2"]
        q = p["mass_1"] / p["mass_2"]
        iota0, *s = bilby_to_lalsimulation_spins(
            p["theta_jn"], p["phi_jl"], p["tilt_1"], p["tilt_2"], p["phi_12"], p["a_1"],
            p["a_2"], p["mass_1"] * msun_kg, p["mass_2"] * msun_kg, 20.0, p["phase"])
        times = np.arange(-4000.0, 80.0, 0.5)
        h0 = gws_sur(q, np.array(s[:3]), np.array(s[3:]), f_low=0, times=times,
                     inclination=iota0, phi_ref=p["phase"], units="dimensionless")[1]

        out = forward_remap_t0_to_fref_gwsur_batch(
            dyn_sur, np.concatenate([[q], s])[None], np.array([M]), 20.0)
        chiA, chiB = out["chiA_at_fref"][0], out["chiB_at_fref"][0]
        iota_ref, phase_ref, dpsi = orientation_at_tref(
            iota0, p["phase"], out["q_ref"][0], out["orbphase_at_tref"][0])
        angles = lalsim.SimInspiralTransformPrecessingWvf2PE(
            iota_ref, *map(float, chiA), *map(float, chiB), p["mass_1"], p["mass_2"],
            20.0, phase_ref)
        iota1, *s1 = bilby_to_lalsimulation_spins(*angles, p["mass_1"] * msun_kg,
                                                  p["mass_2"] * msun_kg, 20.0, phase_ref)
        h1 = gws_sur(q, np.array(s1[:3]), np.array(s1[3:]), f_low=0, f_ref=20.0 * M * MTSUN_SI,
                     times=times, inclination=iota1, phi_ref=phase_ref, units="dimensionless")[1]

        def strain(h, psi):
            return (ifo.antenna_response(ra, dec, gps, psi, "plus") * h.real
                    + ifo.antenna_response(ra, dec, gps, psi, "cross") * (-h.imag))

        d0, d1 = strain(h0, p["psi"]), strain(h1, p["psi"] + dpsi)
        mm_fixed = 1 - np.dot(d0, d1) / np.sqrt(np.dot(d0, d0) * np.dot(d1, d1))
        assert mm_fixed < 1e-4
        # without the psi update the strain is wrong for this strongly precessing sample
        d1_nopsi = strain(h1, p["psi"])
        assert 1 - np.dot(d0, d1_nopsi) / np.sqrt(np.dot(d0, d0) * np.dot(d1_nopsi, d1_nopsi)) > 0.1


# ── (6) likelihood fallback t_ref ─────────────────────────────────────────

class TestTrefFromT0:
    @pytest.mark.parametrize("case", list(PRECESSING))
    def test_fixed_point_close_to_gws(self, model, dyn_sur, case):
        from jax_nrsur7dq4_nn.fref import tref_from_t0_dynamics

        q, A, B = PRECESSING[case]
        t_ref, s_true = _true_t0_spins(dyn_sur, q, A, B)
        params = jnp.asarray(s_true)
        dyn = model.get_dynamics(params)
        t_eager = float(tref_from_t0_dynamics(model, dyn, q, OMEGA_REF))
        f = jax.jit(lambda p: tref_from_t0_dynamics(model, model.get_dynamics(p), p[0],
                                                    OMEGA_REF, n_safe=180))
        t_jit = float(f(params))
        # float32 op-order differences under jit: up to 2e-4 M seen (inplane_q4,
        # weights 1.1), i.e. omega * dt ~ 4e-6 rad of orbital phase
        assert abs(t_jit - t_eager) < 1e-3
        # network spin error, amplified by the rule's sensitivity, limits this
        assert abs(t_eager - t_ref) < 4.0


# ── (7) LAL comparison source keeps NRSur7dq4's time origin ───────────────

class TestLalTdSource:
    def test_matches_gwsurrogate_on_same_conditioning(self, gws_sur):
        pytest.importorskip("lalsimulation")
        from jax_nrsur7dq4_nn.pe.bilby_source import (
            _condition_td_to_fd_numpy, lal_nrsur7dq4_td_frequency_domain, planck_start_taper,
        )

        p = dict(mass_1=42.0, mass_2=33.0, luminosity_distance=400.0, a_1=0.35, tilt_1=0.8,
                 phi_12=0.7, a_2=0.15, tilt_2=1.6, phi_jl=2.5, theta_jn=2.2, phase=5.1)
        kw = dict(duration=4.0, sampling_frequency=2048.0, reference_frequency=20.0)
        freqs = np.fft.rfftfreq(int(kw["duration"] * kw["sampling_frequency"]),
                                1.0 / kw["sampling_frequency"])
        try:
            lal_fd = lal_nrsur7dq4_td_frequency_domain(freqs, **p, **kw)
        except RuntimeError as exc:  # NRSur7dq4 data file not on LAL_DATA_PATH
            pytest.skip(f"LAL NRSur7dq4 unavailable: {exc}")
        if lal_fd is None:
            pytest.skip("LAL NRSur7dq4 unavailable")

        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        msun_kg = 1.988409870698051e30
        iota, *s = bilby_to_lalsimulation_spins(p["theta_jn"], p["phi_jl"], p["tilt_1"],
                                                p["tilt_2"], p["phi_12"], p["a_1"], p["a_2"],
                                                p["mass_1"] * msun_kg, p["mass_2"] * msun_kg,
                                                20.0, p["phase"])
        t, h, _ = gws_sur(p["mass_1"] / p["mass_2"], np.array(s[:3]), np.array(s[3:]),
                          M=p["mass_1"] + p["mass_2"], dist_mpc=400.0, f_low=0, f_ref=20.0,
                          dt=1.0 / kw["sampling_frequency"], inclination=iota,
                          phi_ref=p["phase"], units="mks")
        # the LAL source's start taper, on the same t / M
        h = h * planck_start_taper(t / ((p["mass_1"] + p["mass_2"]) * MTSUN_SI))
        gws_fd = _condition_td_to_fd_numpy(t, h.real, -h.imag, freqs, duration=kw["duration"],
                                           sampling_frequency=kw["sampling_frequency"])
        band = (freqs > 20) & (freqs < 1000)
        for pol in ("plus", "cross"):
            a, b = lal_fd[pol][band], gws_fd[pol][band]
            mm = 1 - np.vdot(a, b).real / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
            assert mm < 1e-6, (pol, mm)


# ── (8) generate_waveform starts at NRSur7dq4's t_low ─────────────────────

class TestGenerateWaveformStart:
    @pytest.mark.parametrize("case", list(PRECESSING))
    def test_f_low_start_matches_gwsurrogate(self, model, dyn_sur, case):
        from jax_nrsur7dq4_nn.model import generate_waveform
        from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import find_input_spins_gwsur

        q, A, B = PRECESSING[case]
        M = 71.0
        Msec = M * MTSUN_SI
        f_low, f_ref = 20.0, 25.0
        params, info = find_input_spins_gwsur(dyn_sur, q, A, B, f_ref, M)
        t_s, hp, hc = generate_waveform(model, jnp.asarray(params), M, 400.0, f_low=f_low,
                                        t_ref=info["t_ref"], anchor_frame_at_tref=True)
        t_low = dyn_sur._get_t_from_omega(np.pi * f_low * Msec, q, A, B, 0.0, None)
        # network spin error at t_ref, amplified by the rule's sensitivity, limits this;
        # the network's own omega crossing was off by up to ~280 M for these systems
        assert abs(t_s[0] / Msec - t_low) < 2.0
        assert np.all(np.isfinite(np.asarray(hp)))


def test_numpy_rule_matches_jax_rule(dyn_sur):
    from jax_nrsur7dq4_nn.nrsur_tref import tref_nrsur_np

    q, A, B = _random_configs(200, seed=11)
    for w in (0.022, 0.05):
        t_np = np.array([tref_nrsur_np(q[k], A[k], B[k], w) for k in range(len(q))])
        t_gws = np.array([dyn_sur._get_t_from_omega(w, q[k], A[k], B[k], 0.0, None)
                          for k in range(len(q))])
        assert np.max(np.abs(t_np - t_gws)) < 1e-9


def test_forward_remap_flags_tref_before_grid_start(model):
    """in_range must be False whenever t_ref falls before t_native[0].

    NRSur7dq4's frozen-spin rule can place t_ref slightly before the first node
    for omega_ref just above the network's omega(t[0]); the remap would then read
    the end cubic past the grid, and gwsurrogate rejects such points.
    """
    from jax_nrsur7dq4_nn.forward_remap import forward_remap_t0_to_fref_batch

    rng = np.random.default_rng(3)
    P, Ms = [], []
    for _ in range(200):
        q = rng.uniform(1, 4)
        v = rng.normal(size=6)
        a = v[:3] / np.linalg.norm(v[:3]) * rng.uniform(0, 0.8)
        b = v[3:] / np.linalg.norm(v[3:]) * rng.uniform(0, 0.8)
        p = np.r_[q, a, b]
        w0 = float(model.get_dynamics(jnp.asarray(p))["omega"][0])
        P.append(p)
        Ms.append(w0 * (1 + rng.uniform(0.0, 0.03)) / (np.pi * 20.0 * MTSUN_SI))
    out = forward_remap_t0_to_fref_batch(model, np.array(P), np.array(Ms), 20.0)
    t0 = float(model.t_native[0])
    assert not np.any(out["in_range"] & (out["t_ref_M"] < t0))
