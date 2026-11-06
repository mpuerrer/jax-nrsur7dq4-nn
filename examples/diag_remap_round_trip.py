#!/usr/bin/env python
"""Round trip of the posterior remap t[0] -> f_ref, checked on detector strain.

A sample in the t[0] spin convention (bilby angles + psi) is remapped to f_ref
exactly as ``remap_posterior_t0_to_fref`` does, converted back to LAL spins with
``bilby_to_lalsimulation_spins`` at f_ref, and evaluated with gwsurrogate at
f_ref. The detector strain must reproduce the t[0]-convention strain of the
original sample *without* phase or time maximisation, for each candidate way of
building the remapped (phase, psi):

  phase from the co-precessing frame, psi unchanged  (CLI before the fix)
  phase from the LAL frame,           psi unchanged
  phase from the LAL frame,           psi +/- dpsi

where dpsi is the rotation of the polarisation basis between the t[0] source
frame (z = L(t0)) and the f_ref source frame (z = L(t_ref)), measured about the
line of sight.

Usage (needs the [pe] extra: bilby, lalsuite, gwsurrogate):
    python examples/diag_remap_round_trip.py
"""
# ruff: noqa: E402  (JAX platform/x64 must be set before importing jax)
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import bilby
import gwsurrogate
import lalsimulation as lalsim
from bilby.gw.conversion import bilby_to_lalsimulation_spins

from jax_nrsur7dq4_nn.constants import MTSUN_SI
from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import forward_remap_t0_to_fref_gwsur_batch
from jax_nrsur7dq4_nn.pe.scripts.remap_posterior_t0_to_fref import orientation_at_tref

MSUN_KG = 1.988409870698051e30
F_REF = 20.0
T = np.arange(-4000.0, 80.0, 0.5)


def quat_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotate_spin(v, phase):
    c, s = np.cos(phase), np.sin(phase)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c, v[2]])


def e_theta(z_axis, N):
    """Polar unit vector at N for a source frame with this z axis."""
    e_phi = np.cross(z_axis, N)
    e_phi /= np.linalg.norm(e_phi)
    return np.cross(e_phi, N)


def signed_angle(a, b, axis):
    return np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b))


def main():
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
    dyn = sur._sur_dimless.dynamics_sur
    ifo = bilby.gw.detector.get_empty_interferometer("H1")
    ra, dec, gps = 1.2, -0.4, 1126259462.4

    samples = {
        "strong precession": dict(mass_1=71 * 3.5 / 4.5, mass_2=71 / 4.5, a_1=0.76, a_2=0.22,
                                  tilt_1=1.17, tilt_2=0.5, phi_12=2.0, phi_jl=1.0,
                                  theta_jn=1.0, phase=0.4, psi=0.3),
        "mild precession": dict(mass_1=60 * 1.5 / 2.5, mass_2=60 / 2.5, a_1=0.35, a_2=0.15,
                                tilt_1=0.9, tilt_2=1.4, phi_12=0.7, phi_jl=2.5,
                                theta_jn=2.2, phase=5.1, psi=1.9),
    }
    for name, p in samples.items():
        M = p["mass_1"] + p["mass_2"]
        q = p["mass_1"] / p["mass_2"]
        fM_ref = F_REF * M * MTSUN_SI
        # t[0] convention: bilby angles converted at the sampling f_ref, spins read as t[0] spins
        iota0, *s = bilby_to_lalsimulation_spins(
            p["theta_jn"], p["phi_jl"], p["tilt_1"], p["tilt_2"], p["phi_12"], p["a_1"],
            p["a_2"], p["mass_1"] * MSUN_KG, p["mass_2"] * MSUN_KG, F_REF, p["phase"])
        sA0, sB0 = np.array(s[:3]), np.array(s[3:])
        _, h0, _ = sur(q, sA0, sB0, f_low=0, times=T, inclination=iota0, phi_ref=p["phase"],
                       units="dimensionless")

        out = forward_remap_t0_to_fref_gwsur_batch(dyn, np.concatenate([[q], sA0, sB0])[None],
                                                   np.array([M]), F_REF)
        chiA, chiB = out["chiA_at_fref"][0], out["chiB_at_fref"][0]        # LAL frame at t_ref
        q_ref, dlt = out["q_ref"][0], out["orbphase_at_tref"][0]
        N_in = np.array([np.sin(iota0) * np.sin(p["phase"]), np.sin(iota0) * np.cos(p["phase"]),
                         np.cos(iota0)])
        N_copr = quat_R(q_ref).T @ N_in
        phase_copr = (0.5 * np.pi - np.arctan2(N_copr[1], N_copr[0])) % (2 * np.pi)
        # what the remap CLI computes
        iota_ref, phase_lal, dpsi = orientation_at_tref(iota0, p["phase"], q_ref, dlt)

        def strain(h, psi):
            Fp = ifo.antenna_response(ra, dec, gps, psi, "plus")
            Fc = ifo.antenna_response(ra, dec, gps, psi, "cross")
            return Fp * h.real + Fc * (-h.imag)

        d0 = strain(h0, p["psi"])

        def rebuild(phase, spinA, spinB):
            # Wvf2PE takes the masses in solar masses (bilby's forward transform takes kg)
            th = lalsim.SimInspiralTransformPrecessingWvf2PE(
                float(iota_ref), *map(float, spinA), *map(float, spinB),
                p["mass_1"], p["mass_2"], F_REF, float(phase))
            theta_jn, phi_jl, t1, t2, p12, a1, a2 = th
            iota1, *s1 = bilby_to_lalsimulation_spins(theta_jn, phi_jl, t1, t2, p12, a1, a2,
                                                      p["mass_1"] * MSUN_KG,
                                                      p["mass_2"] * MSUN_KG, F_REF, phase)
            _, h1, _ = sur(q, np.array(s1[:3]), np.array(s1[3:]), f_low=0, f_ref=fM_ref,
                           times=T, inclination=iota1, phi_ref=phase, units="dimensionless")
            return h1

        def fixed_mismatch(d1):
            return 1 - np.dot(d0, d1) / np.sqrt(np.dot(d0, d0) * np.dot(d1, d1))

        spinA_copr = rotate_spin(chiA, -dlt)
        spinB_copr = rotate_spin(chiB, -dlt)
        h_copr = rebuild(phase_copr, spinA_copr, spinB_copr)
        h_lal = rebuild(phase_lal, chiA, chiB)
        print(f"\n{name}: t_ref={out['t_ref_M'][0]:.1f} M, delta mod 2pi={dlt % (2*np.pi):.3f}, "
              f"dpsi={dpsi:+.4f} rad, phase_lal - phase_copr = "
              f"{(phase_lal - phase_copr) % (2*np.pi):.3f}")
        rows = [("phase from co-precessing frame, psi unchanged", strain(h_copr, p["psi"])),
                ("phase from LAL frame, psi unchanged", strain(h_lal, p["psi"])),
                ("phase from LAL frame, psi + dpsi", strain(h_lal, p["psi"] + dpsi)),
                ("phase from LAL frame, psi - dpsi", strain(h_lal, p["psi"] - dpsi))]
        for lab, d1 in rows:
            print(f"  {lab:<48s} fixed-phase mismatch {fixed_mismatch(d1):.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
