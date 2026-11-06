#!/usr/bin/env python
"""Every f_ref spin-map path of the library against gwsurrogate.

For four systems specified LAL-style (spins at omega_ref = 0.022, i.e. 20 Hz at
M = 71 Msun), compare with gwsurrogate(f_ref):

Part B, waveforms (phase-optimised and fixed-phase flat TD mismatch, iota = pi/3):
  floor           NN and gwsurrogate both in the t[0] gauge, correct t[0] spins
  gws backend     find_input_spins_gwsur -> model(t_ref, anchor_frame_at_tref=True)
  Newton backend  find_input_spins_at_fref -> same
Part C, posterior forward remap of the exact t[0] spins to f_ref, both backends,
  against the exact LAL-frame spins at t_ref (the inputs).

Background and the pre-fix numbers: wavenet/docs/v2_reference_epoch_guide/guide.pdf,
Tables 3-5. Run from the repository root (needs the [pe] extra):

    python examples/diag_spin_map_conventions.py
"""
# ruff: noqa: E402  (JAX platform/x64 must be set before importing jax)
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import gwsurrogate as gws

from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
from jax_nrsur7dq4_nn.constants import MTSUN_SI
from jax_nrsur7dq4_nn.forward_remap import forward_remap_t0_to_fref_batch
from jax_nrsur7dq4_nn.fref import find_input_spins_at_fref
from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import (
    find_input_spins_gwsur, forward_remap_t0_to_fref_gwsur_batch,
)

OMEGA_REF = 0.022
IOTA = np.pi / 3
T_OUT = np.arange(-4200.0, 90.0, 0.25)
F_REF_HZ = 20.0
M_SUN = OMEGA_REF / (np.pi * F_REF_HZ * MTSUN_SI)

CASES = {
    "aligned q=2":             (2.0, [0.0, 0.0, 0.5], [0.0, 0.0, -0.3]),
    "mild precession q=1.5":   (1.5, [0.3, 0.1, 0.2], [0.0, -0.1, 0.1]),
    "strong precession q=3.5": (3.5, [0.7, 0.0, 0.3], [-0.1, 0.0, 0.2]),
    "in-plane 0.8 q=4":        (4.0, [0.8, 0.0, 0.0], [0.0, 0.8, 0.0]),
}


def rotate_spin(v, phase):
    c, s = np.cos(phase), np.sin(phase)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c, v[2]])


def mm(h1, h2, phase_opt=True):
    ov = np.sum(h1 * np.conj(h2))
    ov = np.abs(ov) if phase_opt else np.real(ov)
    return 1 - ov / np.sqrt(np.sum(np.abs(h1) ** 2) * np.sum(np.abs(h2) ** 2))


def ang(u, v):
    return float(np.degrees(np.arccos(np.clip(
        np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def main():
    sur = gws.LoadSurrogate("NRSur7dq4")
    dyn = sur._sur_dimless.dynamics_sur
    model = NRSur7dq4NNModelGeometric()

    def nn(params, t_ref=None):
        kw = {} if t_ref is None else dict(t_ref=jnp.float64(t_ref), anchor_frame_at_tref=True)
        hp, hc = model(jnp.asarray(T_OUT), jnp.asarray(params, dtype=jnp.float64), IOTA, 0.0, **kw)
        return np.asarray(hp) - 1j * np.asarray(hc)

    print(f"omega_ref={OMEGA_REF} (M={M_SUN:.1f} Msun at {F_REF_HZ} Hz), iota=pi/3, phi_ref=0\n")
    print("Part B  NN vs gwsurrogate(f_ref): mismatch phase-optimised / fixed-phase")
    print(f"{'case':<25s} {'floor (t0 gauge)':>20s} {'gws backend':>20s} {'Newton backend':>20s}"
          f"   Newton: t_ref-gws, |s-s_true|, solver")
    rows_C = []
    for name, (q, cA, cB) in CASES.items():
        cA, cB = np.array(cA, float), np.array(cB, float)
        t_ref = dyn._get_t_from_omega(OMEGA_REF, q, cA, cB, 0.0, None)
        _, ph, a, b, _ = dyn(q, cA, cB, t_ref=t_ref)
        s_true = np.concatenate([[q], rotate_spin(a[0], ph[0]), rotate_spin(b[0], ph[0])])

        h_ref = np.asarray(sur(q, cA, cB, f_low=0.0, f_ref=OMEGA_REF / np.pi, times=T_OUT,
                               inclination=IOTA, phi_ref=0.0, units="dimensionless")[1])
        h_ref0 = np.asarray(sur(q, s_true[1:4], s_true[4:], f_low=0.0, times=T_OUT,
                                inclination=IOTA, phi_ref=0.0, units="dimensionless")[1])
        p_G, info_G = find_input_spins_gwsur(dyn, q, cA, cB, F_REF_HZ, M_SUN)
        p_N, info_N = find_input_spins_at_fref(model, q, cA, cB, OMEGA_REF / np.pi)
        p_N = np.asarray(p_N, float)

        cols = []
        for h_nn, h_gw in ((nn(s_true), h_ref0), (nn(p_G, info_G["t_ref"]), h_ref),
                           (nn(p_N, info_N["t_ref"]), h_ref)):
            cols.append(f"{mm(h_gw, h_nn):.1e} / {mm(h_gw, h_nn, False):.1e}")
        print(f"{name:<25s} " + " ".join(f"{c:>20s}" for c in cols)
              + f"   {info_N['t_ref'] - t_ref:+.1e} M, {np.linalg.norm(p_N - s_true):.4f}, "
                f"{info_N.get('solver')}")

        o_nn = forward_remap_t0_to_fref_batch(model, s_true[None], np.array([M_SUN]), F_REF_HZ)
        o_gw = forward_remap_t0_to_fref_gwsur_batch(dyn, s_true[None], np.array([M_SUN]), F_REF_HZ)
        res = {}
        for lab, o in (("NN backend", o_nn), ("gwsurrogate backend", o_gw)):
            x, y = np.asarray(o["chiA_at_fref"])[0], np.asarray(o["chiB_at_fref"])[0]
            res[lab] = (float(np.asarray(o["t_ref_M"])[0]) - t_ref, ang(x, cA),
                        ang(y, cB) if np.linalg.norm(cB) > 0 else 0.0,
                        np.degrees(np.arccos(np.clip(x[2] / np.linalg.norm(x), -1, 1))
                                   - np.arccos(cA[2] / np.linalg.norm(cA))))
        rows_C.append((name, res))

    print("\nPart C  forward remap of the exact t[0] spins to f_ref, vs the exact LAL-frame spins")
    print(f"{'case':<25s} {'backend':<20s} {'t_ref - gws':>12s} {'dir err A':>10s} "
          f"{'dir err B':>10s} {'tilt1 err':>10s}")
    for name, r in rows_C:
        for lab, (dt, eA, eB, et) in r.items():
            print(f"{name:<25s} {lab:<20s} {dt:+11.2e}M {eA:9.3f}d {eB:9.3f}d {et:+9.3f}d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
