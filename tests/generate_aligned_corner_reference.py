#!/usr/bin/env python
"""Write the NRSur7dq4 reference for the aligned-corner regression test.

Weights before version 1.1 failed badly where both spins point nearly along
the orbital angular momentum with |chi| -> 0.8 at q ~ 1 or 4: the training
sampler almost never visited that corner. ``tests/test_aligned_corner.py``
checks the network pieces there against NRSur7dq4 itself. This script stores
the NRSur7dq4 side, so the test needs neither gwsurrogate nor LAL data and runs
in CI with the weights alone.

For every grid point (q, chiA = chiB = (0, 0, c)) it stores, on the inspiral
(t < 0) part of NRSur7dq4's dynamics nodes, which are the network's native grid
(K = 182 of the 230 nodes):

  chi       (N, 6, K)  co-precessing spins chiA, chiB          float32
  quat      (N, 4, K)  co-precessing frame quaternion          float32
  orbphase  (N, K)     orbital phase, zero at the first node   float64
  h_coorb   (N, 2, K)  co-orbital (2,2) and (3,3) modes        complex64

Only the inspiral is stored: that is where the test bounds the errors, and it
keeps the file small.

Run deliberately, and commit the output, only when the grid changes:

    python tests/generate_aligned_corner_reference.py

Needs gwsurrogate (the ``[pe]`` extra) with the NRSur7dq4 data file.
"""

from __future__ import annotations

import json
import os

import numpy as np

import gwsurrogate
from gwsurrogate.new.precessing_surrogate import (
    _splinterp_Cwrapper,
    coorb_spins_from_copr_spins,
    splinterp_many,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "golden", "aligned_corner_nrsur7dq4.npz")

Q_VALUES = (1.0, 1.05, 1.11, 3.9, 4.0)
CHI_Z = (0.75, 0.78, 0.79, 0.80, -0.75, -0.78, -0.79, -0.80)
MODES = ((2, 2), (3, 3))


def _rows(x, n):
    x = np.asarray(x, dtype=np.float64)
    return x if x.shape[0] == n else x.T


def reference(sur, q, c):
    chi = np.array([0.0, 0.0, c])
    quat, orbphase, chiA, chiB, _ = sur.dynamics_sur(
        q, chi.copy(), chi.copy(), init_orbphase=0, init_quat=None,
        t_ref=None, omega_ref=None, omega_low=None)
    quat, chiA, chiB = _rows(quat, 4), _rows(chiA, 3), _rows(chiB, 3)
    tds, tc = sur.tds, sur.t_coorb
    # Co-orbital modes as gwsurrogate evaluates them: dynamics splined to the
    # co-orbital grid, spins rotated into the co-orbital frame, mode fits
    # evaluated there, then splined back to the dynamics nodes.
    a, b = splinterp_many(tc, tds, chiA), splinterp_many(tc, tds, chiB)
    phi_c = _splinterp_Cwrapper(tc, tds, np.asarray(orbphase, dtype=np.float64))
    a_c, b_c = coorb_spins_from_copr_spins(a.T, b.T, phi_c)
    h = sur.coorb_sur(q, a_c, b_c, ellMax=4)
    modes = []
    for ell, m in MODES:
        k = ell * (ell + 1) - 4 + m
        modes.append(_splinterp_Cwrapper(tds, tc, h[k].real)
                     + 1j * _splinterp_Cwrapper(tds, tc, h[k].imag))
    return (np.concatenate([chiA, chiB]), quat,
            np.asarray(orbphase, dtype=np.float64) - float(orbphase[0]),
            np.stack(modes))


def main() -> None:
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")._sur_dimless
    grid = [(q, c) for c in CHI_Z for q in Q_VALUES]
    out = {k: [] for k in ("chi", "quat", "orbphase", "h_coorb")}
    for q, c in grid:
        for key, val in zip(out, reference(sur, q, c)):
            out[key].append(val)
    meta = {
        "source": f"gwsurrogate {gwsurrogate.__version__}, NRSur7dq4 dynamics_sur / coorb_sur",
        "modes": [list(lm) for lm in MODES],
        "gauge": "orbphase = 0 and quat = identity at the first node (the network's t0 gauge)",
    }
    ins = np.asarray(sur.tds) < 0
    np.savez_compressed(
        OUT,
        q=np.array([g[0] for g in grid]),
        chi_z=np.array([g[1] for g in grid]),
        t=np.asarray(sur.tds, dtype=np.float64)[ins],
        chi=np.array(out["chi"])[:, :, ins].astype(np.float32),
        quat=np.array(out["quat"])[:, :, ins].astype(np.float32),
        orbphase=np.array(out["orbphase"])[:, ins],
        h_coorb=np.array(out["h_coorb"])[:, :, ins].astype(np.complex64),
        _meta=np.asarray(json.dumps(meta)),
    )
    print(f"Wrote {OUT} ({len(grid)} points, {os.path.getsize(OUT) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
