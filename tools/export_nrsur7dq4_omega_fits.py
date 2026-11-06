#!/usr/bin/env python
"""Export NRSur7dq4's per-node orbital-frequency fits for the reference-time rule.

gwsurrogate and LALSuite define the reference time of NRSur7dq4 by evaluating the
dynamics surrogate's omega fit at every full time node with the input spins held
fixed, and linearly interpolating the first crossing of omega_ref
(``DynamicsSurrogate._get_t_from_omega``). This script writes exactly the data that
rule needs, so :mod:`jax_nrsur7dq4_nn.nrsur_tref` can reproduce it in JAX:

  t_full       (230,)          full node times (the 233 dynamics nodes minus the
                               RK4 half-nodes 1, 3, 5), in units of M
  orders       (230, NMAX, 7)  basis-function exponents per term (int8, zero padded)
  coefs        (230, NMAX)     fit coefficients (float64, zero padded)
  q_fit_offset, q_fit_slope    map log(q) to the fit's [-1, 1] range
  omega_ref_max                largest allowed omega_ref (``omega_ref_max_model``)

Requires gwsurrogate with the NRSur7dq4 data file. Run from the repository root:

    python tools/export_nrsur7dq4_omega_fits.py
"""
from __future__ import annotations

import pathlib

import numpy as np

import gwsurrogate

OUT = (pathlib.Path(__file__).resolve().parents[1]
       / "src" / "jax_nrsur7dq4_nn" / "data" / "nrsur7dq4_omega_fits.npz")


def main() -> None:
    dyn = gwsurrogate.LoadSurrogate("NRSur7dq4")._sur_dimless.dynamics_sur
    t_all = np.asarray(dyn.t, dtype=np.float64)
    full_idx = [i for i in range(len(t_all)) if i not in (1, 3, 5)]
    q_off, q_slope, q_max_order, chi_max_order = dyn._get_fit_settings()
    assert (q_max_order, chi_max_order) == (3, 2), (q_max_order, chi_max_order)

    fits = [dyn.fit_data[i]["omega"] for i in full_idx]
    nmax = max(len(f["coefs"]) for f in fits)
    orders = np.zeros((len(full_idx), nmax, 7), dtype=np.int8)
    coefs = np.zeros((len(full_idx), nmax), dtype=np.float64)
    for k, f in enumerate(fits):
        n = len(f["coefs"])
        orders[k, :n] = np.asarray(f["bfOrders"], dtype=np.int8)
        coefs[k, :n] = np.asarray(f["coefs"], dtype=np.float64)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        t_full=t_all[full_idx],
        orders=orders,
        coefs=coefs,
        q_fit_offset=np.float64(q_off),
        q_fit_slope=np.float64(q_slope),
        omega_ref_max=np.float64(dyn.omega_ref_max_model),
        source=np.array(f"gwsurrogate {gwsurrogate.__version__}, NRSur7dq4 dynamics "
                        "surrogate, omega fits at the 230 full nodes"),
    )
    n_coef = sum(len(f["coefs"]) for f in fits)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} kB): "
          f"{len(full_idx)} nodes, {n_coef} coefficients, NMAX={nmax}")


if __name__ == "__main__":
    main()
