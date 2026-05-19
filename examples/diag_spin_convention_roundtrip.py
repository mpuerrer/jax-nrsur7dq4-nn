#!/usr/bin/env python
"""Cartesian-spin round-trip diagnostic for the t0 ↔ f_ref remap pair.

The two CLI paths in ``bilby_run_nrsur7dq4nn.py``
(``--spin-convention t0`` + ``--post-remap`` vs ``--spin-convention fref``)
must agree because they sample two equivalent reparameterisations of
the same physical waveform.  For that to hold, the two remaps used
internally have to be inverses of each other:

    NN forward integration   :  s_t0  →  s_fref     (post-hoc remap)
    gwsurrogate backward ODE :  s_fref →  s_t0      (per-likelihood call)

This script samples N random ``(q, chiA, chiB, M_total, f_ref_Hz)`` in
the NRSur7dq4 validity range, treats ``(chiA, chiB)`` as ground-truth
spins at the surrogate's ``t[0]``, runs them through both legs of the
round trip, and reports component-wise differences.

The two surrogates (NN vs gwsurrogate's ``dyn_sur``) are not numerically
inverse to each other beyond their training-residual level, so this is
a *characterisation* — not a pass/fail.  The output includes:

  • distributional statistics of the round-trip error;
  • a 2D scatter of ``|Δχ|`` vs ``(q, χ_perp)`` to expose the
    strongly-precessing tail;
  • a list of samples where NN forward integration produced
    ``|χ| > 1`` (unphysical NN output);
  • a side-by-side plot of NN vs gwsur forward spin trajectories for
    the worst NN-blowup offender, both starting from the same s_t0.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--n-samples", type=int, default=200,
                   help="Number of random draws (default 200).")
    p.add_argument("--seed", type=int, default=0, help="RNG seed.")
    p.add_argument("--q-max", type=float, default=4.0,
                   help="Max mass ratio m1/m2 (default 4, NRSur7dq4 limit).")
    p.add_argument("--chi-max", type=float, default=0.8,
                   help="Max spin magnitude (default 0.8, NRSur7dq4 limit).")
    p.add_argument("--m-total-min", type=float, default=50.0,
                   help="Min total mass in Msun (default 50).")
    p.add_argument("--m-total-max", type=float, default=200.0,
                   help="Max total mass in Msun (default 200).")
    p.add_argument("--f-ref-hz-min", type=float, default=20.0,
                   help="Min f_ref in Hz (default 20).")
    p.add_argument("--f-ref-hz-max", type=float, default=20.0,
                   help="Max f_ref in Hz (default 20; set higher to "
                        "scan a range).")
    p.add_argument("--save", default=None,
                   help="Optional .npz path to save raw results.")
    p.add_argument("--plot-dir", default=None,
                   help="Optional output directory for diagnostic plots.")
    return p


def _draw_samples(rng: np.random.Generator, n: int, args) -> dict:
    """Uniform draws over the NRSur7dq4 validity box."""
    q = rng.uniform(1.0, args.q_max, size=n)

    def _spin_draw():
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        a = rng.uniform(0.0, args.chi_max, size=n)
        return v * a[:, None]

    chiA = _spin_draw()
    chiB = _spin_draw()
    M_total = rng.uniform(args.m_total_min, args.m_total_max, size=n)
    if args.f_ref_hz_min == args.f_ref_hz_max:
        f_ref = np.full(n, args.f_ref_hz_min)
    else:
        f_ref = rng.uniform(args.f_ref_hz_min, args.f_ref_hz_max, size=n)
    return dict(q=q, chiA=chiA, chiB=chiB, M_total=M_total, f_ref=f_ref)


def _summary(name, arr, mask):
    a = arr[mask]
    if len(a) == 0:
        return f"  {name}: (no valid samples)"
    return (f"  {name}: median={np.median(a):.3e}  "
            f"95%={np.quantile(a, 0.95):.3e}  "
            f"max={np.max(a):.3e}")


def _plot_2d_scatter(plot_dir, q, chi_perp, dchi_max, valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(
        q[valid], chi_perp[valid],
        c=np.log10(np.maximum(dchi_max[valid], 1e-12)),
        cmap="viridis", s=22, edgecolors="k", linewidths=0.3,
    )
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label(r"$\log_{10}\,\max(|\Delta\chi_A|, |\Delta\chi_B|)$")
    ax.set_xlabel("mass ratio q = m1/m2")
    ax.set_ylabel(r"in-plane spin proxy $\max(|\chi_{A,\perp}|, |\chi_{B,\perp}|)$")
    ax.set_title("Round-trip error vs precession proxy")
    fig.tight_layout()
    out = os.path.join(plot_dir, "roundtrip_dchi_vs_q_chiperp.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _plot_blowup_traj(plot_dir, idx, q, chiA_t0, chiB_t0, M_total, f_ref,
                     model, dyn_sur, label="blowup", title_prefix=None):
    """Plot NN vs gwsur forward spin trajectories from the same s_t0.

    ``label`` is used in the output filename (``{label}_traj_i{idx}.png``).
    ``title_prefix`` overrides the default suptitle prefix; defaults to
    "Worst NN-blowup offender" for backward compatibility.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax.numpy as jnp

    _MTSUN_SI = 4.925491025543576e-06

    params = jnp.array([float(q), *chiA_t0, *chiB_t0])
    dyn = model.get_dynamics(params)
    t_nn = np.asarray(dyn["t_native"])
    chiA_nn = np.asarray(dyn["chiA"])      # (3, T)
    chiB_nn = np.asarray(dyn["chiB"])
    omega_nn = np.asarray(dyn["omega"])    # (T,)

    # Where would the NN forward remap evaluate the spline?
    # t_ref is found by linear inversion of omega(t) at omega_ref.
    omega_ref = float(np.pi * f_ref * M_total * _MTSUN_SI)
    if omega_ref >= omega_nn[0]:
        idx_t = int(np.searchsorted(omega_nn, omega_ref, side="left"))
        idx_t = max(1, min(idx_t, len(omega_nn) - 1))
        o0, o1 = omega_nn[idx_t - 1], omega_nn[idx_t]
        t0_, t1_ = t_nn[idx_t - 1], t_nn[idx_t]
        frac = (omega_ref - o0) / max(o1 - o0, 1e-30)
        t_ref_M = float(t0_ + frac * (t1_ - t0_))
        t_ref_inside = (t_ref_M >= t_nn[0]) and (t_ref_M <= t_nn[-1])
    else:
        # omega_ref below omega(t_native[0]): extrapolation regime.
        # Reproduce the same arithmetic as _omega_to_tref_linear_jax to
        # show *where* the spline got evaluated.
        o0, o1 = omega_nn[0], omega_nn[1]
        t0_, t1_ = t_nn[0], t_nn[1]
        frac = (omega_ref - o0) / max(o1 - o0, 1e-30)
        t_ref_M = float(t0_ + frac * (t1_ - t0_))
        t_ref_inside = False

    # gwsurrogate forward from t[0]: pass omega_ref=None so dyn_sur
    # interprets the input spins as initial conditions at t[0].
    quat_g, orbphase_g, chiA_g, chiB_g, _ = dyn_sur(
        float(q), np.asarray(chiA_t0).copy(),
        np.asarray(chiB_t0).copy(), omega_ref=None,
    )
    chiA_g = np.asarray(chiA_g)            # (T_g, 3)
    chiB_g = np.asarray(chiB_g)
    t_g = np.asarray(dyn_sur.t)
    t_g_aligned = t_g[:chiA_g.shape[0]]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    comps = ("x", "y", "z")
    for k in range(3):
        ax = axes[0, k]
        ax.plot(t_nn, chiA_nn[k], label="NN", color="C0")
        ax.plot(t_g_aligned, chiA_g[:, k], label="gwsurrogate", color="C1",
                ls="--")
        ax.axvline(t_ref_M, color="r", lw=0.7, alpha=0.7,
                   label=f"t_ref={t_ref_M:.0f} M")
        ax.axvline(t_nn[0], color="k", lw=0.5, alpha=0.5)
        ax.set_ylabel(f"$\\chi_{{A,{comps[k]}}}$")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)

        ax = axes[1, k]
        ax.plot(t_nn, chiB_nn[k], color="C0")
        ax.plot(t_g_aligned, chiB_g[:, k], color="C1", ls="--")
        ax.axvline(t_ref_M, color="r", lw=0.7, alpha=0.7)
        ax.axvline(t_nn[0], color="k", lw=0.5, alpha=0.5)
        ax.set_ylabel(f"$\\chi_{{B,{comps[k]}}}$")
        ax.set_xlabel("t [M]")
        ax.grid(alpha=0.3)

    a1 = float(np.linalg.norm(chiA_t0))
    a2 = float(np.linalg.norm(chiB_t0))
    extrap = "OUTSIDE native grid (extrapolating)" if not t_ref_inside \
        else "inside native grid"
    prefix = title_prefix if title_prefix is not None \
        else "Worst NN-blowup offender"
    fig.suptitle(
        f"{prefix} (i={idx})  "
        f"q={q:.3f}  M={M_total:.1f}  f_ref={f_ref:.2f} Hz  "
        f"|chiA|={a1:.3f}  |chiB|={a2:.3f}\n"
        f"omega_ref = {omega_ref:.4f} rad/M, "
        f"omega(t_native[0]) = {float(omega_nn[0]):.4f} rad/M  →  "
        f"t_ref = {t_ref_M:.0f} M ({extrap})",
        fontsize=10,
    )
    fig.tight_layout()
    out = os.path.join(plot_dir, f"{label}_traj_i{idx}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)

    # Norms vs t (more compact)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_nn, np.linalg.norm(chiA_nn, axis=0), color="C0",
            label="NN  $|\\chi_A|$")
    ax.plot(t_nn, np.linalg.norm(chiB_nn, axis=0), color="C0", ls=":",
            label="NN  $|\\chi_B|$")
    ax.plot(t_g_aligned, np.linalg.norm(chiA_g, axis=1), color="C1", ls="--",
            label="gwsur $|\\chi_A|$")
    ax.plot(t_g_aligned, np.linalg.norm(chiB_g, axis=1), color="C1", ls="-.",
            label="gwsur $|\\chi_B|$")
    ax.axhline(1.0, color="r", lw=0.7, alpha=0.6, label="|χ|=1 (Kerr bound)")
    ax.axvline(t_ref_M, color="r", lw=0.7, alpha=0.7,
               label=f"t_ref={t_ref_M:.0f} M")
    ax.axvline(t_nn[0], color="k", lw=0.5, alpha=0.5,
               label=f"t_native[0]={t_nn[0]:.0f} M")
    ax.set_xlabel("t [M]")
    ax.set_ylabel("|χ|")
    extrap_str = "OUTSIDE native grid → extrapolation" if not t_ref_inside \
        else "inside native grid"
    ax.set_title(
        f"Spin magnitude vs t (i={idx})  —  "
        f"NN remap evaluates spline at t_ref ({extrap_str})"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out2 = os.path.join(plot_dir, f"{label}_norms_i{idx}.png")
    fig.savefig(out2, dpi=130)
    plt.close(fig)

    return out, out2


def main() -> int:
    args = _build_parser().parse_args()

    os.environ.setdefault("JAX_ENABLE_X64", "True")
    import jax
    jax.config.update("jax_enable_x64", True)

    from jax_nrsur7dq4_nn import (
        NRSur7dq4NNModelGeometric,
        forward_remap_t0_to_fref_batch,
    )
    from jax_nrsur7dq4_nn.fref import find_input_spins_gwsur

    print(f"Drawing {args.n_samples} samples (seed={args.seed}) ...",
          file=sys.stderr)
    rng = np.random.default_rng(args.seed)
    draws = _draw_samples(rng, args.n_samples, args)

    n = args.n_samples
    q = draws["q"]
    chiA_t0 = draws["chiA"]
    chiB_t0 = draws["chiB"]
    M_total = draws["M_total"]
    f_ref = draws["f_ref"]

    # ── Leg 1: NN forward t[0] → f_ref ──────────────────────────────────
    print("Forward-remapping (NN) t[0] → f_ref ...", file=sys.stderr)
    model = NRSur7dq4NNModelGeometric()

    chiA_fref = np.empty((n, 3))
    chiB_fref = np.empty((n, 3))
    in_range_fwd = np.empty(n, dtype=bool)

    params_t0 = np.empty((n, 7))
    params_t0[:, 0] = q
    params_t0[:, 1:4] = chiA_t0
    params_t0[:, 4:7] = chiB_t0

    unique_fref = np.unique(f_ref)
    for fr in unique_fref:
        mask = f_ref == fr
        out = forward_remap_t0_to_fref_batch(
            model, params_t0[mask], M_total[mask], f_ref_Hz=float(fr),
        )
        chiA_fref[mask] = out["chiA_at_fref"]
        chiB_fref[mask] = out["chiB_at_fref"]
        in_range_fwd[mask] = np.asarray(out["in_range"]).astype(bool)

    # NN-blowup detection: any |chi| > 1 in the NN's f_ref output is
    # unphysical (Kerr bound).  This is independent of the in_range flag,
    # which only checks ``omega_ref ≤ omega_max_safe``.
    norm_A_fref = np.linalg.norm(chiA_fref, axis=1)
    norm_B_fref = np.linalg.norm(chiB_fref, axis=1)
    blowup = (norm_A_fref > 1.0) | (norm_B_fref > 1.0)
    n_blowup = int(np.sum(blowup))

    # ── Leg 2: gwsurrogate backward f_ref → t[0] ───────────────────────
    print("Backward-remapping (gwsurrogate ODE) f_ref → t[0] ...",
          file=sys.stderr)
    import gwsurrogate
    sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
    dyn_sur = sur._sur_dimless.dynamics_sur

    chiA_t0_back = np.full((n, 3), np.nan)
    chiB_t0_back = np.full((n, 3), np.nan)
    bw_ok = np.zeros(n, dtype=bool)

    for i in range(n):
        try:
            params_back, _ = find_input_spins_gwsur(
                dyn_sur, float(q[i]), chiA_fref[i], chiB_fref[i],
                f_ref_Hz=float(f_ref[i]), M_total_Msun=float(M_total[i]),
            )
            chiA_t0_back[i] = params_back[1:4]
            chiB_t0_back[i] = params_back[4:7]
            bw_ok[i] = True
        except Exception as exc:
            print(f"  [sample {i}] gwsurrogate backward failed: {exc}",
                  file=sys.stderr)

    n_bw_fail = int(np.sum(~bw_ok))

    # ── Compare ─────────────────────────────────────────────────────────
    valid = bw_ok & in_range_fwd & ~blowup
    n_valid = int(np.sum(valid))
    print(f"\n=== Sample bookkeeping ({n} total) ===")
    print(f"  in_range_fwd OK         : {int(np.sum(in_range_fwd))}")
    print(f"  NN output |chi| > 1     : {n_blowup}")
    print(f"  gwsurrogate backward OK : {int(np.sum(bw_ok))}")
    print(f"  valid for stats         : {n_valid}")

    dA = chiA_t0_back - chiA_t0
    dB = chiB_t0_back - chiB_t0
    rA = np.linalg.norm(dA, axis=1)
    rB = np.linalg.norm(dB, axis=1)

    print("\n=== chiA round-trip error (s_t0_back − s_t0) ===")
    print(_summary("|Δchi_A|", rA, valid))
    for k, name in enumerate(("x", "y", "z")):
        print(_summary(f"|Δchi_A_{name}|", np.abs(dA[:, k]), valid))

    print("\n=== chiB round-trip error (s_t0_back − s_t0) ===")
    print(_summary("|Δchi_B|", rB, valid))
    for k, name in enumerate(("x", "y", "z")):
        print(_summary(f"|Δchi_B_{name}|", np.abs(dB[:, k]), valid))

    # In-plane spin proxy (precession driver), evaluated at t[0].
    chi_perp_A = np.linalg.norm(chiA_t0[:, :2], axis=1)
    chi_perp_B = np.linalg.norm(chiB_t0[:, :2], axis=1)
    chi_perp = np.maximum(chi_perp_A, chi_perp_B)
    dchi_max = np.maximum(rA, rB)

    print("\n=== Round-trip error stratified by precession proxy ===")
    print("  bin (chi_perp)        N      median |Δχ|   95th    max")
    bins = [0.0, 0.1, 0.3, 0.5, 0.8]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = valid & (chi_perp >= lo) & (chi_perp < hi)
        nm = int(np.sum(m))
        if nm == 0:
            print(f"  [{lo:.2f}, {hi:.2f})       0      —             —       —")
            continue
        print(f"  [{lo:.2f}, {hi:.2f})  {nm:5d}    "
              f"{np.median(dchi_max[m]):.3e}    "
              f"{np.quantile(dchi_max[m], 0.95):.3e}    "
              f"{np.max(dchi_max[m]):.3e}")

    # ── NN-blowup parameter list ────────────────────────────────────────
    if n_blowup:
        print(f"\n=== NN forward integration produced |χ| > 1 "
              f"({n_blowup} samples) ===")
        print("  i      q       M[Msun]   f_ref[Hz]  |chiA_t0|  |chiB_t0|  "
              "|chiA_fref|  |chiB_fref|")
        idx_blow = np.where(blowup)[0]
        order = np.argsort(np.maximum(norm_A_fref[idx_blow],
                                      norm_B_fref[idx_blow]))[::-1]
        for j in idx_blow[order]:
            print(f"  {j:5d}  {q[j]:.3f}  {M_total[j]:7.1f}  {f_ref[j]:8.2f}  "
                  f"{np.linalg.norm(chiA_t0[j]):8.3f}  "
                  f"{np.linalg.norm(chiB_t0[j]):8.3f}  "
                  f"{norm_A_fref[j]:10.3f}  {norm_B_fref[j]:10.3f}")
    else:
        print("\nNo NN-blowup samples in this draw.")

    # ── Worst valid offenders (where stats apply) ───────────────────────
    if n_valid > 0:
        worst_metric = np.where(valid, dchi_max, -np.inf)
        top = np.argsort(worst_metric)[::-1][:5]
        print("\n=== top 5 worst valid offenders (round-trip error) ===")
        for j in top:
            print(f"  i={j:5d}  q={q[j]:.3f}  M={M_total[j]:6.1f}  "
                  f"f_ref={f_ref[j]:.2f}  |chiA|={np.linalg.norm(chiA_t0[j]):.3f}  "
                  f"|chiB|={np.linalg.norm(chiB_t0[j]):.3f}  "
                  f"χ_perp={chi_perp[j]:.3f}  "
                  f"|Δchi_A|={rA[j]:.3e}  |Δchi_B|={rB[j]:.3e}")

    # ── Plots ──────────────────────────────────────────────────────────
    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)

        scatter_path = _plot_2d_scatter(
            args.plot_dir, q, chi_perp, dchi_max, valid,
        )
        print(f"\nSaved 2D scatter → {scatter_path}", file=sys.stderr)

        if n_blowup:
            # Worst blowup = largest output |χ|.
            idx_blow = np.where(blowup)[0]
            iworst = idx_blow[np.argmax(np.maximum(norm_A_fref[idx_blow],
                                                   norm_B_fref[idx_blow]))]
            p1, p2 = _plot_blowup_traj(
                args.plot_dir, int(iworst),
                float(q[iworst]), chiA_t0[iworst], chiB_t0[iworst],
                float(M_total[iworst]), float(f_ref[iworst]),
                model, dyn_sur,
                label="blowup",
                title_prefix="Worst NN-blowup offender",
            )
            print(f"Saved blowup trajectory plots → {p1}, {p2}",
                  file=sys.stderr)
        else:
            print("(no blowup samples)", file=sys.stderr)

        # Also plot the worst valid offender (largest round-trip error
        # among in-range, non-blowup, gwsur-OK samples).  After the
        # forward-remap fix this is the dynamics-residual gap, not a
        # blowup, so the NN and gwsur curves should track closely.
        if n_valid > 0:
            iworst_valid = int(np.argmax(np.where(valid, dchi_max, -np.inf)))
            p1, p2 = _plot_blowup_traj(
                args.plot_dir, iworst_valid,
                float(q[iworst_valid]),
                chiA_t0[iworst_valid], chiB_t0[iworst_valid],
                float(M_total[iworst_valid]), float(f_ref[iworst_valid]),
                model, dyn_sur,
                label="worst_valid",
                title_prefix="Worst valid offender (largest |Δχ| round-trip error)",
            )
            print(f"Saved worst-valid trajectory plots → {p1}, {p2}",
                  file=sys.stderr)

    if args.save:
        np.savez(
            args.save,
            q=q, chiA_t0=chiA_t0, chiB_t0=chiB_t0,
            M_total=M_total, f_ref=f_ref,
            chiA_fref=chiA_fref, chiB_fref=chiB_fref,
            chiA_t0_back=chiA_t0_back, chiB_t0_back=chiB_t0_back,
            in_range_fwd=in_range_fwd, bw_ok=bw_ok, blowup=blowup,
        )
        print(f"Saved raw results to {args.save}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
