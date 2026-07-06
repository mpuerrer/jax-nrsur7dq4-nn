"""
gwsurrogate-based spin-convention utilities (spins-at-t[0] ↔ spins-at-f_ref).

These helpers integrate the NRSur7dq4 spin equations of motion using
gwsurrogate's internal dynamics surrogate.  Because they require a gwsurrogate
dynamics-surrogate object (obtained by the caller), they live in the optional
parameter-estimation layer rather than the pure-JAX core::

    sur     = gwsurrogate.LoadSurrogate("NRSur7dq4")
    dyn_sur = sur._sur_dimless.dynamics_sur

Both functions are drop-in counterparts to the JAX/NN reference-frequency
helpers in :mod:`jax_nrsur7dq4_nn.fref` / :mod:`jax_nrsur7dq4_nn.forward_remap`
that avoid the NN spin-trajectory fit error on strongly-precessing systems.
"""

from __future__ import annotations

import numpy as np

from jax_nrsur7dq4_nn.fref import WaveformDomainError

# G M_sun / c^3 in seconds.
_MTSUN_SI: float = 4.925491025543576e-06


def find_input_spins_gwsur(
    dyn_sur,
    q: float,
    chiA_at_ref: np.ndarray,
    chiB_at_ref: np.ndarray,
    f_ref_Hz: float,
    M_total_Msun: float,
) -> tuple[np.ndarray, dict]:
    """Find model input parameters via gwsurrogate ODE backward integration.

    Drop-in replacement for :func:`jax_nrsur7dq4_nn.find_input_spins_at_fref_Hz`
    that uses gwsurrogate's internal dynamics surrogate to integrate the spin
    equations of motion backward from ``t_ref`` to ``t[0]``.  The returned t0
    spins are numerically identical to what ``gwsurrogate.NRSur7dq4(f_ref=...)``
    uses internally, so the JAX NN waveform evaluated at those spins agrees with
    gwsurrogate to the NN training residual level — without any Newton
    convergence issues for strongly-precessing configurations.

    Parameters
    ----------
    dyn_sur
        gwsurrogate dynamics surrogate object, obtained via::

            sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
            dyn_sur = sur._sur_dimless.dynamics_sur

    q            : mass ratio m1/m2, in [1, 4].
    chiA_at_ref  : (3,) spin of body A at f_ref.
    chiB_at_ref  : (3,) spin of body B at f_ref.
    f_ref_Hz     : reference GW frequency in Hz.
    M_total_Msun : total mass in solar masses.

    Returns
    -------
    params : (7,) ndarray [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
        Model input parameters with spins at t[0].
    info : dict
        ``t_ref`` (float, M), ``omega_ref`` (float, rad/M),
        ``f_ref_Hz``, ``M_total_Msun``, ``converged`` (always True),
        ``backend`` ("gwsurrogate").
    """
    M_sec = M_total_Msun * _MTSUN_SI
    omega_ref = float(np.pi * f_ref_Hz * M_sec)

    chiA = np.asarray(chiA_at_ref, dtype=np.float64)
    chiB = np.asarray(chiB_at_ref, dtype=np.float64)

    # Passing omega_low == omega_ref makes gwsurrogate return t_low == t_ref
    # (precessing_surrogate.py: it reuses t_ref instead of recomputing), so a
    # single __call__ yields both the spin trajectory and the reference time.
    # This drops the separate _get_t_from_omega call that previously recomputed
    # t_ref via the same private routine __call__ runs internally.
    try:
        _, _, chiA_traj, chiB_traj, t_low = dyn_sur(
            q, chiA.copy(), chiB.copy(),
            omega_ref=omega_ref, omega_low=omega_ref,
        )
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(
            "Could not evaluate the gwsurrogate dynamics surrogate. The "
            "gwsurrogate internal API may have changed, or the wrong object "
            "was passed. Obtain dyn_sur via: sur._sur_dimless.dynamics_sur"
        ) from exc
    except Exception as exc:
        # gwsurrogate raises a bare Exception when the request is outside the
        # surrogate's dynamics range — omega_ref below omega_0 ("too small!",
        # for a low-total-mass system whose waveform starts above this f_ref),
        # above omega_ref_max, or a spin magnitude > 1. Re-raise as a typed
        # domain error so callers can reject the point instead of crashing.
        raise WaveformDomainError(
            f"gwsurrogate spin remap out of domain for q={float(q):.4f}, "
            f"M_total={M_total_Msun:.2f} Msun, f_ref={f_ref_Hz:.3f} Hz "
            f"(omega_ref={omega_ref:.5f} 1/M): {exc}"
        ) from exc

    t_ref = float(t_low)
    params_out = np.concatenate([[float(q)], chiA_traj[0], chiB_traj[0]])
    info = {
        "t_ref": t_ref,
        "f_ref_Hz": f_ref_Hz,
        "M_total_Msun": M_total_Msun,
        "omega_ref": omega_ref,
        "converged": True,
        "backend": "gwsurrogate",
    }
    return params_out, info


def forward_remap_t0_to_fref_gwsur_batch(
    dyn_sur,
    params: np.ndarray,           # (N, 7)
    M_total_Msun: np.ndarray,     # (N,)
    f_ref_Hz: float = 20.0,
    progress: bool = False,
) -> dict[str, np.ndarray]:
    """Forward remap from spins-at-t[0] to spins-at-f_ref via gwsurrogate ODE.

    Drop-in counterpart to
    :func:`jax_nrsur7dq4_nn.forward_remap_t0_to_fref_batch` that uses
    gwsurrogate's dynamics surrogate (CPU, per-sample Python ODE) instead of
    the NN's predicted spin trajectory.  Output dict has the same keys, so
    downstream code is unchanged.

    When to prefer this over the NN forward path
    --------------------------------------------
    The NN's predicted spin/quaternion trajectory is fitted, not solved, and
    its accuracy on strongly-precessing configurations is the dominant error
    source for post-hoc forward remap.  This function bypasses that error by
    integrating gwsurrogate's actual NRSur7dq4 dynamics ODE — the same one
    used internally by ``gwsurrogate.NRSur7dq4(f_ref=...)`` and by
    :func:`find_input_spins_gwsur`.  Forward and backward gwsurrogate paths
    are inverses to integrator tolerance, so the two CLI flows
    (``--spin-convention t0`` post-remapped here vs ``--spin-convention fref``)
    should agree to numerical precision.

    Cost
    ----
    Each sample runs a serial Python ODE call into gwsurrogate (~30–100 ms
    on CPU), so a 10⁴-sample posterior is a few minutes — vs seconds for
    the JAX NN vmap.  Acceptable for one-shot post-hoc remapping.

    Parameters
    ----------
    dyn_sur
        gwsurrogate dynamics surrogate object, obtained via::

            sur = gwsurrogate.LoadSurrogate("NRSur7dq4")
            dyn_sur = sur._sur_dimless.dynamics_sur

    params : (N, 7) array
        ``[q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]`` per sample, with
        spins interpreted as the LAL-source frame at the surrogate's
        ``t_native[0]`` (i.e. the convention used by the NN as input).
    M_total_Msun : (N,) array — total mass per sample in solar masses.
    f_ref_Hz : float — target reference frequency in Hz.
    progress : bool — if True, print a one-line progress every 5% of samples.

    Returns
    -------
    dict with the same keys as
    :func:`jax_nrsur7dq4_nn.forward_remap_t0_to_fref_batch`:
      ``chiA_at_fref``, ``chiB_at_fref``, ``t_ref_M``, ``omega_at_fref``,
      ``q_ref``, ``orbphase_at_tref``, ``in_range``.

    Spins ``chiA_at_fref``, ``chiB_at_fref`` are in the coprecessing-at-t_ref
    frame (L̂(t_ref) = ẑ, x̂_copr at t_ref).  Note: this is NOT yet the "L̂=ẑ,
    n̂=x̂" frame consumed by ``SimInspiralTransformPrecessingWvf2PE`` — the two
    differ by a rotation about ẑ of ``orbphase_at_tref`` because
    ``init_orbphase=0`` is applied at t[0], not t_ref.  Callers that want the
    Wvf2PE-input frame must either rotate the spins by ``Rz(orbphase_at_tref)``
    themselves or use ``q_ref`` and ``orbphase_at_tref`` to compute a consistent
    ``(iota_tref, phase_tref)`` for the Wvf2PE call (see the
    ``remap_posterior_t0_to_fref`` script in this subpackage).
    """
    params = np.asarray(params, dtype=np.float64)
    M_total_Msun = np.asarray(M_total_Msun, dtype=np.float64)
    if params.ndim != 2 or params.shape[1] != 7:
        raise ValueError(f"params must be (N, 7); got {params.shape}")
    if M_total_Msun.shape != (params.shape[0],):
        raise ValueError(
            f"M_total_Msun must be (N,) with N={params.shape[0]}; "
            f"got {M_total_Msun.shape}"
        )

    # The dynamics surrogate's trajectory time grid is offset from dyn_sur.t
    # by the AB4 startup (3 fewer steps, with the first 3 nodes subsampled).
    # See _initialize in gwsurrogate's DynamicsSurrogate.
    t_full = np.asarray(dyn_sur.t, dtype=np.float64)
    t_traj = np.concatenate([t_full[:6:2], t_full[6:]])  # length L - 3

    n = params.shape[0]
    chiA_out = np.full((n, 3), np.nan, dtype=np.float64)
    chiB_out = np.full((n, 3), np.nan, dtype=np.float64)
    t_ref_arr = np.full(n, np.nan, dtype=np.float64)
    omega_at_fref = np.empty(n, dtype=np.float64)
    q_ref_out = np.full((n, 4), np.nan, dtype=np.float64)
    orbphase_at_tref_out = np.full(n, np.nan, dtype=np.float64)
    in_range = np.zeros(n, dtype=bool)

    M_sec = M_total_Msun * _MTSUN_SI
    omega_ref_per_sample = float(np.pi) * float(f_ref_Hz) * M_sec
    omega_at_fref[:] = omega_ref_per_sample

    # gwsurrogate's quaternion grid is the same length as orbphase / chiA_copr
    # (L - 3) but spans the full inertial trajectory (column 0 at t[0] is the
    # identity quaternion by virtue of ``init_quat=I``).
    print_step = max(1, n // 20) if progress else n + 1

    for i in range(n):
        q_i = float(params[i, 0])
        chiA_t0 = np.asarray(params[i, 1:4], dtype=np.float64)
        chiB_t0 = np.asarray(params[i, 4:7], dtype=np.float64)
        omega_ref = float(omega_ref_per_sample[i])

        # Forward integrate from t_native[0].  Default init_orbphase=0 (applied
        # at t[0]) makes the LAL source frame at t[0] coincide with the
        # coprecessing frame at t[0], so chiA_t0 enters the ODE in the correct
        # frame.  At later t the coprecessing frame's x-axis NO LONGER aligns
        # with n̂(t); the two differ by a rotation about ẑ of ``orbphase(t)``.
        try:
            quat_traj, orbphase, chiA_copr, chiB_copr, _ = dyn_sur(
                q_i, chiA_t0.copy(), chiB_t0.copy()
            )
        except Exception:
            in_range[i] = False
            if progress and (i + 1) % print_step == 0:
                print(f"    remap progress: {i + 1}/{n}", flush=True)
            continue

        # omega(t) = d(orbphase)/dt; numpy.gradient handles the boundaries.
        omega = np.gradient(np.asarray(orbphase, dtype=np.float64), t_traj)

        if omega_ref < omega[0] or omega_ref > omega[-1]:
            in_range[i] = False
            if progress and (i + 1) % print_step == 0:
                print(f"    remap progress: {i + 1}/{n}", flush=True)
            continue

        # Linear inversion of omega(t) at omega_ref (gwsurrogate convention).
        idx = int(np.searchsorted(omega, omega_ref, side="left"))
        idx = max(1, min(idx, len(omega) - 1))
        o0, o1 = omega[idx - 1], omega[idx]
        t0g, t1g = t_traj[idx - 1], t_traj[idx]
        frac = (omega_ref - o0) / max(o1 - o0, 1e-30)
        t_ref = float(t0g + frac * (t1g - t0g))
        t_ref_arr[i] = t_ref

        # Spins are in the coprecessing frame at t_ref (L̂(t_ref) = ẑ, x̂_copr at
        # t_ref).  Callers that want the Wvf2PE input frame ("L̂=ẑ, n̂=x̂") need
        # ``orbphase_at_tref`` to either rotate the spins or to recompute a
        # consistent ``(iota_tref, phase_tref)`` pair from N̂ in this frame.
        chiA_out[i] = [np.interp(t_ref, t_traj, chiA_copr[:, k]) for k in range(3)]
        chiB_out[i] = [np.interp(t_ref, t_traj, chiB_copr[:, k]) for k in range(3)]
        # Quaternion is on dyn_sur.t (length L); interpolate component-wise on
        # t_traj instead.  The trajectory length matches because gwsurrogate
        # subsamples the AB4 startup nodes for both quat and chiA_copr in the
        # same way.
        quat_traj_arr = np.asarray(quat_traj, dtype=np.float64)
        # Norm-preserving linear interpolation per component, then re-normalise.
        q_at_ref = np.array([
            np.interp(t_ref, t_traj, quat_traj_arr[k]) for k in range(4)
        ])
        q_norm = np.sqrt(np.sum(q_at_ref * q_at_ref))
        q_ref_out[i] = q_at_ref / max(q_norm, 1e-12)
        orbphase_at_tref_out[i] = np.interp(t_ref, t_traj, orbphase)
        in_range[i] = True

        if progress and (i + 1) % print_step == 0:
            print(f"    remap progress: {i + 1}/{n}", flush=True)

    return {
        "chiA_at_fref": chiA_out,
        "chiB_at_fref": chiB_out,
        "t_ref_M": t_ref_arr,
        "omega_at_fref": omega_at_fref,
        "q_ref": q_ref_out,
        "orbphase_at_tref": orbphase_at_tref_out,
        "in_range": in_range,
    }


__all__ = [
    "find_input_spins_gwsur",
    "forward_remap_t0_to_fref_gwsur_batch",
]
