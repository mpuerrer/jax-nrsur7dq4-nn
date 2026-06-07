"""
Reference-frequency and reference-time spin solver.

Given desired spin vectors at a user-chosen GW reference frequency (or time),
find the model input parameters that produce those spins at the reference
point.  Uses Newton's method with JAX-computed Jacobians.

Public API
----------
find_input_spins_at_fref
    Spins specified at a GW frequency in geometric units (1/M).
find_input_spins_at_fref_Hz
    Convenience wrapper with f_ref in Hz and total mass in solar masses.
find_input_spins_at_tref
    Spins specified at a time in units of M.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from jax_nrsur7dq4_nn.spline import _build_spline_coeffs, _eval_spline

if TYPE_CHECKING:
    from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric


# ── Constants ────────────────────────────────────────────────────────────

MTSUN_SI: float = 4.925491025543576e-06
"""G * M_sun / c^3 in seconds — converts solar masses to geometric time."""


# ── Exceptions ───────────────────────────────────────────────────────────


class WaveformDomainError(ValueError):
    """Raised when a spin/frequency request is outside the surrogate's domain.

    Covers parameter points the surrogate genuinely cannot represent — mass
    ratio or spin magnitude out of range, or a reference frequency below the
    surrogate's start frequency / above its safe inspiral cutoff. The surrogate
    has a fixed duration in geometric units, so its start frequency in Hz scales
    as ``1/M``: for a *low*-total-mass system the waveform begins above a fixed
    ``f_ref`` (e.g. 20 Hz), so ``omega_ref = pi * f_ref * M_sec`` falls below
    ``omega_0`` and the spins cannot be requested there.

    Subclasses :class:`ValueError` so existing ``pytest.raises(ValueError, ...)``
    checks and any ValueError-based callers keep working. Callers such as the
    bilby source model can catch this specific type to *reject* a parameter
    point (return ``None`` → ``-inf`` log-likelihood) instead of crashing the
    whole run.
    """


# ── Internal helpers ─────────────────────────────────────────────────────

_OMEGA_SAFETY_FRACTION: float = 0.8
"""Fraction of the peak orbital frequency used as the safe upper bound.

The NN-predicted omega(t) can oscillate near and after merger.  We cap the
usable inspiral range at this fraction of the global peak to stay well
within the smooth, monotonic inspiral regime.
"""


def _safe_inspiral_range(omega: Array) -> tuple[int, float]:
    """Return the end index and max safe omega for spline inversion.

    Strategy:
      1. Find the global peak of omega (the merger/ringdown peak).
      2. Compute ``omega_max_safe = _OMEGA_SAFETY_FRACTION * omega_peak``.
      3. Walk forward from the start to find the last index where
         ``omega <= omega_max_safe``.  This avoids late-inspiral
         oscillations that break the monotonic-inversion assumption.

    Returns
    -------
    n_safe : int
        One past the last usable index (i.e. ``omega[:n_safe]`` is the
        usable portion).
    omega_max_safe : float
        The safe upper bound on omega_ref.
    """
    omega_np = np.asarray(omega)
    omega_peak = float(omega_np.max())
    omega_max_safe = _OMEGA_SAFETY_FRACTION * omega_peak

    # Last index where omega is still below the safe cap
    below = np.where(omega_np <= omega_max_safe)[0]
    idx_last = int(below[-1]) if len(below) > 0 else 0
    n_safe = idx_last + 1  # exclusive end

    return n_safe, omega_max_safe


def _omega_to_tref(
    t_native: Array,
    omega: Array,
    omega_ref: float,
    n_safe: int | None = None,
) -> Array:
    """Invert omega(t) to find t at a given omega_ref.

    Uses cubic spline interpolation of the inverse function t(omega)
    over the safe inspiral portion (up to ``_OMEGA_SAFETY_FRACTION``
    of the peak frequency).

    Parameters
    ----------
    n_safe : int, optional
        Precomputed end index from :func:`_safe_inspiral_range`.  If
        *None*, it is computed from *omega* (requires concrete values,
        not JAX tracers).

    Returns a scalar JAX array (differentiable w.r.t. omega values).
    """
    if n_safe is None:
        n_safe, _ = _safe_inspiral_range(omega)
    omega_insp = omega[:n_safe]
    t_insp = t_native[:n_safe].astype(jnp.float64)
    omega_insp_f64 = omega_insp.astype(jnp.float64)

    # Build spline of the *inverse* function: t(omega)
    coeffs = _build_spline_coeffs(omega_insp_f64, t_insp)
    t_ref = _eval_spline(
        jnp.atleast_1d(jnp.float64(omega_ref)),
        omega_insp_f64, t_insp, coeffs,
    )
    return t_ref[0]


def _omega_to_tref_linear(
    t_native: Array,
    omega: Array,
    omega_ref: float,
    n_safe: int | None = None,
) -> float:
    """Invert omega(t) with gwsurrogate/LAL-style linear interpolation.

    gwsurrogate's NRSur7dq4 dynamics code finds the first full time node whose
    orbital frequency exceeds ``omega_ref`` and then linearly interpolates in
    ``(omega, t)`` between that node and the preceding one.  Use this for the
    reference-frequency convention where ``t_ref`` is fixed by the requested
    reference-spin state rather than by the solved NN input spins.
    """
    if n_safe is None:
        n_safe, _ = _safe_inspiral_range(omega)

    t_np = np.asarray(t_native[:n_safe], dtype=np.float64)
    omega_np = np.asarray(omega[:n_safe], dtype=np.float64)
    omega_ref_f = float(omega_ref)

    above = np.where(omega_np > omega_ref_f)[0]
    if len(above) == 0:
        raise ValueError(
            f"omega_ref={omega_ref_f:.6f} is above the sampled inspiral range."
        )

    i_hi = int(above[0])
    if i_hi == 0:
        return float(t_np[0])
    i_lo = i_hi - 1

    omega_lo = float(omega_np[i_lo])
    omega_hi = float(omega_np[i_hi])
    if omega_hi == omega_lo:
        return float(t_np[i_lo])

    return float(
        (t_np[i_lo] * (omega_hi - omega_ref_f)
         + t_np[i_hi] * (omega_ref_f - omega_lo))
        / (omega_hi - omega_lo)
    )


def _spins_at_time(
    t_native: Array,
    chiA: Array,
    chiB: Array,
    t_ref: Array,
) -> tuple[Array, Array]:
    """Interpolate spin trajectories at a single time point.

    Parameters
    ----------
    t_native : (T,) float64
    chiA     : (3, T) float32
    chiB     : (3, T) float32
    t_ref    : scalar float64

    Returns
    -------
    chiA_ref, chiB_ref : (3,) float32 each.
    """
    t_q = jnp.atleast_1d(t_ref.astype(jnp.float64))
    t_nat = t_native.astype(jnp.float64)

    def _interp_component(y):
        y64 = y.astype(jnp.float64)
        c = _build_spline_coeffs(t_nat, y64)
        return _eval_spline(t_q, t_nat, y64, c)[0].astype(jnp.float32)

    chiA_ref = jax.vmap(_interp_component)(chiA)  # (3,)
    chiB_ref = jax.vmap(_interp_component)(chiB)  # (3,)
    return chiA_ref, chiB_ref


def _validate_inputs(q: float, chiA: Array, chiB: Array) -> None:
    """Check parameter bounds."""
    if q < 1.0 or q > 4.0:
        raise WaveformDomainError(f"Mass ratio q={q} out of range [1, 4].")
    chiA_np = np.asarray(chiA)
    chiB_np = np.asarray(chiB)
    for name, chi in [("chiA", chiA_np), ("chiB", chiB_np)]:
        if np.any(np.abs(chi) > 0.8):
            raise WaveformDomainError(
                f"|{name}| components must be <= 0.8, got {chi}."
            )


def _validate_omega_ref(omega_ref: float, omega: Array) -> None:
    """Check that omega_ref is within the safe inspiral range."""
    _, omega_max_safe = _safe_inspiral_range(omega)
    omega_min = float(omega[0])
    omega_peak = float(np.asarray(omega).max())
    f_gw_max = omega_max_safe / np.pi
    if omega_ref < omega_min:
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.6f} is below the model's minimum "
            f"orbital frequency {omega_min:.6f} (1/M). "
            f"Try a higher reference frequency."
        )
    if omega_ref > omega_max_safe:
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.6f} exceeds the safe inspiral cutoff "
            f"{omega_max_safe:.6f} (1/M) "
            f"({100*_OMEGA_SAFETY_FRACTION:.0f}% of peak omega "
            f"{omega_peak:.4f}). "
            f"Maximum safe GW frequency: f_GW = {f_gw_max:.6f} (1/M). "
            f"Try a lower reference frequency."
        )


def _validate_tref(t_ref: float, t_native: Array) -> None:
    """Check that t_ref is within the native grid range."""
    t_min = float(t_native[0])
    t_max = float(t_native[-1])
    if t_ref < t_min or t_ref > t_max:
        raise WaveformDomainError(
            f"t_ref={t_ref:.1f} is outside the model's time range "
            f"[{t_min:.1f}, {t_max:.1f}] (M)."
        )


# ── Newton solver core ───────────────────────────────────────────────────

def _solve_newton(
    residual_fn,
    chi_init: Array,
    max_iter: int,
    tol: float,
    verbose: bool,
    *,
    max_backtrack: int = 8,
    spin_bound: float = 0.8,
) -> tuple[Array, dict]:
    """Run damped Newton's method on a 6-d residual function.

    Uses a simple backtracking line search: if a full Newton step increases
    ``||residual||`` or pushes any spin component outside ``[-spin_bound,
    spin_bound]``, the step length is halved (up to ``max_backtrack`` times)
    until progress is made.  This keeps the solver stable for strongly
    precessing configurations where the naive Newton step overshoots the
    valid spin region and the NN then produces garbage.

    Parameters
    ----------
    residual_fn    : callable (6,) -> (6,) — the residual to zero out.
    chi_init       : (6,) initial guess.
    max_iter       : maximum outer iterations.
    tol            : convergence tolerance on ||residual||.
    verbose        : print iteration info.
    max_backtrack  : halving steps per iteration before giving up.
    spin_bound     : reject steps that push |chi_i| above this value.

    Returns
    -------
    chi_solution : (6,) array.
    info         : dict with convergence diagnostics.
    """
    jac_fn = jax.jacobian(residual_fn)

    chi = chi_init.astype(jnp.float64)
    r = residual_fn(chi).astype(jnp.float64)
    residual_norm = float(jnp.linalg.norm(r))
    converged = False
    i = 0

    for i in range(max_iter):
        if verbose:
            print(f"  Newton iter {i}: ||residual|| = {residual_norm:.3e}")

        if residual_norm < tol:
            converged = True
            break

        J = jac_fn(chi).astype(jnp.float64)  # (6, 6)
        try:
            delta = jnp.linalg.solve(J, r)
        except Exception:
            warnings.warn(
                "Jacobian is singular at Newton iteration "
                f"{i}. Returning current best estimate.",
                stacklevel=3,
            )
            break

        # Backtracking: accept the first step that is in-bounds and that
        # decreases the residual norm.
        step = 1.0
        accepted = False
        for _k in range(max_backtrack + 1):
            chi_trial = chi - step * delta
            if float(jnp.max(jnp.abs(chi_trial))) > spin_bound:
                step *= 0.5
                continue
            r_trial = residual_fn(chi_trial).astype(jnp.float64)
            norm_trial = float(jnp.linalg.norm(r_trial))
            if jnp.isfinite(norm_trial) and norm_trial < residual_norm:
                chi = chi_trial
                r = r_trial
                residual_norm = norm_trial
                accepted = True
                break
            step *= 0.5

        if not accepted:
            warnings.warn(
                f"Newton line search stalled at iteration {i} "
                f"(||residual|| = {residual_norm:.3e}). Returning current estimate.",
                stacklevel=3,
            )
            break

    if not converged and residual_norm >= tol:
        warnings.warn(
            f"Newton solver did not converge after {max_iter} iterations "
            f"(||residual|| = {residual_norm:.3e}, tol = {tol:.1e}).",
            stacklevel=3,
        )

    info = {
        "converged": converged,
        "n_iter": i + 1 if not converged else i,
        "residual_norm": residual_norm,
    }
    return chi.astype(jnp.float32), info


# ── Public API ───────────────────────────────────────────────────────────

def find_input_spins_at_tref(
    model: "NRSur7dq4NNModelGeometric",
    q: float,
    chiA_at_ref: Array,
    chiB_at_ref: Array,
    t_ref: float,
    *,
    max_iter: int = 20,
    tol: float = 1e-6,
    verbose: bool = False,
) -> tuple[Array, dict]:
    """Find model input parameters for spins specified at a reference time.

    Parameters
    ----------
    model       : loaded NRSur7dq4NNModel (geometric or physical).
    q           : mass ratio m1/m2, in [1, 4].
    chiA_at_ref : (3,) spin components of body A at t_ref.
    chiB_at_ref : (3,) spin components of body B at t_ref.
    t_ref       : reference time in units of M (must be within model range).
    max_iter    : maximum Newton iterations (default 20).
    tol         : convergence tolerance on ||residual|| (default 1e-8).
    verbose     : print iteration diagnostics.

    Returns
    -------
    params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
        Model input parameters.  Pass directly to ``model(t_out, params)``.
    info : dict
        ``converged`` (bool), ``n_iter`` (int), ``residual_norm`` (float),
        ``t_ref`` (float).
    """
    chiA_at_ref = jnp.asarray(chiA_at_ref, dtype=jnp.float32)
    chiB_at_ref = jnp.asarray(chiB_at_ref, dtype=jnp.float32)
    chi_target = jnp.concatenate([chiA_at_ref, chiB_at_ref])  # (6,)

    _validate_inputs(q, chiA_at_ref, chiB_at_ref)

    # Quick check: get dynamics with the initial guess to validate t_ref
    q_arr = jnp.float32(q)
    init_params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_target])
    dyn0 = model.get_dynamics(init_params)
    _validate_tref(t_ref, dyn0["t_native"])

    t_ref_arr = jnp.float64(t_ref)

    def residual_fn(chi_6):
        params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)])
        dyn = model.get_dynamics(params)
        chiA_ref, chiB_ref = _spins_at_time(
            dyn["t_native"], dyn["chiA"], dyn["chiB"], t_ref_arr,
        )
        return jnp.concatenate([chiA_ref, chiB_ref]) - chi_target

    chi_init = chi_target.astype(jnp.float64)
    chi_sol, info = _solve_newton(residual_fn, chi_init, max_iter, tol, verbose)

    info["t_ref"] = t_ref
    params_out = jnp.concatenate([jnp.atleast_1d(q_arr), chi_sol])
    return params_out, info


def find_input_spins_at_fref(
    model: "NRSur7dq4NNModelGeometric",
    q: float,
    chiA_at_ref: Array,
    chiB_at_ref: Array,
    f_ref: float,
    *,
    max_iter: int = 20,
    tol: float = 1e-6,
    verbose: bool = False,
    t_ref_strategy: str = "reference",
    t_ref_interpolation: str = "linear",
) -> tuple[Array, dict]:
    """Find model input parameters for spins specified at a GW reference frequency.

    Parameters
    ----------
    model       : loaded NRSur7dq4NNModel (geometric or physical).
    q           : mass ratio m1/m2, in [1, 4].
    chiA_at_ref : (3,) spin components of body A at f_ref.
    chiB_at_ref : (3,) spin components of body B at f_ref.
    f_ref       : reference GW frequency in geometric units (1/M).
        Related to the orbital angular frequency by ``omega_ref = pi * f_ref``.
        To convert from Hz, use :func:`find_input_spins_at_fref_Hz`.
    max_iter    : maximum Newton iterations (default 20).
    tol         : convergence tolerance on ||residual|| (default 1e-8).
    verbose     : print iteration diagnostics.
    t_ref_strategy : {"reference", "candidate"}
        How to determine the reference time used by the spin remap.
        ``"reference"`` (default) matches gwsurrogate/LAL NRSur7dq4:
        compute ``t_ref`` once from the requested spins-at-``f_ref`` state,
        then solve for NN input spins at that fixed time. ``"candidate"``
        preserves the older internal round-trip behavior where ``t_ref`` is
        recomputed from each candidate NN input spin vector during Newton.
    t_ref_interpolation : {"linear", "spline"}
        Interpolation used for the fixed ``"reference"`` strategy.
        ``"linear"`` matches gwsurrogate's omega-to-time lookup.

    Returns
    -------
    params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
        Model input parameters.  Pass directly to ``model(t_out, params)``.
    info : dict
        ``converged`` (bool), ``n_iter`` (int), ``residual_norm`` (float),
        ``t_ref`` (float), ``omega_ref`` (float).
    """
    chiA_at_ref = jnp.asarray(chiA_at_ref, dtype=jnp.float32)
    chiB_at_ref = jnp.asarray(chiB_at_ref, dtype=jnp.float32)
    chi_target = jnp.concatenate([chiA_at_ref, chiB_at_ref])  # (6,)

    _validate_inputs(q, chiA_at_ref, chiB_at_ref)

    omega_ref = jnp.pi * f_ref

    # Validate omega_ref against initial-guess dynamics
    q_arr = jnp.float32(q)
    init_params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_target])
    dyn0 = model.get_dynamics(init_params)
    _validate_omega_ref(float(omega_ref), dyn0["omega"])

    if t_ref_strategy not in {"reference", "candidate"}:
        raise ValueError(
            "t_ref_strategy must be either 'reference' or 'candidate', "
            f"got {t_ref_strategy!r}."
        )
    if t_ref_interpolation not in {"linear", "spline"}:
        raise ValueError(
            "t_ref_interpolation must be either 'linear' or 'spline', "
            f"got {t_ref_interpolation!r}."
        )

    # Precompute inspiral cutoff index from concrete omega values. For the
    # candidate strategy this is a structural constant — it must not be
    # recomputed inside the traced residual function (JAX tracers are not
    # convertible to NumPy arrays).
    n_safe, _ = _safe_inspiral_range(dyn0["omega"])

    if t_ref_interpolation == "linear":
        t_ref_init = jnp.float64(
            _omega_to_tref_linear(
                dyn0["t_native"], dyn0["omega"], float(omega_ref), n_safe=n_safe,
            )
        )
    else:
        t_ref_init = _omega_to_tref(
            dyn0["t_native"], dyn0["omega"], omega_ref, n_safe=n_safe,
        )

    if float(t_ref_init) > -50.0:
        warnings.warn(
            f"Reference frequency corresponds to t_ref/M = {float(t_ref_init):.1f}, "
            "which is close to merger. Results may be less accurate.",
            stacklevel=2,
        )

    if t_ref_strategy == "reference":
        t_ref_fixed = t_ref_init

        def residual_fn(chi_6):
            params = jnp.concatenate(
                [jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)]
            )
            dyn = model.get_dynamics(params)
            chiA_ref, chiB_ref = _spins_at_time(
                dyn["t_native"], dyn["chiA"], dyn["chiB"], t_ref_fixed,
            )
            return jnp.concatenate([chiA_ref, chiB_ref]) - chi_target

    else:

        def residual_fn(chi_6):
            params = jnp.concatenate(
                [jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)]
            )
            dyn = model.get_dynamics(params)
            t_ref = _omega_to_tref(
                dyn["t_native"], dyn["omega"], omega_ref, n_safe=n_safe,
            )
            chiA_ref, chiB_ref = _spins_at_time(
                dyn["t_native"], dyn["chiA"], dyn["chiB"], t_ref,
            )
            return jnp.concatenate([chiA_ref, chiB_ref]) - chi_target

    chi_init = chi_target.astype(jnp.float64)
    chi_sol, info = _solve_newton(residual_fn, chi_init, max_iter, tol, verbose)

    if t_ref_strategy == "reference":
        t_ref_final = t_ref_init
    else:
        # Compute final t_ref for the solution.
        final_params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_sol])
        dyn_final = model.get_dynamics(final_params)
        t_ref_final = _omega_to_tref(
            dyn_final["t_native"], dyn_final["omega"], omega_ref, n_safe=n_safe,
        )

    info["t_ref"] = float(t_ref_final)
    info["omega_ref"] = float(omega_ref)
    info["t_ref_strategy"] = t_ref_strategy
    info["t_ref_interpolation"] = t_ref_interpolation
    params_out = jnp.concatenate([jnp.atleast_1d(q_arr), chi_sol])
    return params_out, info


def find_input_spins_gwsur(
    dyn_sur,
    q: float,
    chiA_at_ref: np.ndarray,
    chiB_at_ref: np.ndarray,
    f_ref_Hz: float,
    M_total_Msun: float,
) -> tuple[np.ndarray, dict]:
    """Find model input parameters via gwsurrogate ODE backward integration.

    Drop-in replacement for :func:`find_input_spins_at_fref_Hz` that uses
    gwsurrogate's internal dynamics surrogate to integrate the spin equations
    of motion backward from ``t_ref`` to ``t[0]``.  The returned t0 spins are
    numerically identical to what ``gwsurrogate.NRSur7dq4(f_ref=...)`` uses
    internally, so the JAX NN waveform evaluated at those spins agrees with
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
    M_sec = M_total_Msun * MTSUN_SI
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


def find_input_spins_at_fref_Hz(
    model: "NRSur7dq4NNModelGeometric",
    q: float,
    chiA_at_ref: Array,
    chiB_at_ref: Array,
    f_ref_Hz: float,
    M_total_Msun: float,
    **kwargs,
) -> tuple[Array, dict]:
    """Find model input parameters for spins at a reference frequency in Hz.

    Convenience wrapper around :func:`find_input_spins_at_fref` that converts
    from physical units.

    Parameters
    ----------
    model        : loaded NRSur7dq4NNModel (geometric or physical).
    q            : mass ratio m1/m2, in [1, 4].
    chiA_at_ref  : (3,) spin components of body A at f_ref.
    chiB_at_ref  : (3,) spin components of body B at f_ref.
    f_ref_Hz     : reference GW frequency in Hz.
    M_total_Msun : total mass in solar masses.
    **kwargs     : passed to :func:`find_input_spins_at_fref` (max_iter, tol,
                   verbose).

    Returns
    -------
    params : (7,) array — model input parameters.
    info   : dict — convergence diagnostics. Includes ``f_ref_Hz``.
    """
    # f_geo = f_Hz * (G * M_total / c^3)  in units of 1/M
    f_ref_geom = f_ref_Hz * (M_total_Msun * MTSUN_SI)
    params, info = find_input_spins_at_fref(
        model, q, chiA_at_ref, chiB_at_ref, f_ref_geom, **kwargs,
    )
    info["f_ref_Hz"] = f_ref_Hz
    info["M_total_Msun"] = M_total_Msun
    return params, info
