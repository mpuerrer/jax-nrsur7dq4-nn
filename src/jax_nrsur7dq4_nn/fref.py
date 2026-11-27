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
tref_from_t0_dynamics
    NRSur7dq4 reference time for a system given by its t[0] spins.

Conventions
-----------
Spins "at the reference" are in the LAL source frame at that epoch: ``z`` along
the orbital angular momentum and ``x`` along the separation vector, i.e. the
co-orbital components. The network's spin pieces predict co-precessing
components; their co-orbital components are ``rotate_spin(chi_copr, orbphase)``
at the same time. The reference time for a reference frequency follows
NRSur7dq4's own rule (:mod:`jax_nrsur7dq4_nn.nrsur_tref`), not the crossing of
the network's predicted ``omega(t)``.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from jax_nrsur7dq4_nn.spline import _build_spline_coeffs, _eval_spline
from jax_nrsur7dq4_nn.nrsur_tref import check_omega_ref, rotate_spin, tref_nrsur

if TYPE_CHECKING:
    from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric


# ── Constants ────────────────────────────────────────────────────────────

# Re-exported from jax_nrsur7dq4_nn.constants (single source of truth, LAL-consistent).
from jax_nrsur7dq4_nn.constants import MTSUN_SI as MTSUN_SI  # noqa: E402,F401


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


def _validate_omega_ref(
    omega_ref: float, omega: Array, q: float, chiA: Array, chiB: Array,
) -> None:
    """Check omega_ref against NRSur7dq4's limits and the inspiral cutoff.

    The lower bound is NRSur7dq4's own (frozen-spin frequency at the first
    node for the spins at the reference), so a point is rejected exactly when
    gwsurrogate would reject it. The upper bound keeps the reference in the
    inspiral, below ``_OMEGA_SAFETY_FRACTION`` of the network's peak frequency.
    """
    _, omega_max_safe = _safe_inspiral_range(omega)
    omega_peak = float(np.asarray(omega).max())
    f_gw_max = omega_max_safe / np.pi
    if omega_ref > omega_max_safe:
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.6f} exceeds the safe inspiral cutoff "
            f"{omega_max_safe:.6f} (1/M) "
            f"({100*_OMEGA_SAFETY_FRACTION:.0f}% of peak omega "
            f"{omega_peak:.4f}). "
            f"Maximum safe GW frequency: f_GW = {f_gw_max:.6f} (1/M). "
            f"Try a lower reference frequency."
        )
    check_omega_ref(q, chiA, chiB, omega_ref)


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
    ``||residual||`` or pushes either spin magnitude above ``spin_bound``,
    the step length is halved (up to ``max_backtrack`` times)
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
    spin_bound     : reject steps that push a spin magnitude above this value.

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
        # jnp.linalg.solve does not raise on a singular J; it returns inf/NaN.
        # J is singular whenever a spin is exactly zero: spin-norm projection
        # maps a zero input spin to a zero trajectory with zero derivative, so
        # that spin's rows and columns vanish. The minimum-norm least-squares
        # step then leaves the zero spin at zero and solves for the other.
        delta = jnp.linalg.solve(J, r)
        if not bool(jnp.all(jnp.isfinite(delta))):
            delta = jnp.linalg.lstsq(J, r)[0]
        if not bool(jnp.all(jnp.isfinite(delta))):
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
            mags = (float(jnp.linalg.norm(chi_trial[:3])),
                    float(jnp.linalg.norm(chi_trial[3:])))
            if max(mags) > spin_bound:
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

def _solve_fixed_magnitudes(
    residual_fn,
    chi_init: Array,
    mags: tuple[float, float],
    max_iter: int,
    tol: float,
    verbose: bool,
    *,
    xtol: float = 1e-10,
    gtol: float = 1e-3,
) -> tuple[Array, dict]:
    """Levenberg-Marquardt solve over spin directions with fixed magnitudes.

    NRSur7dq4's spin evolution conserves each spin magnitude, so the t[0]
    spins have the magnitudes of the spins at the reference. Parametrising each
    spin by two angles keeps the solution on those spheres. This removes the
    spurious roots outside the training domain that an unconstrained Newton
    solve can reach (the network does not conserve magnitudes exactly away
    from its domain). The residual can then not vanish exactly; convergence
    is declared when the step in the angles stalls or the point is stationary
    (relative gradient below ``gtol``).
    """
    mags = (float(mags[0]), float(mags[1]))
    active = [k for k in range(2) if mags[k] > 1e-10]

    def to_chi(u):
        parts, idx = [], 0
        for k in range(2):
            if mags[k] > 1e-10:
                th, ph = u[idx], u[idx + 1]
                idx += 2
                parts.append(mags[k] * jnp.stack(
                    [jnp.sin(th) * jnp.cos(ph), jnp.sin(th) * jnp.sin(ph), jnp.cos(th)]))
            else:
                parts.append(jnp.zeros(3, dtype=jnp.float64))
        return jnp.concatenate(parts)

    chi0 = np.asarray(chi_init, dtype=np.float64)
    u = []
    for k in active:
        v = chi0[3 * k:3 * k + 3]
        n = max(np.linalg.norm(v), 1e-300)
        u += [np.arccos(np.clip(v[2] / n, -1.0, 1.0)), np.arctan2(v[1], v[0])]
    u = jnp.asarray(u, dtype=jnp.float64)

    def f(uu):
        return residual_fn(to_chi(uu)).astype(jnp.float64)

    jac_fn = jax.jacobian(f)
    r = f(u)
    cost = float(jnp.sum(r * r))
    lam = 1e-3
    converged = False
    i = 0
    for i in range(max_iter):
        if verbose:
            print(f"  fixed-|chi| LM iter {i}: ||residual|| = {np.sqrt(cost):.3e}")
        if np.sqrt(cost) < tol:
            converged = True
            break
        J = jac_fn(u)
        A = J.T @ J
        g = J.T @ r
        accepted = False
        for _k in range(12):
            du = -jnp.linalg.solve(A + lam * jnp.eye(A.shape[0]), g)
            r_trial = f(u + du)
            cost_trial = float(jnp.sum(r_trial * r_trial))
            if np.isfinite(cost_trial) and cost_trial <= cost:
                u, r, cost = u + du, r_trial, cost_trial
                lam = max(lam / 3.0, 1e-12)
                accepted = True
                break
            lam *= 4.0
        if accepted and float(jnp.max(jnp.abs(du))) < xtol:
            converged = True
            break
        if not accepted:
            # No step lowers the cost: at a least-squares minimum with a
            # nonzero residual (the network does not conserve |chi| exactly),
            # float32 noise blocks further progress. Accept it as converged
            # when the gradient is small relative to ||J|| ||r||.
            rel_grad = float(jnp.linalg.norm(g) /
                             (jnp.linalg.norm(J) * jnp.sqrt(cost) + 1e-300))
            converged = rel_grad < gtol
            break

    info = {
        "converged": bool(converged),
        "n_iter": i + 1,
        "residual_norm": float(np.sqrt(cost)),
    }
    return to_chi(u).astype(jnp.float32), info


def _solve_spins(
    residual_fn,
    chi_init: Array,
    target: Array,
    max_iter: int,
    tol: float,
    verbose: bool,
    *,
    mag_tol: float = 0.02,
) -> tuple[Array, dict]:
    """Newton solve with a fixed-magnitude fallback for spurious roots.

    The unconstrained Newton solve inverts the network's spin map exactly
    where that is well posed. If it fails, or lands on a root whose spin
    magnitudes differ from the targets' by more than ``mag_tol`` (a root the
    true, magnitude-conserving dynamics cannot have), the fixed-magnitude
    solver is used instead. ``info["solver"]`` records which one produced the
    result.
    """
    t = np.asarray(target, dtype=np.float64)
    target_mags = (float(np.linalg.norm(t[:3])), float(np.linalg.norm(t[3:])))
    bound = max(0.8, *target_mags) + 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi, info = _solve_newton(residual_fn, chi_init, max_iter, tol, verbose,
                                  spin_bound=bound)
    c = np.asarray(chi, dtype=np.float64)
    mags = (float(np.linalg.norm(c[:3])), float(np.linalg.norm(c[3:])))
    spurious = any(abs(m - tm) > mag_tol for m, tm in zip(mags, target_mags))
    if info["converged"] and not spurious:
        info["solver"] = "newton"
        return chi, info

    chi2, info2 = _solve_fixed_magnitudes(
        residual_fn, chi_init, target_mags, max(max_iter, 50), tol, verbose)
    info2["solver"] = "fixed-magnitude"
    info2["newton_info"] = dict(info, spin_magnitudes=mags)
    if not info2["converged"]:
        warnings.warn(
            "Spin solver did not converge (Newton and fixed-magnitude fallback); "
            f"||residual|| = {info2['residual_norm']:.3e}.",
            stacklevel=3,
        )
    return chi2, info2


def _orbphase64(model, omega: Array) -> Array:
    """Float64 orbital phase from the network's omega (orbphase(t[0]) = 0).

    Accepts the geometric model or the physical-units wrapper.
    """
    geo = getattr(model, "_inner", model)
    return omega.astype(jnp.float64) @ geo.phase_matrix.T


def _coorb_spins_at_time(model, dyn: dict, t_ref: Array) -> Array:
    """(6,) co-orbital (LAL-frame) spins at ``t_ref`` from network dynamics."""
    chiA_ref, chiB_ref = _spins_at_time(dyn["t_native"], dyn["chiA"], dyn["chiB"], t_ref)
    phase64 = _orbphase64(model, dyn["omega"])
    c = _build_spline_coeffs(dyn["t_native"].astype(jnp.float64), phase64)
    phi = _eval_spline(jnp.atleast_1d(jnp.asarray(t_ref, dtype=jnp.float64)),
                       dyn["t_native"].astype(jnp.float64), phase64, c)[0]
    return jnp.concatenate([rotate_spin(chiA_ref.astype(jnp.float64), phi),
                            rotate_spin(chiB_ref.astype(jnp.float64), phi)])


def _initial_guess(model, q_arr: Array, chi_target: Array, t_ref: Array) -> Array:
    """t[0] spins whose co-orbital spins at t_ref are close to the target.

    Co-precessing spins change little between t[0] and t_ref while the
    co-orbital ones rotate with the orbit, so the target rotated back by the
    accumulated phase is a good start: ``rotate_spin(target, -delta)``.
    """
    dyn0 = model.get_dynamics(jnp.concatenate([jnp.atleast_1d(q_arr),
                                               chi_target.astype(jnp.float32)]))
    phase64 = _orbphase64(model, dyn0["omega"])
    t_nat = dyn0["t_native"].astype(jnp.float64)
    c = _build_spline_coeffs(t_nat, phase64)
    delta = _eval_spline(jnp.atleast_1d(jnp.asarray(t_ref, dtype=jnp.float64)),
                         t_nat, phase64, c)[0]
    t64 = chi_target.astype(jnp.float64)
    return jnp.concatenate([rotate_spin(t64[:3], -delta), rotate_spin(t64[3:], -delta)])


def tref_from_t0_dynamics(
    model,
    dyn: dict,
    q,
    omega_ref,
    *,
    n_iter: int = 6,
    n_safe: int | None = None,
) -> Array:
    """NRSur7dq4 reference time for a system specified by its t[0] spins.

    NRSur7dq4's rule takes the spins *at* the reference, which for a t[0]
    specification are only known once ``t_ref`` is: ``t_ref`` solves
    ``g(t) = rule(chi_coorb(t)) - t = 0``. The co-orbital spins rotate with the
    orbit, so a plain fixed-point iteration contracts only by ~0.5 per step;
    instead, start from the crossing of the network's ``omega(t)`` (typically
    within ~10 M) and take Newton steps with the derivative from ``jax.jvp``.
    Traceable under ``jit``/``vmap`` when ``n_safe`` is given.
    """
    t_ref = _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref, n_safe=n_safe)

    def g(t):
        chi6 = _coorb_spins_at_time(model, dyn, t)
        return tref_nrsur(q, chi6[:3], chi6[3:], omega_ref) - t

    for _ in range(n_iter):
        val, dval = jax.jvp(g, (t_ref,), (jnp.ones_like(t_ref),))
        dval = jnp.where(jnp.abs(dval) < 1e-3, -1.0, dval)
        t_ref = t_ref - val / dval
    return t_ref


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
    chiA_at_ref : (3,) spin of body A at t_ref, LAL source frame (co-orbital).
    chiB_at_ref : (3,) spin of body B at t_ref, LAL source frame (co-orbital).
    t_ref       : reference time in units of M (must be within model range).
    max_iter    : maximum Newton iterations (default 20).
    tol         : convergence tolerance on ||residual|| (default 1e-6).
    verbose     : print iteration diagnostics.

    Returns
    -------
    params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
        Model input parameters (co-orbital spins at t[0]).
    info : dict
        ``converged`` (bool), ``n_iter`` (int), ``residual_norm`` (float),
        ``t_ref`` (float), ``solver`` ("newton" or "fixed-magnitude").
    """
    chiA_at_ref = jnp.asarray(chiA_at_ref, dtype=jnp.float32)
    chiB_at_ref = jnp.asarray(chiB_at_ref, dtype=jnp.float32)
    chi_target = jnp.concatenate([chiA_at_ref, chiB_at_ref])  # (6,)

    _validate_inputs(q, chiA_at_ref, chiB_at_ref)

    q_arr = jnp.float32(q)
    _validate_tref(t_ref, model.t_native)
    t_ref_arr = jnp.float64(t_ref)
    target64 = chi_target.astype(jnp.float64)

    def residual_fn(chi_6):
        params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)])
        dyn = model.get_dynamics(params)
        return _coorb_spins_at_time(model, dyn, t_ref_arr) - target64

    chi_init = _initial_guess(model, q_arr, chi_target, t_ref_arr)
    chi_sol, info = _solve_spins(residual_fn, chi_init, target64, max_iter, tol, verbose)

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
    t_ref_interpolation: str = "spline",
) -> tuple[Array, dict]:
    """Find model input parameters for spins specified at a GW reference frequency.

    Parameters
    ----------
    model       : loaded NRSur7dq4NNModel (geometric or physical).
    q           : mass ratio m1/m2, in [1, 4].
    chiA_at_ref : (3,) spin of body A at f_ref, LAL source frame (co-orbital).
    chiB_at_ref : (3,) spin of body B at f_ref, LAL source frame (co-orbital).
    f_ref       : reference GW frequency in geometric units (1/M).
        Related to the orbital angular frequency by ``omega_ref = pi * f_ref``.
        To convert from Hz, use :func:`find_input_spins_at_fref_Hz`.
    max_iter    : maximum Newton iterations (default 20).
    tol         : convergence tolerance on ||residual|| (default 1e-6).
    verbose     : print iteration diagnostics.
    t_ref_strategy : {"reference", "candidate"}
        ``"reference"`` (default) uses NRSur7dq4's own reference-time rule
        (:func:`jax_nrsur7dq4_nn.nrsur_tref.tref_nrsur`), evaluated with the
        requested spins at the reference, exactly as gwsurrogate and LAL do.
        ``"candidate"`` recomputes ``t_ref`` from the crossing of each
        candidate's predicted ``omega(t)``; it is kept for diagnostics and does
        not reproduce NRSur7dq4's reference epoch.
    t_ref_interpolation : {"linear", "spline"}
        Inversion of the predicted ``omega(t)`` for the ``"candidate"``
        strategy only.

    Returns
    -------
    params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
        Model input parameters (co-orbital spins at t[0]).
    info : dict
        ``converged`` (bool), ``n_iter`` (int), ``residual_norm`` (float),
        ``t_ref`` (float), ``omega_ref`` (float), ``solver``.
    """
    chiA_at_ref = jnp.asarray(chiA_at_ref, dtype=jnp.float32)
    chiB_at_ref = jnp.asarray(chiB_at_ref, dtype=jnp.float32)
    chi_target = jnp.concatenate([chiA_at_ref, chiB_at_ref])  # (6,)
    target64 = chi_target.astype(jnp.float64)

    _validate_inputs(q, chiA_at_ref, chiB_at_ref)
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

    omega_ref = float(jnp.pi * f_ref)
    q_arr = jnp.float32(q)
    dyn0 = model.get_dynamics(jnp.concatenate([jnp.atleast_1d(q_arr), chi_target]))
    _validate_omega_ref(omega_ref, dyn0["omega"], q, np.asarray(chiA_at_ref, float),
                        np.asarray(chiB_at_ref, float))

    # NRSur7dq4's reference time for the requested state (exact gwsurrogate/LAL rule).
    t_ref_rule = tref_nrsur(q, target64[:3], target64[3:], omega_ref)
    if float(t_ref_rule) > -50.0:
        warnings.warn(
            f"Reference frequency corresponds to t_ref/M = {float(t_ref_rule):.1f}, "
            "which is close to merger. Results may be less accurate.",
            stacklevel=2,
        )

    if t_ref_strategy == "reference":
        t_ref_fixed = jnp.float64(t_ref_rule)

        def residual_fn(chi_6):
            params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)])
            dyn = model.get_dynamics(params)
            return _coorb_spins_at_time(model, dyn, t_ref_fixed) - target64

    else:
        n_safe, _ = _safe_inspiral_range(dyn0["omega"])

        def _crossing(dyn):
            if t_ref_interpolation == "linear":
                from jax_nrsur7dq4_nn.forward_remap import _omega_to_tref_linear_jax
                return _omega_to_tref_linear_jax(dyn["t_native"][:n_safe],
                                                 dyn["omega"][:n_safe], omega_ref)
            return _omega_to_tref(dyn["t_native"], dyn["omega"], omega_ref, n_safe=n_safe)

        def residual_fn(chi_6):
            params = jnp.concatenate([jnp.atleast_1d(q_arr), chi_6.astype(jnp.float32)])
            dyn = model.get_dynamics(params)
            return _coorb_spins_at_time(model, dyn, _crossing(dyn)) - target64

    chi_init = _initial_guess(model, q_arr, chi_target, t_ref_rule)
    chi_sol, info = _solve_spins(residual_fn, chi_init, target64, max_iter, tol, verbose)

    if t_ref_strategy == "reference":
        t_ref_final = float(t_ref_rule)
    else:
        dyn_final = model.get_dynamics(jnp.concatenate([jnp.atleast_1d(q_arr), chi_sol]))
        t_ref_final = float(_crossing(dyn_final))

    info["t_ref"] = t_ref_final
    info["omega_ref"] = omega_ref
    info["t_ref_strategy"] = t_ref_strategy
    info["t_ref_interpolation"] = ("nrsur7dq4_rule" if t_ref_strategy == "reference"
                                   else t_ref_interpolation)
    params_out = jnp.concatenate([jnp.atleast_1d(q_arr), chi_sol])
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
