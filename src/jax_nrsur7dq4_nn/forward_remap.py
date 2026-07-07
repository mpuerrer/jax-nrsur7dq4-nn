"""
Post-hoc forward remap of spins from t[0] to t_ref(f_ref).

Companion to ``bilby_source.spin_remap_backend="t0"``: after running PE in
the spins-at-t[0] convention, this module forward-integrates each posterior
sample's NN-predicted spin/quaternion trajectory to t_ref(f_ref) and reports
the spins in the inertial-at-t_ref frame used by ``gwsurrogate(f_ref=...)``.

The CLI wrapper ``examples/remap_posterior_t0_to_fref.py`` uses
:func:`forward_remap_t0_to_fref_batch` to process a whole bilby result file.

Algorithm (per sample)
----------------------
1. Evaluate NN dynamics ``chiA(t), chiB(t), omega(t), quat(t)`` on
   ``t_native`` from the input ``(q, chiA_t0, chiB_t0)``.
2. Find ``t_ref`` such that ``omega_orb(t_ref) = π · f_ref · M_sec`` via
   gwsurrogate-style linear interpolation.
3. Spline-interpolate spins and quaternion at ``t_ref``.
4. Apply ``q(t_ref)⁻¹`` to spin vectors so they are reported in the
   inertial-at-t_ref frame (matches gwsurrogate's f_ref convention).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from jax_nrsur7dq4_nn.fref import _safe_inspiral_range
from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric
from jax_nrsur7dq4_nn.nn_forward import piece_mlp_forward
from jax_nrsur7dq4_nn.constants import MTSUN_SI as _MTSUN_SI


# ── Building blocks ──────────────────────────────────────────────────────


def _omega_to_tref_linear_jax(
    t_native: Array,
    omega: Array,
    omega_ref: Array,
) -> Array:
    """JAX-friendly linear inversion of omega(t) at omega_ref.

    Mirrors ``fref._omega_to_tref_linear`` (gwsurrogate convention) but uses
    only JAX ops so it composes with ``jax.vmap``.

    Returns the t_ref where omega first reaches omega_ref, computed by linear
    interpolation between the bracketing native nodes.  Caller is responsible
    for ensuring omega_ref is within range; out-of-range values are clipped
    (and flagged externally).
    """
    # Find the first index where omega >= omega_ref.  searchsorted with
    # side="left" returns the smallest i with omega[i] >= omega_ref.
    idx = jnp.searchsorted(omega.astype(jnp.float64), omega_ref, side="left")
    idx = jnp.clip(idx, 1, omega.shape[0] - 1)
    o0 = omega[idx - 1].astype(jnp.float64)
    o1 = omega[idx].astype(jnp.float64)
    t0 = t_native[idx - 1].astype(jnp.float64)
    t1 = t_native[idx].astype(jnp.float64)
    # Linear interpolation in (omega, t).
    frac = (omega_ref - o0) / jnp.maximum(o1 - o0, 1e-30)
    return t0 + frac * (t1 - t0)


def _quat_at(
    quat_traj: Array,
    t_native: Array,
    t_ref: Array,
) -> Array:
    """Linearly interpolate a (4, T) quaternion trajectory at scalar t_ref.

    Returns a unit-normalised (4,) float64 quaternion.

    Linear (rather than cubic-spline) interpolation is deliberate: when
    t_ref falls outside ``t_native`` (e.g. f_ref below the surrogate's
    starting omega), ``jnp.interp`` clamps to the boundary value rather
    than extrapolating via the spline's leading/trailing polynomial,
    which can blow up arbitrarily.  The native grid (~230 nodes spanning
    -4300 to 100 M) is fine enough that linear interpolation error is
    well below the NN dynamics training residual.  Out-of-range cases
    are flagged separately via ``in_range`` in the batch wrapper.
    """
    quat64 = quat_traj.astype(jnp.float64)
    t64 = t_native.astype(jnp.float64)
    t_ref64 = t_ref.astype(jnp.float64)
    norm = jnp.sqrt(jnp.sum(quat64 * quat64, axis=0, keepdims=True))
    quat_n = quat64 / jnp.maximum(norm, 1e-12)
    parts = [jnp.interp(t_ref64, t64, quat_n[i]) for i in range(4)]
    q = jnp.stack(parts)
    return q / jnp.maximum(jnp.linalg.norm(q), 1e-12)


def _vec_at(
    vec_traj: Array,
    t_native: Array,
    t_ref: Array,
) -> Array:
    """Linearly interpolate a (3, T) vector trajectory at scalar t_ref.

    Returns (3,) float64.  See :func:`_quat_at` for why this is linear
    rather than cubic-spline interpolation.
    """
    v64 = vec_traj.astype(jnp.float64)
    t64 = t_native.astype(jnp.float64)
    t_ref64 = t_ref.astype(jnp.float64)
    parts = [jnp.interp(t_ref64, t64, v64[i]) for i in range(3)]
    return jnp.stack(parts)


def _rotate_vec_by_quat_inv(q: Array, v: Array) -> Array:
    """Apply rotation R(q⁻¹) to a 3-vector v.

    For unit quaternion ``q = (w, x, y, z)``, the rotation by ``q⁻¹`` of
    a vector ``v`` is ``q⁻¹ ⊗ (0, v) ⊗ q`` evaluated as a vector.

    With the surrogate's quaternion convention (``q(t)`` rotates a vector
    from coprecessing-at-t to inertial-at-t[0]), passing ``q = q(t_ref)``
    here takes a vector from inertial-at-t[0] coordinates to
    coprecessing-at-t_ref — i.e. the frame in which ``L̂(t_ref) = ẑ``.
    """
    # Inverse of unit quaternion = conjugate.
    qi = jnp.array([q[0], -q[1], -q[2], -q[3]])
    # qi ⊗ (0, v) → r1
    w1, x1, y1, z1 = qi[0], qi[1], qi[2], qi[3]
    w2, x2, y2, z2 = 0.0, v[0], v[1], v[2]
    rw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    rx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    ry = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    rz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    # r1 ⊗ q → r2 (the "0"-component is dropped — it's exactly zero for a
    # unit quaternion sandwich, modulo float64 round-off).
    w3, x3, y3, z3 = q[0], q[1], q[2], q[3]
    rrx = rw * x3 + rx * w3 + ry * z3 - rz * y3
    rry = rw * y3 - rx * z3 + ry * w3 + rz * x3
    rrz = rw * z3 + rx * y3 - ry * x3 + rz * w3
    return jnp.stack([rrx, rry, rrz])


# ── Per-sample core ──────────────────────────────────────────────────────


def _forward_remap_one(
    model: NRSur7dq4NNModelGeometric,
    params: Array,        # (7,) [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
    M_total_sec: Array,   # scalar — total mass in seconds
    f_ref_Hz: float,
) -> dict[str, Array]:
    """Single-sample forward remap.  vmap over a leading axis externally."""
    # 1. NN dynamics on t_native.
    dyn = model.get_dynamics(params)
    chiA_traj = dyn["chiA"]   # (3, T)
    chiB_traj = dyn["chiB"]   # (3, T)
    omega = dyn["omega"]      # (T,)
    t_native = dyn["t_native"]  # (T,)
    orbphase_traj = dyn["orbphase"]  # (T,) — anchored at orbphase(t_native[0]) = 0

    # Quaternion is not in get_dynamics; evaluate the same MLP path as in
    # model.__call__.
    params64 = params.astype(jnp.float64)
    params_norm = (
        2.0 * (params64 - model.param_min) / (model.param_max - model.param_min) - 1.0
    ).astype(jnp.float32)
    quat_traj = piece_mlp_forward(
        params_norm,
        model.quat.weights, model.quat.biases,
        model.quat.output_mean, model.quat.output_std,
        model.quat.n_channels, model.quat.n_time,
    )  # (4, T)

    # 2. omega_ref = π · f_ref_Hz · M_sec, then invert.
    omega_ref = jnp.pi * jnp.float64(f_ref_Hz) * M_total_sec
    t_ref = _omega_to_tref_linear_jax(t_native, omega, omega_ref)

    # 3. Interpolate spins, quaternion, and orbphase at t_ref.
    chiA_at_ref_t0frame = _vec_at(chiA_traj, t_native, t_ref)
    chiB_at_ref_t0frame = _vec_at(chiB_traj, t_native, t_ref)
    q_ref = _quat_at(quat_traj, t_native, t_ref)
    orbphase_at_tref = jnp.interp(
        t_ref.astype(jnp.float64),
        t_native.astype(jnp.float64),
        orbphase_traj.astype(jnp.float64),
    )

    # 4. Frame change to coprecessing-at-t_ref (== "L̂(t_ref)=ẑ, n̂_copr(t_ref)=x̂"
    # frame).  q(t) rotates vectors from coprecessing-at-t to inertial-at-t[0],
    # so q(t_ref)⁻¹ takes vectors from inertial-at-t[0] to coprecessing-at-t_ref.
    # This is the frame the gwsurrogate-backend output uses, and the frame
    # SimInspiralTransformPrecessingWvf2PE consumes.
    chiA_at_ref = _rotate_vec_by_quat_inv(q_ref, chiA_at_ref_t0frame)
    chiB_at_ref = _rotate_vec_by_quat_inv(q_ref, chiB_at_ref_t0frame)

    return {
        "chiA_at_fref": chiA_at_ref,
        "chiB_at_fref": chiB_at_ref,
        "t_ref_M": t_ref,
        "omega_at_fref": omega_ref,
        "omega_min": omega[0].astype(jnp.float64),
        "q_ref": q_ref,
        "orbphase_at_tref": orbphase_at_tref,
    }


# ── Public batch API ─────────────────────────────────────────────────────


def forward_remap_t0_to_fref_batch(
    model: NRSur7dq4NNModelGeometric,
    params: np.ndarray,           # (N, 7)
    M_total_Msun: np.ndarray,     # (N,) — solar masses
    f_ref_Hz: float = 20.0,
) -> dict[str, np.ndarray]:
    """Vectorised forward remap from spins-at-t[0] → spins-at-f_ref.

    Parameters
    ----------
    model : NRSur7dq4NNModelGeometric
        The neural-network surrogate.
    params : (N, 7) array
        Per-sample input parameters in the spins-at-t[0] convention:
        ``[q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]``.  These should be
        exactly what ``bilby_to_lalsimulation_spins`` produced when the
        posterior was sampled (with ``spin_remap_backend="t0"``).
    M_total_Msun : (N,) array
        Total mass per sample in solar masses.
    f_ref_Hz : float
        Reference frequency in Hz (orbital ω_ref = π · f_ref_Hz · M_sec).

    Returns
    -------
    dict with numpy arrays:
      ``chiA_at_fref``    (N, 3) — body-A spin in coprecessing-at-t_ref frame
                                  (L̂(t_ref) = ẑ); the frame
                                  ``SimInspiralTransformPrecessingWvf2PE``
                                  consumes for inverse PE conversion.
      ``chiB_at_fref``    (N, 3) — body-B spin in the same frame.
      ``t_ref_M``         (N,)   — reference time in units of M.
      ``omega_at_fref``   (N,)   — π · f_ref_Hz · M_sec (sanity).
      ``q_ref``           (N, 4) — unit quaternion ``q(t_ref) = (w,x,y,z)``,
                                  rotating coprecessing-at-t_ref vectors to
                                  inertial-at-t[0]; needed by callers to
                                  rotate N̂ from inertial-at-t[0] into the
                                  frame where the spin output lives.
      ``orbphase_at_tref`` (N,)  — orbital phase in radians at t_ref,
                                  anchored at orbphase(t_native[0]) = 0;
                                  used by callers to advance the
                                  ``phase`` posterior from t[0] to t_ref.
      ``in_range``        (N,)   bool — False if omega_ref fell outside
                                  ``[omega(t_native[0]), omega_max_safe]``;
                                  the result is then a clamped boundary
                                  value, not an interpolation.

    Notes
    -----
    Out-of-range samples are returned with their (clamped) values.
    Callers should filter on ``in_range`` before using the spins.

    The lower bound is checked per-sample (``omega_min`` depends on
    parameters), the upper bound is computed once from the first sample
    as a cheap proxy for the NN's late-inspiral safety cap.

    Vectorisation: the per-sample core is wrapped in ``jax.vmap``.  Throughput
    on a single CPU is typically a few thousand samples/s; for a 10⁴-sample
    posterior that is a few seconds.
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

    # Compute omega_max_safe once from a representative dynamics output.
    # The safe range depends on parameters but is dominated by NN architecture;
    # we use the first sample as a proxy and validate per-sample below.
    dyn0 = model.get_dynamics(jnp.asarray(params[0]))
    n_safe, omega_max_safe = _safe_inspiral_range(dyn0["omega"])
    omega_max_safe = float(omega_max_safe)

    M_sec = M_total_Msun * _MTSUN_SI
    omega_ref_per_sample = float(np.pi) * float(f_ref_Hz) * M_sec  # (N,)
    in_range_upper = omega_ref_per_sample <= omega_max_safe

    # vmap the per-sample core over the N axis.
    params_jax = jnp.asarray(params)
    M_sec_jax = jnp.asarray(M_sec)

    def _one(p, ms):
        return _forward_remap_one(model, p, ms, f_ref_Hz)

    out = jax.vmap(_one)(params_jax, M_sec_jax)

    chiA_np = np.asarray(out["chiA_at_fref"])
    chiB_np = np.asarray(out["chiB_at_fref"])
    t_ref_np = np.asarray(out["t_ref_M"])
    omega_np = np.asarray(out["omega_at_fref"])
    omega_min_np = np.asarray(out["omega_min"])
    q_ref_np = np.asarray(out["q_ref"])
    orbphase_at_tref_np = np.asarray(out["orbphase_at_tref"])

    # Per-sample lower bound: the NN's omega(t) starts at omega_min, so
    # f_ref values below this correspond to times before t_native[0].
    # Linear interpolation clamps to the boundary in that case, which is
    # not a valid spin remap — flag and let the caller decide.
    in_range_lower = omega_ref_per_sample >= omega_min_np
    in_range = in_range_lower & in_range_upper

    return {
        "chiA_at_fref": chiA_np,
        "chiB_at_fref": chiB_np,
        "t_ref_M": t_ref_np,
        "omega_at_fref": omega_np,
        "q_ref": q_ref_np,
        "orbphase_at_tref": orbphase_at_tref_np,
        "in_range": in_range,
    }


__all__ = [
    "forward_remap_t0_to_fref_batch",
]
