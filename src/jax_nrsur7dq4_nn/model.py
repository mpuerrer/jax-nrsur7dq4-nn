"""
NRSur7dq4NNModelGeometric / NRSur7dq4NNModel: top-level equinox Modules.

NRSur7dq4NNModelGeometric loads all trained piece weights from NRSur7dq4_NN.h5
and evaluates on a caller-supplied time array in geometric units (units of M).

NRSur7dq4NNModel wraps the geometric model with a fixed physical time grid and
amplitude scale: it is the primary user-facing class that returns physical strain.

Data flow
---------
1. Normalize params (7,) → float32 ∈ [-1, 1]
2. chiA piece  → chiA_copr (3, T)   ─┐
   chiB piece  → chiB_copr (3, T)   ─┤→ spin_traj (6, T)
3. omega TCMLP(params_norm, spin_traj) → omega (1, T) → (T,)
4. quat  piece → quat  (4, T)
5. Integrate omega → orbphase (T,) via precomputed phase matrix
6. mode pieces → h_coorb (21, T) complex (re+im stacked in CANONICAL order)
7. Wigner-D rotation → h_inertial (21, T) complex
8. Assemble strain → h_plus_native, h_cross_native (T,)
9. Cubic spline interpolation to t_out → hp, hc (M,)
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from jax_nrsur7dq4_nn.assembly import assemble_strain, rotate_modes
from jax_nrsur7dq4_nn.harmonics import ylm_vector
from jax_nrsur7dq4_nn.loader import load_all
from jax_nrsur7dq4_nn.nn_forward import piece_mlp_forward, tcmlp_forward
from jax_nrsur7dq4_nn.spline import (
    _build_spline_coeffs,
    _eval_spline,
    interpolate_to_grid,
)


# ── Physical constants ────────────────────────────────────────────────────

_MTSUN_SI: float = 4.925491025543576e-06
"""G * M_sun / c^3 in seconds — converts solar masses to seconds."""

_MPC_SI: float = 3.085677581491367e+22
"""Metres per megaparsec."""

_C_SI: float = 299792458.0
"""Speed of light in m/s."""


# Canonical mode ordering used throughout assembly
CANONICAL_MODES: list[tuple[int, int]] = [
    (ell, m) for ell in range(2, 5) for m in range(-ell, ell + 1)
]


def _shift_orbphase_to_tref(
    orbphase64: Float[Array, " T"],
    t_native: Float[Array, " T"],
    t_ref: float | Array,
) -> Float[Array, " T"]:
    """Shift orbphase so that ``orbphase(t_ref) = 0``.

    Matches NRSur7dq4's ``dynamics_sur(t_ref=...)`` convention.  The shift
    enters the Wigner-D rotation as a per-mode factor ``e^{-i m δ}``, which
    is what makes the resulting inertial-frame modes agree with NRSur7dq4
    mode-by-mode.
    """
    coeffs = _build_spline_coeffs(t_native, orbphase64)
    t_ref_arr = jnp.atleast_1d(jnp.asarray(t_ref, dtype=jnp.float64))
    phi_at_tref = _eval_spline(t_ref_arr, t_native, orbphase64, coeffs)[0]
    return orbphase64 - phi_at_tref


def _shift_quat_to_tref(
    quat: Float[Array, "4 T"],
    t_native: Float[Array, " T"],
    t_ref: float | Array,
) -> Float[Array, "4 T"]:
    """Apply ``q_new(t) = q(t_ref)⁻¹ ⊗ q(t)`` so ``q_new(t_ref) = identity``.

    Matches NRSur7dq4's ``dynamics_sur(t_ref=...)`` convention, which
    initialises the integrator with ``q(t_ref) = [1, 0, 0, 0]``.  Our NN
    produces ``q(t)`` in a frame anchored at ``t[0] = identity``; when the
    caller specifies a ``t_ref``, the inertial frame expected downstream is
    anchored at ``t_ref`` instead.  For precessing systems these two frames
    differ by a rigid rotation ``q(t_ref)⁻¹`` — applying it from the left
    realigns every Cayley-Klein rotation so the inertial modes come out in
    the ``t_ref``-aligned frame.
    """
    # Normalise (per-column).  All of this happens in float64 to keep the
    # frame rotation as close to a no-op as possible for non-precessing
    # configurations where the NN's quaternion is already ~identity with
    # ~1e-4 float32 residuals.
    quat64 = quat.astype(jnp.float64)
    norm = jnp.sqrt(jnp.sum(quat64 * quat64, axis=0, keepdims=True))
    quat_n = quat64 / jnp.maximum(norm, 1e-12)

    # Spline-interpolate each component at t_ref (float64)
    t_ref_arr = jnp.atleast_1d(jnp.asarray(t_ref, dtype=jnp.float64))
    q_ref_parts = []
    for i in range(4):
        yi = quat_n[i]
        c = _build_spline_coeffs(t_native, yi)
        q_ref_parts.append(_eval_spline(t_ref_arr, t_native, yi, c)[0])
    q_ref = jnp.stack(q_ref_parts)
    q_ref = q_ref / jnp.maximum(jnp.linalg.norm(q_ref), 1e-12)

    # Unit-quaternion inverse = conjugate: (w, -x, -y, -z)
    w1 = q_ref[0]
    x1 = -q_ref[1]
    y1 = -q_ref[2]
    z1 = -q_ref[3]

    # Hamilton product: q_new = q_ref⁻¹ ⊗ q(t), broadcast over T.
    # Left-multiplication is the correct frame-change direction: if q(t)
    # represents the rotation from the co-precessing frame to the NN's
    # inertial frame (anchored at t[0]), pre-composing with q(t_ref)⁻¹
    # produces the rotation to a new inertial frame aligned with the
    # co-precessing frame at t_ref, i.e. q_new(t_ref) = I as required by
    # NRSur7dq4's dynamics_sur(t_ref=...).
    w2, x2, y2, z2 = quat64[0], quat64[1], quat64[2], quat64[3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return jnp.stack([w, x, y, z], axis=0).astype(quat.dtype)


# ── Sub-module types ──────────────────────────────────────────────────────

class PieceMLPWeights(eqx.Module):
    """Frozen weights for a single PieceMLP piece."""
    weights: list[Array]        # n_layers × (out, in) float32
    biases: list[Array]         # n_layers × (out,) float32
    output_mean: Array          # (n_channels, n_time) float32
    output_std: Array           # (n_channels, n_time) float32
    n_channels: int = eqx.field(static=True)
    n_time: int = eqx.field(static=True)

    @classmethod
    def from_piece_dict(cls, p: dict[str, Any]) -> "PieceMLPWeights":
        return cls(
            weights=[jnp.array(w, dtype=jnp.float32) for w in p["weights"]],
            biases=[jnp.array(b, dtype=jnp.float32) for b in p["biases"]],
            output_mean=jnp.array(p["output_mean"], dtype=jnp.float32),
            output_std=jnp.array(p["output_std"], dtype=jnp.float32),
            n_channels=int(p["n_channels"]),
            n_time=int(p["n_time"]),
        )


class TCMLPWeights(eqx.Module):
    """Frozen weights for a single TimeConditionedMLP piece."""
    weights: list[Array]        # n_layers × (out, in) float32
    biases: list[Array]         # n_layers × (out,) float32
    pe_cache: Array             # (n_time, 1+2*n_pe_freqs) float32
    output_mean: Array          # (n_channels, n_time) float32
    output_std: Array           # (n_channels, n_time) float32
    n_channels: int = eqx.field(static=True)
    n_time: int = eqx.field(static=True)
    n_residual_blocks: int = eqx.field(static=True)
    n_leftover_layers: int = eqx.field(static=True)
    spin_conditioned: bool = eqx.field(static=True)

    @classmethod
    def from_piece_dict(cls, p: dict[str, Any]) -> "TCMLPWeights":
        return cls(
            weights=[jnp.array(w, dtype=jnp.float32) for w in p["weights"]],
            biases=[jnp.array(b, dtype=jnp.float32) for b in p["biases"]],
            pe_cache=jnp.array(p["pe_cache"], dtype=jnp.float32),
            output_mean=jnp.array(p["output_mean"], dtype=jnp.float32),
            output_std=jnp.array(p["output_std"], dtype=jnp.float32),
            n_channels=int(p["n_channels"]),
            n_time=int(p["n_time"]),
            n_residual_blocks=int(p["n_residual_blocks"]),
            n_leftover_layers=int(p["n_leftover_layers"]),
            spin_conditioned=bool(p["spin_conditioned"]),
        )


class WignerTable(eqx.Module):
    """Precomputed Wigner-D polynomial tables for one ell value."""
    ra_idx: Array      # (dim, dim) int32 — ra_exp + max_pow (pre-shifted)
    rb_idx: Array      # (dim, dim) int32
    araSq_idx: Array   # (dim,) int32
    wcoef: Array       # (dim, dim) complex128
    poly: Array        # (dim, dim, max_rho) complex128
    max_pow: int = eqx.field(static=True)   # = 2*ell
    max_rho: int = eqx.field(static=True)

    @classmethod
    def from_table_dict(cls, tbl: dict[str, Any]) -> "WignerTable":
        max_pow = int(tbl["max_pow"])
        poly = np.array(tbl["poly"], dtype=np.float64)
        return cls(
            ra_idx=jnp.array(tbl["ra_exp"] + max_pow, dtype=jnp.int32),
            rb_idx=jnp.array(tbl["rb_exp"] + max_pow, dtype=jnp.int32),
            araSq_idx=jnp.array(tbl["araSq_exp"], dtype=jnp.int32),
            wcoef=jnp.array(tbl["wcoef"], dtype=jnp.complex128),
            poly=jnp.array(poly, dtype=jnp.complex128),
            max_pow=max_pow,
            max_rho=int(poly.shape[2]),
        )


# ── Top-level model ───────────────────────────────────────────────────────

class NRSur7dq4NNModelGeometric(eqx.Module):
    """JAX neural-network surrogate for NRSur7dq4 — geometric units.

    Evaluates on a caller-supplied time array in units of M::

        model = NRSur7dq4NNModelGeometric()
        t_out = jnp.arange(-4300., 100., dt_M)   # time in units of M
        hp_dim, hc_dim = eqx.filter_jit(model)(t_out, params)

    For physical-units output (strain in SI, times in seconds) use the
    higher-level :class:`NRSur7dq4NNModel` wrapper instead.

    Parameters (__call__)
    ---------------------
    t_out  : (M,) time array in units of M.
    params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz].
    inclination : polar viewing angle in radians (default 0).
    phi_ref     : reference azimuthal angle in radians (default 0).
    """

    # Normalisation bounds loaded from HDF5
    param_min: Array        # (7,) float64
    param_max: Array        # (7,) float64

    # Native NRSur7dq4 time grid (230 points)
    t_native: Array         # (230,) float64

    # Precomputed omega-integration matrix: orbphase = omega @ phase_matrix.T
    phase_matrix: Array     # (230, 230) float64

    # Wigner-D tables for ell = 2, 3, 4
    wigner_ell2: WignerTable
    wigner_ell3: WignerTable
    wigner_ell4: WignerTable

    # Canonical mode ordering (static — part of pytree structure)
    mode_list: list = eqx.field(static=True)  # list of (l, m) tuples

    # Piece models
    omega: TCMLPWeights
    quat: PieceMLPWeights
    chiA: PieceMLPWeights
    chiB: PieceMLPWeights
    modes: list             # 21 × PieceMLPWeights, in CANONICAL_MODES order

    # ── Constructor ───────────────────────────────────────────────────────

    def __init__(self, h5path=None):
        """Load model from NRSur7dq4_NN.h5.

        Parameters
        ----------
        h5path : path to the HDF5 file, or None to search default locations
                 (JAX_NRSUR7DQ4_NN_H5 env var, then ~/.jax_nrsur7dq4_nn/).
        """
        data = load_all(h5path)

        # ── Normalisation and grids ────────────────────────────────────
        self.param_min = jnp.array(data["param_min"], dtype=jnp.float64)
        self.param_max = jnp.array(data["param_max"], dtype=jnp.float64)
        self.t_native = jnp.array(data["t_grid"], dtype=jnp.float64)
        self.phase_matrix = jnp.array(data["phase_matrix"], dtype=jnp.float64)

        # ── Wigner tables ──────────────────────────────────────────────
        self.wigner_ell2 = WignerTable.from_table_dict(data["wigner_tables"][2])
        self.wigner_ell3 = WignerTable.from_table_dict(data["wigner_tables"][3])
        self.wigner_ell4 = WignerTable.from_table_dict(data["wigner_tables"][4])

        # ── Mode ordering (canonical) ──────────────────────────────────
        self.mode_list = CANONICAL_MODES

        # ── Piece models ───────────────────────────────────────────────
        pieces = data["pieces"]
        self.omega = TCMLPWeights.from_piece_dict(pieces["omega"])
        self.quat = PieceMLPWeights.from_piece_dict(pieces["quat"])
        self.chiA = PieceMLPWeights.from_piece_dict(pieces["chiA"])
        self.chiB = PieceMLPWeights.from_piece_dict(pieces["chiB"])

        self.modes = [
            PieceMLPWeights.from_piece_dict(pieces[f"mode_l{l}_m{m}"])
            for (l, m) in CANONICAL_MODES
        ]

    # ── Dynamics (intermediate quantities) ────────────────────────────────

    def get_dynamics(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
    ) -> dict[str, Array]:
        """Compute spin trajectories and orbital frequency on the native grid.

        This is the "intrinsic dynamics" part of the forward pass (steps 1–5),
        stopping before the expensive mode / Wigner-D / strain computation.
        Useful for inspecting the predicted spin evolution and for the
        reference-frequency solver in :mod:`jax_nrsur7dq4_nn.fref`.

        Parameters
        ----------
        params : (7,) physical parameters [q, chiAx, chiAy, chiAz,
                 chiBx, chiBy, chiBz].
        t_ref : float or None
            Reference time in units of M.  When given, the returned
            ``orbphase`` is shifted so that ``orbphase(t_ref) = 0``,
            matching NRSur7dq4's ``dynamics_sur(t_ref=...)`` convention.
            When *None* (default), ``orbphase(t[0]) = 0`` as before.

        Returns
        -------
        dict with keys:

        ``t_native``
            (T,) float64 — native time grid in units of M.
        ``chiA``
            (3, T) float32 — spin trajectory of body A.
        ``chiB``
            (3, T) float32 — spin trajectory of body B.
        ``omega``
            (T,) float32 — orbital angular frequency in units of 1/M.
        ``orbphase``
            (T,) float32 — integrated orbital phase.
        """
        # 1. Normalise parameters to [-1, 1]
        params64 = params.astype(jnp.float64)
        params_norm = (
            2.0 * (params64 - self.param_min) / (self.param_max - self.param_min) - 1.0
        ).astype(jnp.float32)

        # 2. chiA and chiB
        chiA_out = piece_mlp_forward(
            params_norm,
            self.chiA.weights, self.chiA.biases,
            self.chiA.output_mean, self.chiA.output_std,
            self.chiA.n_channels, self.chiA.n_time,
        )
        chiB_out = piece_mlp_forward(
            params_norm,
            self.chiB.weights, self.chiB.biases,
            self.chiB.output_mean, self.chiB.output_std,
            self.chiB.n_channels, self.chiB.n_time,
        )
        spin_traj = jnp.concatenate([chiA_out, chiB_out], axis=0)

        # 3. Omega (TCMLP, spin-conditioned)
        omega_out = tcmlp_forward(
            params_norm,
            spin_traj if self.omega.spin_conditioned else None,
            self.omega.weights, self.omega.biases,
            self.omega.pe_cache,
            self.omega.output_mean, self.omega.output_std,
            self.omega.n_channels, self.omega.n_time,
            self.omega.n_residual_blocks, self.omega.n_leftover_layers,
        )
        omega = omega_out[0]

        # 4. Integrate omega → orbital phase, optionally shifted to zero at t_ref
        orbphase64 = omega.astype(jnp.float64) @ self.phase_matrix.T
        if t_ref is not None:
            orbphase64 = _shift_orbphase_to_tref(
                orbphase64, self.t_native, t_ref,
            )
        orbphase = orbphase64.astype(jnp.float32)

        return {
            "t_native": self.t_native,
            "chiA": chiA_out,
            "chiB": chiB_out,
            "omega": omega,
            "orbphase": orbphase,
        }

    # ── Forward pass ──────────────────────────────────────────────────────

    def __call__(
        self,
        t_out: Float[Array, " M"],
        params: Float[Array, "7"],
        inclination: float | Array = 0.0,
        phi_ref: float | Array = 0.0,
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
    ) -> tuple[Array, Array]:
        """Evaluate the waveform surrogate.

        Parameters
        ----------
        t_out       : (M,) target time array in units of M.
        params      : (7,) physical parameters [q, chiAx, chiAy, chiAz,
                      chiBx, chiBy, chiBz].
        inclination : inclination angle in radians.
        phi_ref     : reference azimuthal angle in radians.
        t_ref       : reference time in units of M, or *None*.
            When given, shifts the internal ``orbphase`` so that
            ``orbphase(t_ref) = 0``, matching NRSur7dq4's
            ``dynamics_sur(t_ref=...)`` convention.  When *None*
            (default), ``orbphase(t[0]) = 0`` — the current behaviour.
            ``t_ref=None`` and ``t_ref=t_native[0]`` differ only by
            spline-interpolation round-off.
        anchor_frame_at_tref : bool, optional
            If True (requires ``t_ref is not None``), also rotates the
            quaternion trajectory so that ``q(t_ref) = identity`` — matching
            NRSur7dq4's full ``dynamics_sur(t_ref=...)`` inertial-frame
            convention.  When the caller supplies spin inputs interpreted
            at ``reference_frequency`` (via a Newton remap; see
            :mod:`jax_nrsur7dq4_nn.fref`) this flag is required for the
            resulting waveform to agree with ``gwsurrogate(f_ref=...)``
            for strongly precessing systems.  Default False to preserve
            the frame convention of callers that pass ``params`` as spins
            at ``t[0]``.

        Returns
        -------
        hp, hc : (M,) float32 polarizations interpolated onto t_out.
        """
        # 1. Normalise parameters to [-1, 1] in float32
        params64 = params.astype(jnp.float64)
        params_norm = (
            2.0 * (params64 - self.param_min) / (self.param_max - self.param_min) - 1.0
        ).astype(jnp.float32)

        # 2. chiA and chiB (needed as spin_traj for omega)
        chiA_out = piece_mlp_forward(
            params_norm,
            self.chiA.weights, self.chiA.biases,
            self.chiA.output_mean, self.chiA.output_std,
            self.chiA.n_channels, self.chiA.n_time,
        )  # (3, T)
        chiB_out = piece_mlp_forward(
            params_norm,
            self.chiB.weights, self.chiB.biases,
            self.chiB.output_mean, self.chiB.output_std,
            self.chiB.n_channels, self.chiB.n_time,
        )  # (3, T)
        spin_traj = jnp.concatenate([chiA_out, chiB_out], axis=0)  # (6, T)

        # 3. Omega (TCMLP, spin-conditioned)
        omega_out = tcmlp_forward(
            params_norm,
            spin_traj if self.omega.spin_conditioned else None,
            self.omega.weights, self.omega.biases,
            self.omega.pe_cache,
            self.omega.output_mean, self.omega.output_std,
            self.omega.n_channels, self.omega.n_time,
            self.omega.n_residual_blocks, self.omega.n_leftover_layers,
        )  # (1, T)
        omega = omega_out[0]  # (T,)

        # 4. Quaternion
        quat_out = piece_mlp_forward(
            params_norm,
            self.quat.weights, self.quat.biases,
            self.quat.output_mean, self.quat.output_std,
            self.quat.n_channels, self.quat.n_time,
        )  # (4, T)
        if t_ref is not None and anchor_frame_at_tref:
            quat_out = _shift_quat_to_tref(quat_out, self.t_native, t_ref)

        # 5. Integrate omega → orbital phase via precomputed linear operator
        #    orbphase[i] = integral of omega from t[0] to t[i].
        #    When t_ref is given, also match NRSur7dq4's dynamics_sur(t_ref=...)
        #    convention, which initialises orbphase(t_ref)=0 AND
        #    quat(t_ref)=identity.  The orbphase shift enters Wigner-D as
        #    per-mode e^{-imδ}; the quaternion right-multiplication (gated by
        #    anchor_frame_at_tref) is a rigid rotation of the inertial frame.
        orbphase64 = omega.astype(jnp.float64) @ self.phase_matrix.T
        if t_ref is not None:
            orbphase64 = _shift_orbphase_to_tref(
                orbphase64, self.t_native, t_ref,
            )
        orbphase = orbphase64.astype(jnp.float32)  # (T,)

        # 6. Co-orbital modes → (21, T) complex
        h_parts = []
        for mp in self.modes:
            re_im = piece_mlp_forward(
                params_norm,
                mp.weights, mp.biases,
                mp.output_mean, mp.output_std,
                mp.n_channels, mp.n_time,
            )  # (2, T)
            h_parts.append((re_im[0] + 1j * re_im[1]).astype(jnp.complex64))
        h_coorb = jnp.stack(h_parts, axis=0)  # (21, T) complex64

        # 7. Rotate to inertial frame via Wigner-D
        h_inertial = rotate_modes(
            h_coorb, quat_out, orbphase,
            self.wigner_ell2, self.wigner_ell3, self.wigner_ell4,
        )  # (21, T) complex64

        # 8. Spin-weighted spherical harmonics and strain projection
        # gwsurrogate / LAL convention: azimuthal angle is pi/2 - phi_ref,
        # not phi_ref directly (see gwsurrogate surrogate.py line ~2090).
        ylm = ylm_vector(self.mode_list, inclination, jnp.pi / 2 - phi_ref)  # (21,) complex64
        h_plus_nat, h_cross_nat = assemble_strain(h_inertial, ylm)  # (T,) float32

        # 9. Interpolate to requested time array
        h_both = jnp.stack([h_plus_nat, h_cross_nat], axis=0)  # (2, T)
        h_out = interpolate_to_grid(
            t_out.astype(jnp.float64),
            self.t_native,
            h_both.astype(jnp.float64),
        )  # (2, M)

        return h_out[0].astype(jnp.float32), h_out[1].astype(jnp.float32)


# ── Physical-units wrapper ────────────────────────────────────────────────

def generate_waveform(
    model: NRSur7dq4NNModelGeometric,
    params: Float[Array, "7"],
    M_total_Msun: float,
    dist_mpc: float,
    delta_t_s: float = 1.0 / 4096,
    f_low: float | None = None,
    inclination: float | Array = 0.0,
    phi_ref: float | Array = 0.0,
    t_ref: float | Array | None = None,
) -> tuple[np.ndarray, Array, Array]:
    """Generate a waveform in physical (SI) units.

    Converts the model's internal geometric-unit representation to the
    physical units used in GW data analysis.  The dimensionless strain is
    interpolated onto a uniformly-spaced time grid with spacing *delta_t_s*
    seconds and then scaled by the physical amplitude factor
    ``G M_total / (c^2 d_L)``, matching the convention used by gwsurrogate
    and LALSuite.

    Parameters
    ----------
    model : NRSur7dq4NNModelGeometric
        Loaded geometric surrogate model.
    params : (7,) array
        ``[q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]``.
    M_total_Msun : float
        Total binary mass in solar masses.
    dist_mpc : float
        Luminosity distance in megaparsecs.
    delta_t_s : float
        Output sample spacing in seconds (default: ``1/4096 ≈ 2.44e-4 s``,
        i.e. a 4096 Hz sample rate).
    f_low : float or None
        Lower frequency cutoff in Hz.  When given, the output waveform
        starts at the time when the instantaneous GW frequency first
        reaches *f_low*; earlier data are discarded.  If *None*, the
        full native grid is used (starting at t ≈ −4300 M).
    inclination : float or Array
        Inclination angle in radians (default 0 = face-on).
    phi_ref : float or Array
        Reference azimuthal angle in radians (default 0).

    Returns
    -------
    times_s : numpy.ndarray, shape (N,)
        Sample times in seconds.  Merger is near t ≈ 0.
    hp : JAX array, shape (N,)
        Plus polarization in physical strain (dimensionless SI units).
    hc : JAX array, shape (N,)
        Cross polarization in physical strain (dimensionless SI units).

    Notes
    -----
    The time conversion is ``t_s = (t / M) × M_total_Msun × MTSUN_SI``
    where ``MTSUN_SI = G M_⊙ / c³ ≈ 4.926 × 10⁻⁶ s``.

    The strain amplitude scale is

    .. math::

        A = \\frac{G M_{\\rm total}}{c^2 d_L}
          = \\frac{M_{\\rm total,\\odot} \\times {\\rm MTSUN\\_SI} \\times c}{d_L}

    matching ``amp_scale`` in gwsurrogate ``surrogate.py`` (line ~2043).

    Examples
    --------
    >>> model = NRSur7dq4NNModelGeometric()
    >>> import jax.numpy as jnp
    >>> params = jnp.array([2.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.1])
    >>> times_s, hp, hc = generate_waveform(
    ...     model, params, M_total_Msun=60.0, dist_mpc=400.0,
    ...     delta_t_s=1.0/4096, f_low=20.0,
    ... )
    """
    t_scale = M_total_Msun * _MTSUN_SI    # seconds per M
    dt_M    = delta_t_s / t_scale         # step size in units of M

    t_start_M = float(model.t_native[0])
    t_end_M   = float(model.t_native[-1])

    if f_low is not None:
        # The model's omega(t) is the orbital angular frequency in rad/M.
        # The GW frequency is f_GW = omega / (pi * t_scale) [Hz], so the
        # orbital frequency corresponding to f_low is:
        #   omega_low = pi * f_low * t_scale  [rad/M]
        from jax_nrsur7dq4_nn.fref import _omega_to_tref, _safe_inspiral_range

        omega_low = float(np.pi * f_low * t_scale)
        dyn = model.get_dynamics(params)
        n_safe, omega_max_safe = _safe_inspiral_range(dyn["omega"])

        if omega_low > omega_max_safe:
            raise ValueError(
                f"f_low={f_low:.1f} Hz exceeds the maximum safe GW frequency "
                f"({omega_max_safe / (np.pi * t_scale):.1f} Hz) for "
                f"M_total={M_total_Msun} Msun.  Use a lower f_low."
            )

        if omega_low > float(dyn["omega"][0]):
            # f_low is within the model's frequency range — crop to that time
            t_start_M = float(
                _omega_to_tref(dyn["t_native"], dyn["omega"], omega_low,
                               n_safe=n_safe)
            )
        # else: f_low is below the starting frequency; use full native grid

    # Build output time grid in geometric units
    t_out_M = jnp.arange(t_start_M, t_end_M, dt_M)

    # Evaluate dimensionless strain
    hp_dim, hc_dim = model(t_out_M, params, inclination, phi_ref, t_ref=t_ref)

    # Physical time array in seconds (merger near t ≈ 0)
    times_s = np.asarray(t_out_M) * t_scale

    # Physical strain:  h = G M_total M_sun / (c^2 d_L)
    #                     = M_total_Msun * MTSUN_SI * C_SI / (dist_mpc * MPC_SI)
    amp_scale = M_total_Msun * _MTSUN_SI * _C_SI / (dist_mpc * _MPC_SI)
    hp = hp_dim * amp_scale
    hc = hc_dim * amp_scale

    return times_s, hp, hc


# ── Primary user-facing model (physical units) ────────────────────────────

class NRSur7dq4NNModel(eqx.Module):
    """JAX neural-network surrogate for NRSur7dq4 — physical units.

    Primary user-facing class.  Wraps :class:`NRSur7dq4NNModelGeometric`
    with a fixed physical time grid and amplitude scale pre-computed at
    construction time.  Fully compatible with :func:`eqx.filter_jit` and
    :func:`eqx.filter_vmap`::

        model = NRSur7dq4NNModel(M_total_Msun=60., dist_mpc=400.)
        times_s = model.times_s          # numpy array of sample times [s]

        hp, hc = model(params)           # eager
        hp, hc = eqx.filter_jit(model)(params)

        batched = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(0,)))
        hp_batch, hc_batch = batched(params_batch)

    Parameters (constructor)
    ------------------------
    M_total_Msun : float
        Total binary mass in solar masses.
    dist_mpc : float
        Luminosity distance in megaparsecs.
    delta_t_s : float
        Sample spacing in seconds (default: 1/4096 ≈ 2.44e-4 s).
    t_start_s : float or None
        Start time in seconds.  Default: native grid start (t ≈ −4300 M).
        Pass a fixed value to crop to a desired low-frequency cutoff without
        re-running the frequency inversion on every call.
    geometric_model : NRSur7dq4NNModelGeometric or None
        Pre-loaded geometric model to wrap.  If *None*, loads from *h5path*.
        Pass an already-loaded instance when creating multiple physical models
        for different masses or distances from the same weights.
    h5path : path or None
        Path to HDF5 weights file.  Only used when *geometric_model* is *None*.
    """

    _inner:    NRSur7dq4NNModelGeometric
    t_out_M:   Array                           # fixed output grid in units of M
    t_scale:   float = eqx.field(static=True)  # M_total_Msun * MTSUN_SI [s/M]
    amp_scale: float = eqx.field(static=True)  # G M_total / (c² d_L)

    def __init__(
        self,
        M_total_Msun: float,
        dist_mpc: float,
        delta_t_s: float = 1.0 / 4096,
        t_start_s: float | None = None,
        geometric_model: NRSur7dq4NNModelGeometric | None = None,
        h5path=None,
    ):
        if geometric_model is not None:
            self._inner = geometric_model
        else:
            self._inner = NRSur7dq4NNModelGeometric(h5path)

        self.t_scale   = M_total_Msun * _MTSUN_SI
        self.amp_scale = M_total_Msun * _MTSUN_SI * _C_SI / (dist_mpc * _MPC_SI)

        dt_M      = delta_t_s / self.t_scale
        t_start_M = (
            t_start_s / self.t_scale
            if t_start_s is not None
            else float(self._inner.t_native[0])
        )
        t_end_M = float(self._inner.t_native[-1])
        self.t_out_M = jnp.arange(t_start_M, t_end_M, dt_M)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def times_s(self) -> np.ndarray:
        """Sample times in seconds as a numpy array (merger near t ≈ 0)."""
        return np.asarray(self.t_out_M) * self.t_scale

    @property
    def t_native(self) -> Array:
        """Native time grid in units of M (230 points, from the geometric model)."""
        return self._inner.t_native

    # ── Delegated methods ──────────────────────────────────────────────────

    def get_dynamics(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
    ) -> dict:
        """Compute spin trajectories and orbital frequency on the native grid.

        Delegates to :meth:`NRSur7dq4NNModelGeometric.get_dynamics`.
        See that method for full documentation.
        """
        return self._inner.get_dynamics(params, t_ref=t_ref)

    # ── Forward pass ──────────────────────────────────────────────────────

    def __call__(
        self,
        params: Float[Array, "7"],
        inclination: float | Array = 0.0,
        phi_ref: float | Array = 0.0,
        t_ref: float | Array | None = None,
    ) -> tuple[Array, Array]:
        """Evaluate the waveform in physical strain units.

        Parameters
        ----------
        params : (7,) array [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz].
        inclination : inclination angle in radians (default 0 = face-on).
        phi_ref : reference azimuthal angle in radians (default 0).
        t_ref : reference time in units of M, or *None*.
            When given, shifts the internal ``orbphase`` so that
            ``orbphase(t_ref) = 0``, matching NRSur7dq4's
            ``dynamics_sur(t_ref=...)`` convention.

        Returns
        -------
        hp, hc : (N,) float32 — plus/cross polarizations in physical strain,
            sampled at the times given by :attr:`times_s`.
        """
        hp_dim, hc_dim = self._inner(
            self.t_out_M, params, inclination, phi_ref, t_ref=t_ref,
        )
        return hp_dim * self.amp_scale, hc_dim * self.amp_scale
