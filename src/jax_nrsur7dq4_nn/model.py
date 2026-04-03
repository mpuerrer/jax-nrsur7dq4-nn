"""
NRSur7dq4NNModel: top-level equinox Module.

Loads all trained piece weights from NRSur7dq4_NN.h5, stores them as
immutable equinox Module fields, and exposes a single ``__call__`` that
produces hp, hc polarizations for given time array and physical parameters.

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
from jax_nrsur7dq4_nn.spline import interpolate_to_grid


# Canonical mode ordering used throughout assembly
CANONICAL_MODES: list[tuple[int, int]] = [
    (ell, m) for ell in range(2, 5) for m in range(-ell, ell + 1)
]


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

class NRSur7dq4NNModel(eqx.Module):
    """JAX neural-network surrogate for NRSur7dq4.

    Load once, call repeatedly with jit/vmap::

        model = NRSur7dq4NNModel()
        hp, hc = eqx.filter_jit(model)(times, params)

    Parameters (physical)
    ---------------------
    t_out  : (M,) time array in units of M (e.g. linspace(-4300, 100, 4096)).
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

        # 4. Integrate omega → orbital phase
        orbphase = (
            omega.astype(jnp.float64) @ self.phase_matrix.T
        ).astype(jnp.float32)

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
    ) -> tuple[Array, Array]:
        """Evaluate the waveform surrogate.

        Parameters
        ----------
        t_out       : (M,) target time array in units of M.
        params      : (7,) physical parameters [q, chiAx, chiAy, chiAz,
                      chiBx, chiBy, chiBz].
        inclination : inclination angle in radians.
        phi_ref     : reference azimuthal angle in radians.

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

        # 5. Integrate omega → orbital phase via precomputed linear operator
        #    orbphase[i] = integral of omega from t[0] to t[i]
        orbphase = (
            omega.astype(jnp.float64) @ self.phase_matrix.T
        ).astype(jnp.float32)  # (T,)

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
