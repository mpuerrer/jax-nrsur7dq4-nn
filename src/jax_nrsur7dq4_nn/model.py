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
   each rescaled to the input spin magnitude at every node (the dynamics
   conserve |chi| exactly; see _project_spin_norm)
3. omega TCMLP(params_norm, spin_traj) → omega (1, T) → (T,)
4. quat  piece → quat  (4, T)
5. Integrate omega → orbphase (T,) via precomputed phase matrix
6. mode pieces → h_coorb (21, T) complex (re+im stacked in CANONICAL order)
7. Strain components A_m'(t) = Σ_lm Y_lm D^l_mm'(quat) h_coorb_lm' (9, T), m' = -4..4
8. Cubic spline of A_m' and orbphase from the native grid to t_out
9. hp - i hc = Σ_m' e^{-i m' orbphase} A_m' on t_out → hp, hc (M,)

Only smooth quantities are interpolated.  The native grid is sparse (~9 nodes
per orbit, spacing up to ~37 M: ~4.5 samples per cycle for m = 2 and ~2.2 for
m = 4), so the oscillating strain or inertial modes cannot be splined from it:
doing so was wrong by several per cent near merger and dominated the error
against NRSur7dq4 (~1e-4 mismatch) before steps 7-9 were introduced.  ``get_modes`` additionally rotates to the inertial frame on the
native grid (Wigner-D → h_inertial (21, T)) for diagnostics.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from jax_nrsur7dq4_nn.assembly import (
    normalize_quat,
    rotate_modes,
    strain_from_mprime,
    strain_mprime_components,
)
from jax_nrsur7dq4_nn.harmonics import ylm_vector
from jax_nrsur7dq4_nn.loader import load_all
from jax_nrsur7dq4_nn.nn_forward import (
    piece_mlp_forward,
    stacked_piece_mlp_forward,
    tcmlp_forward,
)
from jax_nrsur7dq4_nn.spline import (
    _build_spline_coeffs,
    _eval_spline,
    interpolate_channels,
    natural_spline_sigma_operator,
    spline_eval_weights,
)


# ── Physical constants ────────────────────────────────────────────────────

# Sourced from jax_nrsur7dq4_nn.constants (single source of truth, LAL-consistent).
from jax_nrsur7dq4_nn.constants import (  # noqa: E402
    MTSUN_SI as _MTSUN_SI,
    MPC_SI as _MPC_SI,
    C_SI as _C_SI,
)


# Canonical mode ordering used throughout assembly
CANONICAL_MODES: list[tuple[int, int]] = [
    (ell, m) for ell in range(2, 5) for m in range(-ell, ell + 1)
]


def _piece_arch_signature(p: "PieceMLPWeights") -> tuple:
    """Architecture key used to bucket same-shaped PieceMLP pieces.

    Two pieces with the same signature can be weight-stacked into one
    :class:`StackedPieceMLPBank` (one batched matmul per layer).
    """
    return (
        tuple(tuple(int(d) for d in w.shape) for w in p.weights),
        p.n_channels,
        p.n_time,
    )


def _group_pieces_by_arch(
    pieces: list["PieceMLPWeights"],
) -> list[list[int]]:
    """Partition piece indices into architecture buckets.

    Returns a list of index-lists; each inner list holds the positions (in the
    input ``pieces`` order) of pieces sharing one architecture signature.
    Buckets are returned in first-appearance order, and indices within a bucket
    keep their original relative order, so reassembly is a stable permutation.
    """
    buckets: dict[tuple, list[int]] = {}
    order: list[tuple] = []
    for i, p in enumerate(pieces):
        sig = _piece_arch_signature(p)
        if sig not in buckets:
            buckets[sig] = []
            order.append(sig)
        buckets[sig].append(i)
    return [buckets[sig] for sig in order]


def _safe_norm(x: Array, axis: int = 0) -> Array:
    """Euclidean norm along ``axis`` with a finite (zero) gradient at ``x = 0``."""
    sq = jnp.sum(x * x, axis=axis)
    nonzero = sq > 0.0
    return jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, sq, 1.0)), 0.0)


def _project_spin_norm(
    chi: Float[Array, "3 T"],
    chi_in: Float[Array, "3"],
) -> Float[Array, "3 T"]:
    """Rescale a predicted spin trajectory to the input spin magnitude.

    NRSur7dq4's dynamics conserve each spin magnitude exactly, and the input
    spins are the spins at the first node, so ``|chi(t)| = |chi_in|`` at every
    node. The spin networks reproduce that only approximately; projecting
    their output back onto the sphere removes the norm error and leaves the
    direction unchanged. A zero input spin gives an exactly zero trajectory.
    Differentiable everywhere, with zero gradient where a norm vanishes.
    """
    target = _safe_norm(chi_in.astype(jnp.float64)).astype(chi.dtype)
    n = _safe_norm(chi, axis=0)                                   # (T,)
    scale = jnp.where(n > 0.0, target / jnp.where(n > 0.0, n, 1.0), 0.0)
    return chi * scale


def _value_at_tref(
    y64: Float[Array, " T"],
    t_native: Float[Array, " T"],
    t_ref: float | Array,
) -> Array:
    """Cubic-spline value of a native-grid series at ``t_ref`` (float64 scalar)."""
    coeffs = _build_spline_coeffs(t_native, y64)
    t_ref_arr = jnp.atleast_1d(jnp.asarray(t_ref, dtype=jnp.float64))
    return _eval_spline(t_ref_arr, t_native, y64, coeffs)[0]


def _shift_orbphase_to_tref(
    orbphase64: Float[Array, " T"],
    t_native: Float[Array, " T"],
    t_ref: float | Array,
) -> Float[Array, " T"]:
    """Shift orbphase so that ``orbphase(t_ref) = 0``.

    Matches NRSur7dq4's ``dynamics_sur(t_ref=...)`` convention for the orbital
    phase. On its own this is only the phase half of the re-anchoring; for
    precessing systems the frame must be re-anchored consistently, see
    :func:`_shift_quat_to_tref`.
    """
    return orbphase64 - _value_at_tref(orbphase64, t_native, t_ref)


def _quat_mul(a: Array, b: Array) -> Array:
    """Hamilton product ``a ⊗ b`` of (4,) or (4, T) quaternions (w, x, y, z)."""
    return jnp.stack([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ], axis=0)


def _shift_quat_to_tref(
    quat: Float[Array, "4 T"],
    t_native: Float[Array, " T"],
    t_ref: float | Array,
    delta: float | Array,
) -> Float[Array, "4 T"]:
    """Re-anchor the frame at ``t_ref``: ``q'(t) = (q_ref ⊗ R_z(δ))⁻¹ ⊗ q(t) ⊗ R_z(δ)``.

    The network predicts the frame dynamics in the gauge ``q(t[0]) = 1``,
    ``orbphase(t[0]) = 0``. NRSur7dq4 with a reference frequency uses the gauge
    ``q(t_ref) = 1``, ``orbphase(t_ref) = 0``. With ``δ = orbphase(t_ref)`` and
    ``q_ref = q(t_ref)`` in the network's gauge, the change of gauge is

    * ``orbphase' = orbphase - δ`` (:func:`_shift_orbphase_to_tref`), and
    * ``q' = (q_ref ⊗ R_z(δ))⁻¹ ⊗ q ⊗ R_z(δ)`` (this function),

    so that the total co-orbital-to-inertial rotation becomes
    ``q' ⊗ R_z(orbphase') = R_z(-δ) ⊗ q_ref⁻¹ ⊗ [q ⊗ R_z(orbphase)]``: a
    *constant* rotation of the inertial frame that puts ``z`` along the orbital
    angular momentum and ``x`` along the separation vector at ``t_ref``, the LAL
    source frame. The right factor ``R_z(δ)`` relabels the co-precessing x axis;
    the left factor moves the inertial frame.

    Applying ``q_ref⁻¹`` alone (the convention before this fix) puts the phase
    shift in the co-orbital frame instead, which is exact only for
    non-precessing systems.
    """
    # Float64 throughout: the frame rotation must be close to a no-op for
    # non-precessing configurations whose float32 quaternion is ~identity.
    quat64 = quat.astype(jnp.float64)
    norm = jnp.sqrt(jnp.sum(quat64 * quat64, axis=0, keepdims=True))
    quat_n = quat64 / jnp.maximum(norm, 1e-12)

    q_ref = jnp.stack([_value_at_tref(quat_n[i], t_native, t_ref) for i in range(4)])
    q_ref = q_ref / jnp.maximum(jnp.linalg.norm(q_ref), 1e-12)

    half = 0.5 * jnp.asarray(delta, dtype=jnp.float64)
    rz = jnp.stack([jnp.cos(half), 0.0 * half, 0.0 * half, jnp.sin(half)])
    qr = _quat_mul(q_ref, rz)
    left = jnp.stack([qr[0], -qr[1], -qr[2], -qr[3]])        # unit-quaternion inverse
    out = _quat_mul(_quat_mul(left[:, None], quat64), rz[:, None])
    return out.astype(quat.dtype)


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


class StackedPieceMLPBank(eqx.Module):
    """Weight-stacked bank of identically-shaped :class:`PieceMLPWeights`.

    Holds ``M`` pieces that share the same architecture (same per-layer
    ``(out, in)`` shapes, same ``n_channels``/``n_time``) with their weights
    concatenated along a leading model axis, so the forward pass is one
    batched matmul per layer instead of ``M`` separate GEMMs.  This is the
    JAX equivalent of the PyTorch model bank and raises GPU occupancy on the
    many small mode/spin MLPs (see ``docs/gpu_batch_roofline_analysis.md``).

    Field shapes
    ------------
    weights : list of (M, out, in) float32, length n_layers.
    biases  : list of (M, out)     float32.
    output_mean / output_std : (M, n_channels, n_time) float32.
    """
    weights: list[Array]        # n_layers × (M, out, in) float32
    biases: list[Array]         # n_layers × (M, out) float32
    output_mean: Array          # (M, n_channels, n_time) float32
    output_std: Array           # (M, n_channels, n_time) float32
    n_models: int = eqx.field(static=True)
    n_channels: int = eqx.field(static=True)
    n_time: int = eqx.field(static=True)

    @classmethod
    def from_pieces(cls, pieces: list[PieceMLPWeights]) -> "StackedPieceMLPBank":
        """Stack a list of same-architecture PieceMLPWeights along a model axis.

        The pieces are kept in the order given; that order defines the bank's
        output ordering.  Raises ``ValueError`` if the pieces do not all share
        the same per-layer shapes / channel / time dimensions.
        """
        if not pieces:
            raise ValueError("cannot build a StackedPieceMLPBank from no pieces")
        ref = pieces[0]
        n_layers = len(ref.weights)
        ref_wshapes = [tuple(w.shape) for w in ref.weights]
        for p in pieces[1:]:
            if (
                len(p.weights) != n_layers
                or [tuple(w.shape) for w in p.weights] != ref_wshapes
                or p.n_channels != ref.n_channels
                or p.n_time != ref.n_time
            ):
                raise ValueError(
                    "StackedPieceMLPBank.from_pieces requires identical "
                    "architecture across all pieces"
                )
        weights = [
            jnp.stack([p.weights[i] for p in pieces], axis=0)
            for i in range(n_layers)
        ]
        biases = [
            jnp.stack([p.biases[i] for p in pieces], axis=0)
            for i in range(n_layers)
        ]
        return cls(
            weights=weights,
            biases=biases,
            output_mean=jnp.stack([p.output_mean for p in pieces], axis=0),
            output_std=jnp.stack([p.output_std for p in pieces], axis=0),
            n_models=len(pieces),
            n_channels=ref.n_channels,
            n_time=ref.n_time,
        )

    def __call__(self, params_norm: Array, compute_dtype: Any = None) -> Array:
        """Evaluate all pieces; returns (M, n_channels, n_time) in bank order.

        ``compute_dtype`` (e.g. ``jnp.bfloat16``) is forwarded to the kernel to
        run the matmuls in reduced precision; ``None`` keeps float32 operands.
        """
        return stacked_piece_mlp_forward(
            params_norm,
            self.weights, self.biases,
            self.output_mean, self.output_std,
            self.n_channels, self.n_time,
            compute_dtype=compute_dtype,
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

    # Natural-cubic-spline second derivatives on t_native: sigma = y @ spline_sigma_op.T
    # (output interpolation of the smooth pieces; a matmul, no runtime solve)
    spline_sigma_op: Array  # (230, 230) float64

    # Wigner-D tables for ell = 2, 3, 4
    wigner_ell2: WignerTable
    wigner_ell3: WignerTable
    wigner_ell4: WignerTable

    # Canonical mode ordering (static — part of pytree structure)
    mode_list: list = eqx.field(static=True)  # list of (l, m) tuples

    # Piece models (per-piece; used by get_dynamics, forward_remap, examples)
    omega: TCMLPWeights
    quat: PieceMLPWeights
    chiA: PieceMLPWeights
    chiB: PieceMLPWeights
    modes: list             # 21 × PieceMLPWeights, in CANONICAL_MODES order

    # Weight-stacked mode bank (the JAX "model bank"): same data as `modes`,
    # grouped by architecture so each layer is one batched matmul over a model
    # axis instead of 21 separate GEMMs.  Used by __call__ for the co-orbital
    # modes only — chiA/chiB are deliberately left per-piece (see __call__).
    mode_banks: list                                  # StackedPieceMLPBank per arch bucket
    mode_bank_indices: list = eqx.field(static=True)  # canonical indices per bucket

    # Optional reduced-precision compute dtype for the mode banks / omega TCMLP
    # (e.g. jnp.bfloat16 to engage bf16 tensor cores).  None (default) keeps
    # float32 operands — TF32 tensor cores via jax_default_matmul_precision.
    # Static so switching triggers a recompile rather than a traced branch.
    # omega is the 85%-of-FLOPs piece but feeds the phase chain, so bf16 there
    # is riskier for faithfulness than on the terminal-output modes.
    mode_compute_dtype: Any = eqx.field(static=True, default=None)
    omega_compute_dtype: Any = eqx.field(static=True, default=None)

    # Rescale the predicted spin trajectories to the input spin magnitudes
    # (see _project_spin_norm). On by default; with_spin_norm_projection(False)
    # gives the raw network output, which is what the model returned before
    # this option existed.
    project_spin_norm: bool = eqx.field(static=True, default=True)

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
        self.spline_sigma_op = jnp.asarray(
            natural_spline_sigma_operator(np.asarray(self.t_native)), dtype=jnp.float64,
        )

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

        # ── Weight-stacked banks ───────────────────────────────────────
        # Group the 21 mode pieces into architecture buckets (l=2,3 are
        # 512×7; l=4 are 256×5) and stack each bucket.  mode_bank_indices[k]
        # gives the canonical positions of the modes in mode_banks[k], so the
        # scattered bank outputs reassemble into CANONICAL_MODES order.
        self.mode_bank_indices = _group_pieces_by_arch(self.modes)
        self.mode_banks = [
            StackedPieceMLPBank.from_pieces([self.modes[i] for i in idx])
            for idx in self.mode_bank_indices
        ]
        # Default: float32 operands (TF32 tensor cores).  Use with_mode_precision
        # / with_omega_precision to opt into bf16 for those stages.
        self.mode_compute_dtype = None
        self.omega_compute_dtype = None
        self.project_spin_norm = True

    # ── Stacked-bank helpers ───────────────────────────────────────────────

    def _eval_mode_banks(
        self, params_norm: Array, compute_dtype: Any = None,
    ) -> Array:
        """Evaluate the stacked mode banks → (21, T) complex64 in canonical order.

        Each bank returns ``(M_bucket, 2, T)`` (re/im channels); we scatter the
        buckets back into the canonical 21-mode ordering and combine the two
        channels into a complex mode time series.

        ``compute_dtype`` is forwarded to each bank's matmuls (``jnp.bfloat16``
        for the bf16 tensor-core path; ``None`` keeps float32 operands).  The
        modes are terminal outputs, so reduced precision here does not feed the
        phase chain — see :meth:`__call__`.
        """
        T = self.modes[0].n_time
        re = jnp.zeros((len(self.modes), T), dtype=jnp.float32)
        im = jnp.zeros((len(self.modes), T), dtype=jnp.float32)
        for bank, idx in zip(self.mode_banks, self.mode_bank_indices):
            out = bank(params_norm, compute_dtype=compute_dtype)  # (M_bucket, 2, T)
            rows = jnp.asarray(idx)
            re = re.at[rows].set(out[:, 0, :])
            im = im.at[rows].set(out[:, 1, :])
        return (re + 1j * im).astype(jnp.complex64)

    def _replace_static(self, **overrides: Any) -> "NRSur7dq4NNModelGeometric":
        """Return a field-for-field copy with the given static fields overridden.

        ``*_compute_dtype`` are static (non-leaf) fields and ``__init__`` takes
        only ``h5path``, so neither ``eqx.tree_at`` nor ``dataclasses.replace``
        can set them.  Build a shallow copy of the frozen module instead.
        """
        new = object.__new__(type(self))
        for name in self.__dataclass_fields__:
            object.__setattr__(new, name, getattr(self, name))
        for name, val in overrides.items():
            object.__setattr__(new, name, val)
        return new

    def with_mode_precision(self, compute_dtype: Any) -> "NRSur7dq4NNModelGeometric":
        """Return a copy that evaluates the mode banks in ``compute_dtype``.

        ``compute_dtype=jnp.bfloat16`` engages the bf16 tensor-core path for the
        21 co-orbital mode MLPs only (~1.2–1.7× faster, ~1e-2 kernel error, but
        negligible waveform *mismatch* since the modes are terminal outputs).
        ``compute_dtype=None`` restores the default float32/TF32 path.  This is
        an eqx-style functional update — the original model is unchanged.
        """
        return self._replace_static(mode_compute_dtype=compute_dtype)

    def with_omega_precision(self, compute_dtype: Any) -> "NRSur7dq4NNModelGeometric":
        """Return a copy that evaluates the omega TCMLP in ``compute_dtype``.

        omega carries ~85% of the model's FLOPs, so it is the highest-leverage
        throughput target — but its output is *integrated* into orbital phase
        and drives the Wigner-D ``e^{-imφ}`` factors, so bf16 here can build a
        coherent phase bias.  Always check the waveform mismatch before using
        it (unlike :meth:`with_mode_precision`, this is not automatically safe).
        ``compute_dtype=None`` restores the default float32/TF32 path.
        """
        return self._replace_static(omega_compute_dtype=compute_dtype)

    def with_spin_norm_projection(self, enabled: bool) -> "NRSur7dq4NNModelGeometric":
        """Return a copy with spin-norm projection switched on or off.

        On (the default), each predicted spin trajectory is rescaled at every
        node to the magnitude of the input spin, which the dynamics conserve
        exactly; this removes the networks' norm drift before the spins
        condition omega. Off returns the raw network output.
        """
        return self._replace_static(project_spin_norm=bool(enabled))

    def _spin_trajectories(
        self, params64: Float[Array, "7"], params_norm: Float[Array, "7"],
    ) -> tuple[Array, Array]:
        """Co-precessing spin trajectories ``(chiA, chiB)``, each (3, T) float32.

        Kept as separate per-piece GEMMs -- NOT weight-stacked -- on purpose:
        chiA/chiB feed the omega TCMLP and the orbital-phase integral, and the
        resulting phase enters the Wigner-D rotation as oscillatory factors
        e^{-imφ} with φ reaching hundreds of radians. A float32 reduction-order
        change (batched einsum vs h@Wᵀ) of only ~1e-6 in the spin trajectory
        therefore amplifies to ~1e-2 in the assembled waveform. The mode pieces
        are terminal outputs with no such amplification, so only those are
        stacked.
        """
        chiA = piece_mlp_forward(
            params_norm,
            self.chiA.weights, self.chiA.biases,
            self.chiA.output_mean, self.chiA.output_std,
            self.chiA.n_channels, self.chiA.n_time,
        )  # (3, T)
        chiB = piece_mlp_forward(
            params_norm,
            self.chiB.weights, self.chiB.biases,
            self.chiB.output_mean, self.chiB.output_std,
            self.chiB.n_channels, self.chiB.n_time,
        )  # (3, T)
        if self.project_spin_norm:
            chiA = _project_spin_norm(chiA, params64[1:4])
            chiB = _project_spin_norm(chiB, params64[4:7])
        return chiA, chiB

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
            (3, T) float32 — co-precessing spin trajectory of body A, rescaled
            to the input magnitude at every node unless
            :meth:`with_spin_norm_projection` switched that off.
        ``chiB``
            (3, T) float32 — spin trajectory of body B (likewise).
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

        # 2. chiA and chiB (norm-projected unless switched off)
        chiA_out, chiB_out = self._spin_trajectories(params64, params_norm)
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
            compute_dtype=self.omega_compute_dtype,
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

    def _pieces(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
    ) -> dict[str, Array]:
        """Shared forward pass: the waveform pieces on the native grid.

        Runs steps 1-6 of the surrogate (spins, omega, quaternion, orbital
        phase, co-orbital modes).  Both :meth:`__call__` and :meth:`get_modes`
        build on this method, so the pieces that enter the strain are exactly
        the ones :meth:`get_modes` exposes -- there is no second code path
        that could drift.

        Returns a dict with ``chiA``, ``chiB``, ``omega``, ``quat_raw`` (the
        quaternion network output; the rotation normalises it), ``orbphase64``
        (float64) and ``h_coorb``.
        """
        # 1. Normalise parameters to [-1, 1] in float32
        params64 = params.astype(jnp.float64)
        params_norm = (
            2.0 * (params64 - self.param_min) / (self.param_max - self.param_min) - 1.0
        ).astype(jnp.float32)

        # 2. chiA and chiB (needed as spin_traj for omega; norm-projected
        #    unless switched off). See _spin_trajectories for why they are not
        #    weight-stacked.
        chiA_out, chiB_out = self._spin_trajectories(params64, params_norm)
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
            compute_dtype=self.omega_compute_dtype,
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
        #    orbphase[i] = integral of omega from t[0] to t[i].
        #    When t_ref is given, change to NRSur7dq4's dynamics_sur(t_ref=...)
        #    gauge, orbphase(t_ref) = 0 and quat(t_ref) = identity. With
        #    δ = orbphase(t_ref), the frame shift (gated by
        #    anchor_frame_at_tref) needs δ, so it is applied here, after the
        #    phase integration. See _shift_quat_to_tref for the derivation.
        orbphase64 = omega.astype(jnp.float64) @ self.phase_matrix.T
        if t_ref is not None:
            delta = _value_at_tref(orbphase64, self.t_native, t_ref)
            if anchor_frame_at_tref:
                quat_out = _shift_quat_to_tref(quat_out, self.t_native, t_ref, delta)
            orbphase64 = orbphase64 - delta

        # 6. Co-orbital modes → (21, T) complex — stacked banks (one batched
        #    matmul per layer per architecture bucket, in place of 21 GEMMs).
        #    mode_compute_dtype (default None → TF32) can opt into bf16 here;
        #    the modes are terminal outputs so reduced precision does not
        #    propagate into the phase chain.
        h_coorb = self._eval_mode_banks(
            params_norm, compute_dtype=self.mode_compute_dtype,
        )  # (21, T) complex64

        return {
            "chiA": chiA_out,
            "chiB": chiB_out,
            "omega": omega,
            "quat_raw": quat_out,
            "orbphase64": orbphase64,
            "h_coorb": h_coorb,
        }

    def _inertial_modes(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
    ) -> dict[str, Array]:
        """Native-grid pieces plus the inertial-frame modes (for :meth:`get_modes`).

        Rotates the co-orbital modes to the inertial frame on the native grid
        (Wigner-D with quaternion and orbital phase).  :meth:`__call__` does
        not use ``h_inertial``: it oscillates too fast to be interpolated from
        the native grid (see the module docstring).
        """
        p = self._pieces(params, t_ref=t_ref, anchor_frame_at_tref=anchor_frame_at_tref)
        orbphase = p["orbphase64"].astype(jnp.float32)  # (T,)

        # 7'. Rotate to inertial frame via Wigner-D
        h_inertial = rotate_modes(
            p["h_coorb"], p["quat_raw"], orbphase,
            self.wigner_ell2, self.wigner_ell3, self.wigner_ell4,
        )  # (21, T) complex64

        return {
            "t_native": self.t_native,
            "chiA": p["chiA"],
            "chiB": p["chiB"],
            "omega": p["omega"],
            "orbphase": orbphase,
            # Unit quaternion actually used by the Wigner-D rotation (which
            # normalises internally; normalising here keeps the rotation input
            # unchanged while exposing the physically meaningful unit quaternion).
            "quat": normalize_quat(p["quat_raw"]),
            "h_coorb": p["h_coorb"],
            "h_inertial": h_inertial,
        }

    def get_modes(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
    ) -> dict[str, Array]:
        """Return the intrinsic dynamics and waveform modes on the native grid.

        Convenience accessor exposing the internal pieces of the forward pass
        without the spherical-harmonic projection.  ``chiA``, ``chiB``,
        ``omega``, ``quat``, ``orbphase`` and ``h_coorb`` are the values
        :meth:`__call__` builds the strain from (same code path via
        :meth:`_pieces`; ``__call__`` keeps the orbital phase in float64).

        ``h_inertial`` oscillates at m times the orbital frequency and the
        native grid gives it only ~4.5 samples per cycle for m = 2 and ~2.2
        for m = 4: do not spline it to a finer grid (several per cent error).  To resample inertial modes, interpolate the smooth pieces
        (``h_coorb``, ``quat``, ``orbphase``) and rotate on the fine grid
        (:func:`jax_nrsur7dq4_nn.assembly.rotate_modes`), as gwsurrogate does.

        Parameters
        ----------
        params, t_ref, anchor_frame_at_tref
            Same meaning as in :meth:`__call__`.

        Returns
        -------
        dict with keys:

        ``t_native``  (T,) float64 -- native time grid in units of M.
        ``chiA``, ``chiB``  (3, T) float32 -- spin trajectories.
        ``omega``  (T,) float32 -- orbital angular frequency (1/M).
        ``orbphase``  (T,) float32 -- integrated orbital phase.
        ``quat``  (4, T) float32 -- unit coprecessing-frame quaternion
        (w, x, y, z); the normalised quaternion used by the Wigner-D rotation.
        ``h_coorb``  (21, T) complex64 -- co-orbital-frame modes.
        ``h_inertial``  (21, T) complex64 -- inertial-frame modes on the
        native grid (diagnostic; see above).

        Mode rows follow ``self.mode_list`` ((l, m) ordering).
        """
        return self._inertial_modes(
            params, t_ref=t_ref, anchor_frame_at_tref=anchor_frame_at_tref,
        )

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
        hp, hc : (M,) float32 polarizations on t_out.  Only smooth pieces
            are interpolated from the native grid; the orbital-phase factors
            are applied on t_out (steps 7-9 of the module docstring).
        """
        p = self._pieces(
            params, t_ref=t_ref, anchor_frame_at_tref=anchor_frame_at_tref,
        )

        # 7. Spin-weighted spherical harmonics and the m' components of the
        #    strain on the native grid.  gwsurrogate / LAL convention: the
        #    azimuthal angle is pi/2 - phi_ref, not phi_ref directly (see
        #    gwsurrogate surrogate.py line ~2090).
        ylm = ylm_vector(self.mode_list, inclination, jnp.pi / 2 - phi_ref)  # (21,) complex64
        A = strain_mprime_components(
            p["h_coorb"], p["quat_raw"], ylm,
            self.wigner_ell2, self.wigner_ell3, self.wigner_ell4,
        )  # (9, T) complex128

        # 8. Interpolate the smooth A_m' and orbital phase to t_out
        y_nat = jnp.concatenate(
            [A.real, A.imag, p["orbphase64"][None, :]], axis=0,
        )  # (19, T) float64
        weights = spline_eval_weights(t_out.astype(jnp.float64), self.t_native)
        y_out = interpolate_channels(y_nat, self.spline_sigma_op, weights)  # (19, M)

        # 9. Restore the orbital-phase factors on t_out: hp - i hc
        h = strain_from_mprime(y_out[:9] + 1j * y_out[9:18], y_out[18])  # (M,) c128

        return h.real.astype(jnp.float32), (-h.imag).astype(jnp.float32)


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
    anchor_frame_at_tref: bool = False,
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
        starts at NRSur7dq4's start time for *f_low* (gwsurrogate/LAL
        ``t_low``), earlier data are discarded.  That time follows
        NRSur7dq4's frozen-spin rule (:func:`jax_nrsur7dq4_nn.nrsur_tref.tref_nrsur`):
        with ``t_ref`` given, the rule uses the spins at ``t_ref`` (as
        gwsurrogate does with ``f_ref`` set); without, the spins at the start
        itself, i.e. ``t_low`` solves ``t = rule(chi_coorb(t))`` (gwsurrogate
        with ``f_ref = f_low``).  If *f_low* lies below the surrogate's start
        frequency, or is *None*, the full native grid is used (from
        t ≈ −4300 M).
    inclination : float or Array
        Inclination angle in radians (default 0 = face-on).
    phi_ref : float or Array
        Reference azimuthal angle in radians (default 0).
    t_ref : float, Array or None
        Reference time in units of M (e.g. ``info["t_ref"]`` from the spin
        solvers), see :meth:`NRSur7dq4NNModelGeometric.__call__`.
    anchor_frame_at_tref : bool
        Also re-anchor the frame at ``t_ref``; needed with ``t_ref`` to
        reproduce NRSur7dq4 at a reference frequency for precessing systems.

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
        from jax_nrsur7dq4_nn.fref import (
            _coorb_spins_at_time, _safe_inspiral_range, tref_from_t0_dynamics,
        )
        from jax_nrsur7dq4_nn.nrsur_tref import omega_frozen_nodes_np, tref_nrsur_np

        omega_low = float(np.pi * f_low * t_scale)
        dyn = model.get_dynamics(params)
        n_safe, omega_max_safe = _safe_inspiral_range(dyn["omega"])

        if omega_low > omega_max_safe:
            raise ValueError(
                f"f_low={f_low:.1f} Hz exceeds the maximum safe GW frequency "
                f"({omega_max_safe / (np.pi * t_scale):.1f} Hz) for "
                f"M_total={M_total_Msun} Msun.  Use a lower f_low."
            )

        # NRSur7dq4's start time for omega_low (gwsurrogate's t_low). It is
        # NRSur7dq4's frozen-spin rule, not the crossing of the predicted
        # omega(t), which differs by up to ~10 M for precessing systems.
        q = params[0]
        if t_ref is not None:
            # spins frozen at the reference epoch, as gwsurrogate with f_ref set
            chi6 = np.asarray(_coorb_spins_at_time(model, dyn, jnp.asarray(t_ref, jnp.float64)))
            if omega_low > float(omega_frozen_nodes_np(q, chi6[:3], chi6[3:])[0]):
                t_start_M = tref_nrsur_np(float(q), chi6[:3], chi6[3:], omega_low)
        elif omega_low > float(dyn["omega"][0]):
            # spins at the start itself (gwsurrogate with f_ref = f_low)
            t_start_M = max(float(tref_from_t0_dynamics(model, dyn, q, omega_low)),
                            t_start_M)
        # else: f_low is below the starting frequency; use full native grid

    # Build output time grid in geometric units
    t_out_M = jnp.arange(t_start_M, t_end_M, dt_M)

    # Evaluate dimensionless strain
    hp_dim, hc_dim = model(t_out_M, params, inclination, phi_ref, t_ref=t_ref,
                           anchor_frame_at_tref=anchor_frame_at_tref)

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

    def with_spin_norm_projection(self, enabled: bool) -> "NRSur7dq4NNModel":
        """Return a copy whose geometric model has spin-norm projection on or off.

        See :meth:`NRSur7dq4NNModelGeometric.with_spin_norm_projection`.
        """
        return eqx.tree_at(
            lambda m: m._inner, self, self._inner.with_spin_norm_projection(enabled),
        )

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

    def get_modes(
        self,
        params: Float[Array, "7"],
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
    ) -> dict:
        """Return the intrinsic dynamics and waveform modes on the native grid.

        Delegates to :meth:`NRSur7dq4NNModelGeometric.get_modes`.  As with
        :meth:`get_dynamics`, the returned arrays are in the model's internal
        geometric convention (native time grid in units of M; ``h_coorb`` /
        ``h_inertial`` are the dimensionless waveform modes).  For physical
        strain modes, multiply by :attr:`amp_scale`.
        """
        return self._inner.get_modes(
            params, t_ref=t_ref, anchor_frame_at_tref=anchor_frame_at_tref,
        )

    # ── Forward pass ──────────────────────────────────────────────────────

    def __call__(
        self,
        params: Float[Array, "7"],
        inclination: float | Array = 0.0,
        phi_ref: float | Array = 0.0,
        t_ref: float | Array | None = None,
        anchor_frame_at_tref: bool = False,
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
        anchor_frame_at_tref : bool
            Also re-anchor the frame at ``t_ref`` (``q(t_ref) = identity``).
            Needed, with ``t_ref`` from the spin solver, to reproduce
            NRSur7dq4 evaluated with spins at a reference frequency for
            precessing systems; the phase shift alone is exact only for
            non-precessing ones.

        Returns
        -------
        hp, hc : (N,) float32 — plus/cross polarizations in physical strain,
            sampled at the times given by :attr:`times_s`.
        """
        hp_dim, hc_dim = self._inner(
            self.t_out_M, params, inclination, phi_ref, t_ref=t_ref,
            anchor_frame_at_tref=anchor_frame_at_tref,
        )
        return hp_dim * self.amp_scale, hc_dim * self.amp_scale
