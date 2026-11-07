"""
JAX waveform assembly: Wigner-D rotation and strain projection.

Ported from the reference PyTorch implementation.  All functions are pure JAX,
suitable for jax.jit / jax.vmap.

Design notes
------------
- Branchless Wigner-D: uses the general Boyle formula with precomputed
  polynomial tables loaded from the HDF5 (no ra≈0 / rb≈0 branch — physical
  quaternions never trigger those cases, and clamping keeps numerics stable).
- Internal complex128 precision for Wigner-D matching the PyTorch reference.
- Mode stacking follows CANONICAL_MODES order: (2,-2)..(2,2) then (3,-3)..
  (3,3) then (4,-4)..(4,4) — 21 modes total.

References
----------
Boyle (2013), arXiv:1302.2919 — Wigner D-matrix formula.
Reisswig convention for spin-weighted spherical harmonics.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


# ── Quaternion utilities ──────────────────────────────────────────────────

def normalize_quat(q: Float[Array, "4 T"]) -> Float[Array, "4 T"]:
    """Normalize quaternion columns to unit norm.  q: (4, T)."""
    norm = jnp.sqrt(jnp.sum(q * q, axis=0, keepdims=True))  # (1, T)
    return q / jnp.maximum(norm, 1e-12)


# ── Power stacks ──────────────────────────────────────────────────────────

def _power_stack(z: Array, max_pow: int) -> Array:
    """z^k for k = -max_pow .. +max_pow, shape (2*max_pow+1, N).

    Index mapping: result[k + max_pow] = z^k.
    max_pow is a static Python int (determined by ell at trace time).

    ``z`` can legitimately be exactly zero: for an identity rotor (rb = 0) or a
    180-degree in-plane rotation (ra = 0), the Cayley-Klein parameter vanishes.
    The negative powers ``z^-k`` are then undefined, but the Wigner-D formula
    only ever multiplies them by compensating ``|z|^2`` factors that vanish at
    least as fast, so the true matrix element is finite (zero).  We therefore
    define ``z^-k := 0`` at ``z = 0``; the ``jnp.where`` guards ``1/z`` so both
    the value and its gradient stay finite (naive ``1/0`` gives NaN — complex
    division by zero is ``nan+nanj`` — which would poison ``nan * 0``).
    """
    N = z.shape[0]
    ones = jnp.ones((1, N), dtype=z.dtype)
    z_rep = jnp.broadcast_to(z[None, :], (max_pow, N))
    pos = jnp.concatenate([ones, jnp.cumprod(z_rep, axis=0)], axis=0)  # (max_pow+1, N)
    is_zero = z == 0
    safe_z = jnp.where(is_zero, jnp.ones_like(z), z)
    inv = jnp.where(is_zero, jnp.zeros_like(z), 1.0 / safe_z)
    inv_rep = jnp.broadcast_to(inv[None, :], (max_pow, N))
    neg = jnp.flip(jnp.cumprod(inv_rep, axis=0), axis=0)              # (max_pow, N)
    return jnp.concatenate([neg, pos], axis=0)                         # (2*max_pow+1, N)


def _nonneg_power_stack(x: Array, max_pow: int) -> Array:
    """x^k for k = 0 .. max_pow, shape (max_pow+1, N).

    max_pow is a static Python int.
    """
    N = x.shape[0]
    ones = jnp.ones((1, N), dtype=x.dtype)
    x_rep = jnp.broadcast_to(x[None, :], (max_pow, N))
    pows = jnp.cumprod(x_rep, axis=0)                  # (max_pow, N): x^1..x^max_pow
    return jnp.concatenate([ones, pows], axis=0)        # (max_pow+1, N)


# ── Wigner D-matrix ───────────────────────────────────────────────────────

def wigner_D_matrix(
    ra: Array,         # (T,) complex128
    rb: Array,         # (T,) complex128
    ra_idx: Array,     # (dim, dim) int32  — ra_exp + max_pow
    rb_idx: Array,     # (dim, dim) int32
    araSq_idx: Array,  # (dim,) int32
    wcoef: Array,      # (dim, dim) complex128
    poly: Array,       # (dim, dim, max_rho) complex128
    max_pow: int,      # static Python int = 2*ell
) -> Array:            # (T, dim, dim) complex128
    """Branchless Wigner D-matrix via precomputed polynomial tables.

    Implements the general-case Boyle (2013) formula:

        D[m, mp] = wcoef[m,mp] * ra^{ra_exp[m,mp]} * rb^{rb_exp[m,mp]}
                   * |ra|^{2*araSq_exp[m]} * sum_k(poly[m,mp,k] * R^k)

    where R = |rb/ra|^2.  All index arrays are pre-shifted so ra_idx[i,j]
    = ra_exp[i,j] + max_pow, making all gathered indices non-negative.

    Parameters
    ----------
    ra, rb     : (T,) complex128 Cayley-Klein parameters.
    ra_idx     : (dim, dim) int32 shifted exponent index for ra powers.
    rb_idx     : (dim, dim) int32 shifted exponent index for rb powers.
    araSq_idx  : (dim,) int32 index for |ra|^2 powers.
    wcoef      : (dim, dim) complex128 Wigner coefficient table.
    poly       : (dim, dim, max_rho) complex128 polynomial coefficient table.
    max_pow    : Python int, equals 2*ell.

    Returns
    -------
    (T, dim, dim) complex128 D-matrix.
    """
    max_rho = poly.shape[2]

    ra_all = _power_stack(ra, max_pow)              # (2*max_pow+1, T) c128
    rb_all = _power_stack(rb, max_pow)

    abs_ra_sq = jnp.real(ra * jnp.conj(ra)).clip(1e-30)     # (T,) f64
    abs_ra_sq_all = _nonneg_power_stack(abs_ra_sq, max_pow)  # (max_pow+1, T)

    ratio_sq = jnp.real(rb * jnp.conj(rb)) / abs_ra_sq      # (T,)
    ratio_all = _nonneg_power_stack(ratio_sq, max_rho - 1)   # (max_rho, T)

    # Advanced indexing: (K, T)[dim, dim] → (dim, dim, T)
    ra_part = ra_all[ra_idx]                # (dim, dim, T) c128
    rb_part = rb_all[rb_idx]                # (dim, dim, T) c128
    araSq_part = abs_ra_sq_all[araSq_idx]  # (dim, T)

    # Polynomial sum: (dim, dim, max_rho) × (max_rho, T) → (dim, dim, T)
    poly_vals = jnp.einsum('ijr,rt->ijt', poly, ratio_all.astype(poly.dtype))

    # Combine all factors: (dim, dim, T)
    D = (
        wcoef[:, :, None]
        * ra_part
        * rb_part
        * araSq_part[:, None, :].astype(wcoef.dtype)
        * poly_vals
    )

    return D.transpose(2, 0, 1)   # (T, dim, dim) complex128


# ── Cayley-Klein parameters from quaternion + orbphase ────────────────────

def _cayley_klein(
    quat: Float[Array, "4 T"],
    orbphase: Float[Array, " T"],
) -> tuple[Array, Array]:
    """Compose quat with orbphase z-rotation, invert, return CK params (ra, rb).

    Follows the gwsurrogate / Boyle 2013 convention used in the PyTorch
    CompiledAssembler: compose q_total = quat * q_orb, then invert by
    negating the xyz components before extracting Cayley-Klein parameters.
    """
    # Normalize
    norm = jnp.sqrt(jnp.sum(quat * quat, axis=0, keepdims=True))  # (1, T)
    q = quat / jnp.maximum(norm, 1e-12)

    # q_orb = (cos(phi/2), 0, 0, sin(phi/2))
    half = 0.5 * orbphase
    qo_w = jnp.cos(half)
    qo_z = jnp.sin(half)

    # Hamilton product: q * q_orb (x2 = y2 = 0)
    w1, x1, y1, z1 = q[0], q[1], q[2], q[3]
    w = w1 * qo_w - z1 * qo_z
    x = x1 * qo_w + y1 * qo_z
    y = y1 * qo_w - x1 * qo_z
    z = z1 * qo_w + w1 * qo_z

    # Invert (negate xyz) → Cayley-Klein params: ra = w - iz, rb = -y - ix
    ra = (w - 1j * z).astype(jnp.complex128)
    rb = (-y - 1j * x).astype(jnp.complex128)
    return ra, rb


# ── Mode rotation ─────────────────────────────────────────────────────────

def rotate_modes(
    h_coorb: Array,  # (21, T) complex64 — CANONICAL_MODES order
    quat: Array,     # (4, T) float32
    orbphase: Array, # (T,) float32
    wigner_ell2,     # WignerTable for ell=2 (from model.py)
    wigner_ell3,     # WignerTable for ell=3
    wigner_ell4,     # WignerTable for ell=4
) -> Array:          # (21, T) complex64
    """Rotate co-orbital frame modes to the inertial frame.

    Uses einsum per ell block: h_rot[i,t] = sum_j D[t,i,j] h[j,t].
    Modes are stacked in CANONICAL_MODES order:
      ell=2: indices  0.. 4 (dim=5)
      ell=3: indices  5..11 (dim=7)
      ell=4: indices 12..20 (dim=9)
    """
    ra, rb = _cayley_klein(quat, orbphase)

    parts = []
    offset = 0
    for ell, tbl in ((2, wigner_ell2), (3, wigner_ell3), (4, wigner_ell4)):
        dim = 2 * ell + 1
        D = wigner_D_matrix(
            ra, rb,
            tbl.ra_idx, tbl.rb_idx, tbl.araSq_idx,
            tbl.wcoef, tbl.poly, tbl.max_pow,
        )                                                  # (T, dim, dim) c128
        D = D.astype(jnp.complex64)                        # (T, dim, dim) c64
        h_block = h_coorb[offset : offset + dim, :]       # (dim, T) c64
        h_rot = jnp.einsum('tij,jt->it', D, h_block)      # (dim, T) c64
        parts.append(h_rot)
        offset += dim

    return jnp.concatenate(parts, axis=0)                 # (21, T) c64


# ── Strain assembly ───────────────────────────────────────────────────────

def assemble_strain(
    h_inertial: Array,  # (n_modes, T) complex64
    ylm_vec: Array,     # (n_modes,) complex64 — precomputed Y^{-2}_{lm}
) -> tuple[Array, Array]:
    """Project inertial-frame modes onto plus/cross polarizations.

    h_+(t) - i h_x(t) = sum_{l,m} Y^{-2}_{lm}(iota, phi) h_{lm}(t)

    Parameters
    ----------
    h_inertial : (n_modes, T) complex array.
    ylm_vec    : (n_modes,) complex array of spin-weighted harmonics.

    Returns
    -------
    h_plus, h_cross : (T,) float32 arrays.
    """
    h_total = jnp.einsum('m,mt->t', ylm_vec, h_inertial.astype(ylm_vec.dtype))
    return h_total.real.astype(jnp.float32), (-h_total.imag).astype(jnp.float32)


# ── Strain via the m' decomposition (smooth pieces only) ──────────────────
#
# The inertial modes are h_lm = sum_m' D^l_{m m'}(q) e^{-i m' phi} h^coorb_{l m'}:
# the orbital-phase rotation R_z(phi) is diagonal in m'.  Projecting onto the
# spin-weighted harmonics therefore splits the strain as
#
#     h_+ - i h_x = sum_{m'=-4}^{4} e^{-i m' phi(t)} A_{m'}(t),
#     A_{m'}(t)   = sum_{l, m} Y_lm D^l_{m m'}(q(t)) h^coorb_{l m'}(t).
#
# A_{m'} carries only the slow coprecessing-frame rotation and the co-orbital
# mode evolution, so it -- like phi -- can be cubic-spline interpolated from
# the sparse native grid.  The strain itself cannot: at ~9 nodes per orbit it
# gets ~4.5 samples per cycle for m = 2 and ~2.2 for m = 4, so a cubic spline
# of it is wrong by several per cent.  Interpolating A_{m'}
# and phi and applying the phase factors on the output grid is exact on the
# nodes and reproduces rotating on the output grid to round-off, at the cost of
# a node-grid Wigner-D plus 19 interpolated channels.

def strain_mprime_components(
    h_coorb: Array,  # (21, T) complex — CANONICAL_MODES order
    quat: Array,     # (4, T) float — coprecessing-frame quaternion (normalised here)
    ylm_vec: Array,  # (21,) complex — Y^{-2}_{lm}(iota, pi/2 - phi_ref)
    wigner_ell2,     # WignerTable for ell=2
    wigner_ell3,     # WignerTable for ell=3
    wigner_ell4,     # WignerTable for ell=4
) -> Array:          # (9, T) complex128, row m' + 4
    """``A_{m'}(t) = sum_{l,m} Y_lm D^l_{m m'}(q(t)) h^coorb_{l m'}(t)`` for m' = -4..4.

    Uses the same Wigner-D tables and conventions as :func:`rotate_modes` with
    the orbital phase set to zero; :func:`strain_from_mprime` restores it.
    """
    T = h_coorb.shape[1]
    ra, rb = _cayley_klein(quat, jnp.zeros((T,), dtype=quat.dtype))
    ylm = ylm_vec.astype(jnp.complex128)
    A = jnp.zeros((9, T), dtype=jnp.complex128)
    offset = 0
    for ell, tbl in ((2, wigner_ell2), (3, wigner_ell3), (4, wigner_ell4)):
        dim = 2 * ell + 1
        D = wigner_D_matrix(
            ra, rb,
            tbl.ra_idx, tbl.rb_idx, tbl.araSq_idx,
            tbl.wcoef, tbl.poly, tbl.max_pow,
        )                                                        # (T, m, m') c128
        h_block = h_coorb[offset : offset + dim, :].astype(jnp.complex128)
        contrib = jnp.einsum(
            "m,tmn,nt->nt", ylm[offset : offset + dim], D, h_block,
        )                                                        # (m', T)
        A = A.at[4 - ell : 4 + ell + 1].add(contrib)
        offset += dim
    return A


def strain_from_mprime(
    A: Array,         # (9, M) complex, row m' + 4
    orbphase: Array,  # (M,) float64 orbital phase
) -> Array:           # (M,) complex128: h_+ - i h_x
    """Strain ``h_+ - i h_x = sum_{m'} e^{-i m' phi} A_{m'}`` (see :func:`strain_mprime_components`)."""
    z1 = jnp.exp(-1j * orbphase.astype(jnp.float64))   # e^{-i phi}
    z2 = z1 * z1
    z3 = z2 * z1
    z4 = z2 * z2
    h = A[4]
    for k, zk in ((1, z1), (2, z2), (3, z3), (4, z4)):
        h = h + A[4 + k] * zk + A[4 - k] * jnp.conj(zk)
    return h
