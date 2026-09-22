"""
JAX waveform assembly: Wigner-D rotation and strain projection.

Ported from the reference PyTorch implementation.  All functions are pure JAX,
suitable for jax.jit / jax.vmap.

Design notes
------------
- Branchless Wigner-D: uses the general Boyle formula with precomputed
  polynomial tables loaded from the HDF5, algebraically rearranged so that
  every power is non-negative (no ra≈0 / rb≈0 branch, no division, and no
  overflow/underflow pair to cancel).
- The Wigner-D working dtype is an explicit choice (``precision.complex_dtype``),
  not something inherited from ``jax_enable_x64``; the formula is written so
  that it is correct in float32 as well as float64 (see ``wigner_D_matrix``).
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

from jax_nrsur7dq4_nn.precision import complex_dtype


# ── Quaternion utilities ──────────────────────────────────────────────────

def normalize_quat(q: Float[Array, "4 T"]) -> Float[Array, "4 T"]:
    """Normalize quaternion columns to unit norm.  q: (4, T)."""
    norm = jnp.sqrt(jnp.sum(q * q, axis=0, keepdims=True))  # (1, T)
    return q / jnp.maximum(norm, 1e-12)


# ── Power stacks ──────────────────────────────────────────────────────────

def _nonneg_power_stack(x: Array, max_pow: int) -> Array:
    """x^k for k = 0 .. max_pow, shape (max_pow+1, N).

    max_pow is a static Python int.

    Only non-negative powers are ever needed (see :func:`wigner_D_matrix`), so
    this is total: it has no 1/x, and at x = 0 it returns [1, 0, ..., 0], which
    is the correct limit of every term it feeds.

    Built by an unrolled running product rather than ``jnp.cumprod``.  max_pow
    is at most 8, so the unrolled form is the same arithmetic in the same
    order, but it uses only ``mul``: ``cumprod``'s reverse rule goes through a
    scatter, which the Metal backend cannot lower for complex64.
    """
    N = x.shape[0]
    pows = [jnp.ones((1, N), dtype=x.dtype)]
    acc = x
    for _ in range(max_pow):
        pows.append(acc[None, :])
        acc = acc * x
    return jnp.concatenate(pows, axis=0)                # (max_pow+1, N)


# ── Wigner D-matrix ───────────────────────────────────────────────────────

def wigner_D_matrix(
    ra: Array,           # (T,) complex
    rb: Array,           # (T,) complex
    ra_idx: Array,       # (dim, dim, max_rho) int32
    ra_conj_idx: Array,  # (dim, dim, max_rho) int32
    rb_idx: Array,       # (dim, dim, max_rho) int32
    rb_conj_idx: Array,  # (dim, dim, max_rho) int32
    wcoef: Array,        # (dim, dim) real
    poly: Array,         # (dim, dim, max_rho) real
    max_pow: int,        # static Python int = 2*ell
) -> Array:              # (T, dim, dim) complex
    """Branchless Wigner D-matrix via precomputed polynomial tables.

    The general-case Boyle (2013) formula is

        D[m, mp] = wcoef[m,mp] * ra^a * rb^b * |ra|^(2*g)
                   * sum_rho poly[m,mp,rho] * R^rho,      R = |rb|^2 / |ra|^2

    with a = ra_exp[m,mp], b = rb_exp[m,mp], g = araSq_exp[m].  Written that
    way it is a product of a divergent and a vanishing factor: ``a`` and ``b``
    reach -2*ell, and for a near-aligned-spin binary |rb| gets down to ~2e-9,
    so rb^-8 ~ 1e69 while the compensating R^8 ~ 5e-139.  Both are comfortably
    inside float64, which is why the cancellation was invisible there, but in
    float32 (max 3.4e38, smallest normal 1.2e-38) the first overflows to inf,
    the second underflows to 0, and inf * 0 = NaN.

    Per-rho term, the two factors cancel *exactly*::

        ra^a * |ra|^(2g) * rb^b * R^rho
            = ra^(a+g-rho) * conj(ra)^(g-rho) * rb^(b+rho) * conj(rb)^rho

    using |z|^2 = z * conj(z).  All four exponents are non-negative for every
    entry with poly != 0 (checked at load time by
    :meth:`~jax_nrsur7dq4_nn.model.WignerTable.from_table_dict`), so the whole
    matrix can be built from non-negative power stacks alone -- no reciprocal
    anywhere, and no division.  Since the quaternion is normalised, |ra| <= 1
    and |rb| <= 1, hence *every* factor here has magnitude <= 1: the
    reformulated expression cannot overflow in any precision.  Where a term
    genuinely underflows (|rb|^16 ~ 1e-139 for a near-identity rotor) it
    flushes to zero, which is its correct value -- there is no longer a huge
    factor waiting to multiply it back up.

    The index tables are pre-shifted to the four non-negative exponents above,
    one per (m, mp, rho), so the runtime work is four gathers, three complex
    multiplies and one contraction over rho.

    Parameters
    ----------
    ra, rb       : (T,) complex Cayley-Klein parameters.
    ra_idx       : (dim, dim, max_rho) int32, exponent of ra.
    ra_conj_idx  : (dim, dim, max_rho) int32, exponent of conj(ra).
    rb_idx       : (dim, dim, max_rho) int32, exponent of rb.
    rb_conj_idx  : (dim, dim, max_rho) int32, exponent of conj(rb).
    wcoef        : (dim, dim) real Wigner coefficient table.
    poly         : (dim, dim, max_rho) real polynomial coefficient table.
    max_pow      : Python int, equals 2*ell.

    Returns
    -------
    (T, dim, dim) complex D-matrix, in the dtype of ``ra``/``rb``.
    """
    ra_pow = _nonneg_power_stack(ra, max_pow)      # (max_pow+1, T)
    rb_pow = _nonneg_power_stack(rb, max_pow)
    ra_pow_conj = jnp.conj(ra_pow)
    rb_pow_conj = jnp.conj(rb_pow)

    # Advanced indexing: (max_pow+1, T)[dim, dim, max_rho] → (dim, dim, max_rho, T)
    terms = (
        ra_pow[ra_idx]
        * ra_pow_conj[ra_conj_idx]
        * rb_pow[rb_idx]
        * rb_pow_conj[rb_conj_idx]
    )

    # Contract over rho, then apply the (dim, dim) prefactor.  wcoef and poly
    # are real (the shipped tables have max|imag| == 0 exactly); they promote
    # to the complex working dtype at trace time, so this costs nothing.
    D = wcoef[:, :, None] * jnp.einsum('ijr,ijrt->ijt', poly, terms)

    return D.transpose(2, 0, 1)   # (T, dim, dim)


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
    cplx = complex_dtype()
    ra = (w - 1j * z).astype(cplx)
    rb = (-y - 1j * x).astype(cplx)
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
            tbl.ra_idx, tbl.ra_conj_idx, tbl.rb_idx, tbl.rb_conj_idx,
            tbl.wcoef, tbl.poly, tbl.max_pow,
        )                                                  # (T, dim, dim)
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
