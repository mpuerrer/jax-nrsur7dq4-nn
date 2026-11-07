"""NRSur7dq4's reference-time rule, ported exactly to JAX.

gwsurrogate and LALSuite do not locate the reference time ``t_ref`` from the
integrated dynamics. ``DynamicsSurrogate._get_t_from_omega`` evaluates the
dynamics surrogate's orbital-frequency fit at every full time node with the
input spins *held fixed* (quaternion identity, orbital phase zero, so the
co-orbital spins equal the input spins), takes the first node whose frequency
exceeds ``omega_ref``, and interpolates linearly in ``(omega, t)`` between it and
the previous node. No ODE is integrated, so ``t_ref`` is a closed-form function
of ``(q, chiA, chiB, omega_ref)``.

A surrogate that inverts its own predicted ``omega(t)`` lands at a different time
even when that prediction is perfect, which shows up as a parameter-dependent
constant phase offset against NRSur7dq4. This module evaluates the rule from the
fit coefficients shipped in ``data/nrsur7dq4_omega_fits.npz`` (written by
``tools/export_nrsur7dq4_omega_fits.py``), so the neural surrogate uses the same
reference epoch as gwsurrogate/LAL.

All functions take the spins at the reference epoch in the LAL source frame
(``z`` along the orbital angular momentum, ``x`` along the separation vector),
which is what gwsurrogate's ``f_ref`` interface and ``lalsimulation`` take.
"""

from __future__ import annotations

import functools
import importlib.resources

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

_DATA_FILE = "nrsur7dq4_omega_fits.npz"


@functools.lru_cache(maxsize=1)
def load_omega_fits() -> dict[str, np.ndarray]:
    """Load the per-node omega fits (cached)."""
    ref = importlib.resources.files("jax_nrsur7dq4_nn").joinpath("data", _DATA_FILE)
    with ref.open("rb") as fh:
        with np.load(fh) as d:
            return {k: np.asarray(d[k]) for k in d.files}


def _fit_params(q: Array, chiA: Array, chiB: Array) -> Array:
    """NRSur7dq4's fit inputs ``[log q, chiAx, chiAy, chiHat, chiBx, chiBy, chi_a]``.

    Mirrors ``get_fit_params`` of gwsurrogate's NRSur7dq4 evaluator; ``chiHat`` is
    Eq. (3) of arXiv:1508.07253 and ``chi_a = (chiAz - chiBz) / 2``.
    """
    eta = q / (1.0 + q) ** 2
    chi_wt = (q * chiA[2] + chiB[2]) / (1.0 + q)
    chi_hat = (chi_wt - 38.0 * eta / 113.0 * (chiA[2] + chiB[2])) / (1.0 - 76.0 * eta / 113.0)
    chi_a = 0.5 * (chiA[2] - chiB[2])
    return jnp.stack([jnp.log(q), chiA[0], chiA[1], chi_hat, chiB[0], chiB[1], chi_a])


def omega_frozen_nodes(q, chiA, chiB) -> Array:
    """Orbital-frequency fit at the 230 full nodes, with the spins held fixed.

    Parameters
    ----------
    q : mass ratio ``m1/m2 >= 1``.
    chiA, chiB : (3,) spins at the reference epoch, LAL source frame.

    Returns
    -------
    (230,) float64 array, aligned with ``load_omega_fits()["t_full"]``.
    """
    fits = load_omega_fits()
    q = jnp.asarray(q, dtype=jnp.float64)
    chiA = jnp.asarray(chiA, dtype=jnp.float64)
    chiB = jnp.asarray(chiB, dtype=jnp.float64)
    xi = _fit_params(q, chiA, chiB)
    xi = xi.at[0].set(fits["q_fit_offset"] + fits["q_fit_slope"] * xi[0])
    # powers[j, n] = xi[j] ** n for n = 0..3 (exponents are <= 3 for q, <= 2 for spins)
    powers = jnp.stack([jnp.ones_like(xi), xi, xi * xi, xi * xi * xi], axis=-1)  # (7, 4)
    orders = jnp.asarray(fits["orders"], dtype=jnp.int32)                        # (230, N, 7)
    terms = powers[jnp.arange(7), orders]                                         # (230, N, 7)
    coefs = jnp.asarray(fits["coefs"], dtype=jnp.float64)                         # (230, N)
    return jnp.sum(coefs * jnp.prod(terms, axis=-1), axis=-1)


def tref_nrsur(q, chiA, chiB, omega_ref) -> Array:
    """NRSur7dq4's reference time for spins given at ``omega_ref``.

    Reproduces ``DynamicsSurrogate._get_t_from_omega`` of gwsurrogate (and the
    LAL implementation it mirrors): first full node ``j >= 1`` with
    ``omega_j > omega_ref``, then linear interpolation in ``(omega, t)``.
    Traceable under ``jit``/``vmap`` and piecewise differentiable in the inputs.
    Domain checks need concrete values; call :func:`check_omega_ref` outside
    ``jit`` where an out-of-range ``omega_ref`` must raise. Like the rest of the
    package, it needs JAX's 64-bit mode; for concrete inputs,
    :func:`tref_nrsur_np` is always float64.

    Parameters
    ----------
    q : mass ratio ``m1/m2 >= 1``.
    chiA, chiB : (3,) spins at the reference epoch, LAL source frame.
    omega_ref : orbital angular frequency at the reference, ``pi * f_ref * M`` (1/M).

    Returns
    -------
    Scalar float64 ``t_ref`` in units of M (peak amplitude at ``t = 0``).
    """
    t_full = jnp.asarray(load_omega_fits()["t_full"], dtype=jnp.float64)
    w = omega_frozen_nodes(q, chiA, chiB)
    omega_ref = jnp.asarray(omega_ref, dtype=jnp.float64)
    above = w[1:] > omega_ref
    j = jnp.argmax(above) + 1
    w0, w1 = w[j - 1], w[j]
    t0, t1 = t_full[j - 1], t_full[j]
    return (t0 * (w1 - omega_ref) + t1 * (omega_ref - w0)) / (w1 - w0)


def omega_frozen_nodes_np(q: float, chiA, chiB) -> np.ndarray:
    """NumPy (always float64) version of :func:`omega_frozen_nodes`.

    For concrete inputs outside ``jit``; independent of JAX's x64 setting.
    """
    fits = load_omega_fits()
    chiA = np.asarray(chiA, dtype=np.float64)
    chiB = np.asarray(chiB, dtype=np.float64)
    q = float(q)
    eta = q / (1.0 + q) ** 2
    chi_wt = (q * chiA[2] + chiB[2]) / (1.0 + q)
    chi_hat = (chi_wt - 38.0 * eta / 113.0 * (chiA[2] + chiB[2])) / (1.0 - 76.0 * eta / 113.0)
    xi = np.array([float(fits["q_fit_offset"]) + float(fits["q_fit_slope"]) * np.log(q),
                   chiA[0], chiA[1], chi_hat, chiB[0], chiB[1], 0.5 * (chiA[2] - chiB[2])])
    powers = np.stack([np.ones_like(xi), xi, xi * xi, xi * xi * xi], axis=-1)
    terms = powers[np.arange(7), fits["orders"].astype(np.intp)]
    return np.sum(fits["coefs"] * np.prod(terms, axis=-1), axis=-1)


def tref_nrsur_np(q: float, chiA, chiB, omega_ref: float) -> float:
    """NumPy (always float64) version of :func:`tref_nrsur` for concrete inputs."""
    t_full = load_omega_fits()["t_full"]
    w = omega_frozen_nodes_np(q, chiA, chiB)
    above = np.nonzero(w[1:] > omega_ref)[0]
    j = int(above[0]) + 1 if len(above) else len(w) - 1
    return float((t_full[j - 1] * (w[j] - omega_ref) + t_full[j] * (omega_ref - w[j - 1]))
                 / (w[j] - w[j - 1]))


def check_omega_ref(q, chiA, chiB, omega_ref) -> None:
    """Raise ``WaveformDomainError`` where gwsurrogate would refuse ``omega_ref``.

    gwsurrogate raises when ``omega_ref`` exceeds ``omega_ref_max_model`` or lies
    below the frozen-spin frequency at the first node (the reference would be
    before the start of the surrogate). Needs concrete (non-traced) inputs.
    """
    from jax_nrsur7dq4_nn.fref import WaveformDomainError

    fits = load_omega_fits()
    omega_ref = float(omega_ref)
    if omega_ref > float(fits["omega_ref_max"]):
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.4f} > {float(fits['omega_ref_max']):.4f}, too large "
            "for NRSur7dq4.")
    w = omega_frozen_nodes_np(q, chiA, chiB)
    if omega_ref < w[0]:
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.5f} is below the starting orbital frequency "
            f"{w[0]:.5f} (1/M) of NRSur7dq4 for these parameters; the reference "
            "would lie before the start of the surrogate. Use a higher reference "
            "frequency or a larger total mass.")
    if not np.any(w[1:] > omega_ref):
        raise WaveformDomainError(
            f"omega_ref={omega_ref:.5f} is never reached by the frozen-spin node fits.")


def rotate_spin(chi, phase):
    """gwsurrogate's ``rotate_spin``: components in a frame rotated by ``+phase``.

    Co-orbital components from co-precessing ones are
    ``rotate_spin(chi_copr, orbphase)``. Works on (3,) or (3, T) arrays.
    """
    chi = jnp.asarray(chi)
    c, s = jnp.cos(phase), jnp.sin(phase)
    return jnp.stack([chi[0] * c + chi[1] * s, -chi[0] * s + chi[1] * c, chi[2]])


__all__ = ["load_omega_fits", "omega_frozen_nodes", "omega_frozen_nodes_np", "tref_nrsur",
           "tref_nrsur_np", "check_omega_ref", "rotate_spin"]
