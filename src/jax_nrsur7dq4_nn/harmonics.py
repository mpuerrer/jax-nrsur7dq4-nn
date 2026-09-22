"""
Spin-weighted spherical harmonics.

Ported from the reference NumPy implementation.  Unlike that original, theta and
phi are JAX arrays so the function is differentiable w.r.t. inclination /
azimuth.  The discrete loop over k is fully unrolled at trace time (ell, m, s
are Python ints, so the loop bounds are static).

Convention: Condon-Shortley phase (-1)^{s+m} matching gwtools / Reisswig.
"""

from __future__ import annotations

from math import factorial, sqrt

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from jax_nrsur7dq4_nn.precision import real_dtype


def spin_weighted_Y(s: int, ell: int, m: int, theta: Array, phi: Array) -> Array:
    """Compute Y^s_{lm}(theta, phi) via the Wigner small-d formula.

    Y^s_{lm} = (-1)^{s+m} sqrt((2l+1)/(4pi)) d^l_{m,-s}(theta) e^{i m phi}

    Parameters
    ----------
    s     : spin weight (int, typically -2).
    ell   : multipole order (int, 2..4).
    m     : azimuthal index (int, -ell..ell).
    theta : polar angle (inclination) — scalar or array.
    phi   : azimuthal angle — scalar or array.

    Returns
    -------
    Complex scalar/array matching the shape of theta/phi, dtype complex64.
    """
    # Evaluated at the widest real dtype this build provides; the result is
    # cast to complex64 below either way.  Measured float32 cost over all 21
    # modes: 3e-7 relative to max|Y|.
    theta = jnp.asarray(theta, dtype=real_dtype())
    phi = jnp.asarray(phi, dtype=real_dtype())
    c = jnp.cos(theta / 2.0)
    sn = jnp.sin(theta / 2.0)

    k_min = max(0, m + s)
    k_max = min(ell + m, ell + s)

    d_val = jnp.zeros_like(theta)
    for k in range(k_min, k_max + 1):
        num = sqrt(
            factorial(ell + m) * factorial(ell - m)
            * factorial(ell + s) * factorial(ell - s)
        )
        den = (
            factorial(ell + m - k) * factorial(k)
            * factorial(k - m - s) * factorial(ell + s - k)
        )
        sign = (-1.0) ** (k - m - s)
        pc = 2 * ell + m + s - 2 * k
        ps = 2 * k - m - s
        d_val = d_val + sign * num / den * c ** pc * sn ** ps

    prefactor = (-1.0) ** (s + m) * sqrt((2 * ell + 1) / (4.0 * np.pi))
    return (prefactor * d_val * jnp.exp(1j * m * phi)).astype(jnp.complex64)


def ylm_vector(
    mode_list: list[tuple[int, int]],
    inclination: Array,
    phi_ref: Array,
) -> Array:
    """Compute the Y^{-2}_{lm} vector for all modes.

    Parameters
    ----------
    mode_list  : list of (l, m) tuples (21 entries for l=2..4).
    inclination: inclination angle in radians.
    phi_ref    : reference azimuthal angle in radians.

    Returns
    -------
    (n_modes,) complex64 array.
    """
    return jnp.stack(
        [spin_weighted_Y(-2, l, m, inclination, phi_ref) for l, m in mode_list]
    ).astype(jnp.complex64)
