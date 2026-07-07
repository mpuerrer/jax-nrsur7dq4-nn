"""Pure JAX implementations of GW detector response functions.

Ports the antenna pattern and time delay computations from
bilby_cython/geometry.pyx to pure JAX, enabling use inside
jax.jit and jax.vmap.

GMST must be pre-computed outside JAX (e.g. via
``bilby_cython.time.greenwich_mean_sidereal_time``) and passed in,
since the GPS→UTC leap-second table is not JAX-traceable.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from jax_nrsur7dq4_nn.constants import C_SI as _C_SI


def _wave_frame_vectors(
    phi: Float[Array, ""],
    theta: Float[Array, ""],
    psi: Float[Array, ""],
) -> tuple[Float[Array, "3"], Float[Array, "3"]]:
    """Compute wave-frame vectors m and n.

    Direct port of ``bilby_cython/geometry.pyx`` lines 121-136.
    """
    cosphi = jnp.cos(phi)
    sinphi = jnp.sin(phi)
    costheta = jnp.cos(theta)
    sintheta = jnp.sin(theta)
    cospsi = jnp.cos(psi)
    sinpsi = jnp.sin(psi)

    m = jnp.array([
        -costheta * cosphi * sinpsi + sinphi * cospsi,
        -costheta * sinphi * sinpsi - cosphi * cospsi,
        sintheta * sinpsi,
    ])
    n = jnp.array([
        -costheta * cosphi * cospsi - sinphi * sinpsi,
        -costheta * sinphi * cospsi + cosphi * sinpsi,
        sintheta * cospsi,
    ])
    return m, n


def antenna_response_plus_cross(
    detector_tensor: Float[Array, "3 3"],
    ra: Float[Array, ""],
    dec: Float[Array, ""],
    gmst: Float[Array, ""],
    psi: Float[Array, ""],
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Compute plus and cross antenna pattern functions.

    Port of ``bilby_cython/geometry.pyx`` (``get_polarization_tensor``
    + ``three_by_three_matrix_contraction``).

    Parameters
    ----------
    detector_tensor : (3, 3) array
        Fixed detector tensor ``D_ij = (x_i x_j - y_i y_j) / 2``.
    ra, dec : scalar
        Right ascension and declination in radians.
    gmst : scalar
        Greenwich Mean Sidereal Time in radians (pre-computed).
    psi : scalar
        Polarisation angle in radians.

    Returns
    -------
    F_plus, F_cross : scalar
        Antenna pattern functions.
    """
    phi = ra - gmst
    theta = jnp.pi / 2 - dec

    m, n = _wave_frame_vectors(phi, theta, psi)

    # F_plus  = D : (mm^T - nn^T) = m^T D m - n^T D n
    # F_cross = D : (mn^T + nm^T) = 2 m^T D n
    f_plus = m @ detector_tensor @ m - n @ detector_tensor @ n
    f_cross = 2.0 * m @ detector_tensor @ n

    return f_plus, f_cross


def time_delay_from_geocenter(
    vertex: Float[Array, "3"],
    ra: Float[Array, ""],
    dec: Float[Array, ""],
    gmst: Float[Array, ""],
) -> Float[Array, ""]:
    """Time delay from Earth geocenter to a detector.

    Port of ``bilby_cython/geometry.pyx`` lines 39-51
    (``time_delay_geocentric`` with ``detector2 = [0, 0, 0]``).

    Parameters
    ----------
    vertex : (3,) array
        Detector vertex position in geocentric coordinates (metres).
    ra, dec : scalar
        Right ascension and declination in radians.
    gmst : scalar
        Greenwich Mean Sidereal Time in radians (pre-computed).

    Returns
    -------
    dt : scalar
        Time delay in seconds.  Positive means the signal arrives at
        the detector *after* the geocenter.
    """
    phi = ra - gmst
    theta = jnp.pi / 2 - dec
    sintheta = jnp.sin(theta)
    costheta = jnp.cos(theta)
    sinphi = jnp.sin(phi)
    cosphi = jnp.cos(phi)

    omega = jnp.array([
        sintheta * cosphi,
        sintheta * sinphi,
        costheta,
    ])
    # bilby convention: detector2=geocenter=[0,0,0], so
    # dt = dot(detector2 - detector1, omega) / c = -dot(vertex, omega) / c
    return -jnp.dot(vertex, omega) / _C_SI
