"""
Working dtypes for the package.

Every stage of the forward pass names the dtype it wants through this module
instead of hard-coding ``jnp.float64`` / ``jnp.complex128``.  The reason is
that a literal ``.astype(jnp.float64)`` is a *silent no-op* when
``jax_enable_x64`` is off: JAX truncates it to float32 and emits only a
``UserWarning``, so the code advertises a precision it is not getting.  Asking
for "the widest real dtype this build actually provides" instead makes every
such cast honest under both settings, and makes the places that genuinely
require float32 (the network weights, the returned strain) visibly deliberate
rather than accidental.

This does not change what the float64 build does: with ``jax_enable_x64`` on,
:func:`real_dtype` is ``float64`` and :func:`complex_dtype` is ``complex128``,
so every call site resolves to exactly the cast it had before.

Not everything follows these: the network weights are float32 on disk and the
GEMMs are float32 by construction (see ``nn_forward``), and ``__call__``
returns float32 strain.  Those stay explicitly float32.
"""

from __future__ import annotations

import jax.numpy as jnp


def real_dtype():
    """Widest real dtype this JAX build provides: float64 with x64, else float32."""
    return jnp.result_type(float)


def complex_dtype():
    """Widest complex dtype this JAX build provides: complex128 with x64, else complex64."""
    return jnp.result_type(complex)
