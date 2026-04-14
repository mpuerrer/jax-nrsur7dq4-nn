"""
Shared pytest fixtures for jax-nrsur7dq4-nn tests.

JAX x64 must be enabled before any JAX import.  This module is loaded by
pytest before any test module, so setting it here is sufficient.
"""

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402 (must come after env-var set)

jax.config.update("jax_enable_x64", True)

import pytest  # noqa: E402

# ── Path resolution ───────────────────────────────────────────────────────

_DEFAULT_H5 = os.environ.get(
    "JAX_NRSUR7DQ4_NN_H5",
    os.path.expanduser("~/.jax_nrsur7dq4_nn/NRSur7dq4_NN.h5"),
)


def _find_h5() -> str | None:
    """Return path to NRSur7dq4_NN.h5 or None if not found."""
    candidates = [
        _DEFAULT_H5,
        os.path.expanduser(
            "~/Documents/research/wavenet/NRSur7dq4_NN.h5"
        ),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


# ── Session-scoped fixtures ───────────────────────────────────────────────

@pytest.fixture(scope="session")
def h5_path():
    p = _find_h5()
    if p is None:
        pytest.skip("NRSur7dq4_NN.h5 not found — set JAX_NRSUR7DQ4_NN_H5")
    return p


@pytest.fixture(scope="session")
def model(h5_path):
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
    return NRSur7dq4NNModelGeometric(h5_path)


@pytest.fixture(scope="session")
def gws_sur():
    """Load gwsurrogate's NRSur7dq4 (skips if unavailable)."""
    gwsurrogate = pytest.importorskip("gwsurrogate")
    try:
        return gwsurrogate.LoadSurrogate("NRSur7dq4")
    except Exception as exc:
        pytest.skip(f"Could not load gwsurrogate NRSur7dq4: {exc}")
