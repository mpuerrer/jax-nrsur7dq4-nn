"""Regression test: package constants must match LALSuite.

Guards against silent drift of the hardcoded SI constants in
``jax_nrsur7dq4_nn.constants`` relative to ``lal.*``. Skipped when LALSuite
is not installed (it is only an optional PE dependency).
"""

import math

import pytest

from jax_nrsur7dq4_nn import constants as C

lal = pytest.importorskip("lal")


@pytest.mark.parametrize("name", ["C_SI", "GMSUN_SI", "MSUN_SI", "MTSUN_SI", "PC_SI"])
def test_constant_matches_lal(name):
    ours = getattr(C, name)
    theirs = getattr(lal, name)
    assert math.isclose(ours, theirs, rel_tol=1e-12, abs_tol=0.0), (
        f"{name}: {ours!r} != lal.{name} {theirs!r}"
    )


def test_mpc_is_one_million_pc():
    assert math.isclose(C.MPC_SI, 1e6 * lal.PC_SI, rel_tol=1e-12, abs_tol=0.0)
