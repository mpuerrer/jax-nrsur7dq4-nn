"""
Waveform golden-file regression test.

Locks the surrogate's numerical output against a stored baseline
(``tests/golden/waveform_golden.npz``, produced by ``generate_golden.py``).
Unlike the gwsurrogate / bilby cross-checks — which use loose mismatch
thresholds and skip when those libraries are absent — this test is sensitive
to *any* change that perturbs the waveform, and runs with only the model
``.h5`` present.

For every parameter case it compares the get_modes pieces (dynamics,
quaternion, co-orbital and inertial modes) *and* the assembled polarizations,
so a failure points at the stage that drifted.

Tolerance note
--------------
Bit-exact reproduction only holds within a fixed environment: float32 XLA
matmuls fuse differently across CPU/GPU, BLAS builds, and JAX releases.  The
comparison therefore uses a tight *relative* tolerance (:data:`RTOL`) rather
than exact equality — sensitive to real algorithmic drift, tolerant of
last-bit noise.  On the machine/JAX that generated the golden the difference
is normally exactly zero.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from golden_cases import (  # noqa: E402
    CASES,
    T_OUT,
    compute_case,
    model_sha256,
    piece_keys,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN_PATH = os.path.join(_HERE, "golden", "waveform_golden.npz")

# Relative tolerance on max|Δ| / max|expected|.  ATOL guards arrays whose
# expected max is ~0.  See module docstring on why this is not exact equality.
#
# Every stored piece is float32/complex64 (the dynamics pieces are computed in
# float64 but downcast for storage).  These drift at the last bits when float32
# matmuls reduce in a different order on a different BLAS build / JAX release —
# the CI Linux/OpenBLAS run differs from the macOS/Accelerate machine that
# generated the golden.  5e-5 clears the observed ~1.05e-5 cross-BLAS drift with
# headroom while staying far tighter than a real regression (O(1e-3) or larger).
RTOL = 5e-5
ATOL = 1e-8


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def golden():
    if not os.path.isfile(GOLDEN_PATH):
        pytest.skip(
            f"golden baseline not found: {GOLDEN_PATH} "
            "— run `python tests/generate_golden.py`"
        )
    with np.load(GOLDEN_PATH, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@pytest.fixture(scope="session")
def golden_meta(golden):
    return json.loads(golden["_meta"].item())


@pytest.fixture(scope="session", autouse=True)
def _check_model_matches_golden(request, golden_meta):
    """Skip the whole module if the model on disk isn't the one the golden
    was generated from — the baseline would be meaningless otherwise."""
    # ``h5_path`` may itself skip (model absent); let that propagate.
    h5_path = request.getfixturevalue("h5_path")
    on_disk = model_sha256(h5_path)
    if on_disk != golden_meta["model_sha256"]:
        pytest.skip(
            "model on disk differs from the golden baseline "
            f"(disk sha256 {on_disk[:12]}…, golden "
            f"{golden_meta['model_sha256'][:12]}…). Regenerate with "
            "`python tests/generate_golden.py` if this change is intended."
        )


# ── Helpers ────────────────────────────────────────────────────────────────


def _assert_close(name, actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, (
        f"{name}: shape {actual.shape} != golden {expected.shape}"
    )
    assert actual.dtype == expected.dtype, (
        f"{name}: dtype {actual.dtype} != golden {expected.dtype}"
    )
    max_abs = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    scale = float(np.max(np.abs(expected))) if expected.size else 0.0
    tol = ATOL + RTOL * scale
    assert max_abs <= tol, (
        f"{name}: waveform drifted — max|Δ|={max_abs:.3e} > tol={tol:.3e} "
        f"(scale={scale:.3e})"
    )


# ── Tests ──────────────────────────────────────────────────────────────────


def test_golden_grids(golden, model):
    """The native grid and output grid must match the baseline exactly."""
    np.testing.assert_array_equal(np.asarray(model.t_native), golden["_t_native"])
    np.testing.assert_array_equal(T_OUT, golden["_t_out"])


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_golden_case(case, golden, model):
    """Every piece and both polarizations reproduce the stored baseline."""
    current = compute_case(model, case)
    name = case["name"]
    for suffix in piece_keys():
        key = f"{name}__{suffix}"
        assert key in golden, f"golden is missing {key}; regenerate it"
        _assert_close(key, current[key], golden[key])
