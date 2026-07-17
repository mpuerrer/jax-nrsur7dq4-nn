"""
Shared definitions for the waveform golden-file regression test.

Single source of truth for the parameter cases, viewing angles, and output
time grid used by both the generator (``tests/generate_golden.py``) and the
test (``tests/test_golden_waveform.py``).  Keeping them here guarantees the
stored baseline and the checked-at-test-time computation exercise identical
inputs.

Each case stores not just the assembled polarizations but the intermediate
pieces (dynamics, quaternion, co-orbital and inertial modes).  A failure then
localises *where* the waveform drifted — NN forward, Wigner-D rotation, or the
final strain projection — instead of only reporting *that* it drifted.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

# ── Output time grid (units of M) ─────────────────────────────────────────
# Well inside the native span (~-4300 .. 100 M) so interpolation never clamps.
T_OUT = np.linspace(-4000.0, 80.0, 2048)

# ── Parameter cases ───────────────────────────────────────────────────────
# Chosen to span the regimes the waveform code must get right:
#   - aligned-spin (rb near zero — the regime adjacent to the identity-rotor
#     NaN edge case; here the NN's tiny non-zero quaternion keeps it finite),
#   - generic precessing (fully exercises the Wigner-D rotation),
#   - mass-ratio extremes (q = 1 and q = 4),
#   - non-spinning.
# Per-case inclination / phi_ref are non-trivial so the Y_lm projection and
# the strain assembly are exercised, not just the modes.
CASES = [
    dict(
        name="aligned_q1",
        params=[1.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.3],
        inclination=0.0,
        phi_ref=0.0,
    ),
    dict(
        name="aligned_q4",
        params=[4.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.1],
        inclination=0.9,
        phi_ref=1.2,
    ),
    dict(
        name="precessing_mild",
        params=[1.5, 0.3, 0.1, 0.4, -0.2, 0.1, 0.2],
        inclination=0.7,
        phi_ref=0.3,
    ),
    dict(
        name="precessing_strong",
        params=[3.0, 0.6, 0.5, 0.1, 0.4, -0.3, 0.2],
        inclination=1.1,
        phi_ref=-0.6,
    ),
    dict(
        name="nonspinning_q2",
        params=[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        inclination=0.5,
        phi_ref=0.8,
    ),
]

# Piece keys returned by ``model.get_modes`` that we snapshot per case.
# ``t_native`` is excluded here — it is model-static and stored once globally.
_PIECE_KEYS = (
    "chiA",
    "chiB",
    "omega",
    "orbphase",
    "quat",
    "h_coorb",
    "h_inertial",
)


def compute_case(model, case: dict) -> dict[str, np.ndarray]:
    """Compute the snapshot arrays for a single case with the given model.

    Returns a flat dict ``{f"{name}__{key}": array}`` covering the get_modes
    pieces plus the assembled polarizations ``hp`` / ``hc`` on ``T_OUT``.
    """
    import jax.numpy as jnp

    name = case["name"]
    params = jnp.asarray(case["params"])
    d = model.get_modes(params)
    out: dict[str, np.ndarray] = {}
    for key in _PIECE_KEYS:
        out[f"{name}__{key}"] = np.asarray(d[key])

    t_out = jnp.asarray(T_OUT)
    hp, hc = model(
        t_out,
        params,
        inclination=case["inclination"],
        phi_ref=case["phi_ref"],
    )
    out[f"{name}__hp"] = np.asarray(hp)
    out[f"{name}__hc"] = np.asarray(hc)
    return out


def piece_keys() -> tuple[str, ...]:
    """The per-case array suffixes stored in the golden file."""
    return _PIECE_KEYS + ("hp", "hc")


def model_sha256(h5_path: str) -> str:
    """SHA-256 of the model HDF5 file, for golden provenance."""
    h = hashlib.sha256()
    with open(h5_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(h5_path: str) -> str:
    """JSON provenance string embedded in the golden file.

    Records the exact model, library versions, and case list so a future
    mismatch can be traced to a model swap or a dependency bump rather than a
    genuine waveform regression.
    """
    import jax

    import jax_nrsur7dq4_nn as pkg

    meta = {
        "model_h5_basename": h5_path.rsplit("/", 1)[-1],
        "model_sha256": model_sha256(h5_path),
        "pkg_version": getattr(pkg, "__version__", "unknown"),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "case_names": [c["name"] for c in CASES],
        "t_out": {"start": T_OUT[0], "stop": T_OUT[-1], "num": T_OUT.size},
    }
    return json.dumps(meta, indent=2)
