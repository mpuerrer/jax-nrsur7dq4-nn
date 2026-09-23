"""The whole forward pass must run, and stay accurate, without x64.

This is the regression test for the float32 port.  The failure it guards
against is not a precision loss but a *range* one: the old Wigner-D formula
evaluated ``rb^-8 ~ 1e69`` against a compensating ``~5e-139``, which in
float32 is ``inf * 0 = NaN``.  The NaN propagated to the output spline, where
lineax's runtime check raised ``A linear solver received non-finite input`` --
so the symptom appeared three stages downstream of the cause.

x64 is a process-wide JAX setting and ``conftest.py`` turns it on for the
whole suite, so the float32 half runs in a subprocess.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import jax.numpy as jnp
import numpy as np
import pytest

# Spread over the model's validity region: q in [1, 4], |chi| <= 0.8, including
# an aligned-spin case (the one whose |rb| gets down to ~2e-9) and equal mass.
PARAMS = np.array([
    [1.0, 0.0, 0.0, 0.8, 0.0, 0.0, -0.8],      # aligned, extremal
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],       # non-spinning, equal mass
    [4.0, 0.5, -0.4, 0.3, -0.2, 0.6, 0.1],     # precessing, extreme mass ratio
    [2.5, -0.45, 0.30, 0.55, 0.40, -0.35, 0.20],
])

# float32 eps is 1.2e-7 and the orbital phase reaches hundreds of radians, so
# a pointwise agreement of ~1e-4 is the float32 floor.  The physically
# meaningful number is the time- and phase-maximised mismatch, which is what a
# matched-filter search or a PE likelihood actually sees.
MISMATCH_TOL = 1e-6
REL_L2_TOL = 5e-4

_CHILD = textwrap.dedent("""
    import json, os, sys
    import numpy as np
    os.environ["JAX_ENABLE_X64"] = "0"
    import jax
    jax.config.update("jax_enable_x64", False)
    import jax.numpy as jnp
    assert not jax.config.jax_enable_x64
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric
    h5, npz = sys.argv[1], sys.argv[2]
    d = np.load(npz)
    model = NRSur7dq4NNModelGeometric(h5 or None)
    assert model.t_native.dtype == jnp.float32, model.t_native.dtype
    out = []
    for p in d["params"]:
        hp, hc = model(jnp.asarray(d["t_out"], dtype=jnp.float32),
                       jnp.asarray(p, dtype=jnp.float32), 0.9, 0.3)
        out.append(np.asarray(hp) - 1j * np.asarray(hc))
    np.save(npz + ".f32.npy", np.array(out))
    print(json.dumps({"ok": True}))
""")


def _match(h1, h2):
    """Time- and phase-maximised match between two complex strains, white noise."""
    n = 1 << int(np.ceil(np.log2(2 * max(len(h1), len(h2)))))
    a = np.zeros(n, dtype=np.complex128)
    b = np.zeros(n, dtype=np.complex128)
    a[: len(h1)] = h1
    b[: len(h2)] = h2
    corr = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))
    norm = np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
    return float(np.max(np.abs(corr)) / norm)


@pytest.fixture(scope="module")
def f32_and_f64(model, h5_path, tmp_path_factory):
    t_out = np.arange(
        float(model.t_native[0]), float(model.t_native[-1]), 0.5, dtype=np.float64
    )
    ref = []
    for p in PARAMS:
        hp, hc = model(jnp.asarray(t_out), jnp.asarray(p), 0.9, 0.3)
        ref.append(np.asarray(hp, np.float64) - 1j * np.asarray(hc, np.float64))

    npz = str(tmp_path_factory.mktemp("f32") / "case.npz")
    np.savez(npz, params=PARAMS, t_out=t_out)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, h5_path, npz],
        capture_output=True, text=True, check=False,
        env={**os.environ, "JAX_ENABLE_X64": "0"},
    )
    if proc.returncode != 0:
        pytest.fail(
            "float32 forward pass failed:\n" + proc.stdout[-2000:] + proc.stderr[-4000:]
        )
    return np.array(ref), np.load(npz + ".f32.npy")


def test_float32_forward_is_finite(f32_and_f64):
    _, h32 = f32_and_f64
    assert np.isfinite(h32).all(), (
        f"{int((~np.isfinite(h32)).sum())} non-finite samples in the float32 waveform"
    )


def test_float32_mismatch_against_float64(f32_and_f64):
    h64, h32 = f32_and_f64
    for p, a, b in zip(PARAMS, h64, h32):
        mismatch = 1.0 - _match(a, b)
        rel_l2 = np.linalg.norm(a - b) / np.linalg.norm(a)
        assert mismatch < MISMATCH_TOL, f"q={p[0]}: mismatch {mismatch:.3e}"
        assert rel_l2 < REL_L2_TOL, f"q={p[0]}: relative L2 {rel_l2:.3e}"
