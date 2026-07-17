#!/usr/bin/env python
"""
Regenerate the waveform golden-file baseline.

Run this deliberately whenever an *intended* change alters the waveform (a
retrain, a physics fix, a new model file).  It writes
``tests/golden/waveform_golden.npz``, which ``tests/test_golden_waveform.py``
then checks against.

Usage
-----
    python tests/generate_golden.py                 # uses the default model
    JAX_NRSUR7DQ4_NN_H5=/path/to/model.h5 \
        python tests/generate_golden.py             # explicit model

The golden is model-specific: the file records a SHA-256 of the model HDF5, and
the test warns if the model on disk no longer matches.  Do not commit a
regenerated golden without understanding why the waveform changed.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from golden_cases import (  # noqa: E402
    CASES,
    T_OUT,
    compute_case,
    provenance,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_H5 = os.environ.get(
    "JAX_NRSUR7DQ4_NN_H5",
    os.path.expanduser("~/.jax_nrsur7dq4_nn/NRSur7dq4_NN.h5"),
)
GOLDEN_PATH = os.path.join(_HERE, "golden", "waveform_golden.npz")


def build_golden(h5_path: str) -> dict[str, np.ndarray]:
    from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

    model = NRSur7dq4NNModelGeometric(h5_path)

    data: dict[str, np.ndarray] = {
        "_meta": np.asarray(provenance(h5_path)),
        "_t_native": np.asarray(model.t_native),
        "_t_out": np.asarray(T_OUT),
    }
    for case in CASES:
        data.update(compute_case(model, case))
    return data


def main() -> None:
    if not os.path.isfile(_DEFAULT_H5):
        raise SystemExit(
            f"Model file not found: {_DEFAULT_H5}\n"
            "Set JAX_NRSUR7DQ4_NN_H5 to the NRSur7dq4_NN.h5 location."
        )
    data = build_golden(_DEFAULT_H5)
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **data)
    n_arrays = len([k for k in data if not k.startswith("_")])
    print(f"Wrote {GOLDEN_PATH}")
    print(f"  {len(CASES)} cases, {n_arrays} snapshot arrays")
    print(f"  size: {os.path.getsize(GOLDEN_PATH) / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
