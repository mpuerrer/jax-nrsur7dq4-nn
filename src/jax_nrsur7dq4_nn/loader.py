"""
Load NRSur7dq4_NN.h5 weights into plain NumPy arrays.

All arrays are returned as NumPy (not JAX) so the caller can decide dtype
and device placement.  Conversion to JAX arrays happens in model.py when
the equinox Module fields are populated.

HDF5 layout expected
--------------------
The file is produced by an offline packing script that serialises the trained
model into the flat HDF5 layout described below.

metadata/
    param_min, param_max   — (7,) float64 parameter normalisation bounds
    t_grid                 — (230,) float64 native time grid
    mode_list              — (21, 2) int  [(l, m), ...]
    piece_keys             — list of str

pieces/{key}/
    model_type             — "piece_mlp" or "tcmlp"
    hidden_dim, n_hidden, n_channels, n_time, n_layers   — int attrs
    output_mean            — (n_channels, n_time) float32
    output_std             — (n_channels, n_time) float32
    weights/
        layer_i_weight     — (out, in) float32
        layer_i_bias       — (out,)    float32
    [tcmlp only]
    pe_freqs               — (n_pe_freqs,) float32
    t_grid                 — (n_time,)     float32
    t_min, t_range         — scalar        float32
    pe_cache               — (n_time, 1+2*n_pe_freqs) float32
    n_residual_blocks, n_leftover_layers  — int attrs

assembly/
    phase_matrix           — (230, 230) float64
    wigner_tables/ell{2,3,4}/
        wcoef, ra_exp, rb_exp, araSq_exp, poly, ...
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np

# Default cache location, mirrors JaxNRSur convention
DEFAULT_CACHE_DIR = Path.home() / ".jax_nrsur7dq4_nn"
DEFAULT_H5_NAME   = "NRSur7dq4_NN.h5"


def get_h5_path(h5path: str | Path | None = None) -> Path:
    """Resolve the HDF5 file path.

    Checks (in order):
    1. Explicit ``h5path`` argument.
    2. ``JAX_NRSUR7DQ4_NN_H5`` environment variable.
    3. ``~/.jax_nrsur7dq4_nn/NRSur7dq4_NN.h5``.

    Raises
    ------
    FileNotFoundError
        If no file is found at the resolved path.
    """
    if h5path is not None:
        p = Path(h5path)
    elif (env := os.environ.get("JAX_NRSUR7DQ4_NN_H5")):
        p = Path(env)
    else:
        p = DEFAULT_CACHE_DIR / DEFAULT_H5_NAME

    if not p.exists():
        raise FileNotFoundError(
            f"NRSur7dq4_NN.h5 not found at {p}.\n"
            "Set the JAX_NRSUR7DQ4_NN_H5 environment variable or pass "
            "h5path= to NRSur7dq4NNModel()."
        )
    return p


def _read_attrs(grp: h5py.Group) -> dict[str, Any]:
    return dict(grp.attrs)


def load_piece(grp: h5py.Group) -> dict[str, Any]:
    """Load one piece group into a plain-Python/NumPy dict."""
    attrs = _read_attrs(grp)
    n_layers = int(attrs["n_layers"])

    piece: dict[str, Any] = {
        "model_type":  attrs["model_type"],
        "hidden_dim":  int(attrs["hidden_dim"]),
        "n_hidden":    int(attrs["n_hidden"]),
        "n_channels":  int(attrs["n_channels"]),
        "n_time":      int(attrs["n_time"]),
        "n_layers":    n_layers,
        "output_mean": grp["output_mean"][()],
        "output_std":  grp["output_std"][()],
        "weights":     [grp[f"weights/layer_{i}_weight"][()] for i in range(n_layers)],
        "biases":      [grp[f"weights/layer_{i}_bias"][()] for i in range(n_layers)],
    }

    if attrs["model_type"] == "tcmlp":
        piece.update({
            "n_pe_freqs":         int(attrs["n_pe_freqs"]),
            "residual":           bool(attrs["residual"]),
            "spin_conditioned":   bool(attrs["spin_conditioned"]),
            "n_residual_blocks":  int(attrs["n_residual_blocks"]),
            "n_leftover_layers":  int(attrs["n_leftover_layers"]),
            "pe_freqs":           grp["pe_freqs"][()],
            "t_grid":             grp["t_grid"][()],
            "t_min":              float(grp["t_min"][()].flat[0]),
            "t_range":            float(grp["t_range"][()].flat[0]),
            "pe_cache":           grp["pe_cache"][()],
        })

    return piece


def load_wigner_tables(h5: h5py.File) -> dict[int, dict[str, np.ndarray]]:
    """Load precomputed Wigner-D coefficient tables for ell = 2, 3, 4."""
    tables = {}
    for ell in [2, 3, 4]:
        grp = h5[f"assembly/wigner_tables/ell{ell}"]
        tables[ell] = {k: grp[k][()] for k in grp}
        tables[ell].update(dict(grp.attrs))
    return tables


def load_all(h5path: str | Path | None = None) -> dict[str, Any]:
    """Load the full HDF5 into a nested dict of NumPy arrays.

    Returns
    -------
    data : dict with keys
        ``metadata``  — dict of scalars and arrays
        ``pieces``    — dict[piece_key, piece_dict]
        ``phase_matrix`` — (230, 230) float64
        ``wigner_tables`` — dict[ell, dict]
        ``t_grid``    — (230,) float64 native time grid
        ``mode_list`` — (21, 2) int array
        ``param_min`` — (7,) float64
        ``param_max`` — (7,) float64
    """
    path = get_h5_path(h5path)
    with h5py.File(path, "r") as h5:
        meta = h5["metadata"]
        param_min  = meta["param_min"][()]
        param_max  = meta["param_max"][()]
        t_grid     = meta["t_grid"][()]
        mode_list  = meta["mode_list"][()]
        piece_keys = [k.decode() if isinstance(k, bytes) else k
                      for k in meta["piece_keys"][()]]

        pieces = {key: load_piece(h5[f"pieces/{key}"]) for key in piece_keys}
        phase_matrix  = h5["assembly/phase_matrix"][()]
        wigner_tables = load_wigner_tables(h5)

    return {
        "param_min":      param_min,
        "param_max":      param_max,
        "t_grid":         t_grid,
        "mode_list":      mode_list,
        "piece_keys":     piece_keys,
        "pieces":         pieces,
        "phase_matrix":   phase_matrix,
        "wigner_tables":  wigner_tables,
    }
