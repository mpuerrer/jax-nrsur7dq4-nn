"""Regression test for the aligned high-spin corner of the parameter space.

With both spins nearly along the orbital angular momentum, |chi| -> 0.8 and
q ~ 1 or 4, the weights before version 1.1 failed badly: their training data
almost never visited that corner. At q = 4, chi_z = +0.80 the spin error reached
1.6, the orbital phase drifted by 18 rad and the quaternion by 0.82, against
NRSur7dq4. Version 1.1 fine-tuned the spin, quaternion and mode networks on
corner-enriched data.

This test compares the network pieces on the inspiral (t < 0) of a 40-point
grid (q in {1, 1.05, 1.11, 3.9, 4}, chiA = chiB = (0, 0, c), |c| in
{0.75, 0.78, 0.79, 0.80}, both signs) with NRSur7dq4, stored in
``tests/golden/aligned_corner_nrsur7dq4.npz`` by
``generate_aligned_corner_reference.py``, so it needs only the weights. Each
bound sits a few times above the version 1.1 error and far below version 1.0's:

=========================================  =======  =======  =========
error, worst over the grid                  v1.0     v1.1     bound
=========================================  =======  =======  =========
max |chi_NN - chi_NRSur| (both spins)       1.6      1.5e-2   2e-2
max |orbphase_NN - orbphase_NRSur| [rad]    18       2.4e-2   5e-2
quaternion distance (sign-independent)      0.82     2.8e-3   1e-2
max |h_lm,NN - h_lm,NRSur| / max|h22|        4.3e-2   9.5e-4   5e-3
=========================================  =======  =======  =========

The modes compared are the co-orbital (2,2) and (3,3). The test skips for
weights older than 1.1.
"""

import os

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "golden", "aligned_corner_nrsur7dq4.npz")
BOUNDS = {"spin": 2e-2, "phase": 5e-2, "quat": 1e-2, "modes": 5e-3}


def _weights_version(h5_path):
    with h5py.File(h5_path, "r") as f:
        v = f["metadata/version"][()] if "version" in f["metadata"] else b"1.0"
    v = v.decode() if isinstance(v, bytes) else str(v)
    return tuple(int(x) for x in v.split("."))


@pytest.fixture(scope="module")
def corner_errors(model, h5_path):
    if _weights_version(h5_path) < (1, 1):
        pytest.skip("aligned-corner accuracy needs model weights version >= 1.1")
    ref = np.load(REFERENCE)
    k = ref["t"].size
    np.testing.assert_allclose(np.asarray(model.t_native)[:k], ref["t"], atol=1e-9)
    n = ref["q"].size
    params = jnp.asarray(np.c_[ref["q"], np.zeros((n, 2)), ref["chi_z"],
                               np.zeros((n, 2)), ref["chi_z"]])
    d = jax.jit(jax.vmap(model.get_modes))(params)

    chi = np.concatenate([np.asarray(d["chiA"]), np.asarray(d["chiB"])], axis=1)[:, :, :k]
    quat = np.asarray(d["quat"])[:, :, :k]
    rows = [model.mode_list.index((2, 2)), model.mode_list.index((3, 3))]
    h = np.asarray(d["h_coorb"])[:, rows, :k]
    h_ref = ref["h_coorb"]
    errors = {
        "spin": np.abs(chi - ref["chi"]).max(axis=(1, 2)),
        "phase": np.abs(np.asarray(d["orbphase"], dtype=np.float64)[:, :k]
                        - ref["orbphase"]).max(axis=1),
        "quat": np.minimum(np.linalg.norm(quat - ref["quat"], axis=1),
                           np.linalg.norm(quat + ref["quat"], axis=1)).max(axis=1),
        "modes": (np.abs(h - h_ref).max(axis=2)
                  / np.abs(h_ref[:, 0]).max(axis=1)[:, None]).max(axis=1),
    }
    return ref["q"], ref["chi_z"], errors


@pytest.mark.parametrize("piece", list(BOUNDS))
def test_aligned_corner(corner_errors, piece):
    q, chi_z, errors = corner_errors
    e = errors[piece]
    bad = [f"q={q[i]:.2f} chi_z={chi_z[i]:+.2f}: {e[i]:.2e}"
           for i in np.flatnonzero(e > BOUNDS[piece])]
    assert not bad, f"{piece} error above {BOUNDS[piece]:.0e} at " + "; ".join(bad)
