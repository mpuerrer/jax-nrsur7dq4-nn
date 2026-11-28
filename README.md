# jax-nrsur7dq4-nn

JAX neural-network surrogate for the NRSur7dq4 precessing binary black hole waveform model.

This package provides a fast, GPU-accelerated waveform model that emulates
[NRSur7dq4](https://arxiv.org/abs/1905.09300) using trained neural networks.
It is `jax.jit`/`jax.vmap`-compatible and differentiable, so it slots into
GPU-accelerated gravitational-wave inference pipelines, while also running
efficiently on CPU.

It also includes an optional parameter-estimation layer
(`jax_nrsur7dq4_nn.pe`, installed with the `[pe]` extra): a JAX likelihood and
bilby-compatible waveform sources, plus a GPU-resident likelihood server that
lets a CPU-driven [bilby](https://github.com/bilby-dev/bilby) sampler offload
batched waveform and log-likelihood evaluation to a shared GPU.

Please see the [paper](https://arxiv.org/abs/2607.24960) for details.

## Features

- Full precessing waveform: orbital phase, quaternion frame, co-orbital modes (ℓ=2..4)
- `jax.jit` + `jax.vmap` compatible — batch 1000s of waveforms in a single GPU kernel
- Differentiable: gradients w.r.t. parameters via `jax.grad`
- ~5× faster than the original NRSur7dq4 per waveform on CPU; much faster batched on GPU

## Installation

```bash
pip install jax-nrsur7dq4-nn
# For GPU support:
pip install "jax-nrsur7dq4-nn[gpu]"
# For the bilby parameter-estimation layer (jax_nrsur7dq4_nn.pe):
pip install "jax-nrsur7dq4-nn[pe]"
# For tests, notebooks, and development tools (implies [pe]):
pip install "jax-nrsur7dq4-nn[dev]"
```

The base install is the pure-JAX waveform core.  The `[pe]` extra adds the
bilby-based parameter-estimation application (`jax_nrsur7dq4_nn.pe`), which
pulls in bilby, gwsurrogate, and lalsuite.

## Quick start

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
from jax_nrsur7dq4_nn import NRSur7dq4NNModel

# Load model (weights resolved from JAX_NRSUR7DQ4_NN_H5 or ~/.jax_nrsur7dq4_nn/;
# see "Model weights" below). Returns waveform on a physical time grid in SI
# strain units.
model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)

# Single waveform: params = [q, chiAx, chiAy, chiAz, chiBx, chiBy, chiBz]
params = jnp.array([1.5, 0.1, 0.0, 0.3, -0.1, 0.0, 0.2])
hp, hc = model(params)   # arrays on model.times_s grid (seconds)

# JIT-compiled
jitted = eqx.filter_jit(model)
hp, hc = jitted(params)

# Batched over 1000 parameter samples (GPU-efficient)
params_batch = jnp.ones((1000, 7)).at[:, 0].set(2.0)
hp_batch, hc_batch = eqx.filter_jit(eqx.filter_vmap(model, in_axes=(0,)))(
    params_batch
)
```

The strain amplitude follows the gwsurrogate / LALSuite convention:
``amp = G M_total / (c² d_L) = M_total_Msun × MTSUN_SI × c / (dist_mpc × Mpc)``.

## One-shot helper and geometric-units interface

`generate_waveform` is a convenience function for one-off use (not JIT/vmap-able):

```python
from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric, generate_waveform

geo_model = NRSur7dq4NNModelGeometric()   # internal geometric units
params    = jnp.array([2.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.1])

times_s, hp, hc = generate_waveform(
    geo_model, params,
    M_total_Msun = 60.0,       # total mass [solar masses]
    dist_mpc     = 400.0,      # luminosity distance [Mpc]
    delta_t_s    = 1.0 / 4096, # sample spacing [seconds]
    f_low        = 20.0,       # start frequency [Hz], NRSur7dq4's t_low rule; None = full waveform
    inclination  = 0.0,
    phi_ref      = 0.0,
)
# times_s : numpy array of sample times in seconds (merger near t ≈ 0)
# hp, hc  : JAX arrays of physical strain (dimensionless SI)
```

For direct access in geometric units (time in M, dimensionless strain):

```python
import jax.numpy as jnp
from jax_nrsur7dq4_nn import NRSur7dq4NNModelGeometric

geo_model = NRSur7dq4NNModelGeometric()
MSUN_SEC  = 4.925491025543576e-06         # G M_sun / c^3 [seconds]
M_total   = 60.0
dt_M      = (1.0 / 4096) / (M_total * MSUN_SEC)
t_out_M   = jnp.arange(float(geo_model.t_native[0]), float(geo_model.t_native[-1]), dt_M)
hp_dim, hc_dim = geo_model(t_out_M, params)  # dimensionless strain
```

## Spins at a reference frequency

By default the spin parameters are defined at the start of the waveform.
To specify spins at a reference GW frequency (as is standard in parameter
estimation), use the reference-frequency solver:

```python
from jax_nrsur7dq4_nn import NRSur7dq4NNModel, find_input_spins_at_fref_Hz

model = NRSur7dq4NNModel(M_total_Msun=60.0, dist_mpc=400.0)

params, info = find_input_spins_at_fref_Hz(
    model,
    q=2.0,
    chiA_at_ref=[0.4, 0.1, 0.3],
    chiB_at_ref=[0.0, 0.0, 0.2],
    f_ref_Hz=20.0,         # reference GW frequency in Hz
    M_total_Msun=60.0,     # total mass in solar masses
)
hp, hc = model(params, t_ref=info["t_ref"], anchor_frame_at_tref=True)
```

The spins at `f_ref` are in the LAL source frame (orbital angular momentum
along `z`, separation vector along `x`), as for `gwsurrogate` and
`lalsimulation`. The solver finds the model input spins whose predicted
trajectories reach these values at the reference time, using Newton's
method with JAX-computed Jacobians (with a fixed-spin-magnitude fallback
for strongly precessing systems). The reference time follows NRSur7dq4's
own rule, so passing `t_ref` with `anchor_frame_at_tref=True` puts the
waveform in the same phase and frame as NRSur7dq4 evaluated at `f_ref`.
Also available: `find_input_spins_at_fref` (geometric units) and
`find_input_spins_at_tref` (reference time).

## Waveform modes and dynamics

`get_modes` returns the intrinsic dynamics and the waveform mode arrays on the
native time grid — the exact internal pieces used to build the strain, without
the spherical-harmonic projection:

```python
d = model.get_modes(params)          # NRSur7dq4NNModel or ...Geometric
d["h_inertial"]   # (21, T) complex — inertial-frame modes (rows follow model.mode_list)
d["h_coorb"]      # (21, T) complex — co-orbital-frame modes
d["quat"]         # (4, T)  float   — unit coprecessing-frame quaternion (w, x, y, z)
d["orbphase"]     # (T,)    float   — integrated orbital phase
d["omega"]        # (T,)    float   — orbital angular frequency [1/M]
d["chiA"], d["chiB"]  # (3, T) float — spin trajectories
d["t_native"]     # (T,)    float   — native time grid [M]
```

The returned arrays are geometric/dimensionless on the native grid (for
physical strain modes, multiply `h_inertial` by `model.amp_scale`). For only the
cheaper spin/frequency dynamics (no modes), use `get_dynamics`.

The spin trajectories are in the co-precessing frame. NRSur7dq4's dynamics
conserve each spin magnitude, so the model rescales the spin networks' output to
the input magnitude at every node before the spins condition `omega`. This
removes the networks' small norm drift and leaves the direction unchanged.
`model.with_spin_norm_projection(False)` returns the raw network output.

The native grid is sparse: about 9 nodes per orbit, up to ~37 M apart.
`h_coorb`, `quat` and `orbphase` are smooth and interpolate accurately from it;
`h_inertial` oscillates at m times the orbital frequency and gets only ~4.5
samples per cycle for m = 2 and ~2.2 for m = 4 (barely above Nyquist), so a
cubic spline of it, or of a strain built from it, is wrong by several per cent.
Do not resample it that way. To resample inertial modes, interpolate `h_coorb`,
`quat` and `orbphase` and rotate on the fine grid
(`jax_nrsur7dq4_nn.assembly.rotate_modes`), as gwsurrogate does. The model's
own strain output interpolates only smooth quantities.

## Parameter estimation: time- to frequency-domain conditioning

The bilby sources of `jax_nrsur7dq4_nn.pe` (`nrsur7dq4_nn_frequency_domain`, and
`lal_nrsur7dq4_td_frequency_domain` for LAL's NRSur7dq4) and the JAX likelihood
(`JAXGravitationalWaveTransient`, which also runs behind the GPU likelihood
server) evaluate the waveform on the analysis time grid, apply a Tukey window
and FFT it. They share two details that matter at the 1e-5 mismatch level:

- **Start taper.** NRSur7dq4 begins at t = −4300 M with about a quarter of its
  peak amplitude. All paths switch the waveform on with the same Planck taper
  over its first `start_taper_M` (a waveform argument and a likelihood
  argument; default 300 M). Its end lies below 20 Hz in the (2,2) mode for
  M ≥ 65 M⊙ at any spin and from ~57 M⊙ for typical spins, close to where
  NRSur7dq4 itself starts at 20 Hz. Keep it equal on both sides of an NN-vs-LAL
  comparison; `start_taper_M=0` restores the hard switch-on of v0.2.1.
- **Exact placement of LAL's samples.** LAL's series starts at its own epoch,
  −4300 M, a fraction of a sample off the analysis grid. The LAL source puts the
  samples on the grid indices at or below them and applies the sub-sample delay
  as a phase after the FFT, which is exact for a band-limited signal. v0.2.1
  interpolated linearly, an error of order (2π f Δt)², a few per cent near
  merger at 2048 Hz (`td_placement="linear"` restores it).

With both, the NN-vs-LAL network mismatch (optimised over time and phase, for
M ∈ [60, 120] M⊙, q ∈ [1, 4], |χ| ≤ 0.8) is a median ~2e-6, down from 5.7e-6, and
no longer depends on the taper length, sampling rate or maximum frequency.

**Absolute log-likelihoods and evidences differ from v0.2.1** (by up to
~0.5 nat at GW150914-like settings), so do not compare absolute ln L or ln Z
between versions. Relative comparisons made within one version, such as NN vs
LAL, use the same conditioning on both sides and are not shifted by it.

Both settings are also process-wide defaults, used wherever no explicit
argument is given: `set_conditioning_defaults(start_taper_M=0,
td_placement="linear")` from `jax_nrsur7dq4_nn.pe` reproduces v0.2.1's
conditioning without changing any call site. Code that patched the v0.2.1
adapters to add a start taper or exact placement should set these defaults
instead; patching on top of this version would taper twice.

## Parameter space

| Parameter | Range |
|-----------|-------|
| mass ratio q = m1/m2 | [1, 4] |
| χ_A (spin on larger BH) | each component ∈ [-0.8, 0.8] |
| χ_B (spin on smaller BH) | each component ∈ [-0.8, 0.8] |

## Development

Clone the repository and install in editable mode with the development extras
(bilby, gwsurrogate, lalsuite, pytest, ruff, …):

```bash
git clone https://github.com/mpuerrer/jax-nrsur7dq4-nn.git
cd jax-nrsur7dq4-nn
pip install -e ".[dev]"
```

**Model weights.** The trained weights (`NRSur7dq4_NN.h5`, ~221 MB) are
distributed separately, not in git, via Zenodo:
[10.5281/zenodo.21177182](https://doi.org/10.5281/zenodo.21177182) (concept DOI,
resolves to the latest version). Use version 1.1 or later of the weights
([10.5281/zenodo.24612791](https://doi.org/10.5281/zenodo.24612791)): version 1.0
is inaccurate where both spins point nearly along the orbital angular momentum
with |χ| close to 0.8 at q near 1 or 4. The test suite's reference waveforms are
generated with version 1.1. Download the file, then point the library at it
with either:

```bash
export JAX_NRSUR7DQ4_NN_H5=/path/to/NRSur7dq4_NN.h5
# or place the file at the default location:
#   ~/.jax_nrsur7dq4_nn/NRSur7dq4_NN.h5
```

Without this, constructing a model raises `FileNotFoundError`.

**Float64.** Enable double precision before creating a model (physical strain
amplitudes are ~1e-21, and the reference-frequency solvers assume float64):

```python
import jax
jax.config.update("jax_enable_x64", True)
```

**Package layout.** The top-level package `jax_nrsur7dq4_nn` is the pure-JAX
waveform core (`NRSur7dq4NNModel`, `generate_waveform`, the NN-based
`find_input_spins_at_*` and `forward_remap_t0_to_fref_batch` helpers) and imports
with only the base dependencies. The bilby parameter-estimation application
lives in the `jax_nrsur7dq4_nn.pe` subpackage — the likelihood
(`JAXGravitationalWaveTransient`), waveform sources
(`nrsur7dq4_nn_frequency_domain`, …), GPU-likelihood server/proxy, the
gwsurrogate ODE-exact spin helpers (`find_input_spins_gwsur`,
`forward_remap_t0_to_fref_gwsur_batch`), and the runnable driver scripts under
`jax_nrsur7dq4_nn.pe.scripts`. Importing `jax_nrsur7dq4_nn.pe` requires the
`[pe]` extra (bilby, gwsurrogate, lalsuite).

**Tests.**

```bash
pytest
```

The whole suite needs the model weights (tests skip if they aren't found).
Beyond that, tests degrade gracefully — those needing an optional dependency
skip when it is absent rather than fail:

- **Base install + weights:** `test_forward`, `test_fref`, `test_stacked_bank`,
  and most of `test_tref_phase`.
- **+ gwsurrogate:** `test_comparison` (accuracy vs. gwsurrogate) and the
  gwsurrogate-agreement cases in `test_tref_phase`.
- **+ bilby:** `test_bilby_likelihood`, and `test_pe_conditioning` (its
  NN-vs-LAL cases also need gwsurrogate and LAL's NRSur7dq4 data on
  `LAL_DATA_PATH`).

**Lint.** [ruff](https://docs.astral.sh/ruff/) is configured in
`pyproject.toml` (line length 100):

```bash
ruff check src tests
```

## Citation

If you use this package, please cite the accompanying paper and the original
NRSur7dq4 model:

```bibtex
@article{Purrer:2026wgp,
    author = {P{\"u}rrer, Michael and Girish, Ashwin and Thomas, Lucy M. and Field, Scott E. and Varma, Vijay},
    title = "{Fast, accurate, and differentiable: a neural-network surrogate for NRSur7dq4 precessing binary black hole waveforms}",
    eprint = "2607.24960",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "7",
    year = "2026"
}

@article{Varma:2019csw,
    author = "Varma, Vijay and Field, Scott E. and Scheel, Mark A. and Blackman, Jonathan and Gerosa, Davide and Stein, Leo C. and Kidder, Lawrence E. and Pfeiffer, Harald P.",
    title = "{Surrogate models for precessing binary black hole simulations with unequal masses}",
    eprint = "1905.09300",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    doi = "10.1103/PhysRevResearch.1.033015",
    journal = "Phys. Rev. Research.",
    volume = "1",
    pages = "033015",
    year = "2019"
}
```

Please also cite the model weights archived on Zenodo:
[10.5281/zenodo.21177182](https://doi.org/10.5281/zenodo.21177182).

## Acknowledgements

The cubic spline interpolation module is adapted from
[JaxNRSur](https://github.com/kazewong/JaxNRSur) (MIT licence).
