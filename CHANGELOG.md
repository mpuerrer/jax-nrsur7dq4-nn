# Changelog

## Unreleased

### Changed: time- to frequency-domain conditioning of the PE layer

- **Start taper.** `nrsur7dq4_nn_frequency_domain`,
  `lal_nrsur7dq4_td_frequency_domain` and `JAXGravitationalWaveTransient` (and so
  the GPU likelihood server) switch the waveform on with a common Planck taper
  over [−4300 M, −4300 M + `start_taper_M`], default 300 M (below 20 Hz in the
  (2,2) mode for M ≥ 65 M⊙ at any spin, from ~57 M⊙ for typical spins), instead
  of a hard step at −4300 M at ~25% of the peak amplitude. That step leaked into the
  analysis band, and since the NN and LAL steps fell a fraction of a sample
  apart it dominated NN-vs-LAL comparisons at the 1e-5 mismatch level.
  `start_taper_M` is a waveform argument of both sources and an argument of
  `JAXGravitationalWaveTransient`, `make_gpu_likelihood_pool` and
  `start_gpu_server`; `0` restores the old behaviour. The driver scripts take it
  as the `start_taper_M` config key (`bilby_run_nrsur7dq4nn.py`) and
  `--start-taper-M` (`importance_sampling_bilby.py`, defaulting to the value
  recorded in the result). New helpers: `planck_start_taper`,
  `DEFAULT_START_TAPER_M`.
- **Exact placement of LAL's samples.** `lal_nrsur7dq4_td_frequency_domain` puts
  LAL's samples on the analysis-grid indices at or below them and applies the
  remaining sub-sample delay as `exp(-2πi f ε Δt)` after the FFT, instead of
  interpolating linearly onto the grid, which left a relative error
  ~(2π f Δt)² ε(1 − ε)/2. The waveform argument `td_placement="linear"` restores
  the old behaviour. `_condition_td_to_fd_numpy` defaults to `placement="auto"`:
  exact for input sampled at the analysis rate (as LAL's is), linear otherwise,
  so every input v0.2.1 accepted is still accepted.
- **Process-wide defaults.** `set_conditioning_defaults(start_taper_M=...,
  td_placement=...)` sets the defaults that both sources read at call time and
  `JAXGravitationalWaveTransient`, `make_gpu_likelihood_pool` and
  `start_gpu_server` read at construction, whenever no explicit argument is
  given. `set_conditioning_defaults(start_taper_M=0, td_placement="linear")`
  reproduces v0.2.1 without changing call sites. Code that monkeypatched the
  v0.2.1 adapters to add a start taper or exact placement should set these
  defaults instead: patching on top of this version would taper twice.
- **Effect.** The NN-vs-LAL NRSur7dq4 network mismatch (optimised over time and
  phase, for M ∈ [60, 120] M⊙, q ∈ [1, 4], |χ| ≤ 0.8) drops from a median 5.7e-6
  to ~2e-6 and no longer depends on the taper length (300/600 M), sampling rate
  (2048/4096 Hz) or maximum frequency (1024/2048 Hz).
- **Absolute log-likelihoods and evidences shift** relative to v0.2.1. At
  GW150914-like settings (2048 Hz) the placement moves the LAL source's ln Z by
  about −0.28 nat and the start taper moves absolute ln Z by about 0.45 nat, so
  absolute ln L and ln Z from different versions are not comparable. Relative
  comparisons made within one version, such as NN vs LAL, use the same
  conditioning on both sides and are not shifted by it.

## 0.2.1 and earlier

No changelog was kept; see the git history up to the tag `v0.2.1`.
