# Injection-recovery example configs

Three parameter-estimation configs recovering the **same simulated signal** —
a precessing 62.5/25 Msun BBH injected with a LAL NRSur7dq4 TD signal —
under three different recovery waveforms. Injection, priors, detectors,
duration, PSD, and reference frequencies are held fixed so the three
posteriors can be compared directly.

Each config is standalone and runnable:

```bash
nrsur7dq4nn-bilby-run --config prec_inj_lal_fd.yaml
```

(Requires the `[pe]` extra: `pip install "jax-nrsur7dq4-nn[pe]"`.)

## The three variants

| Config | Recovery `waveform` | `spin_convention` | `likelihood_backend` |
|---|---|---|---|
| `prec_inj_lal_fd.yaml`     | `lal-fd` | (n/a) | `bilby-cpu`   |
| `prec_inj_lal_td.yaml`     | `lal-td` | (n/a) | `bilby-cpu`   |
| `prec_inj_nn_t0_gpu.yaml`  | `nn`     | `t0`  | `gpu-batcher` |

All three use `injection_waveform: lal-td` — the "truth" is the same LAL
time-domain NRSur7dq4 waveform, regardless of what the recovery uses.

### What each variant probes

- **`lal_fd`** — LAL FD reference: `SimInspiralChooseFDWaveform` with
  `approximant='NRSur7dq4'`. LAL handles its own TD→FD conditioning
  internally. This is the closest analogue to production LIGO/Virgo
  NRSur7dq4 runs.

- **`lal_td`** — LAL TD reference through the custom conditioning path in
  this package (not LAL's internal FD pipeline). Comparing `lal_td` and
  `lal_fd` isolates conditioning-route effects from waveform-model effects.

- **`nn_t0_gpu`** — the neural-network surrogate with spins defined at the
  waveform start (`t0`, the native NN convention — no per-sample root
  solve). Runs on the `gpu-batcher` likelihood backend, which batches
  `log_L` across all `dynesty` workers on one GPU. `post_remap: true`
  converts the sampled `t0` posterior back to the standard `f_ref` spin
  convention after sampling so the output is directly comparable to the
  two LAL runs.

## The injection

```yaml
mass_1: 62.5   mass_2: 25.0
a_1: 0.7       tilt_1: pi/3       phi_12: 1.7
a_2: 0.5       tilt_2: 0.5        phi_jl: 0.3
theta_jn: pi/3   psi: 2.659   phase: 1.3
luminosity_distance: 600.0 Mpc
ra: 1.375   dec: -1.2108
geocent_time: 1126259642.413  (GW150914 GPS time)
```

Detectors `[H1, L1]`, duration 4 s, `sampling_frequency` 4096 Hz,
`f_min = f_ref = 20 Hz`, PSD gap 8 s.

## Priors

Identical across all three configs:

- `chirp_mass ∈ [20, 40] Msun`
- `mass_ratio ∈ [1/4, 1]` (NRSur7dq4 validity)
- spin magnitudes `∈ [0, 0.8]` (NRSur7dq4 validity)
- `luminosity_distance ∈ [10, 3000] Mpc`

## Options that only apply to some variants

Some keys are silently ignored where they don't apply — the runner uses one
config schema across all variants:

- `nn_h5path`, `spin_convention`, `post_remap`, `f_ref_remap_hz`,
  `remap_backend` — used by `waveform: nn` only; ignored for `lal-fd` /
  `lal-td`.
- `gpu_batch_window_ms`, `gpu_max_batch` — used by
  `likelihood_backend: gpu-batcher` only; ignored otherwise.
  `gpu-batcher` itself requires `waveform: nn` and `spin_convention: t0`.
- `remap_backend` is consumed by the **post-run** posterior remap script,
  not by the sampler.
