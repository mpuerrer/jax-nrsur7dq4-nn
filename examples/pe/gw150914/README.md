# GW150914 example configs

Parameter-estimation configuration files targeting the same event (GW150914),
varying only the waveform model, spin convention, and likelihood backend.
Everything else — data settings, priors, sampler settings — is held fixed
so runs are directly comparable.

Each config is standalone and runnable:

```bash
nrsur7dq4nn-bilby-run --config gw150914_lal_fd.yaml
```

(Requires the `[pe]` extra: `pip install "jax-nrsur7dq4-nn[pe]"`.)

## The four variants

| Config | `waveform` | `spin_convention` | `likelihood_backend` | Notes |
|---|---|---|---|---|
| `gw150914_lal_fd.yaml`     | `lal-fd` | (n/a) | `bilby-cpu`   | LAL frequency-domain reference |
| `gw150914_lal_td.yaml`     | `lal-td` | (n/a) | `bilby-cpu`   | LAL time-domain reference |
| `gw150914_nn_t0_gpu.yaml`  | `nn`     | `t0`    | `gpu-batcher` | NN surrogate on GPU, spins at waveform start |

### What each variant is for

- **`lal_fd`** — LAL's own `SimInspiralChooseFDWaveform` path with
  `approximant='NRSur7dq4'`. LAL handles TD→FD conditioning internally.
  This is the closest analogue to production LIGO/Virgo NRSur7dq4 runs and is
  the natural reference posterior to compare NN results against.

- **`lal_td`** — LAL time-domain waveform through the custom conditioning path
  in this package (as opposed to LAL's internal FD pipeline). Useful for
  isolating whether posterior differences come from the waveform model itself
  or from the TD/FD conditioning route.

- **`nn_t0_gpu`** — the neural-network surrogate with spins defined at the
  waveform start (`t0`, ~4300 M before merger — the native NN convention, no
  root solve per likelihood call). Runs on the `gpu-batcher` backend, which
  batches `log_L` across all `dynesty` workers into single JIT calls on one
  GPU. `gpu-batcher` currently requires `waveform: nn` **and**
  `spin_convention: t0`. `post_remap: true` remaps the sampled `t0` posterior
  to spins at `reference_frequency` after sampling so the output posterior is
  directly comparable to the `lal_*` and `nn_fref` runs.

## Options that only apply to some variants

Some keys are silently ignored when their variant doesn't use them. This is
by design — variants can share a schema — but it's worth knowing what's
live where:

- `nn_h5path`, `spin_convention`, `post_remap`, `f_ref_remap_hz`,
  `remap_backend` — used by `waveform: nn` only; ignored for `lal-fd` / `lal-td`.
- `gpu_batch_window_ms`, `gpu_max_batch` — used by
  `likelihood_backend: gpu-batcher` only; ignored otherwise. `gpu-batcher`
  itself requires `waveform: nn` and `spin_convention: t0`.
