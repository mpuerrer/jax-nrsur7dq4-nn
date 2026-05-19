# Plan: verify equivalence of `--spin-convention t0` (with post-remap) and `--spin-convention fref`

## Motivation

`examples/bilby_run_nrsur7dq4nn.py` now exposes two ways to handle the
spin reference convention during PE:

- **`--spin-convention fref`** — sample with bilby angles defined at
  `reference_frequency`; each likelihood call uses gwsurrogate's ODE
  backward integration to remap cartesian spins from f_ref to the
  surrogate's `t[0]` before feeding the NN.
- **`--spin-convention t0`** (default, optionally `--post-remap`) —
  sample with bilby angles defined at `t[0]`; after sampling, the
  posterior is forward-remapped to f_ref via the NN's own spin
  trajectory (`forward_remap_t0_to_fref_batch`).

These should produce the same posterior because the underlying physics
is identical: the NN takes spins at `t[0]` and produces a waveform.
The two paths just differ in which point of the `t[0] ↔ f_ref`
bijection you sample at.

For the two paths to agree we need:

1. **Remap-pair inverse consistency.** gwsurrogate's backward ODE and
   the NN's forward integration must be inverses of each other.
2. **bilby ↔ cartesian round-trip cleanliness.**
   `bilby_to_lalsimulation_spins` and `SimInspiralTransformPrecessingWvf2PE`
   must invert each other to numerical precision.

If both hold, the two CLI paths produce identical likelihoods on
matched inputs and therefore identical posteriors (modulo sampler
noise).

## Two diagnostic scripts

### Check 1 — pure cartesian round trip (cheap, decisive)

Tests assumption (1) only. No bilby, no ifos, no PSD setup.

For N random draws of `(q, χ_A, χ_B, M_total, f_ref_Hz)` covering the
NRSur7dq4 validity range:

1. Treat `s_t0 := (χ_A, χ_B)` as ground truth (interpreted as
   inertial-frame cartesian spins at the surrogate's `t[0]`).
2. Forward-remap with the NN:
   `forward_remap_t0_to_fref_batch` → `s_fref`.
3. Backward-remap with gwsurrogate's ODE:
   `find_input_spins_gwsur(..., s_fref) → s_t0'`.
4. Statistics on `‖s_t0 − s_t0'‖` per component and on the angles
   `(a_i, tilt_i, phi_12, phi_jl)`.

**Pass criterion:** `‖Δs‖ ≲ 1e-4` on in-range samples.

This isolates the remap pair. If Check 1 passes, Check 2 is forced to
pass to within `bilby_to_lalsimulation_spins` round-trip noise.

If Check 1 fails, we know the disagreement is in the remap pair (NN
forward integration vs gwsurrogate ODE), not in the NN waveform itself
or bilby's parameter conversions. Strongly-precessing configurations
(see `project_spin_convention_gap` memory) are worth flagging as a
separate bucket in the histograms — Check 1 should still pass on
those, since both sides use spins at the same physical time.

**Implementation:**
- `examples/diag_spin_convention_roundtrip.py`
- ~50–100 lines, pure NumPy + JAX
- CLI: `--n-samples`, `--seed`, `--f-ref-hz`, `--m-total-msun`
- Output: console summary + optional histogram PNG.

### Check 2 — end-to-end likelihood agreement (operational truth)

Tests assumptions (1) AND (2) together with full bilby plumbing.

Two flavors:

**Strict (manual inverse).**

1. Build two bilby likelihoods sharing ifos+injection: one with
   `spin_remap_backend="gwsurrogate"`, one with `"t0"`.
2. Draw `θ_fref` from the priors used in `bilby_run_nrsur7dq4nn.py`.
3. `logL_A = likelihood_fref.log_likelihood_ratio()` at `θ_fref`.
4. Manually backward-remap `θ_fref → θ_t0`:
   - `bilby_to_lalsimulation_spins(θ_fref, f_ref)` → `s_fref`
   - gwsurrogate ODE → `s_t0`
   - `SimInspiralTransformPrecessingWvf2PE` on `s_t0` → bilby angles
     `θ_t0` reinterpreted as defined at `t[0]`
5. `logL_B = likelihood_t0.log_likelihood_ratio()` at `θ_t0`.
6. Histogram `Δ = logL_A − logL_B`.

**Lazy (reuse production remap).**

1. Same two likelihoods.
2. Draw `θ_t0` from the priors.
3. `logL_B` directly.
4. Run the *forward* post-hoc remap function on a 1-row dataframe to
   get `θ_fref`.
5. `logL_A`.
6. Histogram `Δ`.

Slightly weaker (would not catch a bug that is symmetric in the remap
script), but no manual LAL inverse code path needed and much shorter.

**Pass criterion:** `|Δ| ≲ 1e-3` log-likelihood units on in-range
samples.

**Implementation:**
- `examples/diag_spin_convention_likelihood.py`
- Reuses ifos+injection setup from the run script.
- CLI: `--n-samples`, `--seed`, `--mode {strict,lazy}`.

## Order of work

1. **Check 1 first.** It's the diagnostic that localizes any
   disagreement. If it shows the remap pair is consistent, Check 2 is
   a formality.
2. If Check 1 passes, build the lazy variant of Check 2 to confirm
   the bilby plumbing also lines up end-to-end.
3. The strict variant of Check 2 is only worth building if the lazy
   variant disagrees — at that point the manual inverse pinpoints
   whether the disagreement is in the remap script or in
   `bilby_to_lalsimulation_spins` round-trip.

## Where the results live

Append a short summary to `examples/notes_jax_nrsur_is_integration.md`
or a new `examples/notes_spin_convention_equivalence.md` once the
checks pass, so future readers know the two CLI paths have been
validated against each other.
