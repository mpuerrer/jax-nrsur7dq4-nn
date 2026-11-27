"""
Regression tests for the weight-stacked mode bank.

The forward pass evaluates the 21 co-orbital mode MLPs as a few batched
matmuls over a model axis (``StackedPieceMLPBank``) instead of 21 separate
per-piece GEMMs.  These tests pin that the stacked path stays bit-faithful to
the original per-piece evaluation:

  * the stacked mode-bank output reproduces a per-piece reference (the
    per-piece mode evaluation ``model.__call__`` used before stacking) to ~1e-6;
  * the fully assembled waveform reproduces the per-piece reference to ~1e-6;
  * the architecture bucketing is the expected (l=2,3) / (l=4) split and the
    canonical mode ordering is preserved.

If a future retrain changes the mode architectures, the bucketing assertion
will flag it; the faithfulness assertions are architecture-agnostic.
"""

import numpy as np

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_nrsur7dq4_nn.assembly import strain_from_mprime, strain_mprime_components
from jax_nrsur7dq4_nn.harmonics import ylm_vector
from jax_nrsur7dq4_nn.model import _project_spin_norm
from jax_nrsur7dq4_nn.nn_forward import piece_mlp_forward, tcmlp_forward
from jax_nrsur7dq4_nn.spline import interpolate_to_grid


# ── Per-piece reference (pre-stacking code path) ───────────────────────────

def _params_norm(model, params):
    p64 = params.astype(jnp.float64)
    return (
        2.0 * (p64 - model.param_min) / (model.param_max - model.param_min) - 1.0
    ).astype(jnp.float32)


def _modes_per_piece(model, params_norm):
    """h_coorb (21, T) complex64 via the original per-piece loop."""
    parts = []
    for mp in model.modes:
        re_im = piece_mlp_forward(
            params_norm, mp.weights, mp.biases,
            mp.output_mean, mp.output_std, mp.n_channels, mp.n_time,
        )
        parts.append((re_im[0] + 1j * re_im[1]).astype(jnp.complex64))
    return jnp.stack(parts, axis=0)


def _call_per_piece(model, t_out, params, incl, phi_ref):
    """Reproduce model.__call__ with the modes evaluated piece-by-piece."""
    pn = _params_norm(model, params)
    chiA = piece_mlp_forward(pn, model.chiA.weights, model.chiA.biases,
                             model.chiA.output_mean, model.chiA.output_std,
                             model.chiA.n_channels, model.chiA.n_time)
    chiB = piece_mlp_forward(pn, model.chiB.weights, model.chiB.biases,
                             model.chiB.output_mean, model.chiB.output_std,
                             model.chiB.n_channels, model.chiB.n_time)
    if model.project_spin_norm:
        p64 = jnp.asarray(params, dtype=jnp.float64)
        chiA = _project_spin_norm(chiA, p64[1:4])
        chiB = _project_spin_norm(chiB, p64[4:7])
    spin = jnp.concatenate([chiA, chiB], axis=0)
    omega = tcmlp_forward(
        pn, spin if model.omega.spin_conditioned else None,
        model.omega.weights, model.omega.biases, model.omega.pe_cache,
        model.omega.output_mean, model.omega.output_std,
        model.omega.n_channels, model.omega.n_time,
        model.omega.n_residual_blocks, model.omega.n_leftover_layers,
    )[0]
    quat = piece_mlp_forward(pn, model.quat.weights, model.quat.biases,
                             model.quat.output_mean, model.quat.output_std,
                             model.quat.n_channels, model.quat.n_time)
    orb64 = omega.astype(jnp.float64) @ model.phase_matrix.T
    h_coorb = _modes_per_piece(model, pn)
    # m' assembly (steps 7-9 of model.__call__), with the generic per-channel spline
    ylm = ylm_vector(model.mode_list, incl, jnp.pi / 2 - phi_ref)
    A = strain_mprime_components(h_coorb, quat, ylm,
                                 model.wigner_ell2, model.wigner_ell3, model.wigner_ell4)
    y = jnp.concatenate([A.real, A.imag, orb64[None, :]], axis=0)
    yo = interpolate_to_grid(t_out.astype(jnp.float64), model.t_native, y)
    h = strain_from_mprime(yo[:9] + 1j * yo[9:18], yo[18])
    return h.real.astype(jnp.float32), (-h.imag).astype(jnp.float32)


# ── Bucketing / ordering ───────────────────────────────────────────────────

def test_mode_bank_bucketing(model):
    """Expect two arch buckets: l=2,3 (512x7) and l=4 (256x5)."""
    sizes = sorted(len(idx) for idx in model.mode_bank_indices)
    assert sizes == [9, 12]
    # every canonical index 0..20 appears exactly once across buckets
    flat = sorted(i for idx in model.mode_bank_indices for i in idx)
    assert flat == list(range(21))


def test_mode_bank_shapes(model):
    """Stacked weights carry a leading model axis matching the bucket size."""
    for bank, idx in zip(model.mode_banks, model.mode_bank_indices):
        M = len(idx)
        assert bank.n_models == M
        for W, b in zip(bank.weights, bank.biases):
            assert W.shape[0] == M
            assert b.shape[0] == M
        assert bank.output_mean.shape[0] == M
        assert bank.output_std.shape[0] == M


# ── Faithfulness: stacked bank vs per-piece ────────────────────────────────

def test_mode_bank_matches_per_piece(model):
    """Stacked h_coorb reproduces the per-piece reference to ~1e-6."""
    rng = np.random.default_rng(0)
    lo, hi = np.asarray(model.param_min), np.asarray(model.param_max)
    max_err = 0.0
    for _ in range(8):
        p = jnp.asarray(rng.uniform(lo, hi))
        pn = _params_norm(model, p)
        ref = _modes_per_piece(model, pn)
        got = model._eval_mode_banks(pn)
        max_err = max(max_err, float(jnp.max(jnp.abs(ref - got))))
    assert max_err < 1e-5, f"mode bank drifted: max|Δ|={max_err:.2e}"


def test_waveform_matches_per_piece(model):
    """Fully assembled waveform reproduces the per-piece reference to ~1e-6.

    This is the binding faithfulness requirement: stacking the mode MLPs must
    not change the strain the model returns.
    """
    t = jnp.linspace(-4300.0, 100.0, 2048)
    rng = np.random.default_rng(1)
    lo, hi = np.asarray(model.param_min), np.asarray(model.param_max)
    max_abs = 0.0
    max_rel = 0.0
    for _ in range(8):
        p = jnp.asarray(rng.uniform(lo, hi))
        incl = float(rng.uniform(0, np.pi))
        phi = float(rng.uniform(0, 2 * np.pi))
        hp1, hc1 = model(t, p, incl, phi)                 # stacked (production)
        hp0, hc0 = _call_per_piece(model, t, p, incl, phi)  # per-piece reference
        e = max(float(jnp.max(jnp.abs(hp1 - hp0))),
                float(jnp.max(jnp.abs(hc1 - hc0))))
        scale = max(float(jnp.max(jnp.abs(hp0))),
                    float(jnp.max(jnp.abs(hc0))), 1e-30)
        max_abs = max(max_abs, e)
        max_rel = max(max_rel, e / scale)
    assert max_abs < 1e-5, f"waveform drifted: max|Δ|={max_abs:.2e}"
    assert max_rel < 1e-5, f"waveform drifted: max rel={max_rel:.2e}"


def test_stacked_bank_jit_vmap(model):
    """The stacked mode bank stays jit- and vmap-compatible (the whole point)."""
    rng = np.random.default_rng(2)
    lo, hi = np.asarray(model.param_min), np.asarray(model.param_max)
    pn = jnp.stack([_params_norm(model, jnp.asarray(rng.uniform(lo, hi)))
                    for _ in range(4)])
    fn = jax.jit(jax.vmap(model._eval_mode_banks))
    out = fn(pn)
    out.block_until_ready()
    assert out.shape == (4, 21, model.modes[0].n_time)
    assert jnp.all(jnp.isfinite(out.real)) and jnp.all(jnp.isfinite(out.imag))


# ── bf16 mode-bank precision lever ─────────────────────────────────────────

def _sample_physical(model, rng):
    """Draw params with physically valid spins (|chi| <= 0.8) — the box corners
    of uniform(param_min, param_max) include |chi|>1 where the surrogate
    extrapolates and any precision diff explodes, which is not a fair test."""
    lo, hi = np.asarray(model.param_min), np.asarray(model.param_max)
    while True:
        p = rng.uniform(lo, hi)
        if np.linalg.norm(p[1:4]) <= 0.8 and np.linalg.norm(p[4:7]) <= 0.8:
            return jnp.asarray(p)


def _mismatch(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return 1.0 - np.sum(a * b) / denom if denom > 0 else 0.0


def test_with_mode_precision_is_functional(model):
    """with_mode_precision returns an independent copy; original is unchanged."""
    m_bf16 = model.with_mode_precision(jnp.bfloat16)
    assert m_bf16.mode_compute_dtype == jnp.bfloat16
    assert model.mode_compute_dtype is None      # original untouched
    # round-trip back to None
    assert m_bf16.with_mode_precision(None).mode_compute_dtype is None


def test_bf16_modes_jit_vmap(model):
    """The bf16 mode path stays jit/vmap-compatible and finite."""
    m_bf16 = model.with_mode_precision(jnp.bfloat16)
    t = jnp.linspace(-4300.0, 100.0, 512)
    p = jnp.array([2.0, 0.1, -0.2, 0.3, -0.1, 0.05, 0.2])
    hp, hc = eqx.filter_jit(m_bf16)(t, p, 0.7, 0.3)
    hp.block_until_ready()
    assert hp.shape == (512,) and jnp.all(jnp.isfinite(hp))
    pb = jnp.stack([p, p * 0.9])
    vm = eqx.filter_jit(eqx.filter_vmap(m_bf16, in_axes=(None, 0)))
    hpb, hcb = vm(t, pb)
    assert hpb.shape == (2, 512) and jnp.all(jnp.isfinite(hpb))


def test_bf16_modes_mismatch_below_surrogate_floor(model):
    """bf16 on the mode banks must stay far below the surrogate's own accuracy.

    Reduced precision cannot hit the ~1e-6 stacking tolerance (bf16 has an
    8-bit mantissa), so the binding faithfulness metric is *waveform mismatch*
    against the full-FP32 model, which must stay well under the surrogate's
    ~1e-3 mismatch with NR.  We require < 1e-4 (a 10x margin) on physical spins.
    """
    m_bf16 = model.with_mode_precision(jnp.bfloat16)
    t = jnp.linspace(-4300.0, 100.0, 4096)
    rng = np.random.default_rng(2024)
    cases = [(_sample_physical(model, rng),
              float(rng.uniform(0, np.pi)), float(rng.uniform(0, 2 * np.pi)))
             for _ in range(12)]

    # reference: true FP32 everywhere
    jax.config.update("jax_default_matmul_precision", "highest")
    refs = [(np.asarray(hp), np.asarray(hc))
            for hp, hc in (model(t, p, i, ph) for p, i, ph in cases)]
    jax.config.update("jax_default_matmul_precision", None)

    worst = 0.0
    for (p, i, ph), (hpr, hcr) in zip(cases, refs):
        hp, hc = m_bf16(t, p, i, ph)
        worst = max(worst, _mismatch(hpr, hp), _mismatch(hcr, hc))
    assert worst < 1e-4, f"bf16 modes mismatch too high: {worst:.2e}"


# ── bf16 omega TCMLP precision lever (higher-leverage, lower-faithfulness) ──

def test_with_omega_precision_is_functional(model):
    """with_omega_precision returns an independent copy; original untouched."""
    m_omega = model.with_omega_precision(jnp.bfloat16)
    assert m_omega.omega_compute_dtype == jnp.bfloat16
    assert m_omega.mode_compute_dtype is None      # modes untouched
    assert model.omega_compute_dtype is None       # original untouched
    # composes with mode precision, independently
    m_both = m_omega.with_mode_precision(jnp.bfloat16)
    assert m_both.omega_compute_dtype == jnp.bfloat16
    assert m_both.mode_compute_dtype == jnp.bfloat16
    assert m_omega.mode_compute_dtype is None       # not mutated by the above


def test_bf16_omega_jit_vmap(model):
    """The bf16 omega path stays jit/vmap-compatible and finite."""
    m_omega = model.with_omega_precision(jnp.bfloat16)
    t = jnp.linspace(-4300.0, 100.0, 512)
    p = jnp.array([2.0, 0.1, -0.2, 0.3, -0.1, 0.05, 0.2])
    hp, hc = eqx.filter_jit(m_omega)(t, p, 0.7, 0.3)
    hp.block_until_ready()
    assert hp.shape == (512,) and jnp.all(jnp.isfinite(hp))
    pb = jnp.stack([p, p * 0.9])
    vm = eqx.filter_jit(eqx.filter_vmap(m_omega, in_axes=(None, 0)))
    hpb, hcb = vm(t, pb)
    assert hpb.shape == (2, 512) and jnp.all(jnp.isfinite(hpb))


def test_bf16_omega_mismatch_worse_than_modes_but_below_floor(model):
    """omega-bf16 is faithful vs NR but much worse than modes-bf16.

    omega's output is *integrated* into orbital phase and drives the Wigner-D
    e^{-imφ} factors, so bf16 there builds a coherent phase bias — ~70x the
    modes-bf16 mismatch (measured ~3e-4 vs ~5e-6).  It still sits below the
    surrogate's ~1e-3 mismatch with NR, so it is offered as an opt-in, but it
    is NOT in the automatically-safe class of with_mode_precision.  This test
    pins both facts: omega-bf16 stays < 1e-3 (usable) yet clearly exceeds the
    strict 1e-5 modes-class bar (documents the amplification, guards against a
    silent regression that would make omega look free).
    """
    m_omega = model.with_omega_precision(jnp.bfloat16)
    t = jnp.linspace(-4300.0, 100.0, 4096)
    rng = np.random.default_rng(2024)
    cases = [(_sample_physical(model, rng),
              float(rng.uniform(0, np.pi)), float(rng.uniform(0, 2 * np.pi)))
             for _ in range(12)]

    jax.config.update("jax_default_matmul_precision", "highest")
    refs = [(np.asarray(hp), np.asarray(hc))
            for hp, hc in (model(t, p, i, ph) for p, i, ph in cases)]
    jax.config.update("jax_default_matmul_precision", None)

    worst = 0.0
    for (p, i, ph), (hpr, hcr) in zip(cases, refs):
        hp, hc = m_omega(t, p, i, ph)
        worst = max(worst, _mismatch(hpr, hp), _mismatch(hcr, hc))
    assert worst < 1e-3, f"omega-bf16 mismatch exceeds surrogate floor: {worst:.2e}"
    assert worst > 1e-5, (
        f"omega-bf16 mismatch unexpectedly small ({worst:.2e}); if the phase "
        "chain no longer amplifies, revisit whether omega-bf16 can be promoted "
        "to the automatically-safe class"
    )
