"""
jax_nrsur7dq4_nn.pe: bilby-based parameter-estimation application layer.

This subpackage builds on the pure-JAX core (:mod:`jax_nrsur7dq4_nn`) and adds
the bilby likelihood, waveform sources, GPU-likelihood server/proxy, and the
gwsurrogate-based spin-convention helpers.  It depends on the optional PE
dependencies (bilby, gwsurrogate, lalsuite); install them with::

    pip install "jax-nrsur7dq4-nn[pe]"

Importing this subpackage (or any of its submodules) requires bilby.

Public API
----------
JAXGravitationalWaveTransient
    JAX-accelerated bilby likelihood.
nrsur7dq4_nn_frequency_domain, lal_nrsur7dq4_td_frequency_domain
    Frequency-domain waveform sources for bilby.
build_td_grid, set_process_dyn_sur, init_process_gwsurrogate, LazyDynSur
    Time-domain grid / gwsurrogate process helpers.
planck_start_taper, set_conditioning_defaults, DEFAULT_START_TAPER_M
    The start-of-waveform taper shared by the NN and LAL sources, and the
    process-wide conditioning defaults (``DEFAULT_START_TAPER_M`` here is the
    value at import; the live value is ``bilby_source.DEFAULT_START_TAPER_M``).
find_input_spins_gwsur, forward_remap_t0_to_fref_gwsur_batch
    gwsurrogate ODE-exact spin-convention remapping.
"""

try:
    from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient
    from jax_nrsur7dq4_nn.pe.bilby_source import (
        DEFAULT_START_TAPER_M,
        LazyDynSur,
        build_td_grid,
        init_process_gwsurrogate,
        lal_nrsur7dq4_td_frequency_domain,
        nrsur7dq4_nn_frequency_domain,
        planck_start_taper,
        set_conditioning_defaults,
        set_process_dyn_sur,
    )
    from jax_nrsur7dq4_nn.pe.spin_remap_gwsur import (
        find_input_spins_gwsur,
        forward_remap_t0_to_fref_gwsur_batch,
    )
except ImportError as exc:
    raise ImportError(
        "jax_nrsur7dq4_nn.pe requires the parameter-estimation dependencies "
        "(bilby, gwsurrogate, lalsuite). Install them with:\n"
        '    pip install "jax-nrsur7dq4-nn[pe]"'
    ) from exc

__all__ = [
    "JAXGravitationalWaveTransient",
    "nrsur7dq4_nn_frequency_domain",
    "lal_nrsur7dq4_td_frequency_domain",
    "build_td_grid",
    "planck_start_taper",
    "set_conditioning_defaults",
    "DEFAULT_START_TAPER_M",
    "set_process_dyn_sur",
    "init_process_gwsurrogate",
    "LazyDynSur",
    "find_input_spins_gwsur",
    "forward_remap_t0_to_fref_gwsur_batch",
]
