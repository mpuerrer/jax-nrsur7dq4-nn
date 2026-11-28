"""Worker-side bilby Likelihood proxy for the GPU server.

Each forkserver-spawned dynesty worker holds a :class:`GPULikelihoodProxy`
that converts the current bilby ``self.parameters`` dict into the 16-vector
the JAX likelihood expects, ships it to the GPU server via a dedicated
``multiprocessing.Pipe`` connection, and reads the scalar result back on
the same connection.

Per-worker connection isolation is critical (no cross-talk between workers).
We pre-create ``npool+1`` duplex ``Pipe`` pairs in the parent process (via
:func:`make_gpu_likelihood_pool`) and assign one worker-end to each worker
lazily on first call using a shared atomic counter.

``Connection`` objects (unlike ``Queue``) are picklable at any time via
``reduce_connection`` (fd transfer through the resource_sharer), making them
safe to embed in the proxy that bilby serialises for pool workers.

See :mod:`jax_nrsur7dq4_nn.pe.gpu_likelihood_server` for the GPU side.
"""

from __future__ import annotations

import os
from typing import Any

import bilby
import numpy as np

from jax_nrsur7dq4_nn.constants import MSUN_SI as _SOLAR_MASS_KG


def _bilby_dict_to_paramvec_t0(
    params: dict,
    ifo_start_time: float,
    reference_frequency: float,
) -> np.ndarray:
    """Convert a single bilby parameters dict to the 16-vec for ``spin_remap_backend='t0'``.

    Mirrors :meth:`JAXGravitationalWaveTransient.convert_bilby_samples` for a
    single sample without going through pandas — bilby calls
    ``log_likelihood`` with one parameters dict at a time, and we want to
    avoid DataFrame overhead in the per-sample worker hot path.
    """
    from bilby.gw.conversion import bilby_to_lalsimulation_spins
    from bilby_cython.time import greenwich_mean_sidereal_time

    # bilby samples in chirp_mass/mass_ratio space; mass_1/mass_2 are only
    # present after bilby's parameter conversion runs (which it does for
    # GravitationalWaveTransient but not for a generic Likelihood subclass).
    # Handle both conventions so the proxy works regardless of whether bilby
    # has applied the conversion.
    if params.get("mass_1") is not None and params.get("mass_2") is not None:
        m1 = float(params["mass_1"])
        m2 = float(params["mass_2"])
    elif params.get("chirp_mass") is not None and params.get("mass_ratio") is not None:
        from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
        m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(
            float(params["chirp_mass"]), float(params["mass_ratio"])
        )
    else:
        raise ValueError(
            "Parameters must contain either (mass_1, mass_2) or "
            f"(chirp_mass, mass_ratio); got keys {list(params.keys())}"
        )
    q = m1 / m2
    M_total = m1 + m2

    iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
        theta_jn=float(params["theta_jn"]),
        phi_jl=float(params["phi_jl"]),
        tilt_1=float(params["tilt_1"]),
        tilt_2=float(params["tilt_2"]),
        phi_12=float(params["phi_12"]),
        a_1=float(params["a_1"]),
        a_2=float(params["a_2"]),
        mass_1=m1 * _SOLAR_MASS_KG,
        mass_2=m2 * _SOLAR_MASS_KG,
        reference_frequency=reference_frequency,
        phase=float(params["phase"]),
    )

    geocent_time = float(params["geocent_time"])
    t_geo = geocent_time - ifo_start_time
    gmst = float(greenwich_mean_sidereal_time(geocent_time))

    return np.array([
        q, s1x, s1y, s1z, s2x, s2y, s2z,
        M_total,
        float(params["luminosity_distance"]),
        iota,
        float(params["phase"]),
        float(params["ra"]),
        float(params["dec"]),
        float(params["psi"]),
        t_geo,
        gmst,
    ], dtype=np.float64)


class GPULikelihoodProxy(bilby.core.likelihood.Likelihood):
    """bilby ``Likelihood`` that ships params to a GPU server via Pipe connections.

    Each worker holds a ``multiprocessing.Connection`` (one end of a duplex
    ``Pipe``) and communicates directly with the GPU server via ``send``/
    ``recv``.  ``Connection`` objects are picklable at any time via
    ``reduce_connection`` (unlike ``Queue``), making them safe to embed in the
    proxy that bilby serialises for pool workers.
    """

    def __init__(
        self,
        worker_conns: list,
        worker_idx_counter,
        worker_idx_lock,
        ifo_start_time: float,
        reference_frequency: float,
        noise_log_l: float,
        parameter_keys: list[str] | None = None,
        timeout_s: float = 600.0,
        timing: bool = False,
    ):
        if parameter_keys is None:
            parameter_keys = [
                "mass_1", "mass_2", "luminosity_distance",
                "a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl",
                "theta_jn", "psi", "phase",
                "geocent_time", "ra", "dec",
            ]
        super().__init__(parameters={k: None for k in parameter_keys})

        # One Connection per worker slot; each worker claims one lazily.
        # Connection objects use reduce_connection (fd via resource_sharer)
        # and ARE picklable outside of spawning — safe for pool.map transfers.
        self.worker_conns = worker_conns
        self._worker_idx_counter = worker_idx_counter
        self._worker_idx_lock = worker_idx_lock
        self.ifo_start_time = float(ifo_start_time)
        self.reference_frequency = float(reference_frequency)
        self.noise_log_l_value = float(noise_log_l)
        self.timeout_s = float(timeout_s)
        self.timing = bool(timing)

        # Claimed lazily on first call per worker pid; reset across pickle.
        self._conn = None
        self._owner_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_conn"] = None
        state["_owner_pid"] = None
        return state

    def _ensure_conn(self):
        pid = os.getpid()
        if self._conn is None or self._owner_pid != pid:
            with self._worker_idx_lock:
                idx = self._worker_idx_counter.value
                self._worker_idx_counter.value = idx + 1
            if idx >= len(self.worker_conns):
                raise RuntimeError(
                    f"Worker claimed slot {idx} but only "
                    f"{len(self.worker_conns)} connections were pre-created. "
                    f"Increase npool in make_gpu_likelihood_pool."
                )
            self._conn = self.worker_conns[idx]
            self._owner_pid = pid

    def _params_to_vec(self) -> np.ndarray:
        return _bilby_dict_to_paramvec_t0(
            self.parameters,
            ifo_start_time=self.ifo_start_time,
            reference_frequency=self.reference_frequency,
        )

    def log_likelihood_ratio(self, parameters=None) -> float:
        # bilby 3.x passes parameters as a keyword argument; accept it here
        # so Python enters the function body instead of raising TypeError at
        # the call site (which would silently discard the evaluation in pool
        # workers).  Fall back to self.parameters if not provided (old API).
        if self.timing:
            import time
            t_entry = time.perf_counter()

        if parameters is not None:
            self.parameters.update(parameters)
        self._ensure_conn()
        try:
            vec = self._params_to_vec()
        except Exception:
            return float("-inf")

        if self.timing:
            t_gpu0 = time.perf_counter()
        self._conn.send(vec)
        try:
            log_l_ratio = self._conn.recv()
        except Exception as e:
            import sys
            print(f"[gpu-proxy pid={os.getpid()}] conn error: {e}",
                  file=sys.stderr, flush=True)
            return float("-inf")

        if self.timing:
            t_gpu1 = time.perf_counter()
            n = getattr(self, "_timing_n", 0) + 1
            gpu_ms = getattr(self, "_timing_gpu_ms", 0.0) + (t_gpu1 - t_gpu0) * 1e3
            gap_ms = getattr(self, "_timing_gap_ms", 0.0)
            t_prev = getattr(self, "_timing_t_prev", None)
            if t_prev is not None:
                gap_ms += (t_entry - t_prev) * 1e3
            self._timing_n = n
            self._timing_gpu_ms = gpu_ms
            self._timing_gap_ms = gap_ms
            self._timing_t_prev = t_gpu1
            if n % 200 == 0:
                import sys
                print(
                    f"[gpu-proxy pid={os.getpid()}] "
                    f"n={n} avg_gpu_rt={gpu_ms/n:.1f}ms "
                    f"avg_inter_call={gap_ms/max(n-1,1):.1f}ms",
                    file=sys.stderr, flush=True,
                )

        return float(log_l_ratio)

    def log_likelihood(self, parameters=None) -> float:
        # bilby's GravitationalWaveTransient defines:
        #   log_likelihood = log_likelihood_ratio + noise_log_likelihood.
        # We honour that so dynesty's evidence accounting matches the CPU
        # backend exactly.
        if parameters is not None:
            self.parameters.update(parameters)
        return self.log_likelihood_ratio() + self.noise_log_l_value

    def noise_log_likelihood(self) -> float:
        return self.noise_log_l_value

    def compute_per_detector_log_likelihood(self, samples):
        """Stub required by bilby's post-run conversion pipeline.

        bilby calls ``likelihood.compute_per_detector_log_likelihood(samples)``
        and expects the (possibly augmented) samples back.  The GPU proxy
        doesn't decompose the matched filter per-IFO, so we return the samples
        unchanged.  Per-detector Bayes factors are left blank in the result
        file; evidence and posteriors are unaffected.
        """
        return samples


def make_gpu_likelihood_pool(
    interferometers,
    duration: float,
    sampling_frequency: float,
    reference_frequency: float = 20.0,
    spin_remap_backend: str = "t0",
    batch_window_s: float = 0.002,
    max_batch: int = 64,
    npool: int = 32,
    log_path: str | None = None,
    timeout_s: float = 600.0,
    timing: bool = False,
    start_taper_M: float | None = None,
) -> tuple[Any, Any, Any, "GPULikelihoodProxy"]:
    """Spawn the GPU server and return a ready-to-pickle bilby proxy.

    Uses ``multiprocessing.Pipe`` (duplex) for worker↔server communication.
    ``Connection`` objects are picklable at any time via ``reduce_connection``
    and have ~0.1 ms send/recv latency, vs ~160 ms per op for Manager proxy
    queues (measured).

    Parameters
    ----------
    npool : int
        Must match the ``npool`` / ``queue_size`` passed to
        ``bilby.run_sampler``. One Pipe pair is created per worker slot
        (plus one for the main-process timing call).
    start_taper_M : float, optional
        Start-taper length [M] of the waveform; ``None`` uses the bilby
        sources' default, ``bilby_source.DEFAULT_START_TAPER_M`` (300 M unless
        changed with ``set_conditioning_defaults``).

    Returns
    -------
    proc : multiprocessing.Process
        The GPU server process. Already started and JIT-warmed.
    server_conns : list of Connection
        Server-side pipe ends (returned for shutdown bookkeeping).
    mgr : multiprocessing.managers.SyncManager
        Tiny Manager kept alive only for the worker-index counter/lock.
    proxy : GPULikelihoodProxy
        The bilby Likelihood instance to hand to ``bilby.run_sampler``.
    """
    import multiprocessing
    import jax
    jax.config.update("jax_enable_x64", True)

    from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient
    from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric
    from jax_nrsur7dq4_nn.pe import bilby_source
    from jax_nrsur7dq4_nn.pe.gpu_likelihood_server import start_gpu_server

    if start_taper_M is None:
        start_taper_M = bilby_source.DEFAULT_START_TAPER_M

    # Build the likelihood locally to get noise_log_l for the proxy.
    geo = NRSur7dq4NNModelGeometric()
    local_lk = JAXGravitationalWaveTransient.from_bilby(
        interferometers=interferometers,
        duration=duration,
        sampling_frequency=sampling_frequency,
        geometric_model=geo,
        reference_frequency=reference_frequency,
        spin_remap_backend=spin_remap_backend,
        start_taper_M=start_taper_M,
    )
    noise_log_l = float(local_lk.noise_log_l)
    del local_lk, geo  # release JAX state in the parent before spawn

    # Create npool+1 duplex Pipe pairs: one per worker slot plus one for
    # the main-process timing call that claims slot 0.
    # Connection objects are picklable via reduce_connection (fd transfer
    # through resource_sharer) and are safe for pool.map transfers.
    pipe_pairs = [multiprocessing.Pipe(duplex=True) for _ in range(npool + 1)]
    server_conns = [pair[0] for pair in pipe_pairs]   # server polls these
    worker_conns = [pair[1] for pair in pipe_pairs]   # workers send/recv here

    proc = start_gpu_server(
        interferometers=interferometers,
        duration=duration,
        sampling_frequency=sampling_frequency,
        server_conns=server_conns,
        reference_frequency=reference_frequency,
        spin_remap_backend=spin_remap_backend,
        batch_window_s=batch_window_s,
        max_batch=max_batch,
        log_path=log_path,
        start_taper_M=start_taper_M,
    )

    # Tiny Manager for the slot counter/lock — called once per worker, so
    # Manager proxy overhead is irrelevant here.
    mgr = multiprocessing.Manager()
    worker_idx_counter = mgr.Value("i", 0)
    worker_idx_lock = mgr.Lock()

    ifo_start_time = float(interferometers[0].strain_data.start_time)

    proxy = GPULikelihoodProxy(
        worker_conns=worker_conns,
        worker_idx_counter=worker_idx_counter,
        worker_idx_lock=worker_idx_lock,
        ifo_start_time=ifo_start_time,
        reference_frequency=reference_frequency,
        noise_log_l=noise_log_l,
        timeout_s=timeout_s,
        timing=timing,
    )

    return proc, server_conns, mgr, proxy
