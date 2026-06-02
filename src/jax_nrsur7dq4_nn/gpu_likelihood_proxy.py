"""Worker-side bilby Likelihood proxy for the GPU server.

Each forkserver-spawned dynesty worker holds a :class:`GPULikelihoodProxy`
that converts the current bilby ``self.parameters`` dict into the 16-vector
the JAX likelihood expects, ships it to the GPU server via the shared
``request_q``, and reads the scalar log-likelihood-ratio back from a
per-worker response queue.

Per-worker response queue isolation is critical: if two workers shared one
response queue, the server's reply to worker A could be picked up by
worker B. We guarantee isolation by pre-creating ``npool`` Manager proxy
queues in the parent process (via :func:`make_gpu_likelihood_pool`) and
assigning one to each worker on first call using a shared atomic counter.

Manager proxy queues communicate via socket (not file-descriptor
inheritance), so they work correctly across spawn/forkserver context
boundaries — unlike ``multiprocessing.Manager()`` calls made *inside* a
forkserver-spawned worker, which deadlock.

See :mod:`jax_nrsur7dq4_nn.gpu_likelihood_server` for the GPU side.
"""

from __future__ import annotations

import os
from typing import Any

import bilby
import numpy as np


_SOLAR_MASS_KG = 1.988409870698050731911960804878414216e30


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
    """bilby ``Likelihood`` that ships params to a GPU server via queues."""

    def __init__(
        self,
        request_q,
        response_qs: list,
        worker_idx_counter,
        worker_idx_lock,
        ifo_start_time: float,
        reference_frequency: float,
        noise_log_l: float,
        parameter_keys: list[str] | None = None,
        timeout_s: float = 600.0,
    ):
        if parameter_keys is None:
            parameter_keys = [
                "mass_1", "mass_2", "luminosity_distance",
                "a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl",
                "theta_jn", "psi", "phase",
                "geocent_time", "ra", "dec",
            ]
        super().__init__(parameters={k: None for k in parameter_keys})

        self.request_q = request_q
        # Pre-created Manager proxy queues (one per worker). Manager proxies
        # use sockets, not fd inheritance, so they survive the forkserver
        # boundary without spawning anything in the worker.
        self.response_qs = response_qs
        self._worker_idx_counter = worker_idx_counter
        self._worker_idx_lock = worker_idx_lock
        self.ifo_start_time = float(ifo_start_time)
        self.reference_frequency = float(reference_frequency)
        self.noise_log_l_value = float(noise_log_l)
        self.timeout_s = float(timeout_s)

        # Assigned lazily on first call in each worker; not preserved across
        # the pickle boundary (each worker claims its own slot).
        self._response_q = None
        self._owner_pid = None

    def __getstate__(self):
        # Drop the per-worker assigned queue so each forkserver child claims
        # its own slot. All other state (response_qs list, counter, lock) is
        # picklable and shared across workers.
        self._dbg("__getstate__: proxy being pickled")
        state = self.__dict__.copy()
        state["_response_q"] = None
        state["_owner_pid"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._dbg("__setstate__: proxy unpickled in this process")

    @staticmethod
    def _dbg(msg: str) -> None:
        import sys
        print(f"[proxy pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)

    def _ensure_response_q(self):
        pid = os.getpid()
        if self._response_q is None or self._owner_pid != pid:
            self._dbg("_ensure_response_q: acquiring lock")
            with self._worker_idx_lock:
                self._dbg("_ensure_response_q: lock acquired, reading counter")
                idx = self._worker_idx_counter.value
                self._dbg(f"_ensure_response_q: counter={idx}, incrementing")
                self._worker_idx_counter.value = idx + 1
            self._dbg(f"_ensure_response_q: released lock, claimed slot {idx}")
            if idx >= len(self.response_qs):
                raise RuntimeError(
                    f"Worker claimed slot {idx} but only "
                    f"{len(self.response_qs)} response queues were "
                    f"pre-created. Increase npool in make_gpu_likelihood_pool."
                )
            self._response_q = self.response_qs[idx]
            self._owner_pid = pid
            self._dbg(f"_ensure_response_q: done, slot={idx}")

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
        if parameters is not None:
            self.parameters.update(parameters)
        self._dbg("log_likelihood_ratio: enter")
        self._ensure_response_q()
        self._dbg("log_likelihood_ratio: response_q ready")
        try:
            vec = self._params_to_vec()
        except Exception as e:
            # Log a sample of the parameters to diagnose what bilby is passing
            sample = {k: self.parameters.get(k) for k in
                      ["mass_1", "mass_2", "chirp_mass", "mass_ratio", "a_1"]}
            self._dbg(f"log_likelihood_ratio: params_to_vec failed ({e}); "
                      f"param sample={sample}")
            return float("-inf")

        self._dbg("log_likelihood_ratio: putting request on queue")
        self.request_q.put((self._response_q, vec))
        self._dbg("log_likelihood_ratio: waiting for response")
        try:
            log_l_ratio = self._response_q.get(timeout=self.timeout_s)
        except Exception as e:
            self._dbg(f"log_likelihood_ratio: response timeout/error ({e}), returning -inf")
            return float("-inf")
        self._dbg(f"log_likelihood_ratio: got response {log_l_ratio:.4f}")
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
) -> tuple[Any, Any, Any, "GPULikelihoodProxy"]:
    """Spawn the GPU server and return a ready-to-pickle bilby proxy.

    The returned ``proxy`` is a single ``GPULikelihoodProxy`` instance
    suitable for passing as ``likelihood=`` into ``bilby.run_sampler``.
    ``npool`` response queues are pre-created in the parent process using
    the server's Manager; each worker claims one via a shared counter on
    first call, with no process spawning inside the worker.

    Parameters
    ----------
    npool : int
        Must match the ``npool`` / ``queue_size`` passed to
        ``bilby.run_sampler``. Each worker gets one pre-created response
        queue; exceeding this raises ``RuntimeError`` in the worker.

    Returns
    -------
    proc : multiprocessing.Process
        The GPU server process. Already started and JIT-warmed.
    request_q
        Shared request queue (also held inside the proxy; returned for
        explicit shutdown bookkeeping).
    mgr : multiprocessing.Manager
        The shared manager. Keep alive for the lifetime of the run; killing
        it cuts off all queue communication.
    proxy : GPULikelihoodProxy
        The bilby Likelihood instance to hand to ``bilby.run_sampler``.
    """
    import jax
    jax.config.update("jax_enable_x64", True)

    from jax_nrsur7dq4_nn.bilby_likelihood import JAXGravitationalWaveTransient
    from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric
    from jax_nrsur7dq4_nn.gpu_likelihood_server import start_gpu_server

    # Build the likelihood locally to get noise_log_l for the proxy.
    geo = NRSur7dq4NNModelGeometric()
    local_lk = JAXGravitationalWaveTransient.from_bilby(
        interferometers=interferometers,
        duration=duration,
        sampling_frequency=sampling_frequency,
        geometric_model=geo,
        reference_frequency=reference_frequency,
        spin_remap_backend=spin_remap_backend,
    )
    noise_log_l = float(local_lk.noise_log_l)
    del local_lk, geo  # release JAX state in the parent before spawn

    proc, request_q, mgr = start_gpu_server(
        interferometers=interferometers,
        duration=duration,
        sampling_frequency=sampling_frequency,
        reference_frequency=reference_frequency,
        spin_remap_backend=spin_remap_backend,
        batch_window_s=batch_window_s,
        max_batch=max_batch,
        log_path=log_path,
    )

    # Pre-create one response queue per worker using the server's Manager.
    # Manager proxies communicate via socket, not fd inheritance, so they
    # work correctly across spawn/forkserver context boundaries without
    # requiring any process spawning inside the worker.
    #
    # +1: bilby calls log_likelihood() once in the main process for its
    # timing measurement before the dynesty pool starts; that call claims
    # slot 0 from the counter, so the npool workers claim slots 1..npool.
    response_qs = [mgr.Queue() for _ in range(npool + 1)]
    # Use mgr.Value / mgr.Lock (socket-based proxies) rather than
    # multiprocessing.Value / Lock (fd-backed semaphores). The fd-backed
    # variants require resource_sharer round-trips that deadlock when called
    # from inside forkserver-spawned workers.
    worker_idx_counter = mgr.Value("i", 0)
    worker_idx_lock = mgr.Lock()

    ifo_start_time = float(interferometers[0].strain_data.start_time)

    proxy = GPULikelihoodProxy(
        request_q=request_q,
        response_qs=response_qs,
        worker_idx_counter=worker_idx_counter,
        worker_idx_lock=worker_idx_lock,
        ifo_start_time=ifo_start_time,
        reference_frequency=reference_frequency,
        noise_log_l=noise_log_l,
        timeout_s=timeout_s,
    )

    return proc, request_q, mgr, proxy
