"""Worker-side bilby Likelihood proxy for the GPU server.

Each forkserver-spawned dynesty worker holds a :class:`GPULikelihoodProxy`
that converts the current bilby ``self.parameters`` dict into the 16-vector
the JAX likelihood expects, ships it to the GPU server via the shared
``request_q``, and reads the scalar log-likelihood-ratio back from a
per-worker response queue.

Per-worker response queue isolation is critical: if two workers shared one
response queue, the server's reply to worker A could be picked up by
worker B. We avoid this by lazily creating a fresh ``mgr.Queue()`` keyed
by ``os.getpid()`` the first time each worker's proxy is invoked.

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

    m1 = float(params["mass_1"])
    m2 = float(params["mass_2"])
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
        self.ifo_start_time = float(ifo_start_time)
        self.reference_frequency = float(reference_frequency)
        self.noise_log_l_value = float(noise_log_l)
        self.timeout_s = float(timeout_s)

        # Per-worker manager + response queue, keyed by pid. Each worker
        # spawns its own lightweight Manager process on first call; the
        # resulting Queue proxy is sent to the server via ``request_q``,
        # and the server's ``.put(log_l)`` call is routed back through the
        # worker's local manager. We avoid sharing a parent-side Manager
        # because Manager objects hold weakrefs and aren't picklable.
        self._mgr = None
        self._response_q = None
        self._owner_pid = None

    def __getstate__(self):
        # Drop process-bound state when pickling so the forkserver fan-out
        # works — each worker creates its own manager + queue on first call.
        state = self.__dict__.copy()
        state["_mgr"] = None
        state["_response_q"] = None
        state["_owner_pid"] = None
        return state

    def _ensure_response_q(self):
        import multiprocessing
        pid = os.getpid()
        if self._response_q is None or self._owner_pid != pid:
            self._mgr = multiprocessing.Manager()
            self._response_q = self._mgr.Queue()
            self._owner_pid = pid

    def _params_to_vec(self) -> np.ndarray:
        return _bilby_dict_to_paramvec_t0(
            self.parameters,
            ifo_start_time=self.ifo_start_time,
            reference_frequency=self.reference_frequency,
        )

    def log_likelihood_ratio(self) -> float:
        self._ensure_response_q()
        try:
            vec = self._params_to_vec()
        except Exception:
            # Bad sample (e.g. mass_2 > mass_1 in some sloppy proposal,
            # or out-of-range spin magnitude); dynesty treats -inf as a
            # rejected point.
            return float("-inf")

        self.request_q.put((self._response_q, vec))
        try:
            log_l_ratio = self._response_q.get(timeout=self.timeout_s)
        except Exception:
            return float("-inf")
        return float(log_l_ratio)

    def log_likelihood(self) -> float:
        # bilby's GravitationalWaveTransient defines:
        #   log_likelihood = log_likelihood_ratio + noise_log_likelihood.
        # We honour that so dynesty's evidence accounting matches the CPU
        # backend exactly.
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
    log_path: str | None = None,
    timeout_s: float = 600.0,
) -> tuple[Any, Any, Any, "GPULikelihoodProxy"]:
    """Spawn the GPU server and return a ready-to-pickle bilby proxy.

    The returned ``proxy`` is a single ``GPULikelihoodProxy`` instance
    suitable for passing as ``likelihood=`` into ``bilby.run_sampler``;
    bilby's forkserver pool pickles it once per worker, and each worker
    creates its own response queue lazily on first ``log_likelihood`` call.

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

    # Build the same likelihood once locally so we can grab noise_log_l for
    # the proxy. This is the single piece of GPU-server state the worker
    # needs without going through the queue (used by noise_log_likelihood
    # and to add back into log_likelihood for bilby's accounting).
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

    ifo_start_time = float(interferometers[0].strain_data.start_time)

    proxy = GPULikelihoodProxy(
        request_q=request_q,
        ifo_start_time=ifo_start_time,
        reference_frequency=reference_frequency,
        noise_log_l=noise_log_l,
        timeout_s=timeout_s,
    )

    return proc, request_q, mgr, proxy
