"""GPU log-likelihood server for batched bilby PE.

A single GPU server process holds the JAX :class:`JAXGravitationalWaveTransient`
and a JIT-compiled batched ``log_likelihood`` function. Worker processes (the
forkserver children of dynesty) ship parameter vectors via a shared request
queue and read scalar log-likelihoods back via per-worker response queues.

The server's batching loop collects requests within a small time window or
up to ``max_batch`` and runs them as a single ``vmap`` call, exploiting the
GH200's parallel throughput across all dynesty workers simultaneously.

See :mod:`jax_nrsur7dq4_nn.gpu_likelihood_proxy` for the worker-side proxy.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any


# Sentinel sent on the request queue to terminate the server.
_POISON = None


@dataclass
class _IfoBundle:
    """Minimal per-IFO data needed to build :class:`JAXGravitationalWaveTransient`.

    All fields are plain numpy arrays / Python floats so the bundle is
    picklable across the forkserver boundary.
    """
    name: str
    d_f: Any
    psd: Any
    freqs: Any
    detector_tensor: Any
    vertex: Any
    start_time: float


def _ifos_to_bundles(interferometers) -> list[_IfoBundle]:
    """Extract picklable per-IFO data from a bilby ``InterferometerList``."""
    import numpy as np

    bundles = []
    for ifo in interferometers:
        mask = ifo.frequency_mask
        bundles.append(_IfoBundle(
            name=ifo.name,
            d_f=np.array(ifo.frequency_domain_strain[mask]),
            psd=np.array(ifo.power_spectral_density_array[mask]),
            freqs=np.array(ifo.frequency_array[mask]),
            detector_tensor=np.array(ifo.geometry.detector_tensor),
            vertex=np.array(ifo.geometry.vertex),
            start_time=float(ifo.strain_data.start_time),
        ))
    return bundles


def _server_loop(
    request_q,
    bundles: list[_IfoBundle],
    duration: float,
    sampling_frequency: float,
    reference_frequency: float,
    spin_remap_backend: str,
    batch_window_s: float,
    max_batch: int,
    log_path: str | None,
):
    """Run inside the spawned GPU server process.

    Reads ``(response_q, params_vec)`` tuples from ``request_q`` until it
    receives the poison sentinel. Batches outstanding requests within a
    ``batch_window_s`` window (or up to ``max_batch``), evaluates the
    JIT-compiled log-likelihood once per batch, and routes each scalar
    result back via the originating ``response_q``.
    """
    log_fh = open(log_path, "a", buffering=1) if log_path else sys.stderr

    def _log(msg):
        print(f"[gpu-server pid={os.getpid()}] {msg}", file=log_fh, flush=True)

    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import numpy as np

        from jax_nrsur7dq4_nn.bilby_likelihood import JAXGravitationalWaveTransient
        from jax_nrsur7dq4_nn.model import NRSur7dq4NNModelGeometric

        _log(f"jax backend = {jax.default_backend()}, "
             f"devices = {[str(d) for d in jax.devices()]}")

        ifo_data = {
            b.name: dict(
                d_f=b.d_f, psd=b.psd, freqs=b.freqs,
                detector_tensor=b.detector_tensor, vertex=b.vertex,
                start_time=b.start_time,
            )
            for b in bundles
        }

        geo = NRSur7dq4NNModelGeometric()
        likelihood = JAXGravitationalWaveTransient(
            geometric_model=geo,
            ifo_data=ifo_data,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend=spin_remap_backend,
        )
        # chunk_size=None: a fresh JIT trace per batch size we encounter.
        # The server pads each batch up to ``max_batch`` so only one trace is
        # ever materialised — same shape every call.
        batched_fn = likelihood.build_batched_log_likelihood(chunk_size=None)
        noise_log_l = float(likelihood.noise_log_l)

        # Warmup compile at max_batch. Use a synthetic param vector built from
        # arbitrary in-range numbers; only the SHAPE matters for the trace.
        warm_vec = np.zeros((max_batch, 16), dtype=np.float64)
        warm_vec[:, 0] = 1.0           # q in [1/4, 1]
        warm_vec[:, 7] = 60.0          # M_total
        warm_vec[:, 8] = 400.0         # d_L
        warm_vec[:, 9] = 0.4           # iota
        t0_warm = time.perf_counter()
        _ = np.array(batched_fn(jnp.asarray(warm_vec)))
        _log(f"warmup compile @ max_batch={max_batch} took "
             f"{time.perf_counter() - t0_warm:.2f} s")

        n_evals = 0
        n_batches = 0
        bs_hist = {}
        log_every = max(1, 200)
        t_loop0 = time.perf_counter()

        while True:
            # Block for the first request.
            first = request_q.get()
            if first is _POISON:
                _log("received poison; shutting down")
                break

            # Drain up to max_batch within batch_window_s.
            batch = [first]
            t_window = time.perf_counter() + batch_window_s
            while len(batch) < max_batch:
                remaining = t_window - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    item = request_q.get(timeout=remaining)
                except Exception:
                    break
                if item is _POISON:
                    # Defer poison until current batch returns. Re-queue it
                    # so the next iteration sees it as the "first" item.
                    request_q.put(_POISON)
                    break
                batch.append(item)

            bs = len(batch)
            # Pad to max_batch to keep a single JIT trace shape. Padded rows
            # are computed but discarded.
            if bs < max_batch:
                response_qs = [item[0] for item in batch]
                params_list = [item[1] for item in batch]
                pad_count = max_batch - bs
                params_list.extend([params_list[-1]] * pad_count)
                params_arr = np.stack(params_list, axis=0)
            else:
                response_qs = [item[0] for item in batch]
                params_arr = np.stack([item[1] for item in batch], axis=0)

            try:
                log_l_total = np.array(batched_fn(jnp.asarray(params_arr)))
            except Exception as e:
                _log(f"batched_fn raised: {e!r}; replying inf to all "
                     f"{bs} workers")
                for rq in response_qs:
                    rq.put(float("-inf"))
                continue

            log_l_ratio = log_l_total - noise_log_l
            for i in range(bs):
                response_qs[i].put(float(log_l_ratio[i]))

            n_evals += bs
            n_batches += 1
            bs_hist[bs] = bs_hist.get(bs, 0) + 1
            if n_batches % log_every == 0:
                elapsed = time.perf_counter() - t_loop0
                _log(f"n_batches={n_batches} n_evals={n_evals} "
                     f"avg_bs={n_evals/n_batches:.1f} "
                     f"throughput={n_evals/elapsed:.1f}/s "
                     f"hist={dict(sorted(bs_hist.items()))}")

        _log(f"final stats: n_batches={n_batches} n_evals={n_evals} "
             f"hist={dict(sorted(bs_hist.items()))}")

    except Exception:
        _log("FATAL in server loop:\n" + traceback.format_exc())
        raise
    finally:
        if log_fh is not sys.stderr:
            log_fh.close()


def start_gpu_server(
    interferometers,
    duration: float,
    sampling_frequency: float,
    reference_frequency: float = 20.0,
    spin_remap_backend: str = "t0",
    batch_window_s: float = 0.002,
    max_batch: int = 64,
    log_path: str | None = None,
    mp_context: multiprocessing.context.BaseContext | None = None,
) -> tuple[multiprocessing.Process, Any, Any]:
    """Spawn the GPU server process.

    The bilby pool's forkserver fan-out happens AFTER this returns: each
    worker inherits a live ``request_q`` reference. The server builds the
    JAX likelihood and JIT-compiles it once before the dynesty pool starts.

    Parameters
    ----------
    interferometers : bilby.gw.detector.InterferometerList
        Must already have strain data and PSD set.
    duration, sampling_frequency, reference_frequency : float
        Match the bilby ``WaveformGenerator``.
    spin_remap_backend : str
        Currently only ``"t0"`` is supported by Phase 4 wiring.
    batch_window_s : float
        Time the server will wait to fill a batch after the first request
        arrives. Tune in Phase 5 against ``npool``.
    max_batch : int
        Maximum batch size; this is the shape that's JIT-traced.
    log_path : str, optional
        File to redirect server stderr/info to. If None, server logs go
        to the launching process's stderr.
    mp_context : multiprocessing context, optional
        Defaults to a freshly-created ``"spawn"`` context to avoid forking
        a parent that already imported JAX/threads.

    Returns
    -------
    proc : multiprocessing.Process
        The server process. Already started.
    request_q : multiprocessing.Queue
        Workers put ``(response_q, params_vec)`` tuples here.
    mgr : multiprocessing.Manager
        The shared ``Manager`` for creating per-worker response queues.
        Pass to :func:`make_proxy_factory`.
    """
    if spin_remap_backend != "t0":
        raise ValueError(
            f"Phase-4 GPU server only supports spin_remap_backend='t0'; "
            f"got {spin_remap_backend!r}."
        )

    if mp_context is None:
        # ``spawn`` so the GPU process is fresh — no inherited JAX state, no
        # bilby imports, no threads from the parent. The parent process can
        # remain on ``forkserver`` for the dynesty pool.
        mp_context = multiprocessing.get_context("spawn")

    bundles = _ifos_to_bundles(interferometers)

    mgr = mp_context.Manager()
    request_q = mgr.Queue()

    proc = mp_context.Process(
        target=_server_loop,
        kwargs=dict(
            request_q=request_q,
            bundles=bundles,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend=spin_remap_backend,
            batch_window_s=batch_window_s,
            max_batch=max_batch,
            log_path=log_path,
        ),
        daemon=False,
        name="jax-nrsur7dq4-nn-gpu-server",
    )
    proc.start()
    return proc, request_q, mgr


def stop_gpu_server(proc: multiprocessing.Process, request_q, timeout: float = 30.0):
    """Send the poison sentinel and join the server."""
    try:
        request_q.put(_POISON)
    except Exception:
        pass
    proc.join(timeout=timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
