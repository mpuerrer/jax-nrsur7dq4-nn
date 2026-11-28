"""GPU log-likelihood server for batched bilby PE.

A single GPU server process holds the JAX :class:`JAXGravitationalWaveTransient`
and a JIT-compiled batched ``log_likelihood`` function. Worker processes (the
forkserver children of dynesty) ship parameter vectors via per-worker duplex
``multiprocessing.Pipe`` connections and read scalar log-likelihoods back on
the same connection.

The server polls all worker connections with
``multiprocessing.connection.wait()`` to implement the batch window, then runs
a single ``vmap`` call over the collected vectors.

Using ``Pipe`` (OS-pipe-backed ``Connection`` objects) instead of
``Manager``-proxy queues reduces IPC latency from ~160 ms per op to ~0.1 ms:
``Connection`` objects are picklable at any time via ``reduce_connection``
(unlike ``multiprocessing.Queue`` which requires inheritance), and their
``send``/``recv`` are direct OS read/write syscalls.

See :mod:`jax_nrsur7dq4_nn.pe.gpu_likelihood_proxy` for the worker-side proxy.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any

from jax_nrsur7dq4_nn.pe import bilby_source as _bilby_source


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
    server_conns: list,
    bundles: list[_IfoBundle],
    duration: float,
    sampling_frequency: float,
    reference_frequency: float,
    spin_remap_backend: str,
    batch_window_s: float,
    max_batch: int,
    log_path: str | None,
    start_taper_M: float | None = None,
):
    """Run inside the spawned GPU server process.

    Polls ``server_conns`` (one duplex ``Connection`` per worker slot) using
    ``multiprocessing.connection.wait()``.  Batches ready requests within
    ``batch_window_s``, runs the JIT-compiled log-likelihood, and replies on
    the same connection.
    """
    log_fh = open(log_path, "a", buffering=1) if log_path else sys.stderr

    def _log(msg):
        print(f"[gpu-server pid={os.getpid()}] {msg}", file=log_fh, flush=True)

    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import numpy as np

        from jax_nrsur7dq4_nn.pe.bilby_likelihood import JAXGravitationalWaveTransient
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
            start_taper_M=start_taper_M,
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

        from multiprocessing.connection import wait as mp_wait

        n_evals = 0
        n_batches = 0
        bs_hist = {}
        log_every = max(1, 200)
        t_loop0 = time.perf_counter()

        while True:
            # Block until at least one worker connection has a request ready.
            ready = mp_wait(server_conns, timeout=None)

            # Cap initial read at max_batch: reading more would create
            # variable-shape arrays and trigger XLA recompiles for each
            # unique batch size.
            batch_conns: list = []
            batch_vecs: list = []
            for conn in list(ready)[:max_batch]:
                try:
                    v = conn.recv()
                except EOFError:
                    _log("a worker connection closed; shutting down")
                    return
                if v is _POISON:
                    _log("received poison; shutting down")
                    return
                batch_conns.append(conn)
                batch_vecs.append(v)

            # If not yet at max_batch, try to fill within batch_window_s.
            if len(batch_conns) < max_batch:
                already = set(batch_conns)
                remaining_conns = [c for c in server_conns if c not in already]
                t_deadline = time.perf_counter() + batch_window_s
                while len(batch_conns) < max_batch and remaining_conns:
                    t_left = t_deadline - time.perf_counter()
                    if t_left <= 0:
                        break
                    more = mp_wait(remaining_conns, timeout=t_left)
                    if not more:
                        break
                    for conn in list(more)[:max_batch - len(batch_conns)]:
                        try:
                            v = conn.recv()
                        except EOFError:
                            continue
                        if v is _POISON:
                            _log("received poison; shutting down")
                            return
                        batch_conns.append(conn)
                        batch_vecs.append(v)
                        already.add(conn)
                    remaining_conns = [c for c in remaining_conns
                                       if c not in already]

            bs = len(batch_conns)
            # Pad to max_batch to keep a single JIT trace shape.
            pad = max_batch - bs
            params_arr = np.stack(
                batch_vecs + ([batch_vecs[-1]] * pad if pad else []), axis=0
            )

            try:
                log_l_total = np.array(batched_fn(jnp.asarray(params_arr)))
            except Exception as e:
                _log(f"batched_fn raised: {e!r}; replying -inf to {bs} workers")
                for conn in batch_conns:
                    conn.send(float("-inf"))
                continue

            log_l_ratio = log_l_total - noise_log_l
            for i, conn in enumerate(batch_conns):
                conn.send(float(log_l_ratio[i]))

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
    server_conns: list,
    reference_frequency: float = 20.0,
    spin_remap_backend: str = "t0",
    batch_window_s: float = 0.002,
    max_batch: int = 64,
    log_path: str | None = None,
    mp_context: multiprocessing.context.BaseContext | None = None,
    start_taper_M: float | None = None,
) -> multiprocessing.Process:
    """Spawn the GPU server process.

    Parameters
    ----------
    interferometers : bilby.gw.detector.InterferometerList
        Must already have strain data and PSD set.
    duration, sampling_frequency, reference_frequency : float
        Match the bilby ``WaveformGenerator``.
    server_conns : list of multiprocessing.Connection
        One duplex ``Pipe`` server-end per worker slot, pre-created by the
        caller.  ``Connection`` objects are picklable via ``reduce_connection``
        at any time (unlike ``Queue``), and their ``send``/``recv`` are direct
        OS syscalls with ~0.1 ms latency.
    spin_remap_backend : str
        Currently only ``"t0"`` is supported.
    batch_window_s : float
        Time the server waits after the first request to fill a batch.
    max_batch : int
        Maximum batch size; the shape that gets JIT-traced.
    log_path : str, optional
        Redirect server log to this file.  Defaults to stderr.
    mp_context : multiprocessing context, optional
        Defaults to ``"spawn"`` for a clean GPU process.
    start_taper_M : float, optional
        Start-taper length [M] of the waveform; must match the
        ``start_taper_M`` waveform argument of the bilby source. ``None``
        (default) takes ``bilby_source.DEFAULT_START_TAPER_M`` in this process,
        so the spawned server uses the same value as the sources here.

    Returns
    -------
    proc : multiprocessing.Process
        The server process. Already started.
    """
    if spin_remap_backend != "t0":
        raise ValueError(
            f"Phase-4 GPU server only supports spin_remap_backend='t0'; "
            f"got {spin_remap_backend!r}."
        )

    if mp_context is None:
        mp_context = multiprocessing.get_context("spawn")
    if start_taper_M is None:
        start_taper_M = _bilby_source.DEFAULT_START_TAPER_M

    bundles = _ifos_to_bundles(interferometers)

    proc = mp_context.Process(
        target=_server_loop,
        kwargs=dict(
            server_conns=server_conns,
            bundles=bundles,
            duration=duration,
            sampling_frequency=sampling_frequency,
            reference_frequency=reference_frequency,
            spin_remap_backend=spin_remap_backend,
            batch_window_s=batch_window_s,
            max_batch=max_batch,
            log_path=log_path,
            start_taper_M=start_taper_M,
        ),
        daemon=False,
        name="jax-nrsur7dq4-nn-gpu-server",
    )
    proc.start()
    return proc


def stop_gpu_server(proc: multiprocessing.Process, server_conns: list,
                    timeout: float = 30.0):
    """Send the poison sentinel on one connection and join the server."""
    try:
        server_conns[0].send(_POISON)
    except Exception:
        pass
    proc.join(timeout=timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
