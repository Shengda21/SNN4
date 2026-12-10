"""Full-history L1 reference by chronological divide-and-conquer FFT convolution."""

import importlib.util
from pathlib import Path
import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from numba import njit

_spec = importlib.util.spec_from_file_location(
    "_ecg_reference_baselines", Path(__file__).resolve().parent / "baselines.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


@njit(cache=False)
def _leaf(x, k, memory, pre, post, spikes, left, right, q, eta, threshold):
    for n in range(left, right):
        for d in range(x.shape[1]):
            history = memory[n, d]
            for j in range(left, n):
                history += k[n - j] * post[j, d]
            v = eta * x[n, d] + q * history
            decision = v >= threshold
            pre[n, d] = v
            spikes[n, d] = decision
            post[n, d] = v - threshold * decision


def full_history(currents, alpha, h, leak, threshold=1.0, block_size=64):
    """Return pre/post/spikes of the existing R=0 discrete hybrid model.

    Setup includes kernel construction, cached kernel FFTs and Numba warmup.
    Loop timing covers chronological block solving and all convolution updates.
    Post output is also computational history and is counted in numeric state.
    """
    start = time.perf_counter()
    if int(block_size) != block_size or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    block_size = int(block_size)
    x, q, eta, _ = _base._prepare(currents, alpha, h, leak, threshold, None)
    x = np.ascontiguousarray(x)
    T, D = x.shape
    k = np.zeros(max(T, 1), dtype=float)
    if T > 1:
        k[1:] = _base.discrete_kernel(np.arange(1, T), alpha)
    memory = np.zeros_like(x)
    pre = np.zeros_like(x)
    post = np.zeros_like(x)
    spikes = np.zeros(x.shape, dtype=bool)
    widths = set()

    def collect(width):
        if width <= block_size:
            return
        widths.add(width)
        left = width // 2
        collect(left)
        collect(width - left)

    collect(T)
    kernel_fft = {}
    for width in sorted(widths):
        size = next_fast_len(width + width // 2 - 1)
        kernel_fft[width] = (size, rfft(k[:width], n=size, workers=1))
    # Compile before timing.
    warm = np.zeros((1, D), dtype=float)
    warm_spike = np.zeros((1, D), dtype=bool)
    _leaf(warm, k, warm, warm, warm, warm_spike, 0, 0, q, eta, float(threshold))
    del warm, warm_spike
    setup = time.perf_counter() - start
    start = time.perf_counter()
    peak_fft_arrays = 0
    convolution_updates = 0

    def solve(left, right):
        nonlocal peak_fft_arrays, convolution_updates
        width = right - left
        if width <= block_size:
            _leaf(x, k, memory, pre, post, spikes, left, right, q, eta, float(threshold))
            return
        middle = left + width // 2
        solve(left, middle)
        size, ktransform = kernel_fft[width]
        transformed = rfft(post[left:middle], n=size, axis=0, workers=1)
        transformed *= ktransform[:, None]
        convolution = irfft(transformed, n=size, axis=0, workers=1)
        peak_fft_arrays = max(peak_fft_arrays, transformed.nbytes + convolution.nbytes)
        memory[middle:right] += convolution[middle - left : width]
        convolution_updates += 1
        # No transform or convolution buffers remain live across recursion.
        del transformed, convolution
        solve(middle, right)

    solve(0, T)
    elapsed = time.perf_counter() - start
    state = memory.nbytes + post.nbytes
    params = k.nbytes + sum(value[1].nbytes for value in kernel_fft.values())
    return dict(
        pre=pre,
        voltage=pre,
        post=post,
        spikes=spikes,
        elapsed=elapsed,
        setup_elapsed=setup,
        statebytes=state,
        algorithm_state_bytes=state,
        kernel_parameter_bytes=params,
        peak_explicit_numeric_workspace_bytes=state + params + peak_fft_arrays,
        retained_result_bytes=pre.nbytes + post.nbytes + spikes.nbytes,
        input_bytes=x.nbytes,
        method="full_history_cdq_fft",
        block_size=block_size,
        kernel_fft_cache_entries=len(kernel_fft),
        convolution_updates=convolution_updates,
        memory_note="Numeric state counts future-memory accumulators and post history. Post also appears "
        "among retained outputs; these categories overlap. Kernel/FFT cache is separate. "
        "Peak explicit workspace adds transform and convolution arrays; native FFT buffers "
        "and Python overhead are not process-memory estimates.",
        precision_note="All discrete history weights included. Float64 FFT and direct accumulation "
        "have different rounding; this is not directed-rounding interval arithmetic.",
    )
