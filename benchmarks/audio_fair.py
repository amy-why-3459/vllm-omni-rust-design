"""Fair CPU + multi-thread GIL audio benchmark: A vs B1 vs B2 vs C (PyO3 + AVX-512/AVX2)."""
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np

WORKDIR = Path("/data/why/tmp/omni-rust-rebench")
REPO = Path("/data/why/vllm-omni")
sys.path.insert(0, str(WORKDIR))
import omni_bench_native as native_mod


def load_source():
    key = "vllm_omni.utils.audio_resample"
    spec = importlib.util.spec_from_file_location(key, REPO / "vllm_omni/utils/audio_resample.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    funcs = runpy.run_path(str(REPO / "vllm_omni/protocol/realtime/audio.py"))
    return mod.StreamingAudioResampler, funcs


def stats_us(times_ns):
    arr = np.array(times_ns, dtype=np.float64) / 1000.0
    return {
        "mean_us": round(float(arr.mean()), 3),
        "p50_us": round(float(np.percentile(arr, 50)), 3),
        "p95_us": round(float(np.percentile(arr, 95)), 3),
        "p99_us": round(float(np.percentile(arr, 99)), 3),
        "max_us": round(float(arr.max()), 3),
    }


def time_blocks(fn, blocks, warmup=50):
    for b in blocks[:warmup]:
        fn(b)
    times = []
    outputs = []
    for b in blocks[warmup:]:
        t0 = time.perf_counter_ns()
        out = fn(b)
        times.append(time.perf_counter_ns() - t0)
        outputs.append(out)
    return times, outputs


def bench_fixed_plan(resampler_cls, funcs):
    lib = ct.CDLL(str(WORKDIR / "resample_old.so"))
    old_fn = lib.process_pcm
    old_fn.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_void_p,
                       ct.c_size_t, ct.c_void_p, ct.c_size_t]
    old_fn.restype = ct.c_int
    original = funcs["resample_pcm16_mono"]

    rng = np.random.default_rng(42)
    results = {}
    warmup, steady = 50, 500
    for rate in (24000, 44100, 48000):
        n, m = rate // 50, 320
        samples = rng.integers(-32768, 32768, size=(warmup + steady, n), dtype="<i2")
        blocks = [row.tobytes() for row in samples]

        r = resampler_cls(rate, 16000)
        width = r._phase_kernels.shape[1]
        tap_index = np.arange(m) * r._down + r._half_len
        starts = (tap_index // r._up - (width - 1)).astype(np.int32)
        weights = np.ascontiguousarray(r._phase_kernels[tap_index % r._up], dtype=np.float32)
        padded = np.zeros(n + 2 * width, dtype=np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(padded, width)
        offsets = starts + width
        out_buf = ct.create_string_buffer(m * 2)

        rust_fixed = native_mod.FixedPlanResampler(
            n, starts.tolist(), weights.ravel().tolist(), width, m
        )

        def fn_a(data):
            return original(data, source_rate_hz=rate, target_rate_hz=16000)

        def fn_b1(data):
            r.reset()
            x = np.frombuffer(data, dtype="<i2").astype(np.float32) * np.float32(1 / 32768)
            s = r.process(x, final=True)
            return np.clip(np.rint(s * 32768), -32768, 32767).astype("<i2").tobytes()

        def fn_b2(data):
            padded[width:width + n] = np.frombuffer(data, dtype="<i2")
            s = np.einsum("ij,ij->i", windows[offsets], weights)
            return np.clip(np.rint(s), -32768, 32767).astype("<i2").tobytes()

        def fn_c_old(data):
            if old_fn(data, n, starts.ctypes.data, weights.ctypes.data, width, out_buf, m):
                raise ValueError("fail")
            return out_buf.raw

        def fn_c_pyo3(data):
            return rust_fixed.process(data)

        row = {}
        ref_pcm = None
        for label, fn in [
            ("A_stock", fn_a),
            ("B1_reused", fn_b1),
            ("B2_numpy_einsum", fn_b2),
            ("C_old_ctypes_scalar", fn_c_old),
            ("C_pyo3_simd", fn_c_pyo3),
        ]:
            times, outs = time_blocks(fn, blocks, warmup=warmup)
            pcm = np.frombuffer(b"".join(outs), dtype="<i2").astype(np.int32)
            if ref_pcm is None:
                ref_pcm = pcm
            err = np.abs(pcm - ref_pcm)
            s = stats_us(times)
            s["max_error_lsb"] = int(err.max())
            s["over_1_lsb"] = int((err > 1).sum())
            row[label] = s
        results[str(rate)] = row
    return results


def bench_fused_continuous(resampler_cls, funcs):
    """Real ingress chain: Base64 + (PCM16 or G.711 u-law) + continuous stream resample -> f32le."""
    convert_stock = funcs["convert_input_audio_to_pcm_f32"]
    decode_ulaw_stock = funcs["decode_g711_ulaw"]
    # Build pure-Python LUT for G.711 u-law (Python 3.13 has no audioop)
    ulaw_lut = np.empty(256, dtype="<i2")
    for i in range(256):
        v = (~i) & 0xFF
        sign = v & 0x80
        exp = (v >> 4) & 0x07
        man = v & 0x0F
        sample = ((man << 3) + 0x84) << exp
        ulaw_lut[i] = -(sample - 0x84) if sign else (sample - 0x84)

    def decode_ulaw_numpy_fallback(raw: bytes) -> bytes:
        # Exact Python 3.13 fallback in vllm_omni/protocol/realtime/audio.py#L66-L72
        data = np.frombuffer(raw, dtype=np.uint8)
        value = np.bitwise_not(data).astype(np.int16)
        sign = value & 0x80
        exponent = (value >> 4) & 0x07
        mantissa = value & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        return np.where(sign != 0, -(sample - 0x84), sample - 0x84).astype("<i2").tobytes()

    rng = np.random.default_rng(123)
    warmup, steady = 50, 500
    results = {}

    cases = [
        ("pcm16_24k_to_16k", "pcm16", 24000),
        ("pcm16_44k1_to_16k", "pcm16", 44100),
        ("g711_ulaw_8k_to_16k", "g711_ulaw", 8000),
    ]
    for name, fmt, rate in cases:
        n = rate // 50
        if fmt == "pcm16":
            raw_chunks = [rng.integers(-32768, 32768, size=n, dtype="<i2").tobytes() for _ in range(warmup + steady)]
        else:
            raw_chunks = [rng.integers(0, 256, size=n, dtype=np.uint8).tobytes() for _ in range(warmup + steady)]
        b64_chunks = [base64.b64encode(r).decode("ascii") for r in raw_chunks]

        r_py = resampler_cls(rate, 16000)
        kernels_flat = np.ascontiguousarray(r_py._phase_kernels, dtype=np.float32).ravel().tolist()
        width = r_py._phase_kernels.shape[1]
        r_rs = native_mod.FusedAudioStream(rate, 16000, int(r_py._half_len), kernels_flat, width)

        def fn_a(b64_s):
            out, _, _ = convert_stock(b64_s, fmt, sample_rate_hz=rate, target_sample_rate_hz=16000)
            return out

        def fn_b_stream(b64_s):
            raw = base64.b64decode(b64_s.strip(), validate=False)
            if fmt == "g711_ulaw":
                raw = decode_ulaw_stock(raw)
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
            y = r_py.process(x, final=False)
            return np.ascontiguousarray(y, dtype="<f4").tobytes()

        def fn_b_py313_fallback(b64_s):
            raw = base64.b64decode(b64_s.strip(), validate=False)
            raw = decode_ulaw_numpy_fallback(raw)
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
            y = r_py.process(x, final=False)
            return np.ascontiguousarray(y, dtype="<f4").tobytes()

        def fn_c_fused(b64_s):
            if fmt == "g711_ulaw":
                return r_rs.process_b64_ulaw_to_f32(b64_s)
            return r_rs.process_b64_pcm16_to_f32(b64_s)

        row = {}
        # A (stateless stock)
        t_a, _ = time_blocks(fn_a, b64_chunks, warmup=warmup)
        row["A_stock_convert"] = stats_us(t_a)

        # B (continuous stream Python)
        r_py.reset()
        t_b, outs_b = time_blocks(fn_b_stream, b64_chunks, warmup=warmup)
        row["B_python_stream"] = stats_us(t_b)
        ref_f32 = np.frombuffer(b"".join(outs_b), dtype="<f4")

        if fmt == "g711_ulaw":
            r_py.reset()
            t_b313, _ = time_blocks(fn_b_py313_fallback, b64_chunks, warmup=warmup)
            row["B_python313_no_audioop"] = stats_us(t_b313)

        # C (continuous stream Rust PyO3 + SIMD fused)
        r_rs.reset()
        t_c, outs_c = time_blocks(fn_c_fused, b64_chunks, warmup=warmup)
        got_f32 = np.frombuffer(b"".join(outs_c), dtype="<f4")
        assert got_f32.size == ref_f32.size, (got_f32.size, ref_f32.size)
        max_abs_f32 = float(np.max(np.abs(got_f32 - ref_f32)))
        s_c = stats_us(t_c)
        s_c["max_abs_diff_f32"] = round(max_abs_f32, 8)
        s_c["max_lsb_equiv_i16"] = round(max_abs_f32 * 32768.0, 4)
        row["C_rust_pyo3_simd_fused"] = s_c
        results[name] = row
    return results


def bench_multithread_gil(resampler_cls, funcs):
    """Multi-thread scaling (1/2/4/8/16 threads) to expose CPython GIL contention vs Rust py.allow_threads."""
    os.sched_setaffinity(0, set(range(0, 32)))
    rng = np.random.default_rng(999)
    n_blocks = 2000
    rate = 44100
    n = rate // 50
    b64_chunks = [
        base64.b64encode(rng.integers(-32768, 32768, size=n, dtype="<i2").tobytes()).decode("ascii")
        for _ in range(n_blocks)
    ]
    template = resampler_cls(rate, 16000)
    kernels_flat = np.ascontiguousarray(template._phase_kernels, dtype=np.float32).ravel().tolist()
    width = template._phase_kernels.shape[1]
    half_len = int(template._half_len)

    # Also build optimized precomputed-plan NumPy continuous-like kernel per thread (best possible Python)
    scaling = {}
    for threads in (1, 2, 4, 8, 16):
        # Python continuous StreamingAudioResampler per thread
        py_resamplers = [resampler_cls(rate, 16000) for _ in range(threads)]
        rs_resamplers = [
            native_mod.FusedAudioStream(rate, 16000, half_len, kernels_flat, width)
            for _ in range(threads)
        ]

        def run_py(tid):
            r = py_resamplers[tid]
            r.reset()
            for s in b64_chunks:
                raw = base64.b64decode(s.strip(), validate=False)
                x = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
                y = r.process(x, final=False)
                _ = np.ascontiguousarray(y, dtype="<f4").tobytes()

        def run_rs(tid):
            r = rs_resamplers[tid]
            r.reset()
            for s in b64_chunks:
                _ = r.process_b64_pcm16_to_f32(s)

        # Warmup
        run_py(0)
        run_rs(0)

        with ThreadPoolExecutor(max_workers=threads) as ex:
            t0 = time.perf_counter()
            list(ex.map(run_py, range(threads)))
            dt_py = time.perf_counter() - t0

        with ThreadPoolExecutor(max_workers=threads) as ex:
            t0 = time.perf_counter()
            list(ex.map(run_rs, range(threads)))
            dt_rs = time.perf_counter() - t0

        total_blocks = threads * n_blocks
        py_bps = total_blocks / dt_py
        rs_bps = total_blocks / dt_rs
        scaling[str(threads)] = {
            "python_blocks_per_s": round(py_bps, 1),
            "python_equiv_streams_50fps": round(py_bps / 50.0, 1),
            "rust_blocks_per_s": round(rs_bps, 1),
            "rust_equiv_streams_50fps": round(rs_bps / 50.0, 1),
            "rust_vs_python_speedup": round(rs_bps / py_bps, 2),
        }
    return scaling


def main():
    resampler_cls, funcs = load_source()
    os.sched_setaffinity(0, {32})
    fixed = bench_fixed_plan(resampler_cls, funcs)
    fused = bench_fused_continuous(resampler_cls, funcs)
    mt = bench_multithread_gil(resampler_cls, funcs)
    out = {
        "env": {
            "cpu": "Intel Xeon Platinum 8480C (AVX-512/AVX2/FMA)",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "rust": "1.100.1 (PyO3 0.24.2, -C target-cpu=native, opt-level=3)",
            "warmup_blocks": 50,
            "steady_blocks": 500,
        },
        "fixed_plan_20ms": fixed,
        "fused_continuous_20ms": fused,
        "multithread_gil_44k1": mt,
    }
    (WORKDIR / "audio_fair.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
