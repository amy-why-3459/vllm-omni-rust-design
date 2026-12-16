"""One timed 10-second input stream per rate and implementation. CPU only."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np


def source_functions():
    # Import only NumPy audio code, without the package's accelerator setup.
    key = "vllm_omni.utils.audio_resample"
    spec = importlib.util.spec_from_file_location(key, "vllm_omni/utils/audio_resample.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    funcs = runpy.run_path("vllm_omni/protocol/realtime/audio.py")
    return module.StreamingAudioResampler, funcs["resample_pcm16_mono"]


def candidate_functions(rate, resampler, original, native):
    n, m = rate // 50, 320
    r = resampler(rate, 16000)
    width = r._phase_kernels.shape[1]
    tap_index = np.arange(m) * r._down + r._half_len
    starts = (tap_index // r._up - (width - 1)).astype(np.int32)
    weights = np.ascontiguousarray(r._phase_kernels[tap_index % r._up], dtype=np.float32)
    padded = np.zeros(n + 2 * width, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    offsets = starts + width
    out = ct.create_string_buffer(m * 2)

    def stock(data):
        return original(data, source_rate_hz=rate, target_rate_hz=16000)

    def cached(data):
        r.reset()
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) * np.float32(1 / 32768)
        samples = r.process(x, final=True)
        return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()

    def planned_numpy(data):
        padded[width:width + n] = np.frombuffer(data, dtype="<i2")
        samples = np.einsum("ij,ij->i", windows[offsets], weights)
        return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()

    def planned_rust(data):
        if len(data) != n * 2 or native(data, n, starts.ctypes.data, weights.ctypes.data, width, out, m):
            raise ValueError("invalid buffer")
        return out.raw

    return {"A": stock, "B1": cached, "B2": planned_numpy, "C": planned_rust}


def main():
    resampler, original = source_functions()
    lib = ct.CDLL(str(Path(sys.argv[1]).resolve()))
    native = lib.process_pcm
    native.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_void_p,
                       ct.c_size_t, ct.c_void_p, ct.c_size_t]
    native.restype = ct.c_int
    result = {}
    rng = np.random.default_rng(42)
    for rate in (24000, 44100, 48000):
        samples = rng.integers(-32768, 32768, size=(500, rate // 50), dtype="<i2")
        blocks = [row.tobytes() for row in samples]
        row = result[str(rate)] = {}
        for label, fn in candidate_functions(rate, resampler, original, native).items():
            begin = time.perf_counter_ns()
            outputs = [fn(data) for data in blocks]
            ns = time.perf_counter_ns() - begin
            pcm = np.frombuffer(b"".join(outputs), dtype="<i2").astype(np.int32)
            assert pcm.size == 160000
            if label == "A":
                ref = pcm
            errors = np.abs(pcm - ref)
            row[label] = {"elapsed_ns": ns, "us_per_block": ns / 500000,
                          "max_error_lsb": int(errors.max()), "over_1_lsb": int((errors > 1).sum())}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
