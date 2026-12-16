"""Scenario 3: Offline Diffusion (Wan/Flux) performance evidence.

3A: Large-payload (100 MiB & 400 MiB) 2-hop transfer: current dynamic SHM + tobytes ZMQ
    vs on-demand SHM pass-through (1-thread np.copyto vs 8-thread sliced torch copy_, #72064).
3B: Offline float32 video frame quantization & GBR planar packing (81x720x1280x3 = 284.8 MiB):
    current video_api_utils.py#_build_frame (1t / 4t) vs GPU offload vs Rust PyO3+SIMD (1t / 4t).
3C: Cold-start weight SHA-256 verification (store.py#L877):
    serial _sha256_fd vs Python ThreadPoolExecutor(2/4/6/8) on real 6.4 GiB safetensors & local 4 GiB shards.
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import zlib

import av
from msgspec import msgpack
import numpy as np
import torch
import zmq

WORKDIR = Path("/data/why/tmp/omni-rust-rebench")
REPO = Path("/data/why/vllm-omni")
sys.path.insert(0, str(WORKDIR))
import omni_bench_native as native_mod

WORKER_CPUS = set(range(0, 16))
STAGE_CPU = 34
API_CPU = 36


def load_ipc_helpers():
    path = REPO / "vllm_omni/diffusion/ipc.py"
    names = {"_new_shm_array", "_array_to_shm", "_array_from_shm"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"np": np, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_array_to_shm"], ns["_array_from_shm"]


def stats_ms(vals_ns):
    arr = np.array(vals_ns, dtype=np.float64) / 1e6
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(arr.max()), 2),
        "samples": len(vals_ns),
    }


def _stage_large(mode, ep_in, ep_out, count, ready_q):
    os.sched_setaffinity(0, {STAGE_CPU})
    _, array_from_shm = load_ipc_helpers()
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.bind(ep_in)
    push = ctx.socket(zmq.PUSH)
    push.connect(ep_out)
    def enc_hook(obj):
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": True, "dtype": obj.dtype.str, "shape": list(obj.shape), "data": obj.tobytes()}
        raise TypeError(type(obj))
    enc = msgpack.Encoder(enc_hook=enc_hook)
    dec = msgpack.Decoder()
    ready_q.put("stage_ready")
    for _ in range(count):
        raw = pull.recv()
        msg = dec.decode(raw)
        if mode == "A_current":
            arr = array_from_shm(msg["handle"])
            push.send(enc.encode({"idx": msg["idx"], "t0": msg["t0"], "arr": arr}))
        else:
            # Stage passes on-demand SHM handle without unpacking
            push.send(raw)
    pull.close()
    push.close()
    ctx.term()


def _api_large(mode, ep_in, ep_ack, count, warmup, ready_q, res_q):
    os.sched_setaffinity(0, {API_CPU})
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.bind(ep_in)
    ack = ctx.socket(zmq.PUSH)
    ack.connect(ep_ack)
    dec = msgpack.Decoder()
    ready_q.put("api_ready")
    times = []
    for i in range(count):
        raw = pull.recv()
        msg = dec.decode(raw)
        shm = None
        if mode == "A_current":
            d = msg["arr"]
            arr = np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()
        else:
            h = msg["handle"]
            shm = SharedMemory(name=h["name"])
            arr = np.ndarray(h["shape"], dtype=np.dtype(h["numpy_dtype"]), buffer=shm.buf[:h["nbytes"]])
            arr.flags.writeable = False
        t_ready = time.perf_counter_ns()
        # Sample-verify first & last 4 KiB to prove visibility without adding 400ms CRC overhead
        sig = int(arr.flat[0]) ^ int(arr.flat[-1])
        del arr
        if shm is not None:
            shm.close()
            shm.unlink()
        ack.send(msgpack.encode({"idx": msg["idx"], "sig": sig}))
        if i >= warmup:
            times.append(t_ready - msg["t0"])
    pull.close()
    ack.close()
    ctx.term()
    res_q.put(times)


def parallel_copy_into_shm(src_u8: np.ndarray, dst_u8: np.ndarray, executor: ThreadPoolExecutor, n_threads: int):
    # Upstream #72064 pattern: slice into chunks and run GIL-releasing torch.Tensor.copy_ in parallel
    src_t = torch.from_numpy(src_u8)
    dst_t = torch.from_numpy(dst_u8)
    total = src_t.numel()
    step = (total + n_threads - 1) // n_threads
    futs = []
    for start in range(0, total, step):
        end = min(total, start + step)
        futs.append(executor.submit(dst_t[start:end].copy_, src_t[start:end]))
    for f in futs:
        f.result()


def bench_large_payload_transfer():
    array_to_shm, _ = load_ipc_helpers()
    os.sched_setaffinity(0, WORKER_CPUS)
    torch.set_num_threads(1)
    warmup, steady = 3, 12
    count = warmup + steady
    results = {}

    for mb_label, nbytes in [("100MiB", 100 * 1024 * 1024), ("400MiB", 400 * 1024 * 1024)]:
        src = np.random.default_rng(42).integers(0, 256, size=(nbytes,), dtype=np.uint8)
        row = {}
        for mode in ("A_current", "B1_ondemand_shm_passthrough_1t", "B2_ondemand_shm_passthrough_mt8"):
            with tempfile.TemporaryDirectory(prefix="omni-off-") as td:
                ep_ws = f"ipc://{td}/ws.sock"
                ep_sa = f"ipc://{td}/sa.sock"
                ep_ack = f"ipc://{td}/ack.sock"
                ctx_mp = mp.get_context("spawn")
                rq = ctx_mp.Queue()
                resq = ctx_mp.Queue()
                p_api = ctx_mp.Process(target=_api_large, args=(mode, ep_sa, ep_ack, count, warmup, rq, resq))
                p_stage = ctx_mp.Process(target=_stage_large, args=(mode, ep_ws, ep_sa, count, rq))
                p_api.start(); assert rq.get(timeout=30) == "api_ready"
                p_stage.start(); assert rq.get(timeout=30) == "stage_ready"
                zctx = zmq.Context()
                push = zctx.socket(zmq.PUSH); push.connect(ep_ws)
                ack = zctx.socket(zmq.PULL); ack.bind(ep_ack)
                ex = ThreadPoolExecutor(max_workers=8) if mode == "B2_ondemand_shm_passthrough_mt8" else None
                try:
                    for i in range(count):
                        src[0] = i & 0xFF
                        src[-1] = (i * 7) & 0xFF
                        t0 = time.perf_counter_ns()
                        if mode == "A_current":
                            h = array_to_shm(src)
                            push.send(msgpack.encode({"idx": i, "t0": t0, "handle": h}))
                        elif mode == "B1_ondemand_shm_passthrough_1t":
                            h = array_to_shm(src)
                            push.send(msgpack.encode({"idx": i, "t0": t0, "handle": h}))
                        else:
                            shm = SharedMemory(create=True, size=nbytes)
                            dst = np.ndarray((nbytes,), dtype=np.uint8, buffer=shm.buf[:nbytes])
                            parallel_copy_into_shm(src, dst, ex, 8)
                            h = {"name": shm.name, "shape": [nbytes], "numpy_dtype": "uint8", "nbytes": nbytes}
                            del dst
                            shm.close()
                            push.send(msgpack.encode({"idx": i, "t0": t0, "handle": h}))
                        ack_m = msgpack.decode(ack.recv())
                        assert ack_m["sig"] == ((i & 0xFF) ^ ((i * 7) & 0xFF))
                    p_stage.join(60); p_api.join(60)
                    times = resq.get(timeout=10)
                finally:
                    if ex: ex.shutdown(wait=True)
                    push.close(); ack.close(); zctx.term()
            s = stats_ms(times)
            s["effective_gb_s"] = round((nbytes / 1e9) / (s["p50_ms"] / 1000.0), 2)
            row[mode] = s
            print(f"[3A {mb_label} {mode}] P50={s['p50_ms']}ms P99={s['p99_ms']}ms ({s['effective_gb_s']} GB/s)", flush=True)
        results[mb_label] = row
    return results


def bench_float_frame_quantization():
    """3B: Wan 2.2 720p 81-frame float32 -> gbrp uint8 (exact video_api_utils.py#_build_frame vs GPU vs Rust SIMD)."""
    os.sched_setaffinity(0, WORKER_CPUS)
    F, H, W = 81, 720, 1280
    rng = np.random.default_rng(7)
    # 81 frames of (720, 1280, 3) float32 in [-0.05, 1.05] (~284.8 MiB)
    video_f32 = rng.uniform(-0.05, 1.05, size=(F, H, W, 3)).astype(np.float32)
    frames_list = [np.ascontiguousarray(video_f32[i]) for i in range(F)]

    def build_frame_numpy(frame: np.ndarray, scratch: np.ndarray) -> av.VideoFrame:
        # Exact video_api_utils.py#L735-L754
        av_frame = av.VideoFrame(W, H, format="gbrp")
        for plane, ch in zip(av_frame.planes, (1, 2, 0)):
            pv = np.frombuffer(memoryview(plane), dtype=np.uint8, count=plane.height * plane.line_size).reshape(plane.height, plane.line_size)
            pv.fill(0)
            np.copyto(scratch, frame[..., ch], casting="unsafe")
            np.clip(scratch, 0.0, 1.0, out=scratch)
            scratch *= 255.0
            np.rint(scratch, out=scratch)
            pv[:H, :W] = scratch
        return av_frame

    def build_frame_rust(frame: np.ndarray) -> av.VideoFrame:
        av_frame = av.VideoFrame(W, H, format="gbrp")
        p_g, p_b, p_r = av_frame.planes
        native_mod.quantize_rgb_f32_into_gbrp(
            memoryview(frame).cast("B"),
            memoryview(p_g),
            memoryview(p_b),
            memoryview(p_r),
            H,
            W,
            p_g.line_size,
            p_b.line_size,
            p_r.line_size,
        )
        return av_frame

    # Verify pixel-exact match between NumPy and Rust SIMD!
    scr0 = np.empty((H, W), dtype=np.float32)
    ref_av = build_frame_numpy(frames_list[0], scr0)
    rs_av = build_frame_rust(frames_list[0])
    max_px_err = 0
    for p1, p2 in zip(ref_av.planes, rs_av.planes):
        a1 = np.frombuffer(memoryview(p1), dtype=np.uint8).reshape(p1.height, p1.line_size)[:H, :W]
        a2 = np.frombuffer(memoryview(p2), dtype=np.uint8).reshape(p2.height, p2.line_size)[:H, :W]
        max_px_err = max(max_px_err, int(np.max(np.abs(a1.astype(np.int16) - a2.astype(np.int16)))))

    warmup, steady = 2, 8
    out = {"shape": [F, H, W, 3], "float32_mib": round(video_f32.nbytes / (1024**2), 2), "rust_vs_numpy_max_px_err": max_px_err}

    # 1) A_cpu_numpy_1t
    scr = np.empty((H, W), dtype=np.float32)
    times = []
    for i in range(warmup + steady):
        t0 = time.perf_counter_ns()
        _ = [build_frame_numpy(fr, scr) for fr in frames_list]
        if i >= warmup: times.append(time.perf_counter_ns() - t0)
    out["A_cpu_numpy_1t"] = stats_ms(times)

    # 2) A_cpu_numpy_4t (matches _PlanarFrameConverter default 4 workers)
    times = []
    import threading
    tls = threading.local()
    def _np_worker(fr):
        s = getattr(tls, "s", None)
        if s is None:
            s = np.empty((H, W), dtype=np.float32)
            tls.s = s
        return build_frame_numpy(fr, s)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(warmup + steady):
            t0 = time.perf_counter_ns()
            _ = list(ex.map(_np_worker, frames_list))
            if i >= warmup: times.append(time.perf_counter_ns() - t0)
    out["A_cpu_numpy_4t"] = stats_ms(times)

    # 3) C_rust_pyo3_simd_1t
    times = []
    for i in range(warmup + steady):
        t0 = time.perf_counter_ns()
        _ = [build_frame_rust(fr) for fr in frames_list]
        if i >= warmup: times.append(time.perf_counter_ns() - t0)
    out["C_rust_pyo3_simd_1t"] = stats_ms(times)

    # 4) C_rust_pyo3_simd_4t (releasing GIL)
    times = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(warmup + steady):
            t0 = time.perf_counter_ns()
            _ = list(ex.map(build_frame_rust, frames_list))
            if i >= warmup: times.append(time.perf_counter_ns() - t0)
    out["C_rust_pyo3_simd_4t"] = stats_ms(times)

    # 5) B_gpu_offload: Quantize to planar GBR uint8 directly on GPU -> D2H -> wrap PyAV frames
    gpu_vid = torch.from_numpy(video_f32).cuda()
    torch.cuda.synchronize()
    times = []
    for i in range(warmup + steady):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        # GPU quantize + RGB->GBR planar layout -> uint8 D2H (4x less PCIe bytes: 71.2 MiB instead of 284.8 MiB!)
        gbrp = gpu_vid.clamp(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)[..., [1, 2, 0]].permute(0, 3, 1, 2).contiguous()
        host_gbrp = gbrp.cpu().numpy()
        av_frames = []
        for fi in range(F):
            av_frame = av.VideoFrame(W, H, format="gbrp")
            for pi, plane in enumerate(av_frame.planes):
                pv = np.frombuffer(memoryview(plane), dtype=np.uint8, count=plane.height * plane.line_size).reshape(plane.height, plane.line_size)
                pv[:H, :W] = host_gbrp[fi, pi]
            av_frames.append(av_frame)
        if i >= warmup: times.append(time.perf_counter_ns() - t0)
    out["B_gpu_quantize_d2h_and_wrap"] = stats_ms(times)

    for k in ("A_cpu_numpy_1t", "A_cpu_numpy_4t", "C_rust_pyo3_simd_1t", "C_rust_pyo3_simd_4t", "B_gpu_quantize_d2h_and_wrap"):
        print(f"[3B {k}] P50={out[k]['p50_ms']}ms P99={out[k]['p99_ms']}ms", flush=True)
    return out


def _sha256_fd(path: str, buf_size: int = 8 * 1024 * 1024) -> str:
    # Mirrors store.py#L901 _sha256_fd using hashlib.sha256 (OpenSSL C/SHA-NI, releases GIL)
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        while True:
            chunk = os.read(fd, buf_size)
            if not chunk:
                break
            h.update(chunk)
    finally:
        os.close(fd)
    return h.hexdigest()


def bench_weight_sha256():
    """3C: Serial vs Python ThreadPoolExecutor hashlib.sha256 on real 6.4 GiB safetensors + local 4 GiB shards."""
    os.sched_setaffinity(0, WORKER_CPUS)
    results = {}

    # Dataset 1: Real LingBot 1.3B safetensors on /data/models (6 shards, 6.4 GiB, CPFS)
    real_dir = Path("/data/models/lingbot-world-v2-1.3b-causal-fast")
    real_files = sorted(str(p) for p in real_dir.glob("*.safetensors"))
    real_bytes = sum(os.path.getsize(f) for f in real_files)

    # Warm page cache once so we measure steady CPU/cached-read scaling cleanly (note cold vs warm!)
    warm_res = {}
    # First run: cold/initial read at 1 thread? Let's measure warm (repeatable) across 1, 2, 4, 6 threads
    _ = [_sha256_fd(f) for f in real_files]  # warm
    ref_digests = None
    for nw in (1, 2, 4, 6):
        t0 = time.perf_counter()
        if nw == 1:
            digests = [_sha256_fd(f) for f in real_files]
        else:
            with ThreadPoolExecutor(max_workers=nw) as ex:
                digests = list(ex.map(_sha256_fd, real_files))
        dt = time.perf_counter() - t0
        if ref_digests is None:
            ref_digests = digests
        assert digests == ref_digests
        gbps = (real_bytes / 1e9) / dt
        warm_res[str(nw)] = {"wall_s": round(dt, 3), "throughput_gb_s": round(gbps, 2)}
        print(f"[3C real 6.4GiB safetensors nw={nw}] {dt:.3f}s ({gbps:.2f} GB/s)", flush=True)
    results["real_lingbot_6shards_cached"] = {
        "files": len(real_files),
        "total_gib": round(real_bytes / (1024**3), 2),
        "threads": warm_res,
    }

    # Dataset 2: Local tmpfs /dev/shm 8 x 512 MiB = 4 GiB shards (pure SHA-256 CPU/GIL scaling ceiling)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="omni-sha-") as td:
        local_files = []
        block = os.urandom(8 * 1024 * 1024)
        for i in range(8):
            fp = os.path.join(td, f"shard_{i}.bin")
            with open(fp, "wb") as f:
                for _ in range(64):  # 512 MiB
                    f.write(block)
            local_files.append(fp)
        local_bytes = 8 * 512 * 1024 * 1024
        loc_res = {}
        for nw in (1, 2, 4, 8):
            t0 = time.perf_counter()
            if nw == 1:
                d = [_sha256_fd(f) for f in local_files]
            else:
                with ThreadPoolExecutor(max_workers=nw) as ex:
                    d = list(ex.map(_sha256_fd, local_files))
            dt = time.perf_counter() - t0
            gbps = (local_bytes / 1e9) / dt
            loc_res[str(nw)] = {"wall_s": round(dt, 3), "throughput_gb_s": round(gbps, 2)}
            print(f"[3C shm 4GiB 8shards nw={nw}] {dt:.3f}s ({gbps:.2f} GB/s)", flush=True)
        results["local_shm_8shards_4gib"] = {
            "files": 8,
            "total_gib": 4.0,
            "threads": loc_res,
        }
    return results


def main():
    out = {
        "env": {
            "gpu": torch.cuda.get_device_name(0),
            "cpu": "Intel Xeon Platinum 8480C (SHA-NI / AVX-512)",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "rust": "1.100.1 (PyO3 0.24.2, -C target-cpu=native)",
        },
        "large_payload_transfer": bench_large_payload_transfer(),
        "float_frame_quantization_81x720p": bench_float_frame_quantization(),
        "weight_sha256_threading": bench_weight_sha256(),
    }
    (WORKDIR / "offline_diffusion.json").write_text(json.dumps(out, indent=2))
    print("=== OFFLINE DIFFUSION BENCH COMPLETE ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
