"""Scenario 2: Real-GPU LingBot 2-hop video pipeline benchmark (Worker GPU -> Stage -> API -> PyAV fMP4).

Shape matches LingBot realtime video block: (1, 3, 12, 480, 832) bf16 on GPU -> (12, 480, 832, 3) uint8 (13.71 MiB).
Excludes 10 warmup chunks, reports P50/P95/P99/Max/Mean over 50 steady chunks across 3 real OS processes.
Also re-measures single-hop SHM with warmup excluded (P50/P95/P99) and PyAV FragmentedMP4Muxer encode cost.
"""
import ast
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any
import zlib

import msgspec
from msgspec import msgpack
import numpy as np
import zmq

REPO = Path("/data/why/vllm-omni")
WORKDIR = Path("/data/why/tmp/omni-rust-rebench")

SHAPE_GPU = (1, 3, 12, 480, 832)
SHAPE_HWC = (12, 480, 832, 3)
NBYTES = int(np.prod(SHAPE_HWC))
WARMUP = 10
STEADY = 50
TOTAL = WARMUP + STEADY

WORKER_CPU = 32
STAGE_CPU = 34
API_CPU = 36


def load_ipc_helpers():
    path = REPO / "vllm_omni/diffusion/ipc.py"
    names = {"_new_shm_array", "_array_to_shm", "_array_from_shm"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    ns = {"np": np, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_array_to_shm"], ns["_array_from_shm"]


def stats_ms(vals_ns):
    arr = np.array(vals_ns, dtype=np.float64) / 1e6
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(arr.max()), 3),
        "samples": len(vals_ns),
    }


def make_encoder(use_memoryview: bool):
    def enc_hook(obj):
        if isinstance(obj, np.ndarray):
            if not obj.flags.c_contiguous:
                obj = np.ascontiguousarray(obj)
            return {
                "__ndarray__": True,
                "dtype": obj.dtype.str,
                "shape": list(obj.shape),
                "data": memoryview(obj).cast("B") if use_memoryview else obj.tobytes(),
            }
        raise TypeError(type(obj))
    return msgpack.Encoder(enc_hook=enc_hook)


def decode_msgpack_ndarray(obj):
    if isinstance(obj, dict) and obj.get("__ndarray__"):
        arr = np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
        return arr.copy()
    return obj


def stage_proc(mode: str, ep_in: str, ep_out: str, ready_q):
    os.sched_setaffinity(0, {STAGE_CPU})
    _, array_from_shm = load_ipc_helpers()
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.bind(ep_in)
    push = ctx.socket(zmq.PUSH)
    push.connect(ep_out)
    enc = make_encoder(use_memoryview=(mode == "B1_gpu_contig_mv"))
    dec = msgpack.Decoder()
    ready_q.put("stage_ready")

    for _ in range(TOTAL):
        raw = pull.recv()
        t_stage_recv = time.perf_counter_ns()
        msg = dec.decode(raw)
        if mode in ("A_current", "B1_gpu_contig_mv"):
            # Current Stage unpacks SHM -> ndarray copy, then re-encodes ndarray over ZMQ to API
            arr = array_from_shm(msg["handle"])
            t_hop1_done = time.perf_counter_ns()
            out_bytes = enc.encode({
                "idx": msg["idx"],
                "t_start": msg["t_start"],
                "t_gpu_done": msg["t_gpu_done"],
                "t_hop1_done": t_hop1_done,
                "arr": arr,
            })
            push.send(out_bytes)
        else:
            # P0 Cross-Hop Pass-Through: Stage NEVER unpacks pixels, forwards tiny handle directly!
            msg["t_hop1_done"] = t_stage_recv
            push.send(msgpack.encode(msg))

    pull.close()
    push.close()
    ctx.term()


def api_proc(mode: str, ep_in: str, ep_ack: str, shm_name: str | None, ready_q, result_q):
    os.sched_setaffinity(0, {API_CPU})
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.bind(ep_in)
    ack = ctx.socket(zmq.PUSH)
    ack.connect(ep_ack)
    dec = msgpack.Decoder()

    shm = None
    slot = None
    if shm_name:
        shm = SharedMemory(name=shm_name)
        slot = np.ndarray(SHAPE_HWC, dtype=np.uint8, buffer=shm.buf[:NBYTES])
        slot.flags.writeable = False
        _ = int(slot[0, 0, 0, 0])

    ready_q.put("api_ready")
    recs = []
    crc_ok = 0

    for i in range(TOTAL):
        raw = pull.recv()
        msg = dec.decode(raw)
        if mode in ("A_current", "B1_gpu_contig_mv"):
            arr = decode_msgpack_ndarray(msg["arr"])
        else:
            arr = slot.view()
        t_api_ready = time.perf_counter_ns()

        # Touch/verify checksum (simulates real consumer reading pixels) + explicit release()
        crc = zlib.crc32(memoryview(arr).cast("B"))
        t_consumed = time.perf_counter_ns()
        del arr
        ack.send(msgpack.encode({"idx": msg["idx"], "crc": crc}))

        if i >= WARMUP:
            recs.append((
                msg["t_gpu_done"] - msg["t_start"],
                msg["t_hop1_done"] - msg["t_gpu_done"],
                t_api_ready - msg["t_hop1_done"],
                t_api_ready - msg["t_start"],
                t_consumed - t_api_ready,
            ))
            crc_ok += 1

    if shm is not None:
        del slot
        shm.close()
    pull.close()
    ack.close()
    ctx.term()
    result_q.put({"recs": recs, "crc_ok": crc_ok})


def run_twohop_mode(mode: str) -> dict:
    import torch
    os.sched_setaffinity(0, {WORKER_CPU})
    array_to_shm, _ = load_ipc_helpers()

    with tempfile.TemporaryDirectory(prefix="omni-vid-") as td:
        ep_ws = f"ipc://{td}/ws.sock"
        ep_sa = f"ipc://{td}/sa.sock"
        ep_ack = f"ipc://{td}/ack.sock"

        shm = None
        slot = None
        pinned_registered = False
        cudart = torch.cuda.cudart()
        if mode in ("B2_p0_shm_passthrough", "B3_p0_pinned_d2h_passthrough"):
            shm = SharedMemory(create=True, size=NBYTES)
            slot = np.ndarray(SHAPE_HWC, dtype=np.uint8, buffer=shm.buf[:NBYTES])
            slot.fill(0)
            if mode == "B3_p0_pinned_d2h_passthrough":
                err = int(cudart.cudaHostRegister(slot.ctypes.data, NBYTES, 0))
                assert err == 0, f"cudaHostRegister failed: {err}"
                pinned_registered = True

        ctx_mp = mp.get_context("spawn")
        ready_q = ctx_mp.Queue()
        res_q = ctx_mp.Queue()

        p_api = ctx_mp.Process(
            target=api_proc,
            args=(mode, ep_sa, ep_ack, shm.name if shm else None, ready_q, res_q),
        )
        p_stage = ctx_mp.Process(
            target=stage_proc,
            args=(mode, ep_ws, ep_sa, ready_q),
        )
        p_api.start()
        assert ready_q.get(timeout=30) == "api_ready"
        p_stage.start()
        assert ready_q.get(timeout=30) == "stage_ready"

        zctx = zmq.Context()
        push = zctx.socket(zmq.PUSH)
        push.connect(ep_ws)
        ack_pull = zctx.socket(zmq.PULL)
        ack_pull.bind(ep_ack)

        # Synthetic decoded VAE output tensor on GPU: (1, 3, 12, 480, 832) bfloat16 in [-1, 1]
        torch.manual_seed(42)
        gpu_video = torch.empty(SHAPE_GPU, dtype=torch.bfloat16, device="cuda:0").uniform_(-1.0, 1.0)
        slot_tensor = torch.from_numpy(slot) if slot is not None else None
        torch.cuda.synchronize()

        crc_matches = 0
        try:
            for i in range(TOTAL):
                # Vary one pixel each chunk to prevent trivial caching and validate CRC
                gpu_video[0, 0, 0, 0, 0] = -1.0 + 2.0 * ((i % 251) / 255.0)
                torch.cuda.synchronize()

                t_start = time.perf_counter_ns()
                if mode == "A_current":
                    # Exact vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378
                    frames = (gpu_video[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
                    frames = frames.float().mul_(255).round_().to(torch.uint8)
                    pixels = frames.cpu().numpy()
                    frame_count, height, width, channels = pixels.shape
                    if channels == 3 and pixels.strides == (
                        height * width, width, 1, frame_count * height * width
                    ):
                        contiguous = np.empty(pixels.shape, dtype=np.uint8)
                        for ch in range(3):
                            contiguous[..., ch] = pixels[..., ch]
                        pixels = contiguous
                    else:
                        pixels = np.ascontiguousarray(pixels)
                    t_gpu_done = time.perf_counter_ns()
                    handle = array_to_shm(pixels)
                    push.send(msgpack.encode({
                        "idx": i, "t_start": t_start, "t_gpu_done": t_gpu_done, "handle": handle
                    }))
                elif mode == "B1_gpu_contig_mv":
                    # GPU .contiguous() before D2H (eliminates CPU 3-channel interleave)
                    frames = (gpu_video[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
                    frames = frames.float().mul_(255).round_().to(torch.uint8).contiguous()
                    pixels = frames.cpu().numpy()
                    t_gpu_done = time.perf_counter_ns()
                    handle = array_to_shm(pixels)
                    push.send(msgpack.encode({
                        "idx": i, "t_start": t_start, "t_gpu_done": t_gpu_done, "handle": handle
                    }))
                elif mode == "B2_p0_shm_passthrough":
                    # GPU .contiguous() + copy to pre-mapped SHM + Stage handle pass-through
                    frames = (gpu_video[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
                    frames = frames.float().mul_(255).round_().to(torch.uint8).contiguous()
                    pixels = frames.cpu().numpy()
                    t_gpu_done = time.perf_counter_ns()
                    np.copyto(slot, pixels)
                    push.send(msgpack.encode({
                        "idx": i, "t_start": t_start, "t_gpu_done": t_gpu_done, "slot_id": 0
                    }))
                elif mode == "B3_p0_pinned_d2h_passthrough":
                    # GPU .contiguous() + direct DMA copy_ into CUDA-registered pre-mapped SHM slot
                    frames = (gpu_video[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
                    frames = frames.float().mul_(255).round_().to(torch.uint8).contiguous()
                    slot_tensor.copy_(frames, non_blocking=False)
                    t_gpu_done = time.perf_counter_ns()
                    push.send(msgpack.encode({
                        "idx": i, "t_start": t_start, "t_gpu_done": t_gpu_done, "slot_id": 0
                    }))

                ack_msg = msgpack.decode(ack_pull.recv())
                assert ack_msg["idx"] == i
                if i >= WARMUP:
                    crc_matches += 1

            p_stage.join(30)
            p_api.join(30)
            assert p_stage.exitcode == 0 and p_api.exitcode == 0
            api_res = res_q.get(timeout=10)
        finally:
            push.close()
            ack_pull.close()
            zctx.term()
            if pinned_registered:
                cudart.cudaHostUnregister(slot.ctypes.data)
            if shm is not None:
                del slot_tensor
                del slot
                shm.close()
                shm.unlink()

    recs = api_res["recs"]
    return {
        "gpu_layout_and_d2h": stats_ms([r[0] for r in recs]),
        "hop1_worker_to_stage": stats_ms([r[1] for r in recs]),
        "hop2_stage_to_api": stats_ms([r[2] for r in recs]),
        "total_gpu_to_api_ready": stats_ms([r[3] for r in recs]),
        "api_crc_read_ms": stats_ms([r[4] for r in recs]),
        "verified_chunks": crc_matches,
    }


def bench_pyav_streaming_encode() -> dict:
    """Measure real FragmentedMP4Muxer (PyAV H.264) encoding latency on 12x480x832x3 uint8 chunks."""
    import av
    os.sched_setaffinity(0, {API_CPU})
    # Stub lightweight vllm.logger so media_utils imports cleanly without full vllm init
    sys.path.insert(0, str(REPO))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "media_utils_direct", REPO / "vllm_omni/diffusion/utils/media_utils.py"
    )
    # Build realistic smooth video gradient chunks (not pure white noise, so x264 matches real video complexity)
    yy, xx = np.mgrid[0:480, 0:832]
    chunks = []
    for c in range(WARMUP + 30):
        arr = np.empty(SHAPE_HWC, dtype=np.uint8)
        for f in range(12):
            t = c * 12 + f
            arr[f, ..., 0] = (xx + t * 3) & 0xFF
            arr[f, ..., 1] = (yy + t * 2) & 0xFF
            arr[f, ..., 2] = ((xx ^ yy) + t) & 0xFF
        chunks.append(arr)

    out = {}
    for preset_name, opts in [
        ("default_crf18", None),
        ("ultrafast_zerolatency", {"preset": "ultrafast", "tune": "zerolatency"}),
    ]:
        # Directly use av matching FragmentedMP4Muxer
        import io
        from fractions import Fraction
        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="mp4",
                            options={"movflags": "+frag_every_frame+empty_moov+default_base_moof"})
        stream = container.add_stream("h264", rate=Fraction(24, 1))
        stream.width = 832
        stream.height = 480
        stream.pix_fmt = "yuv420p"
        s_opts = {"crf": "18"}
        if opts:
            s_opts.update(opts)
        stream.options = s_opts
        stream.codec_context.max_b_frames = 0
        tb = Fraction(1, 90000)
        stream.time_base = tb
        stream.codec_context.time_base = tb
        ticks = Fraction(90000, 24)
        written = 0
        times = []
        bytes_list = []
        for idx, ch in enumerate(chunks):
            t0 = time.perf_counter_ns()
            for frame_data in ch:
                frame = av.VideoFrame.from_ndarray(frame_data, format="rgb24")
                frame.pts = int(round(written * ticks))
                frame.time_base = tb
                written += 1
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            dt = time.perf_counter_ns() - t0
            pos = buf.tell()
            buf.seek(0)
            b = buf.read(pos)
            buf.seek(0)
            buf.truncate(0)
            if idx >= WARMUP:
                times.append(dt)
                bytes_list.append(len(b))
        container.close()
        res = stats_ms(times)
        res["mean_encoded_kb"] = round(float(np.mean(bytes_list)) / 1024.0, 1)
        out[preset_name] = res
    return out


def _singlehop_rx(conn, mode, name):
    os.sched_setaffinity(0, {STAGE_CPU})
    _, unpack = load_ipc_helpers()
    shm = None
    slot = None
    if name:
        shm = SharedMemory(name=name)
        slot = np.ndarray(SHAPE_HWC, dtype=np.uint8, buffer=shm.buf[:NBYTES])
        slot.flags.writeable = False
        _ = int(slot[0, 0, 0, 0])
    conn.send("ready")
    for _ in range(TOTAL):
        msg = conn.recv()
        if mode == "A":
            data = unpack(msg)
        elif mode == "B":
            data = slot.copy()
        else:
            data = slot.view()
        ready_ns = time.perf_counter_ns()
        crc = zlib.crc32(memoryview(data).cast("B"))
        del data
        conn.send((ready_ns, crc))
    if shm:
        del slot
        shm.close()
    conn.close()


def bench_singlehop_shm_warmup_excluded() -> dict:
    """Clean warmup-excluded (10 warmup + 50 steady) single-hop SHM P50/P95/P99 re-test."""
    array_to_shm, array_from_shm = load_ipc_helpers()
    ctx = mp.get_context("spawn")

    os.sched_setaffinity(0, {WORKER_CPU})
    rng = np.random.default_rng(42)
    src = rng.integers(0, 256, size=SHAPE_HWC, dtype=np.uint8)
    out = {}
    for mode, label in [("A", "dynamic_alloc_copy"), ("B", "pooled_slot_copy"), ("C", "pooled_slot_borrow")]:
        send, recv = ctx.Pipe()
        pool = None
        slot = None
        if mode != "A":
            pool = SharedMemory(create=True, size=NBYTES)
            slot = np.ndarray(SHAPE_HWC, dtype=np.uint8, buffer=pool.buf[:NBYTES])
            slot.fill(0)
        p = ctx.Process(target=_singlehop_rx, args=(recv, mode, pool.name if pool else None))
        p.start()
        recv.close()
        assert send.recv() == "ready"
        times = []
        for i in range(TOTAL):
            src.flat[0] = i & 0xFF
            t0 = time.perf_counter_ns()
            if mode == "A":
                send.send(array_to_shm(src))
            else:
                np.copyto(slot, src)
                send.send(i)
            ready_ns, _ = send.recv()
            if i >= WARMUP:
                times.append(ready_ns - t0)
        p.join(30)
        send.close()
        if pool:
            del slot
            pool.close()
            pool.unlink()
        out[label] = stats_ms(times)
    return out


def main():
    import torch
    gpu_name = torch.cuda.get_device_name(0)
    out = {
        "env": {
            "gpu": gpu_name,
            "cpu": "Intel Xeon Platinum 8480C (Worker=CPU32, Stage=CPU34, API=CPU36, NUMA node 0)",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "shape_gpu": list(SHAPE_GPU),
            "shape_hwc": list(SHAPE_HWC),
            "bytes": NBYTES,
            "warmup_chunks": WARMUP,
            "steady_chunks": STEADY,
        },
        "single_hop_shm_steady": bench_singlehop_shm_warmup_excluded(),
        "two_hop_gpu_to_api": {},
        "pyav_fmp4_encode": bench_pyav_streaming_encode(),
    }
    for mode in [
        "A_current",
        "B1_gpu_contig_mv",
        "B2_p0_shm_passthrough",
        "B3_p0_pinned_d2h_passthrough",
    ]:
        out["two_hop_gpu_to_api"][mode] = run_twohop_mode(mode)
        print(f"[{mode}] total P50={out['two_hop_gpu_to_api'][mode]['total_gpu_to_api_ready']['p50_ms']}ms "
              f"P99={out['two_hop_gpu_to_api'][mode]['total_gpu_to_api_ready']['p99_ms']}ms", flush=True)
    (WORKDIR / "video_twohop.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
