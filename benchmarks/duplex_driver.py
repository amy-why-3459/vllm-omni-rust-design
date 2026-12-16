"""Sweeps concurrency C16..C256 across Variants A, B, C_audio with isolated server CPU."""
import asyncio
import base64
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import websockets

WORKDIR = Path("/data/why/tmp/omni-rust-rebench")
PYTHON = "/data/why/.venv/bin/python"
SERVER_CPU = "32"
CLIENT_CPUS = set(range(0, 32))
IN_RATE = 24000
IN_CHUNK_SAMPLES = IN_RATE // 50  # 20 ms = 480 samples = 960 bytes


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, method: str = "GET") -> dict:
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode())


async def run_load(port: int, concurrency: int, warmup_s: float = 2.0, steady_s: float = 10.0,
                   pyspy_pid: int | None = None, pyspy_out: Path | None = None):
    rng = np.random.default_rng(42)
    b64_pool = [
        base64.b64encode(rng.integers(-32768, 32768, size=IN_CHUNK_SAMPLES, dtype="<i2").tobytes()).decode("ascii")
        for _ in range(50)
    ]
    append_msgs = [
        json.dumps({"type": "input_audio_buffer.append", "audio": s})
        for s in b64_pool
    ]
    cancel_msg = json.dumps({"type": "response.cancel"})

    stop_event = asyncio.Event()
    measuring = False
    delta_gaps_ms = []
    inbound_sent = 0
    outbound_recv = 0
    errors = 0

    async def client_session(idx: int):
        nonlocal inbound_sent, outbound_recv, errors
        url = f"ws://127.0.0.1:{port}/ws/sess_{idx}"
        try:
            async with websockets.connect(url, max_size=16 * 1024 * 1024, open_timeout=20, compression=None) as ws:
                last_delta_t = None

                async def sender():
                    nonlocal inbound_sent
                    step = 0
                    next_t = time.perf_counter() + (idx % 20) * 0.001
                    while not stop_event.is_set():
                        now = time.perf_counter()
                        if next_t > now:
                            await asyncio.sleep(next_t - now)
                        next_t += 0.02  # 50 Hz = 20 ms chunks
                        await ws.send(append_msgs[step % 50])
                        if measuring:
                            inbound_sent += 1
                        step += 1
                        if step % 200 == 0:  # barge-in every 4s
                            await ws.send(cancel_msg)

                async def receiver():
                    nonlocal outbound_recv, last_delta_t
                    while not stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        msg = json.loads(raw)
                        seq = msg.get("server_event_seq")
                        if seq is not None:
                            await ws.send(json.dumps({"type": "session.ack", "seq": seq}))
                        if msg.get("type") == "response.output_audio.delta":
                            now = time.perf_counter()
                            if measuring:
                                outbound_recv += 1
                                if last_delta_t is not None:
                                    delta_gaps_ms.append((now - last_delta_t) * 1000.0)
                            last_delta_t = now

                t_send = asyncio.create_task(sender())
                t_recv = asyncio.create_task(receiver())
                await stop_event.wait()
                t_send.cancel()
                t_recv.cancel()
                await asyncio.gather(t_send, t_recv, return_exceptions=True)
        except Exception:
            errors += 1

    tasks = [asyncio.create_task(client_session(i)) for i in range(concurrency)]
    await asyncio.sleep(warmup_s)

    http_json(f"http://127.0.0.1:{port}/metrics/start", method="POST")
    measuring = True
    pyspy_proc = None
    if pyspy_pid is not None and pyspy_out is not None:
        pyspy_proc = subprocess.Popen(
            ["py-spy", "record", "--pid", str(pyspy_pid), "--duration", str(int(steady_s - 1)),
             "--rate", "100", "--format", "raw", "--output", str(pyspy_out)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

    await asyncio.sleep(steady_s)
    measuring = False
    server_stats = http_json(f"http://127.0.0.1:{port}/metrics/stop", method="POST")
    if pyspy_proc is not None:
        pyspy_proc.wait(timeout=15)

    stop_event.set()
    await asyncio.gather(*tasks, return_exceptions=True)

    gaps = np.array(delta_gaps_ms, dtype=np.float64) if delta_gaps_ms else np.zeros(1)
    expected_in = concurrency * 50.0 * server_stats["wall_s"]
    expected_out = concurrency * 4.0 * server_stats["wall_s"]
    return {
        "concurrency": concurrency,
        **server_stats,
        "client_inbound_sent": inbound_sent,
        "client_outbound_recv": outbound_recv,
        "inbound_delivery_ratio": round(server_stats["inbound_processed"] / max(expected_in, 1.0), 3),
        "outbound_delivery_ratio": round(outbound_recv / max(expected_out, 1.0), 3),
        "outbound_gap_p50_ms": round(float(np.percentile(gaps, 50)), 2),
        "outbound_gap_p95_ms": round(float(np.percentile(gaps, 95)), 2),
        "outbound_gap_p99_ms": round(float(np.percentile(gaps, 99)), 2),
        "client_errors": errors,
    }


def run_case(variant: str, concurrency: int, capture_pyspy: bool = False) -> dict:
    port = free_port()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["DUPLEX_VARIANT"] = variant
    env["DUPLEX_IN_RATE"] = str(IN_RATE)

    srv = subprocess.Popen(
        ["taskset", "-c", SERVER_CPU, PYTHON, "-B", str(WORKDIR / "duplex_server.py"), str(port)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        pid = None
        for _ in range(100):
            try:
                h = http_json(f"http://127.0.0.1:{port}/health")
                pid = h["pid"]
                break
            except Exception:
                time.sleep(0.1)
        assert pid is not None, f"server failed to start: {srv.stderr.read().decode()}"
        pyspy_out = WORKDIR / f"pyspy_{variant}_c{concurrency}.raw" if capture_pyspy else None
        res = asyncio.run(run_load(port, concurrency, warmup_s=2.0, steady_s=8.0,
                                   pyspy_pid=pid if capture_pyspy else None, pyspy_out=pyspy_out))
        return res
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def parse_pyspy_raw(path: Path) -> dict:
    if not path.exists():
        return {}
    cats = {
        "ws_uvicorn_http": 0,
        "json_encode_decode": 0,
        "journal_delivery_orch": 0,
        "audio_base64_resample": 0,
        "asyncio_loop_epoll": 0,
        "other": 0,
    }
    total = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        stack, cnt_s = line.rsplit(" ", 1)
        cnt = int(cnt_s)
        total += cnt
        low = stack.lower()
        if any(k in low for k in ("audio_resample", "resample_pcm16", "convert_input_audio", "b64decode", "omni_bench_native", "numpy")):
            cats["audio_base64_resample"] += cnt
        elif any(k in low for k in ("session_attachment", "delivery.py", "duplex", "json_byte_len", "events.py")):
            cats["journal_delivery_orch"] += cnt
        elif any(k in low for k in ("json/", "json.", "raw_decode", "iterencode")):
            cats["json_encode_decode"] += cnt
        elif any(k in low for k in ("websockets", "uvicorn", "starlette", "fastapi", "wsproto", "httptools")):
            cats["ws_uvicorn_http"] += cnt
        elif any(k in low for k in ("asyncio", "uvloop", "selectors", "epoll")):
            cats["asyncio_loop_epoll"] += cnt
        else:
            cats["other"] += cnt
    return {
        "total_samples": total,
        "counts": cats,
        "pct": {k: round(100.0 * v / max(total, 1), 1) for k, v in cats.items()},
    }


def main():
    os.sched_setaffinity(0, CLIENT_CPUS)
    results = {"env": {"server_cpu": f"1 physical core (CPU {SERVER_CPU}, Xeon 8480C)", "in_rate_hz": IN_RATE,
                       "in_cadence": "50 Hz (20 ms PCM16 Base64)", "out_cadence": "4 Hz (250 ms, 48 kB PCM -> 64 kB Base64)",
                       "barge_in": "every 4s per session"}, "runs": {}, "pyspy": {}}
    plan = [
        ("A", [16, 32, 64]),
        ("B", [16, 32, 64, 128, 192]),
        ("C_audio", [16, 32, 64, 128, 192]),
    ]
    for variant, concs in plan:
        results["runs"][variant] = []
        for c in concs:
            cap = (variant == "B" and c in (64, 128)) or (variant == "C_audio" and c == 128)
            r = run_case(variant, c, capture_pyspy=cap)
            print(f"[{variant}] C={c}: CPU={r['cpu_pct']}% lag_p50={r['loop_lag_p50_ms']}ms lag_p99={r['loop_lag_p99_ms']}ms in_ratio={r['inbound_delivery_ratio']} out_ratio={r['outbound_delivery_ratio']} out_gap_p99={r['outbound_gap_p99_ms']}ms", flush=True)
            results["runs"][variant].append(r)
            if cap:
                results["pyspy"][f"{variant}_c{c}"] = parse_pyspy_raw(WORKDIR / f"pyspy_{variant}_c{c}.raw")
    (WORKDIR / "duplex_saturation.json").write_text(json.dumps(results, indent=2))
    print("=== SUMMARY JSON WRITTEN ===")
    print(json.dumps(results["pyspy"], indent=2))


if __name__ == "__main__":
    main()
