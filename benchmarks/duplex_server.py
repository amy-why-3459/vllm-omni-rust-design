"""Single-process FastAPI+Uvicorn full-duplex APIServer saturation harness.

Runs real vllm-omni@1729151118 DuplexOutputBuffer, DuplexSessionAttachmentRegistry,
DuplexEventJournal, AudioDelta, StreamingAudioResampler, and realtime audio helpers
against a zero-GPU mock backend to locate the exact Python single-core saturation point.
"""
import asyncio
import base64
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

WORKDIR = Path("/data/why/tmp/omni-rust-rebench")
REPO = Path("/data/why/vllm-omni")
sys.path.insert(0, str(WORKDIR))
import omni_bench_native as native_mod

# Lightweight package stubs so real vllm_omni.engine/protocol/entrypoints.duplex
# modules import cleanly in <0.1s without pulling in torch/vllm CUDA init.
def stub_pkg(name: str, rel: str):
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(REPO / rel)]
    sys.modules[name] = pkg

stub_pkg("vllm_omni", "vllm_omni")
stub_pkg("vllm_omni.utils", "vllm_omni/utils")
stub_pkg("vllm_omni.protocol", "vllm_omni/protocol")
stub_pkg("vllm_omni.protocol.realtime", "vllm_omni/protocol/realtime")
stub_pkg("vllm_omni.protocol.duplex", "vllm_omni/protocol/duplex")
stub_pkg("vllm_omni.engine", "vllm_omni/engine")
stub_pkg("vllm_omni.engine.duplex", "vllm_omni/engine/duplex")
stub_pkg("vllm_omni.entrypoints", "vllm_omni/entrypoints")
stub_pkg("vllm_omni.entrypoints.duplex", "vllm_omni/entrypoints/duplex")

from vllm_omni.utils.audio_resample import StreamingAudioResampler
from vllm_omni.protocol.realtime.audio import convert_input_audio_to_pcm_f32
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import AudioDelta
from vllm_omni.entrypoints.duplex.session_attachment import DuplexSessionAttachmentRegistry

VARIANT = os.environ.get("DUPLEX_VARIANT", "B")  # A, B, C_audio
IN_RATE = int(os.environ.get("DUPLEX_IN_RATE", "24000"))
OUT_INTERVAL_S = float(os.environ.get("DUPLEX_OUT_INTERVAL_S", "0.25"))  # 4 chunks/s = 48 kB PCM
OUT_PCM_BYTES = int(os.environ.get("DUPLEX_OUT_PCM_BYTES", "48000"))

# Pre-build realistic 48 kB PCM -> 64 kB base64 outbound delta payload (as produced by Code2Wav)
OUT_B64_DELTA = base64.b64encode(os.urandom(OUT_PCM_BYTES)).decode("ascii")

# Pre-build shared read-only polyphase kernels (realistic P0 optimization)
_TEMPLATE = StreamingAudioResampler(IN_RATE, 16000)
_KERNELS_FLAT = np.ascontiguousarray(_TEMPLATE._phase_kernels, dtype=np.float32).ravel().tolist()
_WIDTH = _TEMPLATE._phase_kernels.shape[1]
_HALF_LEN = int(_TEMPLATE._half_len)

app = FastAPI()
attachments = DuplexSessionAttachmentRegistry(
    replay_max_bytes_per_session=4 * 1024 * 1024,
    replay_ttl_s=60.0,
)

# Heartbeat event-loop lag monitor (10 ms tick)
loop_lags_ms: list[float] = []
recording_metrics = False
inbound_processed = 0
outbound_sent = 0
barge_ins = 0
_monitor_task = None


async def loop_lag_monitor():
    interval = 0.01
    while True:
        expected = time.perf_counter() + interval
        await asyncio.sleep(interval)
        lag_ms = max(0.0, (time.perf_counter() - expected) * 1000.0)
        if recording_metrics:
            loop_lags_ms.append(lag_ms)


@app.on_event("startup")
async def on_startup():
    global _monitor_task
    _monitor_task = asyncio.create_task(loop_lag_monitor())


def _proc_cpu_s() -> float:
    with open(f"/proc/{os.getpid()}/stat", "r") as f:
        fields = f.read().split()
    utime = int(fields[13])
    stime = int(fields[14])
    return (utime + stime) / os.sysconf(os.sysconf_names["SC_CLK_TCK"])


_win_start_wall = 0.0
_win_start_cpu = 0.0


@app.post("/metrics/start")
async def metrics_start():
    global recording_metrics, inbound_processed, outbound_sent, barge_ins
    global _win_start_wall, _win_start_cpu
    loop_lags_ms.clear()
    inbound_processed = 0
    outbound_sent = 0
    barge_ins = 0
    _win_start_wall = time.perf_counter()
    _win_start_cpu = _proc_cpu_s()
    recording_metrics = True
    return {"ok": True, "pid": os.getpid()}


@app.post("/metrics/stop")
async def metrics_stop():
    global recording_metrics
    recording_metrics = False
    wall = time.perf_counter() - _win_start_wall
    cpu = _proc_cpu_s() - _win_start_cpu
    arr = np.array(loop_lags_ms, dtype=np.float64) if loop_lags_ms else np.zeros(1)
    return {
        "pid": os.getpid(),
        "variant": VARIANT,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cpu_pct": round(100.0 * cpu / max(wall, 1e-6), 2),
        "inbound_processed": inbound_processed,
        "outbound_sent": outbound_sent,
        "barge_ins": barge_ins,
        "loop_lag_samples": len(loop_lags_ms),
        "loop_lag_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "loop_lag_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "loop_lag_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "loop_lag_max_ms": round(float(arr.max()), 3),
    }


@app.get("/health")
async def health():
    return {"ok": True, "pid": os.getpid(), "variant": VARIANT}


@app.websocket("/ws/{session_id}")
async def ws_duplex(websocket: WebSocket, session_id: str):
    global inbound_processed, outbound_sent, barge_ins
    await websocket.accept()

    delivery = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=64)

    async def send_ws(payload: dict[str, object]) -> None:
        await websocket.send_json(payload)

    async def close_ws(reason: str) -> None:
        try:
            await websocket.close(code=1000, reason=reason)
        except Exception:
            pass

    created = await attachments.create(
        session_id=session_id,
        send=send_ws,
        close=close_ws,
        lease_generation=1,
    )

    py_resampler = StreamingAudioResampler(IN_RATE, 16000) if VARIANT == "B" else None
    rs_resampler = (
        native_mod.FusedAudioStream(IN_RATE, 16000, _HALF_LEN, _KERNELS_FLAT, _WIDTH)
        if VARIANT == "C_audio"
        else None
    )

    stop_ev = asyncio.Event()
    epoch = 1
    resp_id = f"resp_{session_id}"

    async def mock_producer():
        nonlocal epoch
        seq = 0
        # Stagger start slightly across sessions
        await asyncio.sleep((hash(session_id) % 250) / 1000.0)
        while not stop_ev.is_set():
            seq += 1
            ev = AudioDelta(
                response_id=resp_id,
                item_id="item_1",
                output_index=0,
                content_index=0,
                delta=OUT_B64_DELTA,
                epoch=epoch,
            )
            try:
                delivery.put(ev)
            except Exception:
                pass
            await asyncio.sleep(OUT_INTERVAL_S)

    async def outbound_pump():
        global outbound_sent
        while not stop_ev.is_set():
            ev = await delivery.get()
            if ev is None:
                break
            payload = ev.to_realtime()
            try:
                entry = await attachments.send_event(
                    session_id,
                    payload,
                    journal=True,
                    event_guard=lambda e=ev: delivery.guard(e),
                )
                if entry is not None and recording_metrics:
                    outbound_sent += 1
            except Exception:
                break

    prod_task = asyncio.create_task(mock_producer())
    pump_task = asyncio.create_task(outbound_pump())

    try:
        while True:
            raw_text = await websocket.receive_text()
            msg = json.loads(raw_text)
            mtype = msg.get("type")
            if mtype == "input_audio_buffer.append":
                b64_audio = msg["audio"]
                if VARIANT == "A":
                    _out, _, _ = convert_input_audio_to_pcm_f32(
                        b64_audio, "pcm16", sample_rate_hz=IN_RATE, target_sample_rate_hz=16000
                    )
                elif VARIANT == "B":
                    raw = base64.b64decode(b64_audio, validate=False)
                    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) * np.float32(1.0 / 32768.0)
                    y = py_resampler.process(x, final=False)
                    _out = np.ascontiguousarray(y, dtype="<f4").tobytes()
                else:  # C_audio
                    _out = rs_resampler.process_b64_pcm16_to_f32(b64_audio)
                if recording_metrics:
                    inbound_processed += 1
            elif mtype == "session.ack":
                await attachments.acknowledge(session_id, int(msg["seq"]))
            elif mtype == "response.cancel":
                delivery.invalidate(resp_id, epoch)
                epoch += 1
                if recording_metrics:
                    barge_ins += 1
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        stop_ev.set()
        delivery.close()
        prod_task.cancel()
        pump_task.cancel()
        try:
            await attachments.close(session_id)
        except Exception:
            pass


if __name__ == "__main__":
    port = int(sys.argv[1])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", ws_max_size=16 * 1024 * 1024, ws_per_message_deflate=False)
