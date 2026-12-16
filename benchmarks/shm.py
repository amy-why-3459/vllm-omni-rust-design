"""One producer, one consumer, one in-flight chunk. Linux, Python 3.12."""
import ast
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import time
from typing import Any
import zlib

import numpy as np


SHAPE = (12, 480, 832, 3)
COUNT = 24
PRODUCER = int(os.environ.get("PRODUCER_CPU", 32))
CONSUMER = int(os.environ.get("CONSUMER_CPU", 34))


def ipc_functions():
    # Isolate CPU helpers from the diffusion module's torch/accelerator imports.
    path = Path("vllm_omni/diffusion/ipc.py")
    names = {"_new_shm_array", "_array_to_shm", "_array_from_shm"}
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    ns = {"np": np, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_array_to_shm"], ns["_array_from_shm"]


def receive(conn, mode, name):
    os.sched_setaffinity(0, {CONSUMER})
    _, unpack = ipc_functions()
    if name:
        shm = SharedMemory(name=name)
        slot = np.ndarray(SHAPE, dtype=np.uint8, buffer=shm.buf)
        slot.flags.writeable = False
        _ = slot[0, 0, 0, 0]
    try:
        conn.send("ready")
        for _ in range(COUNT):
            message = conn.recv()
            if mode == "A":
                data = unpack(message)
            elif mode == "B":
                data = slot.copy()
            else:
                data = slot.view()
            ready_ns = time.perf_counter_ns()
            crc = zlib.crc32(memoryview(data).cast("B"))
            del data
            conn.send((ready_ns, crc))
    finally:
        if name:
            del slot
            shm.close()
        conn.close()


def measure(mode):
    ctx = mp.get_context("spawn")
    send, recv = ctx.Pipe()
    rng = np.random.default_rng(42)
    src = rng.integers(0, 256, size=SHAPE, dtype=np.uint8)
    pack, _ = ipc_functions()
    pool = None
    if mode != "A":
        pool = SharedMemory(create=True, size=src.nbytes)
        slot = np.ndarray(SHAPE, dtype=np.uint8, buffer=pool.buf)
        slot.fill(0)
    consumer = ctx.Process(target=receive, args=(recv, mode, pool.name if pool else None))
    consumer.start()
    recv.close()
    times = []
    try:
        assert send.recv() == "ready"
        for i in range(COUNT):
            src.flat[0] = i
            expected = zlib.crc32(memoryview(src).cast("B"))
            start_ns = time.perf_counter_ns()
            if mode == "A":
                send.send(pack(src))
            else:
                np.copyto(slot, src)
                send.send(i)
            ready_ns, crc = send.recv()
            assert crc == expected
            times.append(ready_ns - start_ns)
        consumer.join(30)
        assert consumer.exitcode == 0
    finally:
        send.close()
        if consumer.is_alive():
            consumer.terminate()
            consumer.join()
        if pool:
            del slot
            pool.close()
            pool.unlink()
    return {"ready_ns": times, "mean_ms": sum(times) / len(times) / 1e6, "crc_ok": len(times)}


if __name__ == "__main__":
    os.sched_setaffinity(0, {PRODUCER})
    print(json.dumps({"shape": SHAPE, "bytes": int(np.prod(SHAPE)),
                      "producer_cpu": PRODUCER, "consumer_cpu": CONSUMER,
                      "modes": {m: measure(m) for m in "ABC"}}, indent=2))
