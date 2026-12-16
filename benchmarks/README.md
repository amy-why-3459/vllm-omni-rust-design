# 三类场景与 Python 瓶颈实测 · 2026-12-16（v3 重测）

[三类场景与性能证据](https://amy-why-3459.github.io/vllm-omni-rust-design/#paths) · [音频与全双工数据](audio_fair.json) · [全双工单核摸顶数据](duplex_saturation.json) · [视频两跳真卡数据](video_twohop.json) · [离线 Diffusion 数据](offline_diffusion.json)

本目录保存初版两项 CPU 微基准（`audio.py`/`audio.json`、`shm.py`/`shm.json`）以及 **2026-12-16 第二轮全场景重测**的完整探针、PyO3 + SIMD Rust crate 与原始 JSON 数据。第二轮实验修正了初版音频探针（`ctypes` 标量循环）和未剔除预热的问题，并直接将三类场景压至真实瓶颈。

## 环境与复现

- 源码基准：[vLLM-Omni `1729151118`](https://github.com/vllm-project/vllm-omni/commit/1729151118ce95b3afc69bbd3cee8d4f0759d5b9)
- 硬件：Linux x86_64，Intel Xeon Platinum 8480C（AVX-512F / AVX2 / FMA / SHA-NI，224 逻辑核，2 NUMA 节点），NVIDIA L20X（143,771 MiB，驱动 `570.133.20`）
- 软件：Python 3.12.13，NumPy 2.2.6，PyTorch 2.14.0+cu130，Rust 1.100.1，PyO3 0.24.2（`RUSTFLAGS="-C target-cpu=native"`，`opt-level=3`，`lto="thin"`，`panic="unwind"`）

### 1. 构建 PyO3 + SIMD Rust 探针扩展

```bash
cd benchmarks/native
PYO3_PYTHON=$(which python) RUSTFLAGS="-C target-cpu=native" cargo build --release
cp target/release/libomni_bench_native.so ../omni_bench_native.so
```

### 2. 场景一 · 音频公平对拍、GIL 扩展与全双工 APIServer 单核摸顶

- [`audio_fair.py`](audio_fair.py) → [`audio_fair.json`](audio_fair.json)：
  - 固定分块 20 ms 重采样公平重测（50 预热 + 500 稳态，剔除预热报 P50/P95/P99）：`A`（现状） vs `B1`（复用） vs `B2`（NumPy `einsum`） vs `C_old`（原 `ctypes` 标量） vs `C_pyo3_simd`（PyO3 + `-C target-cpu=native` 无分支点积）。
  - 真实连续流入口整链融合（`Base64 + PCM16/G.711 μ-law + 连续流多相 FIR → f32le`），并同步测 Python 3.13 无 `audioop` 纯 NumPy G.711 回退。
  - 多线程 GIL 竞争扩展（1/2/4/8/16 线程，对比 Python 负扩展与 Rust `py.allow_threads()`）。
- [`duplex_server.py`](duplex_server.py) + [`duplex_driver.py`](duplex_driver.py) → [`duplex_saturation.json`](duplex_saturation.json)：
  - 单进程 FastAPI + Uvicorn（固定 1 物理核 CPU 32，关闭 `ws_per_message_deflate`），直接运行 `vllm-omni@1729151118` 真实 `DuplexOutputBuffer`、`DuplexSessionAttachmentRegistry`、`DuplexEventJournal`、`event_guard` 与每 4 秒 `delivery.invalidate` 打断。
  - 扫描 `C = 16 → 384`，记录 `/proc/<pid>/stat` CPU%、asyncio event-loop lag P50/P99、入/出站交付率、出站间隔 P99 及 `py-spy` 叶子栈归因。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B benchmarks/audio_fair.py
python -B benchmarks/duplex_driver.py
```

### 3. 场景二 · 实时世界模型真卡两跳视频数据面

- [`video_twohop.py`](video_twohop.py) → [`video_twohop.json`](video_twohop.json)：
  - 在真卡（NVIDIA L20X）+ 3 真实 OS 进程（Worker CPU 32 → Stage CPU 34 → API CPU 36，同 NUMA 0）实测 LingBot `(1, 3, 12, 480, 832)` BF16 → `(12, 480, 832, 3)` `uint8`（13.71 MiB），剔除 10 块预热后统计 50 块稳态 P50/P95/P99。
  - 对比 `A_current`（现状无 `.contiguous()` + 动态 SHM + `tobytes()` ZMQ）、`B1`（仅 GPU `.contiguous()` + `memoryview`）、`B2`（P0 完整跨跳 SHM 句柄透传）、`B3`（P0 预注册 pinned SHM DMA 直写透传），并附单跳 SHM 剔除预热复测及 PyAV `FragmentedMP4Muxer`（默认 `crf=18` vs `ultrafast+zerolatency`）编码耗时。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B benchmarks/video_twohop.py
```

### 4. 场景三 · 离线 Diffusion 超大载荷、浮点帧量化与权重 SHA-256

- [`offline_diffusion.py`](offline_diffusion.py) → [`offline_diffusion.json`](offline_diffusion.json)：
  - **3A**：100 MiB / 400 MiB 两跳传输（现状动态 SHM + `tobytes()` ZMQ vs 纯 Python 按需 SHM 透传单线程 vs `ThreadPoolExecutor(8)` 分片并行 `torch.copy_`，对齐上游 `#72064`）。
  - **3B**：Wan 2.2 720p 81 帧 `float32`（854.3 MiB）转 PyAV `gbrp`（`video_api_utils.py#_build_frame` 1/4 线程 vs 零拷贝 PyO3 SIMD 直写平面 1/4 线程 vs GPU 前移量化+D2H，最大像素误差 0）。
  - **3C**：真实 6.37 GiB 6 分片 `.safetensors`（热缓存）及 `/dev/shm` 4.0 GiB 8 分片上 `store.py` 串行 `_sha256_fd` vs Python `ThreadPoolExecutor(2/4/6/8)` + `hashlib.sha256`。

```bash
CUDA_VISIBLE_DEVICES=0 python -B benchmarks/offline_diffusion.py
```

## 历史初版探针（保留兼容旧链接）

- [`audio.py`](audio.py) / [`resample.rs`](resample.rs) / [`audio.json`](audio.json)：初版 `rustc 1.75.0 -O` + `ctypes` 标量探针（已由 `audio_fair.py` 修正并解释偏差）。
- [`shm.py`](shm.py) / [`shm.json`](shm.json)：初版 24 块含冷启动单跳 SHM 对照（已由 `video_twohop.py` 补充剔除预热的 P50/P95/P99 与真卡两跳数据）。
