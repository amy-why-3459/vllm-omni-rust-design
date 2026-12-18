# vLLM-Omni 双轨 Rust 架构重构设计文档

**架构设计稿 · 2026-12-18（v9 · 第一章聚焦必须由 Rust 解决的硬瓶颈，剥离 P0 非 Rust 止损项）**　｜　Omni 基准 `1729151118`　｜　对齐上游 vLLM 主干（前端 `#72769` 已默认化，后端 `#66862` / `#72875` / `#74449` 评审中）

本设计以 **[图 2（上游 vLLM 双轨架构）](#fig-30)** 与 **[图 3（vLLM-Omni 终极目标架构）](#overall)** 为蓝图，只把**真正撞上 CPython 运行时天花板、或只有 Rust 才能与上游单端口合流**的控制面与高频 CPU 数据面迁入 Rust：**除 `Python Worker & Model Runner`（538k 行模型 + 原生设备库）、`Executor` 与薄启动器永久留 Python 外，收敛为轨道 A 单端口前端 `vllm-omni-rs`、轨道 B 后端控制核与共享纯库 `rust-common/`**；纯 Python/GPU/原生硬件即可解决的架构欠账（视频两跳透传、GPU 量化、NVENC 硬编、线程池 SHA-256、音频连续流缓存）前置为 P0 止损基线，不以 Rust 重写凑数。

**阅读入口**　[Rust 必要性边界](#motivation) · [CPython 硬墙](#python-pain) · [为什么选 Rust](#why-rust) · [必要性实测](#paths) · [架构全景](#overall) · [模块决策总表](#decision) · [详细设计](#modules) · [构建与上游治理](#release) · [路线图与评测](#delivery) · [风险与验收](#risks) · [复核索引](#evidence)

<a id="background"></a>

## 1. 背景、Rust 必要性边界与核心实测

<a id="motivation"></a>

### 1.1 边界前置：哪些问题必须用 Rust，哪些不该用 Rust

多模态推理中的性能与稳定性问题**不能一概归咎于 Python**。先把纯 Python、GPU 算子或原生设备库就能拿走大头收益的架构欠账剥离出去（前置 P0 止损基线），真正**必须通过双轨 Rust 解决的核心工程问题**收敛为以下四类：

| 必须用 Rust 解决的核心工程问题 | 所属场景与模块 | 为什么纯 Python / 其他方案绕不开？ | 对应 Rust 落点与收益锚点 |
|---|---|---|---|
| **1. 高频小块音频热核的 GIL 负扩展与解释器税** | 全双工语音 · `50 Hz`（`20 ms`）入站音频解码与多相重采样 | 即使 P0 改完连续流缓存，128 路仍吃单核 **54–55% CPU**；多线程受 GIL **负扩展**（4T 降 **30.5%**）；Py3.13 移除 `audioop` 后 G.711 再慢 **+22%** | `rust-common/omni-audio-core`（PyO3+SIMD 整链融合）：较优化 Python 再提速 **`6.3–13.8×`**（4T **`32.3×`**），单核上限 **`145 → 300 路`**（[1.3.1](#measurements)） |
| **2. 高并发长连接的单核 `asyncio` 天花板与单主原子打断** | 全双工语音 / 实时交互流 · 高并发 WS + JSON + `journal`/`epoch` 原子打断 | 卸掉音频后单核在 `C=320` 仍被 **JSON (42.6%) + WS (21.4%) + `asyncio` (21.4%)** 封顶 ~300 路；barge-in 要求打断失效与重放日志同进程单主原子，不可外拆独立代理网关 | 轨道 A 纯 Rust 前端 `vllm-omni-rs` + `omni-orchestrator`（P2 动工前须先过 P0 `journal` 去重 + `orjson` 补测并与 8 卡 GPU 容量对照，[1.3.2](#duplex-saturation)） |
| **3. 编译复用上游 `vllm-rs` 单端口底座与多模态缓存** | 全场景入口 · 文本 / 多模态 / 离线与在线统一监听 | 上游 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 已默认启用 Rust 前端（10K Chat **`5.16×`** / TTFT **`-10.2×`**）与 `vllm-mm-cache`（**`17.6–308×`**、砍 `+768.6 MiB` RSS）；Python 插件会触发回退，**只有 Rust** 能编译组合上游单端口（`#43774`/`#74449`），C++/Go 无法复用 | 轨道 A 编译组合 `vllm-cmd/server/chat/mm-cache` + `omni-api-routes`（详见 [2.1](#upstream-model)） |
| **4. 跨语言双向 SHM / 线协议单源治理与上游同轨后端核** | 跨进程数据面（`rust-common`）+ Stage 调度/KV 内核（轨道 B） | 前端切纯 Rust 后，上游 `vllm-shm-object-storage` **缺 Egress 读端与非阻塞位图回收**，Python `__del__` 回收不可控会钉死复用槽位且易致 Schema 静默漂移（`#68343`）；同时上游 AR 调度（`#66862` **`5.2–6.3×`**）与 KV（`#72882` **`11.3–44.3×`**）已转向 Rust | `rust-common/omni-wire-schema` + `omni-shm-protocol`（96B 定长句柄 + 位图 + TTL 轮换）；轨道 B 经公开钩子复用上游 AR/KV，过长时 Profile 门禁后落 `omni-worldkv`（[2.4](#decision)） |

<a id="shm-results"></a><a id="offline-results"></a>

> **明确剥离（不立项 Rust 重写）**：实时世界模型与离线 Diffusion 的主要热点（视频非连续 D2H、Worker→Stage→API 两跳复制、CPU 软编阻塞 250 ms 节拍、854 MiB 浮点帧量化、冷启动串行 SHA-256 校验，以及全双工首期连续流缓存/二次 JSON/ACK 流控）均已在本地实测验证**由 P0 纯 Python / GPU / 原生硬件即可一步到位**，明确排除出 Rust 动机（源码落点见 [3.2.1](#services-2)、[3.3.1](#transport-1)，完整数据见 [`benchmarks/README.md`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/README.md)）。

<details>
<summary>展开查看：已前置剥离至 P0（纯 Python / GPU / 原生硬件，不迁 Rust）的 6 项热点与证伪数据</summary>

| 已剥离的工程问题 | 非 Rust 解法（P0 / 原生硬件） | 实测结论（说明为何不迁 Rust） |
|---|---|---|
| **实时世界模型 · 非连续 D2H 在 CPU 交织**（LingBot） | P0 在 GPU 侧补 1 行 `.contiguous()` | `6.97 → 1.18 ms`（**-81.2%**），无需换语言（[`video_twohop.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.py)） |
| **实时/离线 · Worker → Stage → API 两跳复制**（13.71 MiB / 400 MiB） | P0 纯 Python 固定/按需 SHM 透传句柄 + 8T `torch.copy_` | 视频两跳 `35.63 → 2.81 ms`（**`12.7×`**，可选 pinned `0.61 ms` / `58.1×`），离线 400 MiB `1305.1 → 73.9 ms`（**`17.7×`**）；传输仅占 250 ms 周期 **1.1%** |
| **实时世界模型 · CPU 软编阻塞 250 ms 节拍**（PyAV `libx264`） | P0 切 `ultrafast` → P1/P2 **GPU NVENC** / 独立软编进程池 | `401.7 → 45.6 ms`；`libx264` 本身已是 C/汇编，换 Rust 无加速，根治靠硬件分流（[3.2.1](#services-2)） |
| **离线 Wan 2.2 · 854.3 MiB 浮点帧量化**（`video_api_utils.py`） | P0 **GPU 侧直接量化为 `uint8`**（213.6 MiB） | **实测证伪 CPU 重写**：Rust 4T SIMD（`77.8 ms`）较 NumPy 4T（`116.4 ms`）仅省 `38.6 ms` 且仍须搬 854 MiB；GPU 量化直接砍 **75% PCIe**（端到端 `155.4 ms`，[`offline_diffusion.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.py)） |
| **离线冷启动 · 串行权重 SHA-256 校验**（`store.py#L877`） | P0 **10 行 Python `ThreadPoolExecutor`** + OpenSSL SHA-NI | `1.02–1.07 → 6.07–8.43 GB/s`（**`5.68–8.25×`**），底层已放 GIL 并打满硬件，**永久留 Python** |
| **全双工语音 · 首期算法与协议欠账**（逐块重建、二次 JSON、慢连接积压） | P0 会话级连续流缓存 + `journal` 10 行去重 + ACK `≤ 2` 块流控 | 仅纯 Python 连续流缓存即把单核上限从 **~45 → ~145 路（`3.2×`**）并消除 2652 LSB 失真；须先兑现后再按实测决定 Rust 增量 |

</details>

<a id="python-pain"></a>

#### CPython 无法绕开的三大运行时硬墙

剔除上述 P0 架构欠账后，真正倒逼引入 Rust 的仅是 CPython 运行时的三类固有天花板：

| 运行时硬墙 | 底层机理 | 本地实测证据（[1.3](#paths)） | 纯 Python 能否绕开？ |
|---|---|---|---|
| **1. GIL 导致多线程负扩展** | 字节码与临时小对象分配互斥争抢全局锁 | 44.1 kHz 连续流音频入口 `ThreadPoolExecutor`：2T 降 **16.5%**、4T 降 **30.5%**；PyO3 放 GIL 后 4T 达 **`32.3×`** | **不能**（须下沉至放 GIL 的原生扩展） |
| **2. 高频小块解释器与临时对象税** | 即使核在 NumPy/C，每 20 ms 块仍穿解释器建短命 `bytes`/`ndarray`/`dict` | 128 路优化后纯 Python 音频仍占单核 **54–55% CPU**；Python 3.13 移除 `audioop` 后 G.711 再慢 **+22%** | **不能**（须整链融合成单次零分配原生调用） |
| **3. 单核 `asyncio` 事件循环天花板** | WS、JSON、状态机与协程调度全挤单线程，逼近 90% 即掉音雪崩 | 卸掉音频后 `C=320` 仍被 **JSON (42.6%) + WS (21.4%) + `asyncio` (21.4%)** 封顶 ~300 路（`C=384` 撞墙 99.3%） | **有绝对上限**（突破单核须多副本亲和或轨道 A 原生前端） |

<a id="why-rust"></a>

### 1.2 为什么选择双轨 Rust（而非 C++ 扩展或独立 Go 网关）？

若只解第 1、2 类音频热点，C/C++ 扩展同样能放 GIL；但结合上游 vLLM 主干演进（**[图 2](#fig-30)**），**只有双轨 Rust 同时满足三项硬约束**：① **轨道 A 直接编译组合上游 `vllm-rs` 单端口底座**（免额外代理跳数，保住全双工同进程原子打断）；② **轨道 B 进程内整层控制核放 GIL**（避免上游早期 [`#40459`](https://github.com/vllm-project/vllm/pull/40459) 碎片化 PyO3 覆辙）；③ **共享纯库 `rust-common/` 单源治理跨语言线协议与双向 Egress SHM**（消除 Schema 漂移与 `__del__` 槽位泄漏）。

| 路线 | 定位 | 为什么不能替代双轨 Rust？ |
|---|---|---|
| 纯 Python / GPU / 原生媒体库 | **P0 止损基线** + **永久模型执行层** | 无法打破 GIL 多线程负扩展与单核 `asyncio` 天花板，且无法直接编译复用上游 `vllm-rs` |
| Cython / C++ 扩展 | 现有设备驱动、NVENC 与自定义算子 | 构建链重、缺内存安全，**无法编译组合上游 `vllm-rs` 单端口前端** |
| 独立代理网关（Go / Tokio） | **明确放弃** | 多一跳 IPC 且割裂全双工同进程原子打断，违背上游 `#74449` 单监听方向 |
| **双轨 Rust 控制面（A + B）** | **终极目标（[图 3](#overall)）** | 承担双 Workspace 构建与上游同步成本，换取单端口复用、无 GIL 高并发与跨阶段统一 |

<a id="paths"></a>

### 1.3 必须引入 Rust 的实测证据（音频热核、全双工摸顶与上游红利）

本节仅保留**直接证明 Rust 必要性与触发门禁的实测**（非 Rust P0 止损实测已归并至 1.1 折叠表与 [`benchmarks/README.md`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/README.md)）。测试基准：`vllm-omni@1729151118`（Python 3.12.13 / NumPy 2.2.6 / PyTorch 2.14.0+cu130 / Rust 1.100.1 / PyO3 0.24.2 `-C target-cpu=native`），剔除预热报告 P50/P95/P99。

<a id="measurements"></a>

#### 1.3.1 音频融合热核与多线程 GIL 负扩展压测（已过 P1 性能门禁）

固定单核启用 AVX-512/AVX2/FMA，50 预热 + 500 稳态块，误差按 `int16` 刻度 `1/32768` 折算（[`audio_fair.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_fair.py) · [`audio_fair.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_fair.json)；注：误用 `ctypes` 标量调用反而慢 4–28%，必须走 PyO3 零拷贝 + SIMD 融合）：

| 口径（20 ms 块 → 16 kHz） | A · 现状逐块重建 | B · P0 优化 Python 连续流 | **C · Rust PyO3+SIMD** | **C / B（Rust 净提速）** | 误差上限 |
|---|---:|---:|---:|---:|---:|
| 固定分块 · 24 / 44.1 / 48 kHz（均值） | 249.9 / 910.5 / 239.2 μs | 14.83 / 16.36 / 17.03 μs | **5.08 / 7.91 / 8.64 μs** | **2.92× / 2.07× / 1.97×** | ≤ 1 LSB |
| 整链融合 · PCM16 24 kHz（`Base64+FIR`） | 259.92 μs | 50.79 μs（P99 57.0） | **6.19 μs**（P99 8.7） | **8.2×** | 0.012 LSB |
| 整链融合 · PCM16 44.1 kHz（`Base64+FIR`） | 936.75 μs | 56.69 μs（P99 64.5） | **9.03 μs**（P99 14.3） | **6.3×** | 0.008 LSB |
| 整链融合 · G.711 8 kHz（Py3.12 / Py3.13） | 256.68 μs | 48.83 / 59.54 μs | **4.32 μs**（P99 4.8） | **11.3× / 13.8×** | 0.012 LSB |

| 44.1 kHz 多线程 GIL 压测（`ThreadPoolExecutor`） | Python 连续流（blocks/s） | Python 扩展比 | Rust `allow_threads`（blocks/s） | Rust 扩展比 | Rust / Py |
|---:|---:|---:|---:|---:|---:|
| **1T / 2T / 4T** | 17,871 / 14,923 / 12,413 | 1.00× / **0.84×** / **0.69×（负扩展）** | 113,917 / 215,571 / **400,777** | 1.00× / 1.89× / **3.52×** | **6.37× / 14.45× / 32.29×** |
| **8T** | 12,248（~245 路） | 0.69× | 248,499（短调回抢 GIL，较 4T 降 38%） | 2.18× | **20.29×** |

**拍板**：`A → B` 先靠 P0 纯 Python 补齐连续流欠账；但 `B → C` 仍稳定拿到 **6.3–13.8×** 单核净收益与 **32.3×** 4T 吞吐（打破 GIL 负扩展）。**`omni-audio-core` 作为 P1 首个 Rust 热核落地**（过渡期 PyO3 单核直调或批处理 `≤ 4T` 防 8T 回抢 GIL；P2 合流前端阻塞池后消灭 FFI）。

<a id="duplex-saturation"></a>

#### 1.3.2 全双工单核并发摸顶与单主原子性反推（定义 P2 前端准入门禁）

**1. 16 路单卡基线反推“绝不拆独立代理网关”**　MiniCPM-o 4.5 单卡 16 路真实推理（[配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml)，GPU Busy 65.9%、`audio_rtf=0.99`）中，APIServer 仅占 **42.6% CPU**（Stage 0 Thinker 85.5% 且未开[增量 Fbank](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L346)，Stage 1 43.7%，Stage 2 16.5%/17.0%）。`py-spy`（12 s / 304 样本）显示**编排与状态占 50.0%、`asyncio` 18.4%，而 WS/JSON/Base64 仅 15.8%**（输出 9.2%、ZMQ 6.6%）——单拆独立网络代理 `omni-gateway` 会新增 IPC 唤醒并破坏同进程打断原子性，且低路数下前端并非瓶颈。

**2. 单核 APIServer 并发摸顶（`C=16 → 384`）**　单进程 `FastAPI + Uvicorn` 绑 **1 物理核**（关 deflate），加载真实 `DuplexOutputBuffer`、`DuplexEventJournal`、`event_guard` 与每 4 s `invalidate` 打断，施加 50 Hz 入站（20 ms 24→16 kHz）+ 4 Hz 出站（64 kB Base64 JSON + ACK），2 s 预热 + 8 s 稳态（[`duplex_server.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_server.py) · [`duplex_saturation.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_saturation.json)）：

| 并发会话 | A · 现状 Python（逐块重建滤波器） | B · P0 Python（连续流缓存） | C_audio · B + Rust PyO3/SIMD 音频 |
|---:|---|---|---|
| **C=16 / 32** | CPU `32.6% / 68.2%` · 100% 交付 | CPU **`13.1% / 24.7%`** · 100% 交付 | CPU **`6.1% / 11.6%`** · 100% 交付 |
| **C=64** | **CPU `99.5%` 撞墙** · lag P99 `92.9 ms` · 出站 `79.5%` | CPU **`45.4%`** · lag P99 `0.9 ms` · 99.9% 交付 | CPU **`22.2%`** · lag P99 `0.9 ms` · 100% 交付 |
| **C=128** | （C96 崩溃：出站 `28.3%`，间隔 P99 `1225 ms`） | CPU **`85.0%`** · lag P99 `1.5 ms` · 100% 交付 | CPU **`42.7%`**（腰斩）· lag P99 `1.3 ms` · 100% 交付 |
| **C=192** | — | **CPU `97.8%` 撞墙** · lag P99 `81.0 ms` · 出站 `80.2%` | CPU **`62.1%`** · lag P99 `2.1 ms` · 99.9% 交付 |
| **C=256 / 320 / 384** | — | C256 **`99.6%` 雪崩**（出站 `38.5%`） | C256 **`80.8%`** · C320 **`95.6%` 临界** · C384 **`99.3%` 撞墙** |
| **单核稳态上限** | **~45 路** | **~145 路（P0 3.2×）** | **~300 路（较 B 再翻倍 2.1×）** |

<a id="fig-34"></a>

**图 1　全双工语音高并发（C=128 单核）Python 痛点与重构后流水线回放**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    subgraph Before["Before · 现状单核 C=128 痛点"]
        B1["入站音频占 55% CPU（4T GIL 退化 -30.5%）"] --> B2["DuplexJournal 二次 JSON 序列化占 16–22%"] --> B3["asyncio 事件循环饱和 · lag P99 81–93ms · 出站掉音"]
    end
    subgraph After["After · P0 + 轨道 B PyO3/SIMD 预期"]
        A1["PyO3+SIMD 融合 6–9μs/块（音频仅占 10.9%）"] --> A2["同进程单主 event_guard + 单次 JSON 估算"] --> A3["C=128 CPU 42.7% · lag P99 1.29ms · 单核上限 45→145→300 路"]
    end
    Before -->|"P0 连续流 + journal 去重 + P1 PyO3 融合"| After
```

**撞墙点 `py-spy` 归因**：`B @ C=128/192` 音频占 **55.0%/54.0%**（JSON 15.6%/22.5%、WS 11.3%/10.5%、`asyncio` 14.2%/10.5%、`journal` 3.9%/2.6%）；`C_audio @ C=320` 音频降至 **10.9%**，瓶颈完全转移至 **JSON 42.6% + WS 21.4% + `asyncio` 21.4%**（`journal` 3.6%）。

> **P2 全双工迁入 Rust 前端的实测门禁（防止过度重构）**：[`DuplexEventJournal.record()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L120) 每帧对 64 kB dict 多做一次 `json_byte_len()`（相邻 [`delivery.py#L136`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L136) 已直接计长），令上文 42.6% JSON 占比混入二次序列化税。**动工 P2 前须先补测「P0（`journal` 去重 + `orjson`/`uvloop`）+ P1 音频核」的真实上限**，并与单机 8 卡 GPU 最大会话数对照——仅当单核 CPU 仍先于 GPU 撞墙、或为合流上游 `#74449` 单端口时，才将全双工编排迁入轨道 A。

**3. 上游 Rust 底座复用红利（轨道 A / B 协同依据，明细见 [2.1](#benefits)）**　上游前端默认化（`#72769`）10K Chat 吞吐 **`5.16×`** / TTFT **`-10.2×`**、`vllm-mm-cache` **`17.6–308×`** 兼省 `+768.6 MiB` RSS；后端 AR 调度（`#66862`）**`5.2–6.3×`**、`vllm-kv-cache`（`#72882`）**`11.3–44.3×`**（端到端 P99 ITL **`-54.7% ~ -65.9%`**）。

<a id="architecture"></a>

## 2. 总体目标架构、边界权衡与模块决策

<a id="benefits"></a>
<a id="upstream-model"></a>

### 2.1 上游 vLLM 双轨架构与复用基线

截至 **2026-12-17**，上游 `vllm` 已确立双轨格局：前端轨 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 已合入默认 `auto`（`abort`、零 PyO3），内核轨 [`#66862`](https://github.com/vllm-project/vllm/pull/66862) 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875)/[`#72882`](https://github.com/vllm-project/vllm/pull/72882) 评审中（`unwind`）。上游 Q4 Roadmap（[`#61024`](https://github.com/vllm-project/vllm/issues/61024)）明确 **`EngineCore loop / Executor` 与 `GPU Worker & Model Runner` 永久留 Python**（MRV2 由 `#63439` 扁平化优化）；[`#74422`](https://github.com/vllm-project/vllm/pull/74422)/[`#74449`](https://github.com/vllm-project/vllm/issues/74449) 中的 `"supervised worker"` 指被托管的 Rust 前端子进程。

<a id="fig-30"></a>

**图 2　上游 vLLM 双轨 Rust 架构：前端已默认化，后端内核评审中，Worker / Model Runner 永久留 Python**（与图 3 对称；独立高清 SVG 渲染）

```mermaid
flowchart TB
    L["Python 薄启动与裁决 · auto + --dry-run (#72401/#72769)"] -.-> R["vllm-cmd / vllm-server (已合入 Rust, panic=abort)"]
    EXT["下游单端口扩展入口 (#74422/#74449 托管前端子进程, 评审中)"] -.-> R
    R --> C["vllm-chat · llm-multimodal + #73214 Provider"]
    C --> T["vllm-text → vllm-llm + #53454 流式会话"]
    T --> Z["vllm-engine-core-client · ZMQ / Msgpack"]
    C -.-> M["vllm-shm-object-storage (Ingress 写) + vllm-mm-cache (已合入)"]
    subgraph EC["EngineCore 进程（Python loop / Executor + 轨道 B Rust 内核）"]
        K["轨道 B · rust_core (#66862 5.2×) + vllm-kv-cache (#72882 11.3–44.3×) (评审中, unwind)"]
        EX["Python EngineCore loop & MultiprocExecutor（永久留 Python）"]
        K <-->|进程内薄 PyO3| EX
    end
    Z <-->|ZMQ 控制帧 + SHM 句柄| K
    EX -->|单卡同进程 / 多卡 IPC 下发 SchedulerOutput| E["Python Worker & Model Runner (永久留 Python · MRV2)"]
    M -.->|Ingress 单写多读 SHM| E
    E --> D["原生设备库 · PyTorch / CUDA Graph / Triton / FlashInfer / NCCL·NIXL"]
    classDef rs fill:#e3f6ef,stroke:#168773,color:#0d4b40
    classDef wip fill:#fff4e0,stroke:#d97706,stroke-dasharray:5 3,color:#854607
    classDef py fill:#e8f3fe,stroke:#2563eb,color:#15436e
    classDef hw fill:#eef2f6,stroke:#64748b,color:#334155
    class R,C,T,Z,M rs
    class EXT,K wip
    class L,EX,E py
    class D hw
```

| 类别 | 上游组件与 PR / RFC | 实测红利与 Omni 协同策略 |
|---|---|---|
| **已合入 Rust** | `vllm-cmd/server/chat/text/llm/client`（`#40848`/`#43469`/`#43774`/`#72769`）、[`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache)（`#67902`–`#73144`、`#68672`） | 前端 10K Chat **`5.16×`** / TTFT **`-10.2×`**、Mock **2.1M out tok/s**；MM 缓存 **`17.6–308×`**、砍 `+768.6 MiB` 冗余 RSS。**直接编译复用**，Omni 仅补 Egress 读端与 Schema 严校验（防 `#68343`） |
| **评审中 Rust** | 轨道 A：`#74422`/`#74449`、`#53452`/`#53454`、`#69115`、`#73214`；轨道 B：`#66862`（+`#66889` `xgrammar`）、`#72875`/`#72882` | 调度 **`5.2–6.3×`**、`xgrammar` **`6.8×`**、KV **`11.3–44.3×`**（端到端 P99 ITL **`-54.7% ~ -65.9%`**）。**P2 里程碑门控对接**，延期由 P1 `#43774` 原型 + Python 全双工兜底 |
| **永久 Python/GPU** | `frontend_selection.py`、`Executor`、`Model Runner`；传输 PR `#72064`（8T `copy_`）、`#73430`（按需溢出）、`#68400`（静态大槽警示） | 遵循上游传输实战经验；Omni 增量集中在 **Multi-Stage DAG 与 Egress 大媒体流水线** |

<details>
<summary>展开查看：上游 vLLM 各已合入与待合入 PR / RFC 官方实测明细（核自 2026-12-16）</summary>

| PR / RFC 与状态 | 测试环境与负载 | 上游官方实测收益 |
|---|---|---|
| **已合入 · Rust 前端默认化** [`#40848`](https://github.com/vllm-project/vllm/pull/40848) · [`#43283`](https://github.com/vllm-project/vllm/pull/43283) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769)（[`#40846`](https://github.com/vllm-project/vllm/issues/40846)） | `Qwen3-0.6B`，4×GB200 DP=4，`c=1024` | Decode 流式：`559.79 req/s` / P50 TTFT `50.51 ms`（对比 4 进程 Python `+10%` / TTFT 降 **`3.3×`**）；10K Chat 预热：`837.00 req/s` / P50 TTFT `596.92 ms`（吞吐 **`5.16×`**、TTFT 降 **`10.2×`**，超 32 进程 Python） |
| **已合入 · 前端极限吞吐（`mimalloc`）** [`#43469`](https://github.com/vllm-project/vllm/pull/43469) | GB200 DP=4，Mock & `Qwen3-0.6B` | Mock 天花板 **`2.06M–2.13M out tok/s`**（相对 Python `4.5–5.0×`）；真实 `(32, 512)` 吞吐 **`+26.4%`** |
| **已合入 · 多模态 SHM 缓存四部曲** [`#67902`](https://github.com/vllm-project/vllm/pull/67902) · [`#68476`](https://github.com/vllm-project/vllm/pull/68476) · [`#70942`](https://github.com/vllm-project/vllm/pull/70942) · [`#72617`](https://github.com/vllm-project/vllm/pull/72617) · [`#73144`](https://github.com/vllm-project/vllm/pull/73144) | `Qwen3-VL-4B`，1×GB200，256² & 720p | 100% 哈希命中：`preprocess_image_ms` `10.159 → 0.010 ms`（总预处理 **`17.6×`**）；100% UUID 命中：`media_fetch_ms` `0.586 → 0.011 ms`（总预处理 **`0.035 ms` / `~308×`**，端到端均值 `-8.4%`） |
| **已合入 · 跳过冗余引擎 LRU 缓存** [`#68672`](https://github.com/vllm-project/vllm/pull/68672) | `Qwen3-VL-2B`，GB10，64 张 `1024²` | EngineCore RSS 增长 **`+768.6 MiB → +0.2 MiB`** |
| **评审中 · Rust `KVCacheManager`** [`#72875`](https://github.com/vllm-project/vllm/issues/72875) · [`#72882`](https://github.com/vllm-project/vllm/pull/72882) | 100K 前缀微基准 & 真实 GPU 服务 | CPU 查找/分配/释放 **`11.3–44.3×`**（`full 12.1×`、`hybrid-mamba 28.2×`、`dsv4 44.3×`）；端到端 `16K c=64` **P99 ITL `-54.7%`**（64 MiB MQ 对照 **`-65.9%`**、吞吐 **`+40.3%`**）、`32K c=128` TTFT P50 **`-23.2%`** |
| **评审中 · Rust EngineCore + `xgrammar`** [`#66862`](https://github.com/vllm-project/vllm/pull/66862) · [`#66889`](https://github.com/vllm-project/vllm/pull/66889) | `Qwen3-0.6B` `c=1024` & `DSV4.1 + Mooncake` | 1024 并发调度 `8.97/10.37 → 1.71/1.90 ms`（**`5.2–5.5×`**）；128K SHA-256 **`9.6×`**；4 投机 `grammar_bitmask` **`119 → 17.6 ms`（`6.8×`）**；端到端吞吐 `+6.1–8.8%`、TTFT `-16–17%` |
| **评审中 · Python SHM 传输优化与警示** [`#73430`](https://github.com/vllm-project/vllm/pull/73430) · [`#72064`](https://github.com/vllm-project/vllm/pull/72064) · [`#68400`](https://github.com/vllm-project/vllm/pull/68400) | TP4/8 图像广播 & `0.13–4.29 GiB` 拷贝 | `#73430` 按需溢出广播 **`1.4–3.04×`**（`2048²` P99 ITL `-13.7%`）；`#72064` 8T `copy_` **`5.2–6.4×`**；`#68400` 扩静态槽至 6 GiB 端到端仅 `+0.8%` 且 `cudaHostRegister` 耗 `0.17 s/GiB` |

</details>

<a id="architecture-1"></a>

### 2.2 vLLM-Omni 终极目标架构

与 **[图 2](#fig-30)** 保持 1:1 对称，按 **前端、Stage/EngineCore、Worker** 三类物理进程切分（模块归属与门禁统一见 [2.4](#decision)）：

<a id="overall"></a>

<a id="fig-12"></a>

**图 3　vLLM-Omni 终极目标架构：前端单端口 + EngineCore/Stage 控制面 + 独立/多卡 Python Worker**（绿实线 = 复用上游已合入，绿虚线 = 跟踪上游评审中，橙实线 = Omni 新增 Rust，蓝/灰 = 永久 Python/原生库；独立高清 SVG 渲染）

```mermaid
flowchart TB
    U["[对齐上游] Python 薄启动器 · frontend_selection / 插件注册 (保持 Python)"]
    A0["[Omni 新增] vllm-omni-rs 单端口编译装配 · 组合上游 #43774/#74449 (Rust, abort)"]
    U --> V1
    A0 -.->|编译组合| V1
    subgraph FE["轨道 A · 单端口前端与编排进程 vllm-omni-rs (panic=abort · 零 Python · 无 C 软编)"]
        V1["[复用] vllm-cmd / vllm-server (已合入 Rust)"]
        O1["[Omni 新增] omni-api-routes · TTS/图像/视频/全双工 WS (Rust)"]
        V2["[复用] vllm-chat / llm-multimodal (已合入 Rust)"]
        O2["[Omni 新增] omni-media-pipeline · 音频 SIMD (独立阻塞池) + 轻量 fMP4 封装 (Rust)"]
        V3["[复用] vllm-text → vllm-llm (已合入 Rust)"]
        O3["[Omni 新增] omni-orchestrator + coordinator-client · DAG / 原子打断 / 路由订阅 (Rust)"]
        V4["[复用] vllm-engine-core-client · ZMQ/Msgpack (已合入 Rust)"]
        O4["[Omni 新增 · rust-common] omni-wire-schema · 96B 定长句柄防 #68343 (Rust)"]
        M1["[复用+双向] vllm-shm-object-storage + omni-shm-protocol (Ingress 写 / Egress 读)"]
        M2["[复用] vllm-mm-cache · 多模态主机缓存 (已合入 Rust)"]
        V1 --> V2 --> V3 --> V4
        O1 --> O2 --> O3 --> O4
    end
    COORD["独立/单机同进程轻量协调服务 · omni-coordinator（多前端副本防脑裂）"] -.->|版本化路由快照| O3
    subgraph STAGE["后端 Stage / EngineCore 进程（轨道 B 调度/KV 内核 + Python Executor · unwind）"]
        S1["[复用上游] Rust AR Scheduler · #66862 (5.2×) 经公开钩子组合，不双链 .so"]
        S2["[Omni 新增] omni-diffusion-scheduler · 通用队列/热槽/CFG·SP/96B 句柄透传"]
        K1["[复用上游] vllm-kv-cache · #72882 (11.3–44.3×) 离散前缀缓存"]
        K2["[Omni 新增] omni-worldkv · 6-DoF 位姿检索/Rewind + CUDA Event 延迟回收"]
        EX["Python Stage / MultiprocExecutor 胶水与算法 Cache 钩子（Cache-DiT / TeaCache）"]
        S1 <--> EX
        S2 <--> EX
        K1 <--> EX
        K2 <--> EX
    end
    subgraph WK_PROC["Python Worker & Model Runner 进程（单卡共进程 / 多卡 TP·SP·CFG 独立子进程）"]
        C1["[Omni 新增] omni-stage-connector（Worker 侧 Egress SHM 写端 / RDMA 票据）"]
        W["Python Worker & Model Runner · 538k 行模型 / GPU .contiguous() / 优先 GPU NVENC 直编"]
        D["成熟原生设备库 · PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / NVENC·独立软编池"]
        C1 <--> W --> D
    end
    V4 <-->|ZMQ 控制 + 96B 句柄| S1
    O4 <-->|ZMQ 控制 + 96B 句柄| S2
    EX <-->|单卡 PyO3 / 多卡 IPC 下发 BatchPlan & 透传第一跳句柄| W
    M1 <-.->|双向 SHM（Ingress 写 / Egress 读 · 96B 句柄）| C1
    classDef rs fill:#e3f6ef,stroke:#168773,color:#0d4b40
    classDef rswip fill:#ecfaf5,stroke:#168773,stroke-dasharray:5 3,color:#0d4b40
    classDef omni fill:#fff4e0,stroke:#d97706,color:#854607
    classDef py fill:#e8f3fe,stroke:#2563eb,color:#15436e
    classDef hw fill:#eef2f6,stroke:#64748b,color:#334155
    class V1,V2,V3,V4,M1,M2 rs
    class S1,K1 rswip
    class A0,O1,O2,O3,O4,COORD,S2,K2,C1 omni
    class U,EX,W py
    class D hw
```

<a id="cross-lang"></a>

### 2.3 重构对比、语言选型与边界铁律

<a id="fig-37"></a>

**图 4　全系统重构对比：旧结构痛点（上） → 新 3 类进程与 3 类跨语言交界（下）**（蓝 = 跨进程消息，紫 = 同进程 PyO3，灰 = 原生设备库，绿虚线 = 零拷贝 SHM/RDMA；独立高清 SVG 渲染）

```mermaid
flowchart LR
    subgraph FE["1. 前端进程 · vllm-omni-rs (纯 Rust)"]
        FE1["HTTP/WS 接入 · 音频融合 · 多阶段编排 · 全双工打断"]
    end
    subgraph ST["2. Stage 控制进程 (Python 壳 + Rust 核)"]
        ST_PY["Python Executor + 策略钩子"]
        ST_RS["Rust 调度器 / KV / WorldKV"]
        ST_PY <-->|"同进程 PyO3 (unwind)"| ST_RS
    end
    subgraph WK["3. Worker 执行进程 (Python 模型 + Rust 写端)"]
        WK_PY["Python Worker & Model Runner (538k 行模型)"]
        WK_RS["Rust 连接器 (SHM 写端 / RDMA 租约)"]
        DEV["原生设备库 · PyTorch / CUDA / NVENC / OpenSSL / RDMA"]
        WK_PY <-->|"同进程 PyO3 (unwind)"| WK_RS
        WK_PY -->|"原生调用"| DEV
    end
    FE <-->|"跨进程 ZMQ + 96B 句柄"| ST_PY
    ST_PY <-->|"Python IPC (BatchPlan ↔ 水位)"| WK_PY
    FE <-.->|"双向 SHM 零拷贝 (Ingress写 / Egress读)"| WK_RS
    WK_RS -.->|"Stage 间 P2P 直连 (SHM / RDMA，不绕前端)"| WK_RS
```

<a id="lang-choice"></a>

#### 为什么 3 类进程选这 3 种语言形态？

| 进程 | 形态 | 核心权衡 | 为什么不选另一极端 |
|---|---|---|---|
| **1. 前端** `vllm-omni-rs` | **纯 Rust**（`abort`） | 50 Hz 音频与数百并发长连接撞穿单核 `asyncio`+GIL，须彻底脱 Python | 留 Python 照样卡死；把 C `libx264` 塞入 `abort` 进程又会放大崩溃半径，故软编外置 |
| **2. Stage**（AR / Diffusion） | **Python 壳 + Rust 核**（`unwind`） | ① 单卡 `UniProc` 同进程直调零 IPC；② 对齐上游 `#66862`/`#72882` 嵌入 `EngineCore`；③ 稳定账本沉 Rust，高频 `Cache-DiT`/`TeaCache` 留 Python；④ 每步仅 1 次批级 FFI | 强拆纯 Rust 进程会逼单卡多一跳 IPC、重造 `Executor` 且改算法须重编 wheel，零收益高维护 |
| **3. Worker**（单/多卡） | **Python 模型 + 薄 Rust 写端 + 原生库** | 538k 行 PyTorch 模型与 CUDA/Triton/NVENC/OpenSSL/RDMA 属原生生态；仅抽薄 Rust 核管 Egress SHM 与 RDMA 租约 | Rust 重写模型或密码学/驱动毫无算力收益且脱离上游生态 |

<a id="principles"></a>
<a id="boundary-rules"></a>

#### 3 类跨语言边界铁律与永久非目标

| 边界 | 发生位置 | 交互机制 | 硬约束（参照上游 [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md)） |
|---|---|---|---|
| **① 跨进程消息** | 前端 ↔ Stage；前端 ↔ 软编池 | ZMQ / UDS 控制帧 + 96B SHM 句柄 | 大张量绝不进消息拷贝；双向 Schema 字段数严校验（防 `#68343`） |
| **② 同进程 PyO3** | Stage 调调度/KV；Worker 调写端 | 薄 PyO3（`unwind`）+ `allow_threads` | 整批/整块调用；**绝不长期持 `PyObject`**；显式 `release()`；`unwind` 拦 panic，禁传 GPU 裸指针；**禁在 `vllm-omni-native.so` 中静态双链上游核** |
| **③ 原生设备库** | Worker 计算、硬编、校验与跨机 | PyTorch / CUDA / NVENC / OpenSSL / RDMA | **永久非目标**：538k 模型、设备原生库与高频算法 Cache 策略永久不迁 Rust；不承诺跨 Worker 迁模型现场 |

<details>
<summary>展开查看：全系统 12 条跨语言交互审计清单（研发对接用）</summary>

| # | 调用方 | 被调方 | 边界 | 交互与数据 | 关键约束 |
|---:|---|---|---|---|---|
| 1 | `frontend_selection.py`（Py） | `vllm-omni-rs`（Rust） | 启动 | `subprocess` + stdin + 32B 密钥 fd | 一次性裁决，禁经环境变量传密钥 |
| 2 | `vllm-omni-rs`（Rust） | Stage `Executor`（Py） | IPC | ZMQ + `omni-wire-schema` + 96B 句柄 | 星型控制；未知/缺失字段 fail-fast |
| 3 | `vllm-omni-rs`（Rust） | Worker（Py） | SHM | 上游 `vllm-shm-object-storage`（Ingress） | 兼容 macOS ≤ 30B SHM 名 |
| 4 | Worker `omni-stage-connector` | 前端 / 独立软编池 | SHM | `omni-shm-protocol`（Egress 透传） | 显式 `release()` + 位图 + TTL 轮换 |
| 5 | `vllm-omni-rs`（Rust） | 独立软编池（C/PyAV） | UDS | 96B 句柄 ↔ 百 KB H.264 NAL | 仅无 NVENC 卡启用；崩溃不击穿前端 |
| 6 | 前端 `coord-client`（Rust） | `omni-coordinator`（Rust） | ZMQ | PUB/SUB 版本化路由快照 | 单机同进程，多前端独立防脑裂 |
| 7 | P1 过渡 Python API | `omni-audio-py`（Rust） | PyO3 | `decode_..._into` 放 GIL | 单核直调 / 批处理 ≤ 4T；P2 后退场 |
| 8 | Stage 0 `omni-ar-adapter` | 上游 `vllm._rust_*` | 钩子 | 上游公开钩子组合 | 禁静态双链上游 `.so` |
| 9 | Stage 1 `Executor` + Cache 钩子 | `omni-diffusion-scheduler` / `worldkv` | PyO3 | 批级 `BatchPlan` / `PoseQuery` | 两核内纯 Rust 互调；Cache 留 Py 回调 |
| 10 | Stage `MultiprocExecutor`（Py） | 多卡 Worker（Py） | IPC | 广播 `BatchPlan` ↔ 回传句柄与水位 | 单卡 `UniProc` 退化同进程直调 |
| 11 | Worker `Model Runner`（Py） | `omni-stage-connector-py`（Rust） | PyO3 | 槽位分配 / 96B 句柄 / RDMA 租约 | 只碰主机缓冲与元数据，不碰 GPU 指针 |
| 12 | Worker（Py/Rust） | PyTorch / CUDA / NVENC / OpenSSL / RDMA | 原生 | 算子、显存直编、SHA-256、P2P | 永久原生边界 |

</details>

<a id="decision-4"></a><a id="decision-1"></a>
<a id="decision"></a>

### 2.4 模块优先级决策总表与双轨门禁（SSOT）

| 模块 / 能力 | 终态来源与 Crate | 物理进程 / 轨道 | 阶段与门禁 | 决策依据 |
|---|---|---|---|---|
| **两跳透传与双向 SHM** | 上游 `vllm-shm-object-storage` + `rust-common/omni-shm-protocol` | Worker 写（B）↔ 前端读（A） | **P0 透传 → P2 双向统一**（性能） | P0 先拿 **B2 `12.7×`**；补齐上游缺少的 Egress 读端与 96B 句柄 |
| **实时世界模型视频编码** | P0 `ultrafast` → P1/P2 **GPU NVENC** / 独立软编池 | Worker GPU / 独立软编池 | **P0 止损 → P1/P2 硬件分流**（性能） | 软编占 `45.6–401.7 ms` 是真瓶颈，按 GPU 有无硬编分流 |
| **全双工音频融合核** | `rust-common/omni-audio-core` + 过渡壳 `omni-audio-py` | P1 API（B）→ P2 阻塞池（A） | **P1 主线**（性能已过关） | 实测 **`6.3–13.8×`**（4T **`32.3×`**），P2 零改动链入前端 |
| **单端口前端与路由** | 上游 `vllm-rs` + `vllm-omni-rs`/`omni-api-routes`/`omni-media-pipeline`/`omni-wire-schema` | 轨道 A 前端（`abort`） | **P1 先导 → P2 全双工合流**（上游 + 补测） | P1 借 `#43774` 吃单阶段与离线；P2 先过 `journal`+`orjson` 补测 |
| **DAG 编排与集群协调** | `omni-orchestrator` + `omni-coordinator` | 轨道 A（多前端协调独立） | **P2 → P3**（上游 + 一致性） | 声明式 DAG + 单主原子打断；多前端独立协调防脑裂 |
| **AR 调度与离散 KV** | 复用上游 `#66862` + `#72882` + 薄钩子 `omni-ar-adapter` | Stage 进程 | **P2**（上游门控） | P0 清 `fast_allocate` patch；P2 公开钩子组合，禁双链 `.so` |
| **连续位姿记忆（`WorldKV`）** | `omni-worldkv-core + -py` | Stage 进程（B） | **P2**（先过长时 Profile） | 6-DoF 检索与前缀缓存正交；淘汰绑 CUDA Event 完成水位 |
| **Diffusion 通用调度** | `omni-diffusion-scheduler` | Stage 进程（B） | **P3**（一致性） | 下沉通用队列/热槽/CFG·SP/透传；`Cache-DiT`/`TeaCache` 留 Py 钩子 |
| **跨阶段连接控制面** | `omni-stage-connector` | Worker 进程（B） | **P3**（一致性） | 统一 Egress SHM 写端与跨机 RDMA 显式租约 |
| **模型、权重校验与设备库** | **永久留 Python / 原生库** | Executor + Worker | **永不迁移** | 538k 模型保迭代敏捷；权重校验 10 行线程池 `8.43 GB/s` 已跑满硬件 |

**双轨立项门禁（A → B → C 分阶段归因）**：严格拆分算法/GPU 优化（`A → B`）与语言迁移（`B → C`），按 Amdahl 定律优先削减整条关键路径——① **性能门禁**（音频、全双工、`WorldKV`）：在基线 `B` 证明 CPU 瓶颈超阈且 `B → C` 达预设收益，否则停在 `B`；② **一致性门禁**（P3 通用调度/连接面/协调器）：须证跨语言净减负且尾延迟、内存与算法迭代敏捷度零回退；③ **等价门禁**：剔除预热报 P50/P95/P99/Max，状态机跑确定性种子**差分 fuzzing** 证逐位等价。

<a id="architecture-3"></a>

### 2.5 三层源码布局（唯一目录规范）

因 Cargo `[profile.*]` 与全局 allocator 按 Workspace 生效，采用**单向共享纯库 + 物理隔离双发布 Workspace**，按 `[P1] → [P3]` 渐进建包（`vllm_omni/` 保留模型、策略钩子、`Executor`、`omni-ar-adapter` 与 `frontend_selection.py`）：

```text
# 共享纯库：无独立发布产物，零 libpython，不绑 panic/allocator（被 A/B 单向路径引用）
rust-common/crates/
├── omni-wire-schema/                  [P1] 控制帧、96B 句柄与 Schema 黄金校验
├── omni-shm-protocol/                 [P1/P2] 双向环形 SHM、HMAC-128 与位图回收
└── omni-audio-core/                   [P1] 连续流 SIMD 重采样 + Base64 + G.711

# 轨道 A：单端口前端与编排（独立 Workspace，panic = "abort"，零 PyO3，锁定上游 tag）
rust-frontend/crates/
├── omni-api-routes/                   [P1→P2] 多模态与全双工 WS 路由（#43774 / #53452）
├── omni-media-pipeline/               [P2] 阻塞池音频处理 + 轻量 fMP4 封装（无 C 软编）
├── omni-orchestrator/                 [P2/P3] DAG 编排 + 单主全双工状态机
├── omni-coordinator/                  [P3] 集群协调服务 + 嵌入式只读订阅端
└── vllm-omni-rs/                      [P1→P2] 编译组合上游 vllm-rs 的单端口二进制

# 轨道 B：后端控制内核伴生包（独立 Workspace，panic = "unwind"，maturin 纯 CPU 包）
rust-native/crates/
├── omni-audio-py/                     [P1 过渡] 包装 omni-audio-core（P2 合入前端后退场）
├── omni-worldkv-core/ + -py/          [P2] 6-DoF 位姿检索 + Rewind + 延迟回收
├── omni-diffusion-scheduler/ + -py/   [P3] 通用调度热槽/CFG·SP/透传（Cache 留钩子）
└── omni-stage-connector/ + -py/       [P3] Worker Egress SHM 写端 + 跨机 RDMA 票据
```

<a id="modules"></a>

## 3. 核心模块详细设计（原结构 → 重构目标）

以下相对路径默认位于 `vllm_omni/` 下，按请求流聚焦「现状源码 → 改造目标」。

<a id="services"></a>

### 3.1 前端与编排重构：单端口纯 Rust `vllm-omni-rs`

<a id="fig-39"></a>

**图 5　3.1 前端进程 `vllm-omni-rs` 内部架构与重构后请求流**（绿 = 复用上游，橙 = Omni 新建，红虚线 = 外部隔离进程；独立高清 SVG 渲染）

```mermaid
flowchart LR
    CLI["客户端 HTTP/WS"] <--> SRV["[复用上游] vllm-server + #43774 router_extension"]
    SRV --> CHAT["[复用上游] vllm-chat / tokenizer"]
    SRV --> RT["[Omni新建] omni-api-routes"]
    RT --> AUDIO["[Omni新建] omni-audio-core 阻塞池"]
    AUDIO --> ORCH["[Omni新建] omni-orchestrator (DAG/journal/epoch)"]
    RT <--> ORCH
    CHAT --> ECC["[复用上游] engine-core-client"]
    ORCH <--> ECC
    ORCH -.-> IN_SHM["[复用上游] vllm-shm-object-storage (Ingress)"]
    OUT_SHM["[Omni新建] omni-shm-protocol (Egress读)"] -.-> MUX["[Omni新建] omni-media-pipeline (fMP4)"]
    MUX --> RT
```

| 子模块 | 现状源码与痛点 | 重构目标 |
|---|---|---|
| **HTTP / WS 接入** | `entrypoints/openai/api_server.py`（172 KB）+ `serving_*.py` + `duplex/websocket.py`：单核事件循环 ~300 路撞墙 | `vllm-omni-rs`（`vllm-server` + `omni-api-routes`）同端口接文本与 `/v1/images`、`/v1/videos`、`/v1/realtime` |
| **入站音频**（[3.1.1](#services-1)） | `duplex/audio_encoding.py`、`engine/duplex/audio.py`、`live/audio.py`：逐块建滤波器失真 2652 LSB、GIL 负扩展 | `omni-audio-core` 整链融合 + 跨块保状态（≤ 1 LSB），跑在前端**独立有界阻塞池** |
| **DAG 与打断**（[3.1.2](#services-4)） | `engine/orchestrator.py` + `duplex_orchestrator.py` + `duplex/delivery.py`：二次 JSON 税、打断缺水位、大载荷绕前端 | `omni-orchestrator`（声明式 `StageGraph`）：控制星型 + Stage 间 P2P 直连；单主原子 `journal/epoch` |
| **集群协调** | `distributed/omni_coordinator/omni_coordinator.py`：`fork` 派生，多前端易路由脑裂 | `omni-coordinator` 服务端（ZMQ PUB/SUB 快照）+ 前端无锁 `ArcSwap` 订阅端 |

<a id="services-1"></a>

#### 3.1.1 音频处理核（`omni-audio-core`）

- **跨块保状态**：`AudioStreamResampler` 跨块保留延迟线与全局 `Arc` 只读系数表（`reset()` 打断清状态、`flush_into()` 流末补尾），24→16 kHz 误差从 **2652 LSB** 降至 **0 LSB**（验收 ≤ 1 LSB，`int16` 刻度）。
- **零分配融合**：`decode_base64_and_resample_into` / `decode_pcm_and_resample_into(..., out: &mut [f32]) -> Result<usize>` 单次完成 `Base64 → G.711/PCM16 → f32 → SIMD 多相 FIR`；过渡期 PyO3 单核直调或批处理 `≤ 4T`，P2 并入前端阻塞池后消灭 FFI。

<details>
<summary>展开查看：4 类输入采样率的多相滤波器参数（目标 16 kHz）</summary>

按仓库公式（约分后 `20 × max(up, down) + 1` 抽头），输出样本数上界 `ceil(in_samples * up / down) + max_delay`：

| 采样率 | up / down | 抽头数 | 要点 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 融合 `Base64 + G.711 (μ/A-law) + FIR`，`4.32 μs`，≤ 1 LSB |
| 24 kHz | 2 / 3 | 61 | 全双工主链路，`6.19 μs`，支持显式 `flush_into()` |
| 44.1 kHz | 160 / 441 | 8821 | 大表全局 `Arc` 只读共享，`9.03 μs` |
| 48 kHz | 1 / 3 | 61 | 整数 3:1 降采样专用 SIMD 快路径 |

</details>

<a id="services-3"></a><a id="orchestrator-design"></a><a id="coordinator-design"></a>
<a id="services-4"></a>

#### 3.1.2 全双工打断原子语义与重连边界

在前端同进程单主临界区内闭合打断与回放（**[图 6](#fig-21)**）：① 原子递增 `epoch` 并广播 `Cancel(req_id, epoch)`，下游 Stage 持久记 **`min_valid_epoch`** 丢弃迟到旧块；② 限制单连接未确认出站音频 **`≤ 2` 块（500 ms）**，防内核 TCP 缓冲积压旧音；③ 断线亲和回原实例，校验令牌与代次后按序重放 `journal`，中途遇新打断立即切新 `epoch`。

<a id="fig-21"></a>

**图 6　单主原子语义下的全双工语音请求、打断与回放路径**

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 前端单主进程（API + 编排 + journal + epoch）
    participant W as 后端 Stage / Worker
    C->>S: WebSocket 音频与控制（打断 / 会话事件）
    S->>S: 阻塞池执行音频融合（omni-audio-core）
    S->>W: 提交模型输入或广播 Cancel(epoch)
    W-->>S: 返回音频结果（附 response_id 与 epoch）
    S->>S: 原子临界区：校验 epoch 未失效 → 写入 journal
    S-->>C: 按序发送音频（受 ≤2 块 in-flight 窗口流控）
    C->>S: 确认已消费序号（ACK）
    S->>S: 按确认水位回收 journal
```

<details>
<summary>展开查看：断线重连首期承诺与非首期范围</summary>

| 场景 | 首期承诺 | 非首期范围 |
|---|---|---|
| 原前端存活断线重连 | 令牌有效且日志覆盖缺失序号时，亲和回原实例轮换令牌并重放 | 日志超限后的全量重同步 |
| 多前端水平扩展 | L7 按会话亲和回原实例 | 跨实例迁移在途推理现场 |
| 并发重连 / 旧连接迟到 | 代次与租约隔离，激活失败回滚 | 多实例共享租约与持久化日志 |
| Worker 退出 / 状态丢失 | 明确终止会话并返回原因 | 一致快照、KV 与 VAE 恢复 |

</details>

<a id="backend-ar"></a><a id="backend-diffusion"></a><a id="backend-worldkv"></a><a id="backend-connector"></a>
<a id="services-5"></a>

### 3.2 后端重构：Stage 控制核与视频硬件分流

下表仅列后端**实际改造的控制面模块**（538k 行模型与权重校验按 [2.4](#decision) 留 Python/原生层；完整分层见 **[图 7](#fig-36)**）：

| 模块 | 进程 | 现状源码与痛点 | 重构目标 |
|---|---|---|---|
| **AR 调度与离散 KV** | Stage | `core/sched/omni_ar_scheduler.py`（8.4k 行）+ `fast_allocate.py`：子类覆写 + monkey-patch 侵入上游 | 清 `fast_allocate` patch，经薄 `omni-ar-adapter` 调上游 `#66862`/`#72882` 公开钩子（不双链 `.so`） |
| **Diffusion 通用调度** | Stage | `diffusion/sched/`（`step_scheduler.py`/`request_scheduler.py`）与 `diffusion/cache/*` 耦合 | 通用队列/热槽/CFG·SP/透传下沉 `omni-diffusion-scheduler`；`Cache-DiT`/`TeaCache` 留 Python 钩子 |
| **连续位姿记忆（`WorldKV`）** | Stage | `experimental/ar_diffusion/worldkv.py` + `diffusion_kv/manager.py`：纯 Python 检索；Stage 无 CUDA Context 易踩脏 GPU | 独立核 `omni-worldkv`（过 Profile 门禁后）：6-DoF 近邻检索 + Rewind；淘汰槽入延迟队列，等 Worker 回传 **`completed_step_watermark: u64`** 安全释放 |

<a id="fig-36"></a>

**图 7　3.2 后端进程内部架构：Stage 控制进程 + Worker 执行进程与视频硬件分流**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    IN["来自前端：ZMQ 控制帧 + 96B SHM 句柄"]
    subgraph STAGE_PROC["Stage 控制进程"]
        EX["Python Stage / MultiprocExecutor + 算法策略钩子"]
        RS_S["Rust 控制核：AR 钩子复用(#66862/#72882) · Diffusion 通用调度 · WorldKV"]
        EX <-->|"同进程批级 PyO3 (unwind)"| RS_S
    end
    subgraph WK_PROC["Worker 执行进程"]
        WK["Python Worker & Model Runner（538k 行模型 · 永久留 Python）"]
        CONN["Rust 连接器写端：omni-stage-connector（SHM 写端 / RDMA 租约）"]
        DEV["原生设备库：PyTorch · CUDA · NVENC · OpenSSL 线程池 · RDMA"]
        WK <-->|"同进程 PyO3 (unwind)"| CONN
        WK --> DEV
    end
    IN <--> EX
    EX <-->|"单卡直调 / 多卡 IPC：下发 BatchPlan ↔ 回传 96B 句柄与完成水位"| WK
    classDef rs fill:#fff1d3,stroke:#b78120,color:#583e12
    classDef py fill:#e5eef9,stroke:#396b99,color:#163450
    class RS_S,CONN rs
    class IN,EX,WK,DEV py
```

<a id="services-2"></a>

#### 3.2.1 实时视频编码：按 GPU 有/无 NVENC 硬件分流

由于 **A100 / H100 / H200 / B200 无 NVENC 硬编引擎**（仅 L4 / L20 / L20X / L40S / RTX 具备），按硬件分流：

| 硬件 / 场景 | 现状瓶颈 | 重构目标 | 收益 |
|---|---|---|---|
| **有 NVENC 卡**（L4/L20/L40S/RTX） | 13.71 MiB RGB 跨两跳 → 主机软编 `45.6–401.7 ms` | Worker **GPU 显存内 RGB→NV12 + NVENC 直编**，跨进程仅传百 KB NAL，前端封 fMP4（上线核查会话配额） | 消灭 D2H、大 SHM 与主机软编 |
| **无 NVENC 卡**（A100/H100/H200/B200） | 13.71 MiB RGB 进主机 `libswscale` + `libx264` 拖垮在线连接 | Worker **GPU 先转 `YUV420p`** → 96B 句柄交**独立软编子进程池**（`slice-threads`）→ UDS 回传 NAL 并 `release()` | 带宽减半（`6.86 MiB`）、去 `libswscale`、隔离崩溃 |
| **离线浮点帧**（Wan / Flux） | 传 `float32`（854 MiB）到主机量化 | Worker **GPU 直接量化 `uint8`** + 按需 SHM 8T `copy_` 透传 | 砍 **75% PCIe**（`214 MiB`） |

<a id="transport"></a>

### 3.3 进程间共享内存、序列化与跨机连接重构

<a id="transport-1"></a>

#### 3.3.1 源码改造清单与「复用上游 vs 新建」边界

数据路径从 **4 次拷贝 + 双轨 SHM（`35.63 ms`）** 收口为 **1 次写入 + Stage 跳过 `unpack` 透传 96B 句柄（P0 B2 `2.81 ms`、离线 400 MiB `73.9 ms`）**（**[图 8](#fig-15)**）：

<a id="fig-15"></a>

**图 8　3.3 跨进程双向共享内存与线协议重构：4 次拷贝（上） → 1 次写入 + 96B 透传（下）**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    subgraph Ring["同机共享区 · omni-shm-protocol"]
        K["32B 握手密钥与位图/代次元数据"]
        D["64B 原子槽头 + 对齐张量字节"]
    end
    W["Worker 进程（写入 1 次）"] -->|"1. 写入连续数据"| D
    W -->|"2. 发 96B 签名句柄"| S["Stage 进程（跳过 unpack 纯透传）"]
    S -->|"3. 原样转发句柄"| R["前端 / 独立软编池（读端）"]
    R -->|"4. 验签并零拷贝只读 mmap"| D
    R -->|"5. finally 显式 release() 原子 +1"| D
    W -->|"6. 位图回收 / TTL 代次轮换"| K
    classDef mem fill:#d9f1eb,stroke:#167966,color:#103c35
    class K,D mem
```

**1）现有 `vllm_omni/` 源码改造清单（全路径统一收口，P0 纯 Python 即拿 12.7×）**：

| 源码位置 | 现状痛点 | 改造动作 | 阶段 |
|---|---|---|---|
| [`lingbot_world/pipeline.py#_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378) | 非连续张量 `.cpu().numpy()` 触发 CPU 三通道交织（`6.97 ms`） | GPU 补 `.contiguous()`（无 NVENC 卡可直转 `YUV420p`） | P0 |
| [`diffusion/ipc.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) + [`data.py#L965`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/data.py#L965) + `diffusion_worker.py` | 默认关 `enable_registered_shm` 逐块建段；[接收即复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)且靠 `__del__` | 小块固定环槽、大块按需 SHM + 8T `copy_`；显式 `release()` 取代 `__del__` | P0→P2 |
| `multiproc_executor.py` + [`stage_diffusion_proc.py#L625`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625) + [`serialization.py#L109`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) | 强制 `unpack`；`_encode_ndarray` 调 `arr.tobytes()` 过 ZMQ | 识别透传句柄**跳过 `unpack`** 原样转发；内联小数组改 `memoryview` | P0 |
| [`stage_diffusion_client.py#L223`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) + [`video_api_utils.py#L1057`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057) + [`media_utils.py#L29`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) | 反序列化整块；默认软编 `401.7 ms` | 只读 `mmap`（`writeable=False`）；P0 切 `ultrafast` 并把 `release` 接入 `_QueuedChunk.on_consumed` 的 `finally` | P0→P2 |
| `omni_connectors/connectors/{shm,mooncake,nixl}_connector.py` | 与 `ipc.py` 双轨分裂；跨机缺统一租约回收 | 收口至 `omni-shm-protocol`（同机）与 `omni-stage-connector`（跨机 `RdmaTransferLease` + `AckRelease`） | P2/P3 |

**2）上游 `vllm` 复用 vs `vllm-omni` 新建边界（实查上游主干源码）**：

| 能力 | 策略 | 实查依据 |
|---|---|---|
| **Ingress（前端写输入 → 后端读）** | **复用上游** | Rust [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) + `vllm-mm-cache` 与 Python `shm_object_storage.py` 已完整覆盖 |
| **P0 环形缓冲与大张量模式** | **复用 / 遵循** | 复用上游双向 Python 模式，遵循 `#72064`（8T `copy_`）、`#73430`（按需溢出）、`#68400`（控容量） |
| **Egress Rust 读端（Worker 写 → 前端读）** | **新建** | **关键实查缺口**：上游 Rust `vllm-shm-object-storage` **仅有写端**，无读端与 PyO3 写端绑定，由 `omni-shm-protocol` 补齐双向 |
| **两跳句柄透传 + 严格字段校验** | **新建** | 上游仅一跳经 `MsgpackSerde`；Omni 在 `omni-wire-schema` 建 96B 定长句柄 + 字段数校验 |
| **位图回收 / TTL 代次轮换 / 孤儿清扫** | **新建** | 上游为严格 FIFO（单慢读者卡全环）；Omni 多路流式需 64B 槽头位图、硬 TTL 轮换与 sweeper |
| **同机 SHM + 跨机 RDMA 编排** | **新建** | `omni-stage-connector` 统一同机 96B 句柄与跨机 RDMA 租约（Stage 间 P2P 直传） |

<a id="transport-3"></a>
<a id="transport-2"></a>

#### 3.3.2 防泄漏、防卡死与容量治理

若按 600 MB 静态预留 4 通道 × 8 槽会将 `/dev/shm` 撑爆至 **19.2 GB**（`#68400` 同类教训）。重构后以 4 重机制兜底（**[图 9](#fig-16)**）：① 消费端 `finally` 显式 `release()`（长期持有须先拷私有副本）；② 按 `slot_id` 位图回收消除 FIFO 阻塞，池满或 > 32 MiB 自动切**按需一次性 SHM**；③ 存活协程漏释放超硬 TTL（如 30 s）切 **`generation + 1`** 新段，旧段排空后 `munmap`/`unlink`（严禁对活跃映射 `ftruncate` 防 `SIGBUS`）；④ 按需段 `omni_<pid>_<seq>` 读端打开即 `unlink`，后台 sweeper 清崩溃残留，小环与大段分离预算。

<a id="fig-16"></a>

**图 9　重构后共享内存槽位生命周期与代次自愈状态机**

```mermaid
stateDiagram-v2
    direction TB
    [*] --> Free
    Free --> Writing: 写者按位图分配 slot_id
    Writing --> Published: 写入完成，签发 96B 句柄
    Published --> Consuming: 读者验签并借用
    Consuming --> Free: 显式 release() 满足 reader_count
    Writing --> Fallback: 写超时 / 设备异常（保留映射）
    Published --> Stalled: 队列满或读者失联
    Consuming --> Stalled: 慢消费者 / 协程异常漏 release
    Stalled --> Free: 读者恢复释放 / 进程退出回收
    Stalled --> GenerationRotate: 超硬 TTL：建 generation+1 新段，旧段排空 unlink
    Stalled --> Fallback: 新块自动走按需 SHM（带 sweeper）或内联
    GenerationRotate --> Free: 切入新代次空闲槽
    Fallback --> [*]
```

<a id="transport-4"></a>

#### 3.3.3 线协议与防漂移（`omni-wire-schema`）

`rust-common/omni-wire-schema` 单源定义全部跨语言控制帧与句柄：① 帧头含魔数、版本、字段数与 Schema 指纹，未知/缺失字段立刻 fail-fast（防 `#68343`），CI 跑双向黄金字节回归；② 96B 句柄全字段 **HMAC-SHA256-128**（32B 密钥经握手 fd 分发），读端校验维数、偏移边界与 `monotonic_id`；③ 仅改标量元数据时只改控制帧，原样透传张量句柄。

<details>
<summary>展开查看：精确字节布局（64B 槽头 + 96B 句柄 + 按需段）与异常恢复矩阵</summary>

```text
WireEnvelope { magic: u32, proto_ver: u16, field_count: u16, schema_hash: u64, req_id, stage_id, epoch, payload }

// 1. 64B cache-line 对齐槽头（跨进程禁放标准 Mutex，Little-Endian）
ShmSlotHeader (64B, #[repr(C, align(64))]) {
    state: AtomicU32,            // 0=Free, 1=Writing, 2=Published(Release), 3=Stalled
    reader_count: AtomicU32,     // 读者 Acquire 校验，显式 release() 执行 AcqRel fetch_add(1)
    expected_readers: u32,       // reader_count >= expected_readers 后写者回收
    flags: u32,                  // 布局/色彩标志（RGB24 / YUV420p）
    slot_monotonic_id: u64,      // 与句柄 monotonic_id 强一致校验，防 ABA 与重复 release()
    _reserved: [u8; 40],         // 补齐 64B 消除伪共享
}

// 2. 96B 自然对齐定长句柄（零 padding：24 + 48 + 16 + 8 = 96B；pool_id 握手映射 ≤30B SHM 名兼容 macOS）
ShmTensorHandle (96B 定长) {
    offset: u64,                 // [0..8)   校验 offset + nbytes <= pool_size
    nbytes: u64,                 // [8..16)  连续字节长度
    monotonic_id: u64,           // [16..24) 防 ABA / 陈旧句柄
    shape: [u64; 6],             // [24..72) 最多 6 维
    hmac_tag: [u8; 16],          // [72..88) 截断 HMAC-SHA256-128（全字段覆盖）
    pool_id: u16,                // [88..90) 写者分区池 ID
    generation: u16,             // [90..92) 代次号
    slot_id: u16,                // [92..94) 槽位 ID
    dtype: u8, ndim: u8,         // [94..96) 保留 bfloat16 位模式，ndim <= 6
}

// 3. 按需溢出段描述符（32B 会话主密钥签名，shm_open 后立即 unlink）
OnDemandShmHandle { shm_name: [u8; 30], nbytes: u64, monotonic_id: u64, shape: [u64; 6], dtype: u8, ndim: u8, hmac_tag: [u8; 16] }
```

| 异常场景 | 必须执行的动作 | 恢复边界 |
|---|---|---|
| 写者超时 / DMA 状态未知 | 保留源张量、映射与设备事件，不签发句柄 | 清理失败则隔离段，待 Worker 重启 |
| 读者取消、崩溃或漏 `release()` | 新块回退按需 SHM / 内联；超硬 TTL 触发 **`generation + 1`** 轮换 | 不阻塞健康会话；旧段排空后 `unlink` |
| 按需 SHM 打开前对端崩溃 | 读端 `shm_open` 后即 `unlink`；sweeper 按 `omni_<pid>_<seq>` 清理 | 无 `/dev/shm` 孤儿残留 |
| 陈旧/篡改句柄或重复确认 | 验 HMAC-128、`generation` 与 `monotonic_id` 后拒绝 | 旧确认不影响新代次 |

</details>

<a id="release"></a>

## 4. 构建打包、启动裁决与上游协同治理

<a id="release-1"></a>

### 4.1 双轨制品、工具链与 ABI 边界

保留主包为纯 Python `py3-none-any.whl`（[`pyproject.toml`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1) Python 3.11–3.14，[`setup.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43) 按设备选依赖），双轨制品物理分离（**[图 10](#fig-24)**）：

<a id="fig-24"></a>

**图 10　4.1 双轨独立构建产物与启动期一次性裁决**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    A["主包 · setuptools（纯 Python）"] --> P["现有 Python wheel 与优化实现"]
    B["轨道 B · rust-native/ (panic=unwind)"] --> N["maturin · 窄范围 CPU 伴生包"]
    C["轨道 A · rust-frontend/ (panic=abort)"] --> S["单端口上游扩展二进制 vllm-omni-rs"]
    P --> X{"启动期一次性探针与版本校验"}
    N --> X
    S --> X
    X -->|匹配且允许| R["锁定进程组执行路径"]
    X -->|缺失或 auto 回退| F["回退已验证 Python 路径"]
    X -->|强制模式不兼容| E["Fail-closed 拒绝启动"]
    classDef stable fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef err fill:#fbe7e4,stroke:#b96050,color:#642e24
    class P,F stable
    class E err
```

| 制品 | 工具链与 Workspace | ABI 与发布约束 |
|---|---|---|
| `rust-common/` | 无独立发布产物，零 `libpython` | 被双轨单向路径引用，CI 验共享依赖一致 |
| 纯 Python 主包 | `setuptools`（`py3-none-any.whl`） | 无 Rust 工具链亦可跑完整 P0 回退路径 |
| `vllm-omni-native`（轨道 B） | `rust-native/`，`maturin`，`unwind` | 纯 CPU，**禁链 CUDA/ROCm/NPU**、**禁静态双链上游核**；`abi3-py311` **不兼容 Py3.13t/3.14t no-GIL**（走独立 wheel 或回退） |
| `vllm-omni-rs`（轨道 A） | `rust-frontend/`，`abort`，[`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）/ MSRV 1.95+ | 锁上游 tag 与 `Cargo.lock`（夜间漂移探测）；验单端口监听、`--dry-run`、信号退出 |

<a id="release-2"></a>

### 4.2 启动期一次性裁决与实例级灰度回滚

对齐上游 [`#72401`](https://github.com/vllm-project/vllm/pull/72401)，只保留粗粒度启动期裁决（**无运行中按请求动态静默降级**），异常按实例摘流排空后重启回退（**[图 11](#fig-25)**）：

| 开关 | 启动期行为（全进程组写死） | 运行期约束 |
|---|---|---|
| `VLLM_OMNI_NATIVE=0`（默认） | 轨道 B 扩展全走 Python | 打印单行决策日志 |
| `VLLM_OMNI_NATIVE=auto` | 校验版本、ABI（含 no-GIL）与 Schema 指纹后广播 `0`/`1` | 生命周期内不中途切换 |
| `VLLM_OMNI_NATIVE=1` | 缺失或探针失败直接 **fail-closed 拒绝启动** | 防 CI / 压测静默落回 Python |
| `VLLM_USE_RUST_FRONTEND={0,auto,1}` | 沿用上游 `#72401`/`#72769` + `--dry-run` 与插件规则 | 异常按实例摘流重启回退 |

<a id="fig-25"></a>

**图 11　4.2 实例级灰度发布与安全回滚流程**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    A["离线对拍 + 双向 Schema 校验 + 差分 fuzzing"] --> B["灰度实例以明确配置启动"]
    B --> C{"正确性、尾延迟、资源指标通过？"}
    C -->|通过| D["按实例批次扩大灰度范围"]
    C -->|失败| E["停止向灰度实例分派新会话"]
    E --> F["排空在途会话与显式释放句柄"]
    F --> G["切回纯 Python 实例配置并重启"]
    G --> H["核查残余 SHM、日志与错误计数"]
```

<a id="upstream"></a>

### 4.3 与上游 vLLM 的升级兼容、双栈治理与回退门禁

- **入口适配与依赖锁**：收敛 `vllm.entrypoints.*` 调用，跟进 [`#52131`](https://github.com/vllm-project/vllm/pull/52131)、[`#47454`](https://github.com/vllm-project/vllm/pull/47454)/[`#65546`](https://github.com/vllm-project/vllm/pull/65546) 的 `EndpointPlugin` 演化；锁定上游 tag + 夜间 CI 编译探测。
- **P1→P3 双栈防漂移**：新模型与算法策略唯一留 Python；跨阶段字段先合入 `omni-wire-schema` 生成双向黄金测试，实验性路由只在 Python 单点迭代，禁长期双写。
- **`#72769` 默认 `auto` 回归门禁**：上游默认 `auto`（[`#68784`](https://github.com/vllm-project/vllm/issues/68784)）遇 `general_plugins`/`endpoint_plugins` 自动回退 Python；升级上游必跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口回归（**[图 12](#fig-14)**），并按**五步顺序排错**：普通 `vllm serve` → Omni Python 回退 → `rust-common` Schema/SHM → 轨道 B 伴生包 → 轨道 A `vllm-omni-rs`。

<a id="fig-14"></a>

**图 12　4.3 上游 `#72769` 默认 `auto` 回退策略与分层升级验证链**（独立高清 SVG 渲染）

```mermaid
flowchart LR
    A["服务启动"] --> B{"上游 #74449 扩展与 --dry-run 通过？"}
    B -->|是| C["单端口编译扩展 vllm-omni-rs（同监听挂载 Omni 路由与编排）"]
    B -->|否 · auto 回退| D["锁定现有 Python 单主入口（插件规则回退）"]
    B -->|强制 1 且不兼容| F["Fail-closed 拒绝启动"]
    C --> E["同一组协议、Schema 与多阶段契约测试"]
    D --> E
    classDef err fill:#fbe7e4,stroke:#b96050,color:#642e24
    class F err
```

<a id="delivery"></a>

## 5. 分阶段演进路线图与评测口径

<a id="delivery-1"></a>

### 5.1 四阶段门控演进路线图

鉴于 P2/P3 依赖上游开放 PR/RFC，采用**「上游里程碑 + 实测门槛」事件门控**推进（**[图 13](#fig-26)**）：

<a id="fig-26"></a>

**图 13　5.1 从 P0 纯 Python / GPU 止损到图 3 终极双轨 Rust 架构的门控四阶段演进**（独立高清 SVG 渲染）

```mermaid
flowchart TB
    A["阶段 0（P0）· 纯 Python/GPU 止损 + 补测基线 + #72769 门禁"] --> A1["视频 · GPU 连续化 + B2 透传 (12.7×默认/可选B3 58×) + ultrafast"]
    A --> A2["语音 · 连续流缓存 + journal 去重/orjson 补测 + 轻量 spawn"]
    A --> A3["离线 · 400MiB 8T copy_ (17.7×) + 线程池 SHA-256 (8.4GB/s 保留)"]
    A1 --> B1["阶段 1A（P1 · rust-common + 轨道 B）· omni-audio (6.3–13.8×) + 评估 GPU NVENC"]
    A2 --> B1
    A3 --> B2["阶段 1B（P1 · 轨道 A 前移）· vllm-omni-rs 先导原型 (#43774) + 96B Wire Schema"]
    A2 --> B2
    B1 --> C["阶段 2（P2 · 上游门控）· 达标合流全双工/DAG (#74449/#53452) + 钩子复用 AR/KV + Profile 过关后落地 WorldKV"]
    B2 --> C
    C --> D["阶段 3（P3 · 一致性门禁）· 通用 Diffusion 调度 + Worker Egress 连接面 + 多副本 Coordinator"]
    D --> E["终极目标达成 · 物理进程清晰切分 + 双栈零漂移 + 实例级灰度"]
    classDef aim fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef mid fill:#fff1d3,stroke:#b78120,color:#583e12
    class B1,B2,C,D mid
    class E aim
```

| 阶段 & 工作量 | 启动门控 | 交付项（角色） | 退出门禁（评审闭环点） |
|---|---|---|---|
| **P0 · 纯 Python/GPU 止损**（2–3 周） | 立即启动 | B2 透传 + `ultrafast` + `release()`；离线 8T `copy_` + GPU 量化 + 线程池 SHA-256；音频缓存 + `journal` 去重 + 轻量 `spawn` + `bisect` 池；清 `fast_allocate` patch（性能/音视频/运行时） | 产出 **`journal`+`orjson` 全双工真实上限（对照 8 卡 GPU）**、**`WorldKV` 长时 CPU Profile** 与 `#72769` 三入口回归 |
| **P1 · 双轨起跑 + NVENC 评估**（3–4 周） | P0 通过 | 建 `rust-common/`、`rust-native/` 交付 `omni-audio-core/-py`；前移 `rust-frontend/` 与 `omni-wire-schema` 跑通 `vllm-omni-rs` 先导原型（`#43774`）；完成 **GPU NVENC PoC**（音视频/前端/运行时/CI） | 音频 ≤ 1 LSB + `maturin`/no-GIL 通；产出 **NVENC 相对 B2+软编池的延迟与会话配额结论** |
| **P2 · 上游里程碑合流**（4–6 周） | `#74449`/`#53452`、`#66862`/`#72882` 定稿 + 补测达标 | `vllm-omni-rs` 合入全双工、`omni-media-pipeline` 与 `omni-orchestrator`；公开钩子适配上游 AR/KV；Profile 过关后落 `omni-worldkv`；落 NVENC / 独立软编池分流（前端/调度/KV/多模态） | 零双 `.so` 冲突、96B 双向校验、SHM 代次轮换、`WorldKV` CUDA Event 延迟回收与差分 fuzzing 零回归 |
| **P3 · 一致性门禁收口**（4–6 周） | 证净减负且保护指标零回退 | 收口 `omni-diffusion-scheduler`、`omni-stage-connector` 与多副本 `omni-coordinator`（调度/分布式/发布） | 证维护净减负、滚动升级零脑裂、完成全套实例级灰度回滚演练 |

<a id="delivery-2"></a>

### 5.2 性能实验与业务指标口径

| 场景 | 配置 | 核心指标 | 同报上下文 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，C16/32/64 与 8 卡满载 | 首段音频、掉音、**打断残留音频**、帧间隔 P99、稳定路数 | 扣二次 JSON 后核秒/音频秒、队列深度、GIL 等待、GPU Busy、Fbank |
| 世界模型 | LingBot Stepwise 单请求，定分辨率/轨迹/种子 | 首块、稳态块间隔 P50/P95/P99、动作生效延迟 | 预热块数、B2 vs B3、**`ultrafast` vs NVENC**、PSNR/SSIM、溢出与轮换率 |
| 多实例实时 | 多前端 + 多后端，定总设备数 | 每实例及总帧率、尾延迟、公平性与重连恢复 | 区分多前端共享协调与单实例；验滚动升级零脑裂 |
| 离线 Diffusion | Wan2.2 完整视频 & Flux2 图像 | 端到端耗时、吞吐、内存与 `/dev/shm` 峰值 | 去噪、VAE、float32 vs uint8 同口径 D2H 与编码重叠 |
| 控制面与冷启动 | `spawn` 协调、`WorldKV` Profile、校验 → P3 | 启动就绪、注册可路由、故障摘除、校验吞吐 | 广播触发、冷/热文件缓存、`WorldKV` 长时 CPU 占比 |

<a id="fig-27"></a>

**图 14　5.2 世界模型端到端测量点（t0 → t7）与时钟 / 内存上报口径**（独立高清 SVG 渲染）

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as 单端口入口与编排
    participant S as Stage（透传句柄）
    participant W as Worker
    C->>A: t0 提交动作，附事件 ID
    A->>S: t1 接纳并转发
    S->>W: t2 在指定块应用动作
    W->>W: t3 推理、GPU 连续化与 D2H/NVENC 就绪
    W-->>S: t4 写入共享区/压缩流并交付 96B 句柄
    S-->>A: t5 透传句柄/压缩流到达封装端（零像素复制）
    A->>A: t6 fMP4 封装（或独立软编池编码）完成并显式 release()
    A-->>C: t7 客户端收到对应画面
```

- **时钟**：客户端同源单调时钟算 `t7 − t0`；跨机只录本地单调段耗时；GPU 段用 CUDA Event 禁人为全局同步。
- **统计与内存**：剔除预热报 P50/P95/P99/Max，拆分首块/稳态/flush；分报 RSS、PSS、唯一 `/dev/shm`、溢出/轮换次数、锁页量与显存，禁多进程 RSS 直接相加。

<a id="delivery-3"></a>
<a id="risks"></a>

## 6. 工程风险与验收门禁矩阵

| 维度 | 硬约束与缓解 | 验收与失败注入验证 |
|---|---|---|
| **Workspace 隔离与 `unwind`** | `rust-common/` 被 `rust-native/`（`unwind`）与 `rust-frontend/`（`abort`）单向引用 | `rust-common/` 过单测与 loom/Miri；CI 验零环依赖；注入 panic 验 Worker 转异常不崩 |
| **双 `.so` 冲突与上游延期** | AR 仅经上游公开钩子组合；`rust-frontend/` 锁 tag + 夜间探测；延期由 P1 原型 + Py 全双工兜底 | `vllm` + `vllm-omni-native` 共存零符号冲突；模拟关闭 `#74449` 验降级可用 |
| **前端爆炸半径与路由脑裂** | 音频放独立阻塞池；**禁 C 软编进前端**；多前端拆独立 `omni-coordinator` 服务端 + 只读订阅端 | 畸形视频流不击穿全双工；滚动重启前端零脑裂；状态模块 24 h 长稳 |
| **SHM 泄漏与跨机租约** | 显式 `release()` + 位图 + 硬 TTL `generation+1` 轮换 + 按需 `unlink`/sweeper + fd 传密钥；macOS 守 30B 名与单次 `ftruncate` | 模拟漏 `release()`、慢读者与 `SIGKILL` 验自愈、无死锁/无 `SIGBUS`/零 `/dev/shm` 残留；RDMA 租约超时回收 |
| **`WorldKV` 踩脏 GPU** | 淘汰槽入 `free_after_event` 延迟队列，等 Worker CUDA Event 完成水位释放 | 高频 Rewind + 异步 CUDA Stream 压测输出零数值损坏 |
| **Schema 漂移与语义等价** | `omni-wire-schema` 单源 + 96B HMAC-128 + 字段数严校验（`#68343`）；状态机跑确定性**差分 fuzzing** | 增删字段或篡改 `offset` 立刻报错；音频 ≤ 1 LSB、视频画质达标、状态机差分零差异 |
| **FFI / GIL 与准入门禁** | 整层下沉；`omni-audio-py` 单核/批处理 `≤ 4T`；Cache 策略留 Py 钩子；双轨门禁分离 | 核查 4T/8T 与新增 Cache 免重编 wheel；性能模块 `B→C` 达标、P3 净减负且零回退 |
| **`#72769` 与 no-GIL 兼容** | 启动期一次裁决、强制模式 fail-closed；`abi3-py311` 对 Py3.13t/3.14t 自动回退 | 纯 Python 主包独立可装；过三入口、no-GIL 与实例回滚演练 |

**可观测性与隐私**：日志/Trace 关联 `request_id / session_id / chunk_index / stage_id / replica_id`（高基数 ID 不入 Prometheus 标签），绝不记录原始音视频、密钥与恢复令牌。

<a id="evidence"></a>

## 附录　源码与上游复核索引

Omni 源码基于 `vllm-omni@1729151118ce95b3afc69bbd3cee8d4f0759d5b9`；上游基于 `vllm-project/vllm@main`（2026-12-17，含 `#61024` / `#63439`）：

| 主题 | 固定版本链接 |
|---|---|
| 并发限制、KV 容量与像素布局 | [拒绝多序列配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_engine_routing.py#L216) · [两份 KV 容量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_kv_cache.py#L518) · [LingBot 像素布局](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L348-L378) · [多卡 DP 并发](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539) |
| 视频服务、显式释放与第二跳 | [实时接口](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/api_server.py#L2110) · [显式消费释放](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) · [`arr.tobytes()` 拷贝点](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) · [压测参数限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/benchmarks/test_realtime_video_serve.py#L250) |
| 全双工原子打断与音频 | [运行时设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/fullduplex.md) · [`event_guard` 原子校验](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) · [`invalidate` 失效语义](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) · [音频流式测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai_api/test_audio_format.py#L151) |
| 控制面 P0 证据与终态对象 | [协调器 spawn TODO](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68) · [串行权重 SHA-256](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877-L909) · [153 行内存池](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45) · [Diffusion 调度器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214) · [WorldKV 传输](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_worldkv_transfers.py) |
| 上游 vLLM Rust 主干与 PR/RFC | [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) · [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) · [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) · [`#61024`](https://github.com/vllm-project/vllm/issues/61024) · [`#63439`](https://github.com/vllm-project/vllm/issues/63439) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769) · [`#74422`](https://github.com/vllm-project/vllm/pull/74422) · [`#74449`](https://github.com/vllm-project/vllm/issues/74449) · [`#53452`](https://github.com/vllm-project/vllm/issues/53452) · [`#73214`](https://github.com/vllm-project/vllm/pull/73214) · [`#72875`](https://github.com/vllm-project/vllm/issues/72875) · [`#66862`](https://github.com/vllm-project/vllm/pull/66862) · [`#68343`](https://github.com/vllm-project/vllm/issues/68343) · [`#68400`](https://github.com/vllm-project/vllm/pull/68400) · [`#72064`](https://github.com/vllm-project/vllm/pull/72064) · [`#73430`](https://github.com/vllm-project/vllm/pull/73430) |
