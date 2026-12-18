# vLLM-Omni 双轨 Rust 架构重构设计文档

**架构设计稿 · 2026-12-18（v7 · 精简为 6 章单一信源结构，消除跨章重复并统一目录路径）**　｜　Omni 基准 `1729151118`　｜　对齐上游 vLLM 主干（前端 `#72769` 已默认化，后端 `#66862` / `#72875` / `#74449` 评审跟踪中）

模型完成一次推理，用户还要等多久才能听到下一段音频、看到下一组画面？这段等待取决于 CPU 处理、进程间传输、编码器选型、调度控制面与客户端消费速度。本设计以 **[图 4（上游 vLLM 双轨架构）](#fig-30)** 与 **[图 5（vLLM-Omni 终极目标架构）](#overall)** 为核心蓝图，划定 Python、Rust 与设备原生库的长期边界：

- **终态架构（物理进程双轨 + 共享纯库）**：除 `Python Worker & Model Runner`（538k 行多模态模型 + 原生设备库）、`Executor` 与薄启动器永久留 Python 外，控制面与高频 CPU 数据面收敛为 **轨道 A（`rust-frontend/`，单端口 `vllm-omni-rs`，编译组合上游 `vllm-rs`）**、**轨道 B（`rust-native/`，后端 Stage/Worker 控制内核）** 与零 Python 依赖的 **共享纯库层 `rust-common/`**。
- **实测收益锚点**：P0 纯 Python/GPU 止损先拿视频两跳 **12.7×**（`35.63 → 2.81 ms`）、离线 400 MiB **17.7×**、权重校验 **8.43 GB/s**；P1 音频融合核提速 **6.3–13.8×**（4T **32.3×**）；叠加复用上游前端（TTFT 降 **3–10×**、缓存 **17.6–308×**）与后端内核（调度 **5.2×**、KV **11.3–44.3×**）。
- **门控推进路线**：按 `P0 止损基线 → P1 双轨并行起跑 + NVENC 评估 → P2 上游里程碑合流 → P3 一致性门禁收口` 推进，严格区分**性能驱动门禁**与**一致性驱动门禁**。

**阅读入口**　[重构动机](#motivation) · [Python 痛点](#python-pain) · [为什么选 Rust](#why-rust) · [三类场景实测](#paths) · [架构全景](#overall) · [模块决策总表](#decision) · [详细设计](#modules) · [构建与上游治理](#release) · [路线图与验收](#delivery) · [风险与门禁](#risks) · [复核索引](#evidence)

<a id="background"></a>

## 1. 背景、痛点与实测证据

<a id="motivation"></a>

### 1.1 为什么要重构：三类场景与 Python 五大痛点

当 vLLM-Omni 从单次请求返回结果扩展到多阶段、长连接、可交互生成任务时，同一份数据会反复经历转换、跨进程传输与异步消费，且用户随时会打断、转向、断线或取消。重构的核心是**把数据布局、单主所有权与显式释放条件写进接口**，而不是只替换某个局部序列化函数。

| 场景与代表模型 | 高频路径特征 | 核心工程问题 | 用户可见指标 |
|---|---|---|---|
| **全双工语音** · MiniCPM-o 4.5 | 50 Hz 入站音频与 4 Hz 出站流交错，随时打断（barge-in） | 逐块重建滤波器耗 CPU，慢连接积压旧音频；需保证打断失效与重放日志的单主原子性 | 首段音频延迟、掉音、打断残留音频、稳定会话数 |
| **实时世界模型** · LingBot、ABot | 持续按块生成视频帧，下一块接收新动作 | 非连续 D2H 在 CPU 交织像素，再跨 Worker → Stage → API 两跳复制；CPU 软编阻塞 250 ms 节拍 | 首块延迟、稳态块间隔、动作到画面生效时间 |
| **离线 Diffusion** · Wan、Flux | 超大张量（100–600 MiB）与模型权重冷启动 | 重复拷贝推高主机内存峰值；串行权重校验拖慢冷启动；需分离重叠搬运与阻塞热点 | 作业完成时间、吞吐、主机内存与 `/dev/shm` 峰值 |

<a id="python-pain"></a>

#### Python 语言与 CPython 运行时的五大结构性痛点

在补齐架构与算法欠账后，多模态高并发实时场景仍会撞上 CPython 的五类固有瓶颈：

| 痛点 | 底层机理 | vLLM-Omni 实测与源码证据 | 能否在纯 Python 内绕开？ |
|---|---|---|---|
| **1. GIL 导致 CPU 多路负扩展** | 字节码与小对象分配互斥争抢锁，线程越多越慢 | 44.1 kHz 音频入口 `ThreadPoolExecutor`：**2T 降 16.5%，4T 降 30.5%**（`17.9k → 12.4k blocks/s`）；PyO3 放 GIL 后 4T 达 **`32.3×`**（[1.3.1](#measurements)） | **不能**（须下沉至释放 GIL 的原生扩展） |
| **2. 单核 `asyncio` 天花板与雪崩** | WS、JSON、会话状态全挤在单线程，逼近 90% CPU 即触发全量掉音雪崩 | 单核摸顶（[1.3.1](#duplex-saturation)）：P0 优化后 `C=192` 仍以 `97.8%` 撞墙；卸载音频后 `C=320` 被 **JSON (42.6%) + WS (21.4%) + `asyncio` (21.4%)** 封顶 ~300 路 | **局部缓解后仍有绝对上限**（突破需亲和扩副本或轨道 A 原生前端） |
| **3. 高频小块解释器与临时对象税** | 即使核在 NumPy/C，每个 20 ms 块仍频繁穿过解释器并分配短命 `bytes`/`ndarray`/`dict` | 128 路 × 50 Hz 下优化 Python 连续流仍吃单核 **54–55% CPU**；Python 3.13 移除 `audioop` 后 G.711 再慢 **+22%** | **难以消除**（需整链融合成单次零分配原生调用） |
| **4. 缺编译期所有权与确定性析构** | 引用计数 + `__del__` 在异常栈帧、取消或循环引用时回收不可控 | 复用环形 SHM 沿用 `_SharedMemoryLease.__del__`（[`ipc.py#L49`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)）会钉死槽位致死锁 | **靠工程契约规避**（显式 `release()` / `on_consumed` + 溢出回退） |
| **5. 多进程绕开 GIL 的拷贝与 `fork` 税** | 拆进程引发 `fork` 与 CUDA/ZMQ 冲突及大载荷跨跳序列化拷贝 | LingBot 13.71 MiB 两跳 **`35.63 ms`**、400 MiB **`1305 ms`**；[`runtime.py#L66`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L66) 被迫 `fork` | **可基本解决**（GPU 连续化 + 跨跳透传压至 **`0.61–2.81 ms`**；轻量 `spawn`） |

> **痛点边界结论**：第 4、5 类痛点靠 **P0 纯 Python/GPU 架构修复**即可拿走 12–58× 收益；真正倒逼引入 Rust 的，是高并发实时流撞上第 1、2、3 类天花板的热点与多阶段控制面统一需求。

<a id="why-rust"></a>

### 1.2 为什么选择 Rust 重构？

对齐上游 vLLM 的双轨实践（**[图 4](#fig-30)**），Rust 在 vLLM-Omni 中承担三类不可替代价值：

- **轨道 B · 进程内整层控制内核与自闭环热点**：将整段热点或整层状态机收进 Rust（避免上游早期 [`#40459`](https://github.com/vllm-project/vllm/pull/40459) 碎片化 PyO3 覆辙），独占/只读输入下释放 GIL，按实测门禁依次覆盖音频热核、上游 AR/KV 适配、`WorldKV` 与 Diffusion 通用调度/连接面。
- **轨道 A · 编译复用上游单端口底座 `vllm-rs`**：上游已在 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 默认启用 Rust 前端并推进 `#74422` / `#74449` 单端口扩展、`/v1/realtime`（`#53452`）及内置 SHM/多模态缓存。选用 Rust 才能把上游前端与 Omni 多模态路由、DAG 编排编译进**单一端口二进制 `vllm-omni-rs`**，消除额外代理跳数与跨进程状态脑裂。
- **清晰边界**：绝不接管 538k 行 PyTorch 模型层与成熟原生设备库（CUDA/Triton/RDMA/OpenSSL/NVENC），且将 `panic = "abort"` 前端与 `panic = "unwind"` 后端物理隔离在双 Workspace。

| 候选路线 | 适用定位 | 局限与取舍 |
|---|---|---|
| 纯 Python / GPU / 原生媒体库 | **P0 即时止损基线**与**永久模型执行层** | 无法打破单核 `asyncio` 与多线程 GIL 天花板 |
| Cython / C++ 扩展 | 已有 C/C++ 设备驱动与自定义 GPU/RDMA 算子 | 多平台构建复杂、无内存安全保证，无法直接编译组合上游 `vllm-rs` |
| 独立代理网关（如 Go / Tokio 代理） | **明确放弃** | 新增网络跳数与跨进程打断脑裂，违背上游 `#74449` 单监听方向 |
| **双轨 Rust 控制面（A + B）** | **终极目标架构（图 5）** | 承担双 Workspace 构建、Schema 防漂移与上游同步成本，换取单端口与跨阶段统一 |

<a id="paths"></a>

### 1.3 三类场景瓶颈与实测证据

以下全部 Omni 实测均基于 `vllm-omni@1729151118`（Python 3.12.13 / NumPy 2.2.6 / PyTorch 2.14.0+cu130 / Rust 1.100.1 / PyO3 0.24.2 `-C target-cpu=native`），剔除预热报告 P50/P95/P99，脚本与原始 JSON 归档于 [`benchmarks/README.md`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/README.md)（上游 vLLM 官方 PR 实测收益归口于 [2.1 节](#benefits)）。

<a id="measurements"></a>

#### 1.3.1 全双工语音：单核并发摸顶、融合音频与 GIL 压测

**1. 16 路单卡基线与架构反推**　MiniCPM-o 4.5 单卡 16 路实测（[部署配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml)，GPU Busy 65.9%，`audio_rtf = 0.99`）中，APIServer 仅占 **42.6% CPU**（Stage 0 Thinker 85.5% 且尚未开启[增量 Fbank](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L346)，Stage 1 43.7%，Stage 2 16.5%/17.0%）。`py-spy` 叶子栈（**图 1**）表明**编排与状态处理占 50.0%、`asyncio` 占 18.4%，WS/JSON/Base64 仅占 15.8%**——单拆独立网络代理 `omni-gateway` 会新增 IPC 唤醒并破坏同进程原子打断，反而得不偿失。

<a id="fig-9"></a>

**图 1　16 路 APIServer 的 304 个采样点**（`py-spy` 12 s，100 Hz，反推绝不拆独立代理 `omni-gateway`）

```mermaid
pie showData
    title APIServer 样本分布（16 路单卡）
    "编排与状态处理" : 152
    "asyncio 事件循环" : 56
    "WebSocket、JSON 与 Base64" : 48
    "输出处理" : 28
    "ZMQ 与序列化" : 20
```

<a id="duplex-saturation"></a>

**2. 单核 APIServer 并发摸顶压测（`C=16 → 384`）**　将单进程 `FastAPI + Uvicorn` 绑至 **1 物理核**（关闭 `ws_per_message_deflate`），加载真实 `DuplexOutputBuffer`、`DuplexEventJournal`、`event_guard` 与每 4 s `delivery.invalidate` 打断逻辑，独立核施加 **50 Hz 入站（20 ms 24→16 kHz）+ 4 Hz 出站（250 ms，64 kB Base64 JSON + ACK）**，2 s 预热 + 8 s 稳态（[`duplex_server.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_server.py) · [`duplex_saturation.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_saturation.json)）：

| 并发会话 | A · 现状 Python（逐块重建滤波器） | B · P0 Python（连续流缓存） | C_audio · B + Rust PyO3/SIMD 融合音频 |
|---:|---|---|---|
| **C=16 / 32** | CPU `32.6% / 68.2%` · 100% 交付 | CPU **`13.1% / 24.7%`** · 100% 交付 | CPU **`6.1% / 11.6%`** · 100% 交付 |
| **C=64** | **CPU `99.5%` 撞墙** · lag P99 `92.9 ms` · 出站 `79.5%` | CPU **`45.4%`** · lag P99 `0.9 ms` · 99.9% 交付 | CPU **`22.2%`** · lag P99 `0.9 ms` · 100% 交付 |
| **C=128** | （C96 崩溃：出站 `28.3%`，间隔 P99 `1225 ms`） | CPU **`85.0%`** · lag P99 `1.5 ms` · 100% 交付 | CPU **`42.7%`**（腰斩）· lag P99 `1.3 ms` · 100% 交付 |
| **C=192** | — | **CPU `97.8%` 撞墙** · lag P99 `81.0 ms` · 出站 `80.2%` | CPU **`62.1%`** · lag P99 `2.1 ms` · 99.9% 交付 |
| **C=256 / 320 / 384** | — | C256 **`99.6%` 雪崩**（出站 `38.5%`） | C256 **`80.8%`** · C320 **`95.6%` 临界** · C384 **`99.3%` 撞墙** |
| **单核稳态上限** | **~45 路** | **~145 路（P0 提速 3.2×）** | **~300 路（相对 B 再翻倍 2.1×）** |

<a id="fig-34"></a>

**图 2　全双工语音高并发（C=128 单核）Python 痛点与重构后流水线回放**（上区为现状饱和掉音，中轴为四阶段改造契约，下区为 P0 + 轨道 B 融合后的低占用平稳回放；独立高清 SVG 渲染）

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

**撞墙点 `py-spy` 叶子栈归因**：

| 撞墙配置（100 Hz 采样） | 音频 Base64 + 重采样 | JSON 编解码 | WebSocket 帧 | `asyncio` 循环 | `journal`/`delivery` |
|---|---:|---:|---:|---:|---:|
| **B（P0 Python）@ C=128 / 192** | **55.0% / 54.0%** | 15.6% / 22.5% | 11.3% / 10.5% | 14.2% / 10.5% | 3.9% / 2.6% |
| **C_audio（B + PyO3 音频）@ C=320** | **10.9%** | **42.6%** | **21.4%** | **21.4%** | 3.6% |

> **新定位的 P0 热点与 P2 补测门禁**：[`DuplexEventJournal.record()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L120) 每帧对含 64 kB Base64 的 dict 调一次 `json_byte_len()`（相邻 [`delivery.py#L136`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L136) 已直接计长），令上表 42.6% JSON 占比混入了二次序列化税。P0 10 行去重后，动工 P2 全双工迁移前须先补测 **「P0（`journal` 去重 + `orjson`/`uvloop`）+ P1 音频核」真实上限**，并与单机 8 卡 GPU 最大会话数对照确定触发阈值。

**3. 音频融合核公平对拍与多线程 GIL 压测**　固定单核启用 AVX-512/AVX2/FMA，剔除 50 块预热统计 500 稳态块（[`audio_bench.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.py) · [`audio_bench.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.json)），误差 `LSB` 按 `int16` 刻度（`1/32768`）折算（注：误用 `ctypes` 标量调用会比优化 NumPy 慢 4–28%，必须走 PyO3 零拷贝 + SIMD 整链融合）：

| 评测口径（20 ms 块 → 16 kHz） | A · 现状函数 | B · 优化 Python 连续流 | **C · Rust PyO3+SIMD** | C 相对 B 提速 | 误差上限 |
|---|---:|---:|---:|---:|---:|
| 固定分块 · 24 / 44.1 / 48 kHz（均值） | 249.9 / 910.5 / 239.2 μs | 14.83 / 16.36 / 17.03 μs | **5.08 / 7.91 / 8.64 μs** | **2.92× / 2.07× / 1.97×** | ≤ 1 LSB |
| 整链融合 · PCM16 24 kHz（`Base64+FIR`） | 259.92 μs | 50.79 μs（P99 57.0） | **6.19 μs**（P99 8.7） | **8.2×** | 0.012 LSB |
| 整链融合 · PCM16 44.1 kHz（`Base64+FIR`） | 936.75 μs | 56.69 μs（P99 64.5） | **9.03 μs**（P99 14.3） | **6.3×** | 0.008 LSB |
| 整链融合 · G.711 8 kHz（Py3.12 / Py3.13） | 256.68 μs | 48.83 / 59.54 μs | **4.32 μs**（P99 4.8） | **11.3× / 13.8×** | 0.012 LSB |

**多线程 GIL 扩展压测（44.1 kHz 连续流入口，`ThreadPoolExecutor`）**：

| 线程数 | Python 连续流（blocks/s） | Python 扩展比 | Rust PyO3 `allow_threads`（blocks/s） | Rust 扩展比 | Rust / Python |
|---:|---:|---:|---:|---:|---:|
| **1T / 2T / 4T** | 17,871 / 14,923 / 12,413 | 1.00× / **0.84×** / **0.69×（负扩展）** | 113,917 / 215,571 / **400,777** | 1.00× / 1.89× / **3.52×** | **6.37× / 14.45× / 32.29×** |
| **8T** | 12,248（~245 路） | 0.69× | 248,499（6–9 μs 短调回抢 GIL，相对 4T 降 38%） | 2.18× | **20.29×** |

**拍板**：P0 连续流缓存 + `journal` 去重 + 补测基线；P1 交付首个 Rust 热核 `omni-audio-core`（过渡期 PyO3 单核直调或批处理 `≤ 4` 线程规避 8T 回抢 GIL）；P2 达补测阈值且上游扩展定稿后合流轨道 A。

<a id="shm-results"></a>

#### 1.3.2 实时世界模型：两跳拷贝点、真卡实测与编码瓶颈

**1. 源码拷贝点与评测边界**　以 LingBot `/v1/realtime/video` 为例，像素出卡后存在 4 段瓶颈：

| 路段 | 源码现状 | 改造动作 |
|---|---|---|
| 设备布局与 D2H | [`_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378) `.permute()` 后**未调 `.contiguous()`** 即 `.cpu().numpy()`，引发 14 MiB CPU 交织 | **P0 GPU 修复**：补 `.contiguous()`，消灭整块 CPU 交织 |
| 第一跳 Worker → Stage | [`_ndarray_to_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) 动态建段（[`enable_registered_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/data.py#L965) 默认关），[接收即复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)且靠 `__del__` 释放 | 改为固定环槽 + 显式 `release()`，与第二跳联合改造 |
| 第二跳 Stage → API | [`_encode_ndarray`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) 调 `arr.tobytes()` 整块过 ZMQ 至 [`StageDiffusionClient`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) | **P0 核心修复**：Stage 跳过 `unpack`，**原样透传 96B 定长 SHM 句柄** |
| 编码与显式释放 | [流式编码器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057) PyAV `libx264` 默认 `crf=18` 耗 `401.7 ms`；已预留 [`on_consumed`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) / [`release_streaming_output`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625) | **P0** 切 `ultrafast+zerolatency` 并接入 `release()`；**P1/P2** 按 GPU 有无 NVENC 分流（详见 [3.2.1](#services-2)） |

> **评测边界**：[LingBot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml#L15) / [ABot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/abot_world_stepwise.yaml#L16) 单副本 Stepwise 配置 `max_num_seqs=1`（[runner.py#L263](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L263)，保留 2 份会话状态交替隔离，[CLI](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/cli/benchmark/cli_args.py#L688) 限并发 1）；多卡 DP（[`multiproc_executor.py#L539`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539)）、完整 Wan vs TAEW2.2 解码器与 [`WorldKV`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L670) 须单列评测，传输层按写者分区支持 MPSC。

**2. 真卡三进程两跳实测与 PyAV 编码对照**　单机真卡同 NUMA 三独立进程，构造 `(1, 3, 12, 480, 832)` BF16 → `(12, 480, 832, 3)` `uint8`（`13.71 MiB`），走真实 POSIX SHM + ZMQ `ipc://` 并逐块校验 CRC32，剔除 10 块预热统计 50 稳态块（[`video_twohop.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.py) · [`video_twohop.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.json)）：

| 路径（50 稳态块，CRC 100% 通过） | GPU 布局 + D2H（P50） | 第一跳 Worker→Stage | 第二跳 Stage→API | **总就绪 P50 / P99** | 相对 A 提速 |
|---|---:|---:|---:|---:|---:|
| **A · 现状**（无 `.contiguous()` + 动态 SHM + `tobytes()`） | 6.97 ms | 14.59 ms | 14.12 ms | **35.63 / 41.17 ms** | 1.0× |
| **B1 · 仅补 GPU `.contiguous()` + `memoryview`** | **1.31 ms**（-81.2%） | 15.14 ms | 12.66 ms | **29.39 / 33.46 ms** | 1.21× |
| **B2 · P0 默认基线**（`.contiguous()` + 固定 SHM + 句柄透传，**零锁页风险**） | **1.18 ms** | **1.60 ms** | **0.024 ms** | **2.81 / 2.91 ms** | **12.7×** |
| **B3 · 可选增强**（`.contiguous()` + pinned SHM 直写 + 透传，受 `RLIMIT_MEMLOCK` 约束） | **0.56 ms** | **0.029 ms** | **0.025 ms** | **0.61 / 0.76 ms** | **58.1×** |

<a id="fig-35"></a>

**图 3　实时世界模型两跳与离线大载荷跨进程流水线回放**（上区为现状三段拷贝空泡 35.63ms 与默认 libx264 阻塞，中轴为 P0 改造与 NVENC 演进方向，下区为透传与下一块推理满重叠；独立高清 SVG 渲染）

```mermaid
flowchart TB
    subgraph BeforeV["Before · 现状两跳拷贝与软编阻塞"]
        V1["GPU 非连续 CPU 交织 7.0ms"] --> V2["第一跳动态 SHM 14.6ms"] --> V3["Stage 解包 + tobytes ZMQ 14.1ms（总 35.6ms）"] --> V4["默认 libx264 401.7ms 击穿 250ms 节拍"]
    end
    subgraph AfterV["After · P0 推荐 B2 透传 (2.81ms) / 可选 B3 锁页 (0.61ms) + NVENC 演进"]
        W1["GPU .contiguous() + D2H（B2: 1.18ms / 可选 B3 Pinned: 0.56ms）"] --> W2["Stage 零解包透传 96B 定长句柄（B2 总 2.81ms 12.7× / B3 0.61ms 58×）"] --> W3["P0 切 ultrafast 45.6ms 满重叠 + release() → P1/P2 评估 GPU 直连 NVENC 仅传压缩流"]
    end
    BeforeV -->|"P0 跨跳透传（离线 400MiB 17.7× · SHA-256 8.4GB/s）"| AfterV
```

**单跳复测与 API 侧 PyAV `FragmentedMP4Muxer` 耗时对照**：

| 测量项（同 `13.71 MiB` 块，剔除 10 块预热） | P50 | P95 | P99 | 关键结论 |
|---|---:|---:|---:|---|
| 单跳纯 Python SHM（动态复制 / 固定复制 / 固定借用，50 块） | 14.32 / 2.40 / **1.01 ms** | 17.29 / 3.63 / 1.03 ms | 18.25 / 4.41 / **1.04 ms** | 单跳借用提速 `14.1×`，须配合跨跳透传 |
| PyAV `FragmentedMP4Muxer`（默认 `crf=18`，30 块） | **401.69 ms** | 412.18 ms | **415.56 ms** | 单核默认软编击穿 250 ms 预算 |
| PyAV `FragmentedMP4Muxer`（`ultrafast + zerolatency`，30 块） | **45.57 ms** | 46.11 ms | **46.91 ms** | 最快 CPU 软编（含 `rgb24→yuv420p`）仍为传输的 **16–75×** |

**拍板**：P0 默认落 **B2 透传（`2.81 ms`，占 250 ms 周期仅 1.1%，无锁页风险）+ `ultrafast`**；**B3 锁页直写**仅省 `2.2 ms` 且受 `RLIMIT_MEMLOCK` 与 `cudaHostRegister` 约 `0.17 s/GiB` 首请求税约束，仅作可选增强。主瓶颈已转至 CPU 软编（`45.57 ms`），P1/P2 按 GPU 硬件分流根治（[3.2.1](#services-2)）。

<a id="offline-results"></a>

#### 1.3.3 离线 Diffusion：超大载荷、浮点帧量化与并行权重校验

结合[异步输出设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/feature/async_diffusion_output.md)，针对 100–400 MiB 跨跳拷贝、[`video_api_utils.py#L729`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L729) 浮点帧量化（及 [Base64 参考视频解码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L355)）与 [`store.py#L877`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877) 权重校验完成三项实测（[`offline_diffusion.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.py) · [`offline_diffusion.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.json)）：

- **实测 3A · 超大载荷两跳传输（3 预热 + 12 稳态，对齐上游 `#72064` / `#73430`）**：

| 载荷大小 | A · 现状（动态 SHM + `tobytes()` ZMQ） | B1 · 按需 SHM 透传（1T `np.copyto`） | **B2 · 按需 SHM 透传 + 8T `torch.copy_`** | B2 相对 A 提速 |
|---|---|---|---|---:|
| **100 MiB** | P50 `321.53 ms` / P99 `335.04 ms`（0.33 GB/s） | P50 `76.13 ms` / P99 `77.86 ms`（1.38 GB/s） | **P50 `18.34 ms` / P99 `20.39 ms`（5.72 GB/s）** | **17.5×** |
| **400 MiB** | P50 `1305.06 ms` / P99 `1350.39 ms`（0.32 GB/s） | P50 `310.93 ms` / P99 `330.85 ms`（1.35 GB/s） | **P50 `73.87 ms` / P99 `84.59 ms`（5.68 GB/s）** | **17.7×** |

- **实测 3B · 离线浮点帧量化打包（Wan 2.2 720p `81 × 720 × 1280 × 3 float32 = 854.3 MiB`，Rust vs NumPy 误差 = `0`）**：

| 实现方案（2 预热 + 8 稳态） | 测量口径 | P50 | P99 | 结论 |
|---|---|---:|---:|---|
| `A_1t` / `A_4t` · 现状 NumPy（1T / 4T） | 纯主机量化（不含 `854.3 MiB` D2H） | 458.38 / **116.39 ms** | 511.72 / 120.89 ms | 4T 线性提速 `3.94×`，但仍须搬 854 MiB float32 |
| `B_GPU` · **GPU 侧量化 + `213.6 MiB` uint8 D2H** | **端到端**（含 GPU 量化 + D2H + 封装） | **155.37 ms** | 163.40 ms | **最优解**：直接砍掉 **75%（640.7 MiB）PCIe 流量** |
| `C_1t` / `C_4t` · Rust PyO3 SIMD（1T / 4T） | 纯主机量化（不含 `854.3 MiB` D2H） | 295.54 / **77.78 ms** | 300.13 / 83.91 ms | 相对 4T NumPy 仅快 `1.50×`（省 38.6 ms），不单立 CPU 重写 |

- **实测 3C · 冷启动权重 SHA-256 并行校验（10 行 `ThreadPoolExecutor` + `hashlib.sha256`，底层 OpenSSL SHA-NI 放 GIL）**：

| 数据集 | 1 线程（现状串行） | 2 线程 | 4 线程 | 6 / 8 线程 | 扩展比 |
|---|---:|---:|---:|---:|---:|
| **6.37 GiB LingBot 6 分片（热缓存）** | 6.405 s（1.07 GB/s） | 3.070 s（2.23 GB/s） | 2.004 s（3.41 GB/s） | **1.127 s（6.07 GB/s，6T）** | **5.68×** |
| **4.0 GiB 本地 `/dev/shm` 8 分片** | 4.206 s（1.02 GB/s） | 2.007 s（2.14 GB/s） | 1.003 s（4.28 GB/s） | **0.510 s（8.43 GB/s，8T）** | **8.25×** |

**拍板**：三项热点均由 P0 纯 Python/GPU 直接解决（17.7×、砍 75% PCIe、8.43 GB/s）；**权重校验默认长期保留 10 行 Python 线程池实现，不再立项迁 Rust**。

<a id="principles"></a>

### 1.4 设计原则与永久非目标

参照上游 [`vllm/rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md)，全方案收敛为五条硬原则：

1. **终态一致、双轨门禁推进**：区分**性能驱动门禁**（P1/P2 热点须证 `B → C` 显著收益）与**一致性驱动门禁**（P3 收口须证跨语言净减负且保护指标零回退），绝不跳过 P0 盲目重写。
2. **单主所有权与显式确定性释放**：可变状态机由单一语言单进程独占，Rust 内核不长期持有 `PyObject`；复用 SHM 槽位强制显式 `release()` / `with` 归还，绝不依赖 `__del__`。
3. **最大化复用上游、禁止双 `.so` 静态冲突**：前端底座与多模态缓存直接编译复用上游，AR 调度/KV 仅经上游公开钩子组合（严禁在 `vllm-omni-native.so` 中与 `vllm` 重复静态链接同一 Rust 核）；单端口编译进 `vllm-omni-rs`，不另拆独立代理。
4. **三层源码隔离与爆炸半径可控**：零 Python 纯库 `rust-common/` 被 `rust-frontend/`（`abort`）与 `rust-native/`（`unwind`）单向引用；严禁将重型 C 视频软编链接进 `abort` 前端；启动期一次性裁决，强制模式 fail-closed。
5. **坚守永久非目标**：**538k 行 `Python Worker & Model Runner`、设备原生库（PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / NVENC）及高频迭代算法 Cache 策略（`Cache-DiT` / `TeaCache`）永久留 Python/原生层**；不维护细粒度组合开关，不承诺跨 Worker 迁移在途模型现场。

<a id="architecture"></a>

## 2. 总体目标架构、边界权衡与模块决策

<a id="benefits"></a>
<a id="upstream-model"></a>

### 2.1 上游 vLLM 双轨架构与复用基线

截至 **2026-12-17**，上游 `vllm-project/vllm` 已形成物理隔离的双轨体系：**前端轨**（`rust/` 独立子进程、`panic = "abort"`、零 PyO3，[`#72769`](https://github.com/vllm-project/vllm/pull/72769) 已合入默认 `auto`）与**内核轨**（`EngineCore` 进程内纯核 + 薄 PyO3、`panic = "unwind"`，[`#66862`](https://github.com/vllm-project/vllm/pull/66862) 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#72882`](https://github.com/vllm-project/vllm/pull/72882) 评审中）。上游 Q4 2026 Roadmap（[`#61024`](https://github.com/vllm-project/vllm/issues/61024)）明确 **`Python EngineCore loop / Executor` 与 `GPU Worker & Model Runner` 不向 Rust 重写**（MRV2 CPU 开销由 `#63439` 扁平数组优化）；[`#74422`](https://github.com/vllm-project/vllm/pull/74422) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 中的 `"supervised worker"` 指托管 Rust 前端子进程，并非 GPU Worker。

<a id="fig-30"></a>

**图 4　上游 vLLM 双轨 Rust 架构：前端已默认化，后端内核评审中，Worker / Model Runner 永久留 Python**（与图 5 严格 1:1 对称：绿实线 = 已合入 `vllm@main`，橙虚线 = 开放评审中 PR/RFC，蓝/灰 = 永久 Python/原生设备库；独立高清 SVG 渲染）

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

| 上游分类 | 代表组件与 PR / RFC | 核心红利与对 vLLM-Omni 的协同策略 |
|---|---|---|
| **已合入 Rust（绿实线）** | `vllm-cmd/server/chat/text/llm/engine-core-client`（`#40848`/`#43469`/`#43774`/`#72769`）、[`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache)（`#67902`–`#73144`、`#68672`） | 单 Rust 前端 10K Chat 吞吐 **`5.16×`** / TTFT 降 **`10.2×`**、Mock 天花板 **2.1M out tok/s**；多模态 SHM 缓存提速 **`17.6–308×`**、消减 EngineCore `+768.6 MiB` 冗余 RSS。**直接编译复用**，仅由 Omni 补齐 Egress 读端与严格 Schema 校验（防 `#68343`） |
| **开放评审中 Rust（橙虚线）** | 轨道 A 扩展：`#74422` / `#74449`（单端口扩展）、`#53452` / `#53454`（WS Realtime）、`#69115`（STT）、`#73214`（MM Provider）；轨道 B 内核：`#66862`（AR Scheduler + `#66889` `xgrammar`）、`#72875` / `#72882`（`vllm-kv-cache`） | 调度提速 **`5.2–6.3×`**、`xgrammar` 投机 **`6.8×`**、KV CPU 微基准 **`11.3–44.3×`**（端到端 P99 ITL **`-54.7% ~ -65.9%`**）。**P2 里程碑门控对接**：AR 侧经公开钩子组合复用，延期时以 P1 `#43774` 原型 + Python 全双工兜底 |
| **永久 Python / GPU（蓝/灰）** | `frontend_selection.py`（`#72400`/`#72401`/`#72769`）、`EngineCore loop / Executor`、`Worker & Model Runner`；Python 传输优化 `#72064`（8T `copy_` `5.2–6.4×`）、`#73430`（按需溢出 `3.0×`）、`#68400`（盲扩静态大槽反面教训） | 沿用上游传输实战经验（按需溢出 + 8T 并发拷贝，禁盲扩固定大槽）；Omni 差异集中在 **Multi-Stage DAG 与 Egress 大媒体流水线** |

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

与上游 **[图 4](#fig-30)** 保持 1:1 架构对称，按 **前端进程、Stage/EngineCore 控制进程、Worker 执行进程**三类物理进程切分（模块逐行归属与分阶段门禁统一见 [2.4 决策总表](#decision)）：

<a id="overall"></a>

<a id="fig-12"></a>

**图 5　vLLM-Omni 终极目标架构：前端单端口 + EngineCore/Stage 控制面 + 独立/多卡 Python Worker**（绿实线 = 复用上游已合入 Rust，绿虚线 = 跟踪上游评审中 Rust，橙实线 = vLLM-Omni 新增 Rust，蓝/灰 = 永久 Python / 原生设备库；独立高清 SVG 渲染）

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

### 2.3 架构重构对比、语言选型理由与 3 类跨语言边界

**[图 6](#fig-37)** 上下直观对照旧链路 3 大病灶与重构后的 **3 类进程 × 3 类跨语言边界**：

<a id="fig-37"></a>

**图 6　全系统重构对比：旧结构痛点（上） → 新 3 类进程与 3 类跨语言交界（下）**（蓝 = 跨进程消息，紫 = 同进程 PyO3，灰 = 原生设备库，绿虚线 = 零拷贝 SHM / RDMA；独立高清 SVG 渲染）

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

| 进程 | 重构形态 | 核心权衡 | 为什么不选另一极端 |
|---|---|---|---|
| **1. 前端进程**<br>`vllm-omni-rs` | **纯 Rust**（`abort`）<br>零 Python FFI | 高并发长连接与 50 Hz 音频/JSON 小包直接撞穿 Python 单核 `asyncio` + GIL（~300 路撞墙），必须彻底脱离 Python | 留 Python 壳照样卡死循环；把易崩 C `libx264` 塞进 `abort` 前端又会放大爆炸半径，故无硬编卡软编拆独立子进程 |
| **2. Stage 控制进程**<br>（AR / Diffusion） | **Python 壳 + Rust 核**<br>批级 PyO3（`unwind`） | ① **单卡零 IPC**：`UniProc` 下 Stage 与 Worker 同进程直调；<br>② **上游同轨**：`#66862` / `#72882` 均嵌入 Python `EngineCore` + `Executor`；<br>③ **机制与策略分离**：稳定高 CPU 账本/查表沉 Rust（5–44×），高频演进的 `Cache-DiT`/`TeaCache` 与插件留 Python；<br>④ **低频批调用**：每步仅 1 次 FFI，外壳胶水微秒级不撞 GIL | 强拆成纯 Rust 进程会让单卡被迫多一跳 IPC、重造 `Multiproc/RayExecutor` 且改算法策略须重编 wheel——性能零增益而维护暴涨 |
| **3. Worker 进程**<br>（单/多卡） | **Python 模型 + 薄 Rust 写端 + 原生设备库** | 538k 行 PyTorch 模型、CUDA Graph、Triton、NVENC、OpenSSL 与 RDMA 天然属 Python + C++/CUDA 生态；仅把跨进程 Egress SHM 写端与 RDMA 租约抽为薄 Rust 核 | 用 Rust 重写模型层或密码学/RDMA 驱动毫无算力收益且脱离上游生态 |

<a id="boundary-rules"></a>

#### 3 类跨语言边界铁律（全系统只允许这 3 种交界）

| 边界类型 | 位置 | 交互机制 | 硬约束 |
|---|---|---|---|
| **① 跨进程消息（Rust ↔ Py/C）** | 前端 ↔ Stage；前端 ↔ 独立软编池 | ZMQ / UDS 控制帧 + 双向 SHM **96B 定长句柄** | 大张量绝不进消息拷贝；双向 Schema 字段数严格校验（防 `#68343`） |
| **② 同进程函数（Python ↔ Rust）** | Stage 调调度/KV；Worker 调连接器写端 | 薄 PyO3（`unwind`）+ `allow_threads` | **按整批/整块调用**；放 GIL 后绝不碰 Python 对象，**Rust 绝不长期持有 `PyObject`**；有限资源显式 `release()`；`unwind` 拦 panic 转异常，禁传 GPU 显存裸指针 |
| **③ 底层原生调用（Py/Rust → C++/CUDA）** | Worker 模型计算、硬编、权重校验、RDMA | PyTorch / CUDA / NVENC / OpenSSL / 厂商 RDMA | **永久保留原生生态**，绝不重造算子、密码学或驱动轮子 |

<details>
<summary>展开查看：全系统 12 条跨语言交互审计清单（研发对接用）</summary>

| # | 调用方（语言 · 进程） | 被调方（语言 · 进程） | 边界类型 | 交互机制与数据 | 关键约束 |
|---:|---|---|---|---|---|
| 1 | `frontend_selection.py`（Python 启动器） | `vllm-omni-rs`（Rust 前端） | Py → Rust 启动 | `subprocess` + stdin 配置 + 32B 会话密钥 fd | 启动期一次性执行，禁经环境变量传密钥 |
| 2 | `vllm-omni-rs`（Rust 前端） | Stage 0/1 `Executor`（Python） | Rust ↔ Py IPC | ZMQ + `omni-wire-schema`（Msgpack + 96B 句柄） | 星型控制面；未知/缺失字段 fail-fast |
| 3 | `vllm-omni-rs`（Rust 前端） | Worker 进程（Python） | Rust → Py SHM | 上游 `vllm-shm-object-storage`（Ingress 写） | 兼容 macOS ≤ 30B SHM 名 |
| 4 | Worker `omni-stage-connector`（Rust） | 前端（Rust 读端）或独立软编池（C/PyAV） | Rust → Rust/C SHM | `omni-shm-protocol`（Egress 写，96B 句柄透传） | 显式 `release()` + 位图回收 + TTL 代次轮换 |
| 5 | `vllm-omni-rs`（Rust 前端） | 独立视频软编池（C `libx264` / PyAV） | Rust ↔ C/Py UDS | UDS 传 96B 句柄 ↔ 回传百 KB H.264 NAL | 仅无 NVENC 卡启用；故障不击穿前端 |
| 6 | 前端 `coord-client`（Rust） | `omni-coordinator-server`（Rust） | Rust ↔ Rust ZMQ | ZMQ PUB/SUB 版本化成员快照 | 单机同进程，多前端独立部署防脑裂 |
| 7 | P1 过渡期 Python APIServer | `omni-audio-py`（Rust 伴生包） | Py ↔ Rust PyO3 | `decode_..._into(..., out: &mut [f32])` 放 GIL | 单核直调 / 批处理 ≤ 4T；**P2 合入前端后此 FFI 消灭** |
| 8 | Stage 0 Python `Executor` + `omni-ar-adapter` | 上游 `vllm._rust_core` / `vllm._rust_kv_cache` | Py ↔ Rust 公开钩子 | 经上游预编译扩展的公开钩子组合 | **禁止在 `vllm-omni-native.so` 中静态双链上游核** |
| 9 | Stage 1 Python `Executor` + Cache 钩子 | `omni-diffusion-scheduler` / `omni-worldkv` | Py ↔ Rust PyO3 | 批级 `BatchPlan` / 扁平 `PoseQuery` + 水位 | 两核进程内纯 Rust 互调；Cache 策略留 Python 回调 |
| 10 | Stage Python `MultiprocExecutor` | 多卡 Worker 子进程（Python） | Py ↔ Py IPC | ZMQ / SHM 广播 `BatchPlan` ↔ 回传句柄与水位 | 单卡 `UniProc` 退化为同进程直调 |
| 11 | Worker Python `Model Runner` | `omni-stage-connector-py`（Rust） | Py ↔ Rust PyO3 | 申请 Egress SHM 槽位 / 96B 句柄 / RDMA 租约 | 仅操作主机连续缓冲与元数据，不碰 GPU 指针 |
| 12 | Worker `Model Runner` / `connector` | PyTorch / CUDA / NVENC / OpenSSL / RDMA | Py/Rust → 原生 | 算子、显存直编、多线程 SHA-256、跨机 P2P | 永久原生边界；权重校验保持 P0 Python 线程池 |

</details>

<a id="decision-4"></a><a id="decision-1"></a>
<a id="decision"></a>

### 2.4 模块优先级决策总表与双轨准入门禁（SSOT）

下表为全系统**唯一的模块归属、轨道与分阶段裁决表**（所有后续章节以本表为单一信源）：

| 模块 / 能力 | 终态来源与 Crate 归属 | 物理进程 / 轨道 | 阶段与门禁类型 | 决策依据与关键边界 |
|---|---|---|---|---|
| **视频两跳透传与双向 SHM** | **复用上游 + 共享纯库**（`vllm-shm-object-storage` + `rust-common/omni-shm-protocol`） | Worker 写端（B）↔ 前端读端（A） | **P0 透传 → P2 双向统一**（性能门禁） | P0 纯 Python/GPU 先拿 **B2 `12.7×`（2.81 ms）**；补齐上游缺少的 Egress 读端与 96B 定长句柄 |
| **实时世界模型视频编码** | **原生硬件/隔离软编**（P0 `ultrafast` → P1/P2 **Worker GPU NVENC** / 独立软编池） | Worker GPU（主线）/ 独立软编池（无硬编卡） | **P0 预设止损 → P1/P2 分流根治**（性能门禁） | CPU 软编 `45.6–401.7 ms` 才是真瓶颈；有 NVENC 卡显存直编，无硬编卡 GPU 转 `YUV420p` 交独立进程 |
| **全双工音频融合热核** | **Omni 新增 Rust**（`rust-common/omni-audio-core` + 过渡壳 `omni-audio-py`） | P1 API 进程（B）→ P2 前端阻塞池（A） | **P1（轨道 B 主线）**（性能门禁已过） | 实测 **`6.3–13.8×`**（4T **`32.3×`**）；过渡期单核直调/批处理 `≤ 4T`，P2 零改动单向链入前端 |
| **单端口前端与多模态路由** | **复用上游 + Omni 新增**（`vllm-cmd/server/chat/mm-cache` + `vllm-omni-rs`/`omni-api-routes`/`omni-media-pipeline`/`omni-wire-schema`） | 轨道 A 前端（`abort`） | **P1 先导前移 → P2 全双工合流**（上游门控 + 补测门禁） | P1 借已合入 `#43774` 吃单阶段多模态与离线薄路由；P2 合流全双工前须先完成 `journal` 去重 + `orjson` 补测并与 8 卡 GPU 容量对照 |
| **DAG 编排与集群协调** | **Omni 新增 Rust**（`omni-orchestrator` + `omni-coordinator` 服务端/订阅端） | 轨道 A（多前端下协调服务端独立部署） | **P2 → P3**（上游门控 + 一致性门禁） | 承接声明式 DAG 与单主 `journal`/`epoch` 原子打断；多前端副本拆独立轻量协调服务防脑裂 |
| **AR 调度与离散 `PrefixCache`** | **复用上游 Rust**（`#66862` 5.2× + `#72882` 11.3–44.3× + 薄钩子 `omni-ar-adapter`） | Stage 进程 | **P2**（上游合入门控） | P0 先清 `fast_allocate` monkey-patch；P2 经公开钩子组合接入，**严禁双链 `.so`** |
| **连续位姿记忆（`WorldKV`）** | **Omni 新增 Rust**（`omni-worldkv-core + -py`） | Stage 进程（轨道 B `unwind`） | **P2**（**先补长时 Profile 过性能门禁**） | 6-DoF 检索与离散前缀正交；淘汰槽须等 Worker 完成水位（CUDA Event）异步安全释放 |
| **Diffusion 通用调度器** | **Omni 新增 Rust**（`omni-diffusion-scheduler`） | Stage 进程（轨道 B `unwind`） | **P3**（一致性门禁） | 仅下沉通用队列、热槽、CFG/SP 分片与 96B 透传；**`Cache-DiT`/`TeaCache` 保留 Python 策略钩子** |
| **跨阶段连接控制面** | **Omni 新增 Rust**（`omni-stage-connector`） | Worker 进程（轨道 B `unwind`） | **P3**（一致性门禁） | 收口 Worker 侧 Egress SHM 写端与跨机 RDMA/Mooncake 显式租约（底层调原生 RDMA 库） |
| **模型执行、权重校验与设备库** | **永久留 Python / 原生生态**（538k 行模型、`Executor`、P0 10 行线程池 SHA-256、原生库） | Executor + Worker 进程 | **永久不迁移** | 与上游 `#61024` 边界一致；权重校验 `8.43 GB/s` 已跑满硬件，不做无意义 Rust 重写 |

**A / B / C 评测与双轨准入门禁**：坚持把算法/GPU 改造（`A → B`）与语言迁移（`B → C`）分开归因（分别报告 `1 − T_B/T_A`、`1 − T_C/T_B` 与 `1 − T_C/T_A`，按 Amdahl 定律优先削减整条关键路径）：
- **性能驱动门禁**（音频核、全双工前端、`WorldKV`）：须在实测基线 `B` 上证明可归因 CPU 瓶颈超阈值且 `B → C` 达到预设最小收益，否则停在 `B`；
- **一致性驱动门禁**（P3 Diffusion 通用调度、连接控制面、协调器）：允许单模块微延迟与 `B` 持平，但须证消除跨语言胶水带来净维护减负，且尾延迟、内存与算法迭代敏捷度零回退；
- **等价门禁**：剔除预热报告 P50/P95/P99/Max，状态机类模块按上游 `#66862`/`#72882` 范式跑确定性种子**差分 fuzzing** 证逐位等价。

<a id="architecture-3"></a>

### 2.5 三层源码布局（唯一目录规范）

因 Cargo 的 `[profile.*]`（`panic`、`lto`）与全局 allocator 在 Workspace 内全局生效，按**“一层零 Python/无 panic 假设共享纯库 + 两个物理隔离发布 Workspace”**组织，随 `[P1] → [P3]` 门控渐进创建（`vllm_omni/` 下仅保留模型层、策略钩子、`Executor`、`omni-ar-adapter` 与薄启动器 `frontend_selection.py`）：

```text
# 共享纯库层：无独立发布产物，零 libpython 依赖，不绑定 panic 或 allocator（被 A/B 单向路径引用）
rust-common/
└── crates/
    ├── omni-wire-schema/              [P1 前移] 跨语言控制帧、96B 定长句柄与 Schema 黄金校验（防 #68343）
    ├── omni-shm-protocol/             [P1/P2] 双向环形 SHM 布局、HMAC-128 与槽位位图回收
    └── omni-audio-core/               [P1 已过门槛] 纯 Rust 连续流 SIMD 重采样 + Base64 + G.711（6.3–13.8×）

# 轨道 A：全 Rust 单端口前端与编排（独立 Workspace，panic = "abort"，零 PyO3，单向引用 ../rust-common）
rust-frontend/
├── Cargo.toml                         锁定上游 vllm-cmd/server/chat/text/llm/client/shm/mm-cache 版本 tag
└── crates/
    ├── omni-api-routes/               [P1 离线/单阶段薄路由 → P2 全双工 WS] 多模态协议路由（#43774 / #53452）
    ├── omni-media-pipeline/           [P2] 链接 omni-audio-core（独立阻塞池）+ 轻量 fMP4 封装（不含 C 软编）
    ├── omni-orchestrator/             [P2/P3] Multi-Stage DAG 编排 + 单主全双工状态机（journal/epoch 原子打断）
    ├── omni-coordinator/              [P3] 集群协调服务（独立/单机同进程）+ 嵌入式只读订阅端
    └── vllm-omni-rs/                  [P1 先导原型 → P2 完整装配 (#74422/#74449)] 单端口统一二进制

# 轨道 B：后端控制内核伴生包（独立 Workspace，panic = "unwind"，沿用宿主 allocator，单向引用 ../rust-common）
rust-native/
├── Cargo.toml                         [profile.release] panic = "unwind"（严禁静态双链上游 .so）
├── pyproject.toml                     maturin 构建 vllm-omni-native（纯 CPU 伴生包）
└── crates/
    ├── omni-audio-py/                 [P1 过渡] 包装 omni-audio-core（单核直调 / 批处理 ≤4T；P2 合入前端后退场）
    ├── omni-worldkv-core/ + -py/      [P2 · Profile 过关后] Stage 进程 6-DoF 位姿检索 + Rewind + CUDA Event 延迟回收
    ├── omni-diffusion-scheduler/ + -py [P3 · 一致性门禁] Stage 进程通用队列/热槽/CFG·SP/96B 透传（Cache 策略留钩子）
    └── omni-stage-connector/ + -py    [P3 · 一致性门禁] Worker 侧 Egress SHM 写端 + 跨机 RDMA 票据
```

<a id="modules"></a>

## 3. 核心模块详细设计（原结构 → 重构目标）

> **阅读导引**：本章按请求流依次展开 **3.1 前端与编排 → 3.2 后端调度与视频编码 → 3.3 跨进程 SHM 与线协议**，聚焦「源码现状 → 重构目标与关键细节」（相对路径默认位于 `vllm_omni/` 下）。

<a id="services"></a>

### 3.1 前端与编排重构：从“单核 FastAPI 混跑”到纯 Rust `vllm-omni-rs`

把挤在单核 Python `uvicorn/asyncio` 的路由、入站音频、全双工 `journal`、多阶段编排与 `fork` 协调器整体迁入单端口 `vllm-omni-rs`，重型 C 视频软编彻底移出前端进程（**[图 7](#fig-39)**）：

<a id="fig-39"></a>

**图 7　3.1 前端进程 `vllm-omni-rs` 内部架构与重构后请求流**（绿 = 复用上游 `vllm-rs`，橙 = `vllm-omni` 新建，红虚线 = 外部故障隔离进程；底部汇总标准 Chat、全双工语音、实时视频 3 条路径；独立高清 SVG 渲染）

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

| 前端子模块 | 现状源码与痛点 | 重构目标结构 |
|---|---|---|
| **HTTP / WS 接入** | `entrypoints/openai/api_server.py`（172 KB）+ `serving_*.py` + `duplex/websocket.py`<br>单核扛 JSON + WS + `asyncio`，~300 路撞墙 | 单端口 `vllm-omni-rs`（`vllm-server` + `omni-api-routes`），同监听承接文本与 `/v1/images`、`/v1/videos`、`/v1/realtime` |
| **入站音频处理**（[3.1.1](#services-1)） | `duplex/audio_encoding.py`、`engine/duplex/audio.py`、`live/audio.py`<br>逐块建滤波器失真 2652 LSB；多线程受 GIL 倒退 30.5% | `omni-audio-core` 整链融合 + 跨块保状态（≤ 1 LSB），跑在前端**独立有界阻塞池**不占 Tokio I/O |
| **DAG 编排与打断**（[3.1.2](#services-4)） | `engine/orchestrator.py` + `duplex_orchestrator.py` + `duplex/delivery.py`<br>`journal` 二次 JSON 税；打断缺水位致残留旧音；部分大载荷绕回前端 | 内嵌 `omni-orchestrator`（声明式 `StageGraph`）：控制星型 + Stage 间大张量 P2P 直连；单主原子 `journal/epoch` + `≤ 2` 块流控 |
| **集群路由协调** | `distributed/omni_coordinator/omni_coordinator.py`<br>Python `fork` 派生，多前端易路由脑裂 | `omni-coordinator` 拆轻量服务端（ZMQ PUB/SUB 快照）+ 前端无锁 `ArcSwap` 订阅端；单机同进程，多前端独立部署 |

<a id="services-1"></a>

#### 3.1.1 音频实时处理核（`omni-audio-core`）关键设计

- **跨块保状态**：提供有状态连续流 `AudioStreamResampler`（跨块保留多相滤波器延迟线，全局 `Arc` 共享只读系数表，`reset()` 打断清状态、`flush_into()` 仅在流结束补尾），1 秒 24→16 kHz 正弦波误差从旧实现 **2652 LSB** 压至 **0 LSB**（验收 ≤ 1 LSB，`int16` 刻度）。
- **零分配融合接口**：单次调用融合 `Base64 → G.711/PCM16 → f32 → SIMD 多相 FIR`，由调用方传入目标缓冲（`decode_base64_and_resample_into` / `decode_pcm_and_resample_into(..., out: &mut [f32]) -> Result<usize>`）。P1 过渡期 PyO3 单核直调或批处理 `≤ 4T`，P2 合入前端阻塞池后消灭 FFI。

<details>
<summary>展开查看：4 类输入采样率的多相滤波器参数与核内优化细则</summary>

按仓库现有公式（约分后取 `20 × max(up, down) + 1` 抽头，目标 16 kHz），输出样本数上界为 `ceil(in_samples * up / down) + max_delay`：

| 输入采样率 | 约分后 up / down | 总抽头数 | 实现要点 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 融合 `Base64 + G.711 (μ-law/A-law) + FIR`，单块 `4.32 μs`，误差 ≤ 1 LSB |
| 24 kHz | 2 / 3 | 61 | 全双工主链路（20 ms 块），单块 `6.19 μs`，支持显式 `flush_into()` |
| 44.1 kHz | 160 / 441 | 8821 | 大系数表全局 `Arc` 只读共享，避免每会话重复分配，单块 `9.03 μs` |
| 48 kHz | 1 / 3 | 61 | 整数 3:1 降采样专用 SIMD 快路径，零多余插零分支 |

</details>

<a id="services-3"></a><a id="orchestrator-design"></a><a id="coordinator-design"></a>
<a id="services-4"></a>

#### 3.1.2 全双工打断原子语义与重连边界

全双工打断（barge-in）须消除乱序迟到块与内核 TCP 发送缓冲吐出的旧音频，重构后在前端同进程单主临界区内闭合（**[图 8](#fig-21)**）：
1. **单主原子代次 + 下游水位**：前端原子递增 `epoch` 并向活跃 Stage 广播 `Cancel(req_id, epoch)`；下游 Stage 持久记 **`min_valid_epoch`**，直接丢弃迟到旧块；
2. **出站窗口流控**：限制单连接未确认（in-flight）出站音频 **`≤ 2` 块（500 ms）**，不让旧音频积压在内核 TCP 缓冲；
3. **重连亲和回放**：断线亲和回原实例，校验令牌与租约代次后按序重放 `journal`；重放中途遇新打断立即终止并切新 `epoch`。

<a id="fig-21"></a>

**图 8　单主原子语义下的全双工语音请求、打断与回放路径**（`journal` 与 `invalidate` 始终在前端同一进程内完成）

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
<summary>展开查看：断线重连边界承诺与未纳入首期范围的能力</summary>

| 场景 | 首期承诺 | 需独立设计（非首期承诺） |
|---|---|---|
| 客户端断线、原前端实例存活 | 令牌有效且日志覆盖缺失序号时，亲和回原实例轮换令牌并按序重放 | 日志过期或超限后的全量重新同步 |
| 多前端水平扩展 | L7 代理按会话亲和路由回原实例 | 跨实例迁移在途推理现场 |
| 并发重连 / 旧连接迟到关闭 | 以连接代次和租约隔离，激活失败按现有逻辑回滚 | 多实例共享一致租约与持久化日志 |
| 后端 Worker 退出 / 世界模型状态丢失 | 明确终止旧会话并返回状态丢失原因 | 一致快照、KV 与 VAE 状态恢复 |

</details>

<a id="backend-ar"></a><a id="backend-diffusion"></a><a id="backend-worldkv"></a><a id="backend-connector"></a>
<a id="services-5"></a>

### 3.2 后端重构：Stage / Worker 分层与视频编码硬件分流

将纯 CPU 调度与 KV 账本沉入 Stage Rust 核，模型与算法 Cache 策略留在 Python，视频编码按 GPU 硬件能力分流（**[图 9](#fig-36)**）：

| 后端模块 | 所在进程 | 现状源码与痛点 | 重构目标结构 |
|---|---|---|---|
| **AR 调度与离散 KV** | Stage | `core/sched/omni_ar_scheduler.py`（8.4k 行）+ `fast_allocate.py`<br>子类覆写 + monkey-patch 侵入上游，升级必断 | 清 `fast_allocate` patch，经薄 `omni-ar-adapter` 通过上游公开钩子组合 `#66862` / `#72882`（不双链 `.so`） |
| **Diffusion 调度与缓存** | Stage | `diffusion/sched/`（`step_scheduler.py`/`request_scheduler.py`）+ `diffusion/cache/*`<br>通用热槽调度与高频算法策略耦合 | 通用队列、热槽、CFG/SP 分片与 96B 透传下沉 `omni-diffusion-scheduler`；`Cache-DiT`/`TeaCache` 保留 Python 策略钩子 |
| **连续位姿记忆（`WorldKV`）** | Stage | `experimental/ar_diffusion/worldkv.py` + `diffusion_kv/manager.py`<br>纯 Python 检索；Stage 无 CUDA Context，淘汰易踩脏 GPU | 独立核 `omni-worldkv`（过 Profile 门禁后落地）：6-DoF 近邻检索 + 滑动淘汰 + Rewind；淘汰槽入延迟队列，等 Worker 回传 **`completed_step_watermark: u64`** 安全释放 |
| **模型前向与权重校验** | Worker | 538k 行 PyTorch 模型与 `Model Runner`；冷启动串行 SHA-256 | 模型层永久留 Python/CUDA；权重校验保留 P0 10 行 Python 线程池调 OpenSSL SHA-NI（`8.43 GB/s`） |

<a id="fig-36"></a>

**图 9　3.2 后端进程内部架构：Stage 控制进程 + Worker 执行进程与视频硬件分流**（绿 = 公开钩子复用上游，橙 = Omni 新建 Rust 核，蓝 = 保留 Python 壳/策略/模型，灰 = 永久原生生态，红虚线 = 独立软编隔离；独立高清 SVG 渲染）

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

#### 3.2.1 实时视频编码重构：按 GPU 有/无 NVENC 硬件分流

由于 **A100 / H100 / H200 / B200 无 NVENC 硬编引擎**（仅 L4 / L20 / L20X / L40S / RTX 具备），视频编码必须硬件分流：

| 场景 / 硬件 | 现状瓶颈 | 重构目标结构 | 核心收益 |
|---|---|---|---|
| **有 NVENC 卡**<br>L4 / L20 / L40S / RTX | 两跳传 13.71 MiB RGB → API 进程内 `libx264` 软编（`45.6–401.7 ms`） | Worker 在 **GPU 显存内 RGB→NV12 + NVENC 硬编**，跨进程仅传百 KB H.264 NAL，前端纯 Rust 封装 fMP4（上线前核查并发会话配额） | 消灭 13.71 MiB D2H、大 SHM 搬运与主机 CPU 软编 |
| **无 NVENC 主力卡**<br>A100 / H100 / H200 / B200 | 13.71 MiB RGB 进主机做 `libswscale` + `libx264`，软编抖动拖垮在线连接 | ① Worker **GPU 先转 `RGB24 → YUV420p`**；② 96B SHM 句柄交**独立软编子进程池**（`slice-threads`）；③ UDS 回传 NAL 由前端封装并 `release()` | 带宽立砍 **50%**（`13.71 → 6.86 MiB`），消灭 `libswscale`；进程隔离保护 `abort` 前端 |
| **离线浮点帧视频**<br>Wan / Flux | Worker 传 `float32`（854 MiB）到主机量化 | Worker **GPU 侧直接量化为 `uint8`**，走按需 SHM + 8T `torch.copy_` 透传 | 砍 **75% PCIe 流量**（`854 → 214 MiB`），无需 CPU 重写 |

<a id="transport"></a>

### 3.3 进程间共享内存、序列化与跨机连接重构

<a id="transport-1"></a>

#### 3.3.1 数据高速路、现有代码改造清单与「复用 vs 新建」边界

重构前后数据路径从 **4 次拷贝 + 两套不兼容 SHM（`35.63 ms`）** 收敛为 **1 次写入 + Stage 跳过 `unpack` 原样透传 96B 句柄（P0 B2 `2.81 ms`，离线 400 MiB `73.9 ms`）**，详见 **[图 10](#fig-15)**：

<a id="fig-15"></a>

**图 10　3.3 跨进程双向共享内存与线协议重构：4 次拷贝（上） → 1 次写入 + 96B 透传（下）**（绿 = 复用上游 `vllm`，橙 = Omni 新建补齐 Egress 读端与防泄漏治理，蓝 = P0 优先改造代码；独立高清 SVG 渲染）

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

**1）现有 `vllm_omni/` 代码改造清单（P0 纯 Python 即可先拿 12.7× 收益）**：

| 现有源码 | 现状痛点 | 改造动作 | 阶段 |
|---|---|---|---|
| `diffusion/models/lingbot_world/pipeline.py`（`_uint8_frames`） | 非连续张量直接 `.cpu().numpy()`，CPU 三通道交织（`6.97 ms`） | GPU 补 `.contiguous()`（无 NVENC 卡可 GPU 转 `YUV420p`），删 CPU 交织 | P0 |
| `diffusion/ipc.py` + `diffusion/worker/diffusion_worker.py` | 逐块 `SharedMemory(create=True)`；`_SharedMemoryLease` 靠 `__del__` | 小块走固定环槽、大块按需 SHM + 8T `torch.copy_`；显式 `release()` 取代 `__del__` | P0 → P2 |
| `diffusion/executor/multiproc_executor.py` + `stage_diffusion_proc.py` + `omni_connectors/utils/serialization.py` | 强制 `unpack`；`_encode_ndarray` 调 `arr.tobytes()` 塞 ZMQ | 识别透传句柄**跳过 `unpack`** 原样转发；`serialization.py` 加句柄标记、内联小数组改 `memoryview` | P0 |
| `diffusion/stage_diffusion_client.py` + `video_api_utils.py` + `diffusion/utils/media_utils.py` | 反序列化整块字节；`FragmentedMP4Muxer` 默认软编 `401.7 ms` | 只读 `mmap`（`writeable=False`）；将 `lease.release` 接入 `_QueuedChunk.on_consumed` 并在 `finally` 归还 | P0 → P2 |
| `omni_connectors/connectors/shm_connector.py` + `mooncake_*` / `nixl_connector.py` | 与 `ipc.py` 双轨分裂；跨机缺统一租约回收 | 收口至 `omni-shm-protocol`（同机）与 `omni-stage-connector`（跨机 `RdmaTransferLease` + `AckRelease`） | P2/P3 |

**2）上游 `vllm` 复用 vs `vllm-omni` 新建边界（实查上游源码确认）**：

| 传输能力 | 策略 | 实查依据与落点 |
|---|---|---|
| **Ingress（前端写输入图/视频 → 后端读）** | **直接复用上游** | 上游 Rust [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) + `vllm-mm-cache` 与 Python `shm_object_storage.py` 已完整覆盖 |
| **P0 Python 环形缓冲与大张量模式** | **复用 / 遵循** | 上游 Python `shm_object_storage.py` 已有双向读写 + HMAC；沿用 `#72064`（8T `copy_`）、`#73430`（按需溢出）、`#68400`（控容量） |
| **Egress Rust 读端（Worker 写 → 前端读）** | **必须新建** | **关键实查缺口**：上游 Rust `vllm-shm-object-storage` 目前**仅有写端**，无 Rust 读端与 PyO3 写端绑定，由 `rust-common/omni-shm-protocol` 补齐双向单源布局 |
| **两跳句柄透传 + 严格线协议校验** | **必须新建** | 上游仅一跳且经 `MsgpackSerde` 打包对象；Omni 在 `omni-wire-schema` 建 96B 定长句柄 + 字段数严校验 |
| **位图非阻塞回收 / TTL 代次轮换 / 孤儿清扫** | **必须新建** | 上游为严格 FIFO（单慢读者卡全环）；Omni 多路流式并发需 64B 槽头位图回收、硬 TTL 轮换与按需段 sweeper |
| **同机 SHM + 跨机 RDMA 多阶段编排** | **必须新建** | `omni-stage-connector` 统一同机 96B 句柄与跨机 RDMA 租约（Stage 间 P2P 直传不绕前端） |

<a id="transport-3"></a>
<a id="transport-2"></a>

#### 3.3.2 防泄漏、防卡死与容量治理

按最大 600 MB 视频预留固定大槽会把 4 通道 × 8 槽 `/dev/shm` 撑爆至 **19.2 GB**（上游 `#68400` 同类教训）。重构后以 4 重机制兜底（**[图 11](#fig-16)**）：
1. **显式 `release()`**：消费端在 `finally` 归还槽位；需长期持有时在边界拷贝私有副本后立即释放。
2. **位图回收 + 满池按需溢出**：按 `slot_id` 位图分配消除 FIFO 队头阻塞；池满或 > 32 MiB 离线载荷自动切**按需一次性 SHM**。
3. **硬 TTL 代次轮换**：存活读者单协程漏释放超硬 TTL（如 30 s）时，写者切 **`generation + 1`** 新段，旧段排空后 `munmap`/`unlink`（严禁对活跃映射 `ftruncate` 防 `SIGBUS`）。
4. **孤儿清扫 + 分离预算**：按需段命名 `omni_<pid>_<seq>`，读者 `shm_open` 后立即 `unlink`，后台 sweeper 清理崩溃残留；小固定环与超大按需段分离预算。

<a id="fig-16"></a>

**图 11　重构后共享内存槽位生命周期与代次自愈状态机**（慢消费自动溢出回退，漏释放超 TTL 自动轮换新代次）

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

#### 3.3.3 线协议与跨语言防漂移（`omni-wire-schema`）

所有跨语言控制帧与句柄由 `rust-common/omni-wire-schema` 单源定义，守住三条底线：
- **严格字段校验**：帧头含魔数、版本、字段数与 Schema 指纹；未知或缺失关键字段立刻 fail-fast（防 `#68343`），CI 跑双向黄金字节回归。
- **句柄防伪防越界**：96B 句柄全字段覆盖 **HMAC-SHA256-128**（32B 密钥经启动握手 fd 分发，绝不走环境变量），读端强校验维数、偏移边界与 `monotonic_id`。
- **元数据修补零拷贝**：末阶段仅更新标量元数据时只改控制帧，原样透传大张量句柄。

<details>
<summary>展开查看：精确字节布局（64B 槽头 + 96B 句柄 + 按需段）与异常恢复矩阵（研发实现规范）</summary>

```text
WireEnvelope { magic: u32, proto_ver: u16, field_count: u16, schema_hash: u64, req_id, stage_id, epoch, payload }

// 1. 共享区 64B cache-line 对齐槽头（跨进程严禁放标准 Mutex，固定 Little-Endian）
ShmSlotHeader (64B, #[repr(C, align(64))]) {
    state: AtomicU32,            // 0=Free, 1=Writing, 2=Published(Release), 3=Stalled
    reader_count: AtomicU32,     // 读者 Acquire 校验，显式 release() 执行 AcqRel fetch_add(1)
    expected_readers: u32,       // 本次签发目标读者数（reader_count >= expected_readers 后写者回收）
    flags: u32,                  // 布局/色彩标志（RGB24 / YUV420p 等）
    slot_monotonic_id: u64,      // 与句柄 monotonic_id 强一致校验，防 ABA 与重复 release()
    _reserved: [u8; 40],         // 补齐 64B 独立缓存行，消除伪共享
}

// 2. 固定池 96B 自然对齐定长句柄（固定 Little-Endian，零 padding：24 + 48 + 16 + 8 = 96B）
//    建池握手期将 pool_id 映射至 ≤30B POSIX SHM 名称（兼容 macOS 31B 限制，且 macOS 仅 ftruncate 一次）
ShmTensorHandle (96B 定长) {
    offset: u64,                 // [0..8)   槽位内数据偏移（强校验 offset + nbytes <= pool_size）
    nbytes: u64,                 // [8..16)  连续字节长度
    monotonic_id: u64,           // [16..24) 防 ABA / 陈旧句柄
    shape: [u64; 6],             // [24..72) 最多 6 维连续形状（保留空张量/标量语义）
    hmac_tag: [u8; 16],          // [72..88) 截断 HMAC-SHA256-128（覆盖全部元字段）
    pool_id: u16,                // [88..90) 写者分区池 ID
    generation: u16,             // [90..92) 池代次号（支持 Stalled 轮换）
    slot_id: u16,                // [92..94) 槽位 ID（支持位图非阻塞回收）
    dtype: u8, ndim: u8,         // [94..96) 保留 bfloat16 位模式，ndim <= 6
}

// 3. 按需溢出段描述符（使用启动期 32B 会话主密钥 session_hmac_key 签名，shm_open 后立即 unlink）
OnDemandShmHandle { shm_name: [u8; 30], nbytes: u64, monotonic_id: u64, shape: [u64; 6], dtype: u8, ndim: u8, hmac_tag: [u8; 16] }
```

| 异常场景 | 必须执行的动作 | 恢复与隔离边界 |
|---|---|---|
| 写者超时、设备 DMA 状态未知 | 保留源 Tensor、目标映射与设备事件，不签发句柄（未确认设备停止访问前禁复用或取消映射） | 清理失败则隔离该段，待 Worker 安全重启 |
| 读者取消、崩溃或单协程漏 `release()` | 新块自动回退按需 SHM / 内联；超硬 TTL 后触发**代次轮换（`generation + 1`）** | 不覆写旧段、不阻塞健康会话；旧段排空后 `munmap`/`unlink` |
| 按需 SHM 打开窗口期对端崩溃 | 读者 `shm_open` 后立即 `unlink`；sweeper 按 `omni_<pid>_<seq>` 存活与 TTL 清理孤儿 | 长期运行无 `/dev/shm` 孤儿残留 |
| 陈旧句柄、重复确认或跨代误读 | 校验全字段 HMAC-128、`generation` 与 `monotonic_id`，拒绝无效句柄 | 旧确认不得影响新代次数据 |

</details>

<a id="release"></a>

## 4. 构建打包、启动裁决与上游协同治理

<a id="release-1"></a>

### 4.1 双轨独立制品、工具链与 ABI 边界

保留现有主包为纯 Python `py3-none-any.whl`（[`pyproject.toml`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1) 支持 Python 3.11–3.14，[`setup.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43) 按设备选依赖），双轨 Rust 制品严格物理分离（**[图 12](#fig-24)**）：

<a id="fig-24"></a>

**图 12　4.1 双轨独立构建产物与启动期一次性裁决**（物理隔离 `rust-common` / `rust-native (unwind)` / `rust-frontend (abort)`，全进程组一次写死；独立高清 SVG 渲染）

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

| 制品 / 层级 | 构建链与 Workspace 约束 | ABI 与发布边界 |
|---|---|---|
| 共享纯库 `rust-common/` | 无独立发布产物，零 `libpython`、无 panic/allocator 假设 | 被轨道 A / B 单向路径引用，CI 校验共享依赖版本一致 |
| 纯 Python 主包 | `setuptools`（`py3-none-any.whl`） | 无需 Rust 工具链即可运行完整 P0 Python 回退路径 |
| 轨道 B · `vllm-omni-native` | `rust-native/`，`maturin`，**`panic = "unwind"`**，沿用宿主 allocator | 纯 CPU 伴生包，**绝不链接 CUDA/ROCm/NPU**，**禁静态双链上游 Rust 核**；Linux x86_64/aarch64 评估 `abi3-py311`，**明确 `abi3` 不兼容 Python 3.13t/3.14t free-threaded（no-GIL）**，no-GIL 走独立 wheel 或回退 Python |
| 轨道 A · `vllm-omni-rs` | `rust-frontend/`，**`panic = "abort"`**，对齐上游 [`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）与 MSRV（1.95+） | 锁定上游 `vllm` 版本 tag 与 `Cargo.lock`（夜间 CI 漂移探测）；验证单端口监听、`--dry-run`、信号与退出 |

<a id="release-2"></a>

### 4.2 启动期一次性裁决与实例级灰度回滚

采用对齐上游 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 的粗粒度启动期裁决（不维护细粒度组合开关，**绝不做运行中按请求动态静默降级**）：

| 环境变量 | 启动期行为（全进程组一次写死） | 运行期约束 |
|---|---|---|
| `VLLM_OMNI_NATIVE=0`（默认起步） | 轨道 B 伴生扩展全走 Python 路径 | 打印单行决策日志记录后端及原因 |
| `VLLM_OMNI_NATIVE=auto` | 一次性校验版本、ABI（含 no-GIL 检查）与 Schema 指纹，将 `0`/`1` 裁决广播给所有子进程 | 生命周期内不中途切换，确保多 Worker 行为一致 |
| `VLLM_OMNI_NATIVE=1` | 强制启用；缺失伴生包或探针失败直接 **fail-closed 拒绝启动** | 防止 CI / 压测静默落回 Python 掩盖故障 |
| `VLLM_USE_RUST_FRONTEND={0,auto,1}` | 沿用上游 `#72401` / `#72769` 机制，借 `--dry-run` 与插件规则在启动期裁决轨道 A | 异常按实例摘流排空后重启回退（**[图 13](#fig-25)**） |

<a id="fig-25"></a>

**图 13　4.2 实例级灰度发布与安全回滚流程**（启动期锁定后端，异常按实例摘流排空并显式 `release()` 回退；独立高清 SVG 渲染）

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

- **入口适配与依赖锁定**：所有对 `vllm.entrypoints.*` 的调用收敛在适配层，跟踪 [`#52131`](https://github.com/vllm-project/vllm/pull/52131)、[`#47454`](https://github.com/vllm-project/vllm/pull/47454) / [`#65546`](https://github.com/vllm-project/vllm/pull/65546) 的 `EndpointPlugin` 演化；`rust-frontend/` 锁定上游 tag 配合夜间 CI 编译探测提前暴露内部 crate 签名变更。
- **P1→P3 过渡期双栈治理（防双写漂移）**：① 模型定义与高频算法策略（`Cache-DiT` / `TeaCache`）始终唯一留在 Python，接入新模型无需改两套控制面；② 跨阶段字段一律先合入 `rust-common/omni-wire-schema` 生成双向黄金测试，未稳定契约的实验路由只在 Python 单点迭代，严禁长期双写。
- **`#72769` 默认 `auto` 回归门禁**：上游自 2026-12-15 默认切为 `auto`（[`#68784`](https://github.com/vllm-project/vllm/issues/68784)），按 `#72401` 规则检测到 `general_plugins` / `endpoint_plugins` 时自动回退 Python 前端。每次升级上游必跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口回归（**[图 14](#fig-14)**）。

<a id="fig-14"></a>

**图 14　4.3 上游 `#72769` 默认 `auto` 回退策略与分层升级验证链**（三入口必测 + 统一契约回归 + 由底向上五步排错；独立高清 SVG 渲染）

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

**五步分层升级验证顺序**：普通 `vllm serve` → Omni Python 插件回退 → `rust-common` 双向 Schema/SHM 测试 → 轨道 B 伴生包（含上游公开钩子适配）→ 轨道 A 单端口二进制 `vllm-omni-rs`。

<a id="delivery"></a>

## 5. 分阶段演进路线图与评测口径

<a id="delivery-1"></a>

### 5.1 四阶段门控演进路线图

已完成源码核对、上游边界核查与全场景实测。鉴于 P2/P3 依赖上游开放 PR/RFC（`#74449`/`#53452`/`#66862`/`#72882`），演进采用**「上游里程碑 + 实测门槛」事件门控**而非硬绑日历日期（**[图 15](#fig-26)**）：

<a id="fig-26"></a>

**图 15　5.1 从 P0 纯 Python / GPU 止损到图 5 终极双轨 Rust 架构的门控四阶段演进**（以「上游里程碑 + 性能/一致性门槛」事件驱动推进；独立高清 SVG 渲染）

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

| 阶段 | 启动门控与参考工作量 | 参与角色 | 核心交付与退出门禁 |
|---|---|---|---|
| **P0 · 纯 Python/GPU 止损与补测基线** | 立即启动（2–3 周） | 性能、音视频、运行时 | 落地视频 B2 透传（`12.7×`）+ `ultrafast` + 显式 `release()`、离线 8T `copy_`（`17.7×`）+ GPU 量化 + 线程池 SHA-256（`8.43 GB/s` 长期保留）、音频连续流 + `journal` 去重 + 轻量 `spawn` 与 `bisect` 池；补齐 **`journal`+`orjson` 全双工真实上限**与 **`WorldKV` 长时 Profile**；清 `fast_allocate` patch 并建 `#72769` 三入口门禁 |
| **P1 · `rust-common` 与双轨起跑 + NVENC 评估** | P0 退出门禁通过（3–4 周） | 音视频、前端、运行时、CI | ① 建 `rust-common/` 与 `rust-native/`，交付 **`omni-audio-core + -py`**（≤ 1 LSB，打通 `maturin`/`abi3`/no-GIL 回退）；② 前移 `rust-frontend/` 与 **`omni-wire-schema`**，基于 `#43774` 跑通 **`vllm-omni-rs` 先导原型**（单阶段多模态/离线薄路由）；③ 完成 **Worker GPU NVENC 压缩码流 PoC** |
| **P2 · 上游里程碑门控合流** | `#74449`/`#53452` 与 `#66862`/`#72882` 定稿 + 性能补测达标（4–6 周） | 前端、调度、KV、多模态 | ① `vllm-omni-rs` 合入全双工 WS、`omni-media-pipeline` 与 `omni-orchestrator`（上游延期时以 P1 原型 + Python 全双工兜底）；② 经公开钩子适配上游 AR/KV，Profile 过关后交付 **`omni-worldkv`**（含 CUDA Event 回收 + 差分 fuzzing）；③ 视 P1 PoC 落地 **GPU NVENC / 独立软编池分流** |
| **P3 · 一致性门禁收口** | 证明净维护减负且保护指标零回退（4–6 周） | 调度、分布式、发布 | 收口 **`omni-diffusion-scheduler`**（通用核）、**`omni-stage-connector`**（Worker Egress 写端 + 跨机 RDMA 租约）与多副本 **`omni-coordinator`**；完成全套双向 Schema CI 与实例级灰度回滚演练 |

<a id="delivery-2"></a>

### 5.2 性能实验与业务指标口径

| 业务场景 | 评测配置 | 主要业务指标 | 必须同报上下文 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，C16/C32/C64 与单机 8 卡最大会话数 | 首段音频、掉音、停顿、**打断残留音频**、帧间隔 P99、稳定会话数 | 扣 `journal`+`orjson` 后核秒/音频秒、队列深度、GIL 等待、GPU Busy、Fbank 开关 |
| 世界模型 | LingBot Stepwise 单请求，固定分辨率、轨迹、种子与解码器 | 客户端首块、稳态块间隔 P50/P95/P99、动作到生效画面时间 | 剔除预热块数、B2 vs B3、**`ultrafast` vs GPU NVENC**、PSNR/SSIM、SHM 溢出与代次轮换率 |
| 多实例实时服务 | 多前端副本 + 多独立后端，固定设备总数 | 每实例及总有效帧率、尾延迟、公平性与中断恢复 | 区分多前端共享协调与单实例多请求；验证前端滚动升级零脑裂 |
| 离线 Diffusion | Wan2.2 完整视频 & Flux2 图像 | 端到端完成时间、吞吐、峰值内存与 `/dev/shm` | 去噪、VAE、854 MiB float32 vs 214 MiB uint8 同口径 D2H 与编码重叠 |
| 控制面与冷启动 | 轻量 `spawn` 协调器、`WorldKV` Profile、权重校验 → P3 收口 | 启动就绪、注册到可路由、故障摘除、校验吞吐 | 广播触发方式、文件冷/热缓存、`WorldKV` 长时帧数 CPU 占比 |

<a id="fig-27"></a>

**图 16　5.2 世界模型端到端测量点（t0 → t7）与时钟 / 内存上报口径**（记录真正生效的 chunk 块号，剔除预热报告 P50/P95/P99/Max；独立高清 SVG 渲染）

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

- **时钟口径**：客户端同源单调时钟算 `t7 − t0`；跨机只录各段本地单调耗时，未校时禁直接相减；设备计算用 CUDA Event，避免人为全局同步。
- **稳态统计**：一律剔除预热块输出 P50 / P95 / P99 / Max；拆分首块、稳态与尾部 flush，不把控制包计为可播画面。
- **内存口径**：分开报告进程 RSS、PSS、唯一 `/dev/shm`、溢出回退与代次轮换次数、峰值锁页量及显存，不直接相加多进程 RSS。

<a id="delivery-3"></a>
<a id="risks"></a>

## 6. 工程风险与验收门禁矩阵

下表统一收口全系统的**工程风险、设计约束、验收标准与失败注入验证**：

| 风险 / 验收维度 | 设计约束与缓解方案 | 验收通过条件与失败验证 |
|---|---|---|
| **双 Workspace 隔离与 `unwind` 安全** | 物理隔离 `rust-common/`、`rust-native/`（`unwind`）与 `rust-frontend/`（`abort`）单向引用 | `rust-common/` 通过单测与 loom/Miri；CI 校验零环依赖；注入 Rust panic 验证宿主 Worker 转异常不崩 |
| **上游双 `.so` 冲突与 PR 延期** | AR 侧仅经公开钩子组合（不双链 `rust_core`）；`rust-frontend/` 锁 tag + 夜间漂移探测；P2 上游门控，延期由 P1 原型 + Python 全双工兜底 | `pip install vllm` + `vllm-omni-native` 共存零符号冲突；模拟关闭 `#74449` 验证降级路径完整可用 |
| **前端 `abort` 爆炸半径与多前端脑裂** | 音频 SIMD 跑独立阻塞池；**严禁重型 C 软编链接进前端**（走 GPU NVENC 或独立软编池）；多前端部署独立轻量 `omni-coordinator` 服务端 + 只读订阅端 | 注入畸形视频流不击穿全双工会话；滚动重启前端副本零路由脑裂；状态模块过 24 h 长稳 |
| **跨进程 SHM 泄漏、卡死与跨机租约** | 显式 `release()` + 位图回收 + 硬 TTL 代次轮换（`generation+1`）+ 按需段 `unlink`/sweeper + 密钥握手 fd；macOS 守 30B 名与单次 `ftruncate`；跨机 RDMA 显式租约 | 模拟单协程漏 `release()`、慢消费者、对端 `SIGKILL` 验证池自愈、零死锁、无 `SIGBUS`、`/dev/shm` 零孤儿残留；RDMA 租约超时自动回收 |
| **`WorldKV` 异步淘汰踩脏 GPU** | Rewind / 淘汰槽入 `free_after_event` 延迟队列，确认 Worker 完成水位（CUDA Event）后才归还空闲表 | 高频交互 Rewind + 异步 CUDA Stream 压测输出零数值损坏 |
| **双 Schema 静默漂移与语义等价** | `omni-wire-schema` 单源定义，96B 句柄全字段 HMAC-128；双向黄金字节 + 字段数严格校验（防 `#68343`）；状态机跑确定性种子**差分 fuzzing** | 故意增删字段或篡改 `offset` 立即报错；音频 ≤ 1 LSB（`int16` 刻度含跨块相位），视频帧序/画质达标，状态机差分零差异 |
| **FFI 粒度、GIL 与双轨准入门禁** | 整层状态机下沉防 `#40459`；过渡期 `omni-audio-py` 单核直调/批处理 `≤ 4T`；`Cache-DiT`/`TeaCache` 留 Python 钩子；性能/一致性门禁分离 | 核查 4T/8T 吞吐与新增 Cache 算法免重编 wheel；性能模块 `B → C` 达标，P3 一致性模块净减负且核心指标零回退 |
| **上游 `#72769` 误切与 no-GIL 兼容** | 启动期一次性裁决，强制模式 fail-closed；`abi3-py311` 对 Python 3.13t/3.14t 自动回退 | 纯 Python 主包独立可装；升级上游必过 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口、no-GIL 与实例回滚演练 |

**可观测性与隐私红线**：追踪统一关联 `request_id / session_id / chunk_index / stage_id / replica_id`，高基数 ID 只进受控日志/Trace 不作 Prometheus 标签；绝不记录原始音视频、密钥与恢复令牌。

<a id="evidence"></a>

## 附录　源码与上游复核索引

Omni 源码核对基于 `vllm-omni@1729151118ce95b3afc69bbd3cee8d4f0759d5b9`；上游 vLLM 核对基于 `vllm-project/vllm@main`（2026-12-17，含 `#61024` 与 `#63439`）：

| 主题 | 固定版本源码与上游链接 |
|---|---|
| 并发限制、KV 容量与像素布局 | [拒绝多序列配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_engine_routing.py#L216) · [两份 KV 容量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_kv_cache.py#L518) · [LingBot 像素布局](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L348-L378) · [多卡 DP 并发](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539) |
| 视频服务、显式释放与第二跳 | [实时接口](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/api_server.py#L2110) · [显式消费释放](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) · [`arr.tobytes()` 拷贝点](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) · [压测参数限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/benchmarks/test_realtime_video_serve.py#L250) |
| 全双工原子打断与音频 | [运行时设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/fullduplex.md) · [`event_guard` 原子校验](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) · [`invalidate` 失效语义](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) · [音频流式测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai_api/test_audio_format.py#L151) |
| 控制面 P0 证据与终态对象 | [协调器 spawn TODO](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68) · [串行权重 SHA-256](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877-L909) · [153 行内存池](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45) · [Diffusion 调度器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214) · [WorldKV 传输](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_worldkv_transfers.py) |
| 上游 vLLM Rust 主干与关键 PR/RFC | [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) · [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) · [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) · [`#61024`](https://github.com/vllm-project/vllm/issues/61024) · [`#63439`](https://github.com/vllm-project/vllm/issues/63439) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769) · [`#74422`](https://github.com/vllm-project/vllm/pull/74422) · [`#74449`](https://github.com/vllm-project/vllm/issues/74449) · [`#53452`](https://github.com/vllm-project/vllm/issues/53452) · [`#73214`](https://github.com/vllm-project/vllm/pull/73214) · [`#72875`](https://github.com/vllm-project/vllm/issues/72875) · [`#66862`](https://github.com/vllm-project/vllm/pull/66862) · [`#68343`](https://github.com/vllm-project/vllm/issues/68343) · [`#68400`](https://github.com/vllm-project/vllm/pull/68400) · [`#72064`](https://github.com/vllm-project/vllm/pull/72064) · [`#73430`](https://github.com/vllm-project/vllm/pull/73430) |

**下一次评审四项闭环验证清单**（均须附可复现配置、剔除预热的 P50/P95/P99 与差分对拍日志）：
1. **P0 补测**：`journal` 去重 + `orjson`/`uvloop` 后的全双工单核真实上限（对照 8 卡 GPU 会话数），以及 `WorldKV` 长时 CPU Profile 占比；
2. **P1 硬编 PoC**：Worker GPU 直连 NVENC 相对 B2 + 独立软编池的端到端延迟与会话配额；
3. **P2 上游合流**：对接 `#74449`/`#66862`/`#72882` 后的零双 `.so` 冲突、96B 双向 Schema 校验、SHM 代次轮换与 `WorldKV` CUDA Event 延迟回收；
4. **P3 一致性收口**：`omni-diffusion-scheduler`（算法留钩子）、`omni-stage-connector` 与多副本 `omni-coordinator` 的维护净减负与滚动升级零脑裂。
