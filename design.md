# vLLM-Omni 双轨 Rust 架构重构设计文档

**架构设计稿 · 2026-12-17（v6 · 重构第 4 章为“3 进程 + 3 跨语言交界”请求流结构，主干与底层细节分层）**　｜　Omni 基准 `1729151118`　｜　对齐上游 vLLM 主干（前端 `#72769` 已默认化，后端 `#66862` / `#72875` / `#74449` 评审跟踪中）

模型完成一次推理，用户还要等多久才能听到下一段音频、看到下一组画面？这段等待取决于 CPU 处理、进程间传输、编码器选型、调度控制面与客户端消费速度。本设计以 **[图 5（上游 vLLM 双轨架构）](#fig-30)** 与 **[图 6（vLLM-Omni 终极目标架构）](#overall)** 为核心蓝图，系统划定 Python、Rust 与设备原生库的长期边界，并给出基于实测 ROI 与上游里程碑门控的分阶段演进路线。

**总体方案（终态一致 + 门控演进）**　为与上游 vLLM 演进方向保持一致并消除多阶段流水线（AR + Diffusion）的 Python 控制面割裂与 GIL 尾延迟，**终极目标架构收敛为“除 `Python Worker & Model Runner`（538k 行多模态模型 + 设备原生库）与薄启动插件入口外，其余控制面与高频 CPU 数据面按物理进程切分的双轨 Rust 体系（+ 共享无依赖核心层 `rust-common/`）”**：① **轨道 A（`rust-frontend/`，`panic = "abort"`）** 直接编译组合上游已合入的 `vllm-cmd/server/chat/text/llm/client/shm/mm-cache`，并在同一单端口二进制 `vllm-omni-rs` 内叠加 Omni 新增的多模态路由、轻量媒体封装/音频 SIMD（独立阻塞线程池，不将重型 C 软编塞入 `abort` 进程）、`Multi-Stage DAG` 编排、全双工单主状态机与协调订阅端（不另起独立代理 `omni-gateway`）；② **轨道 B（`rust-native/`，`panic = "unwind"`）** 在后端区分 **EngineCore/Stage 进程**（调度与 KV 控制内核）与 **Worker 进程**（Egress SHM/RDMA 写端与执行层）——AR 侧经上游公开钩子组合复用 `#66862` / `#72882`（避免双 `.so` 静态链接冲突），Omni 增量补齐 `omni-audio`、`omni-worldkv`、`omni-diffusion-scheduler`（通用队列/槽位下沉，算法级 Cache 策略保留可扩展钩子）与 `omni-stage-connector`。工程落地坚持**双轨门禁与里程碑门控**：**P0 先用纯 Python / GPU 止损基线立拿 B2 透传 12.7×（可选 B3 锁页 58.1×）/ 400 MiB 17.7× / SHA-256 8.4 GB/s 与低延迟编码预设 → P1 双轨并行（轨道 B 落地 `omni-audio`，轨道 A 前移 `vllm-omni-rs` 先导原型与 `rust-common/omni-wire-schema`，并评估 GPU 侧 NVENC 硬编路线）→ P2 按上游里程碑与实测门禁合流全双工/DAG、AR 调度/KV 与 `omni-worldkv` → P3 按一致性门禁收敛 Diffusion 通用调度、跨阶段连接控制面与集群协调**。

**阅读入口**　[重构动机](#motivation) · [Python 痛点](#python-pain) · [为什么选 Rust](#why-rust) · [三类场景实测](#paths) · [音频与摸顶压测](#measurements) · [模块优先级](#decision) · [架构全景](#overall) · [实施与验收](#delivery) · [复核索引](#evidence)

<a id="background"></a>

## 1. 背景、痛点与重构动机

<a id="motivation"></a>

### 1.1 为什么要重构？

当 vLLM-Omni 从一次请求返回一份结果，扩展到多阶段、长连接、可交互的生成任务时，同一份数据可能经历多次转换、跨进程传输和异步消费。过去按请求分配一次的资源，可能变成每个音频块或每组视频帧都要分配一次。用户还会在生成中途打断、转向、断线或取消请求。此时系统既要按时交付下一块，也要知道上一块是否还在使用。

| 场景与代表模型 | 一次请求内反复发生什么 | 设计要解决的问题 | 用户可见的指标 |
|---|---|---|---|
| 全双工语音 · MiniCPM-o 4.5 | 采集、重采样、编排、回传与打断交错进行 | 逐块重建滤波器浪费 CPU，慢连接可能积压旧音频。需要保持打断失效与重放日志的单主原子性，区分模型等待、编排和发送等待 | 首段音频时间、掉音、打断后残留音频、稳定会话数 |
| 实时世界模型 · LingBot、ABot | 一个会话持续生成多帧视频块，下一块还可能接收新动作 | 像素落到主机后先在 CPU 做通道交织，再跨 Worker → Stage → API 两跳复制。需要前置 GPU 连续化、打通跨跳句柄透传并显式界定消费完成时机 | 首块、稳态块间隔、动作到画面生效时间 |
| 离线 Diffusion · Wan、Flux | 输入解码、设备计算、结果搬运与编码有不同的并行度 | 大结果会增加主机内存峰值。需要把后台重叠工作和真正阻塞完成的工作分开，并用多线程并行化独立权重校验 | 同等质量下的作业完成时间、吞吐、峰值内存 |

三类路径共用的重构点是**把数据的格式、单主所有权和显式释放条件写进接口**。例如，视频 Worker 交付一个数组后，Stage 能否直接把句柄透传给 API 编码端而不解包复制，取决于它们能否访问同一共享区、编码器何时显式确认读完，以及取消后由谁回收。明确这些条件，才有依据选择透传、复用或复制。只替换某个序列化函数无法回答这些问题。

<a id="python-pain"></a>

#### Python 语言与 CPython 运行时的五大痛点

在把架构与算法欠账（如逐块重建滤波器、GPU 漏 `.contiguous()`、重复拷贝）收口之后，vLLM-Omni 在多模态高并发实时场景下依然会撞上 **Python 语言本身与 CPython 运行时的五类结构性痛点**：

| Python / CPython 痛点 | 底层机理 | vLLM-Omni 实测与源码证据 | 能否在纯 Python 内彻底绕开？ |
|---|---|---|---|
| **1. GIL 导致 CPU 密集多路“负扩展”** | CPython 全局解释器锁令多线程字节码与小临时对象创建互斥争抢，线程越多反而越慢 | 44.1 kHz 连续流音频入口用 `ThreadPoolExecutor`：**2 线程吞吐倒退 16.5%，4 线程倒退 30.5%**（`17.9k → 12.4k blocks/s`），而 Rust PyO3 释放 GIL 后 4 线程达 **`32.3×`**（[1.4.1](#measurements)） | **不能**（除非切多进程承担 IPC/状态分裂税，或下沉至释放 GIL 的原生扩展） |
| **2. 单核 `asyncio` 事件循环天花板与雪崩** | WebSocket 收发、JSON 编解码、会话状态机与日志全挤在单一事件循环线程；一旦逼近 90% CPU 无法借用空闲核，微小同步阻塞即引发全量连接掉音雪崩 | 单核全双工摸顶（[1.4.1](#duplex-saturation)）：即使做完 P0 连续流缓存，`C=192` 仍打满 `97.8%` 撞墙（lag P99 `81.0 ms`）；卸载音频后，`C=320` 依然被 **JSON (42.6%) + WS (21.4%) + `asyncio` (21.4%)** 封顶在 ~300 路/核 | **局部缓解后仍有绝对上限**（单核约 300 路；突破需多 Worker 亲和路由或轨道 A 原生事件循环） |
| **3. 高频小块的解释器分发与临时对象税** | 即使核心计算落在 NumPy/C，每个 20 ms 块仍需反复穿过解释器并分配多个短生命周期 `bytes` / `ndarray` / `dict`，放大 CPU 与 GC/RSS 抖动 | 128 路 × 50 Hz = 6,400 次/秒音频入站下，优化后 Python 连续流仍吃掉单核 **54–55% CPU**；Python 3.13 移除 `audioop` 后 G.711 退回纯 NumPy 多轮临时数组分配，单块再增 **+22%**（[1.4.1](#measurements)） | **难以消除**（需整链融合成单次原生零分配调用，即轨道 B `omni-audio-core`） |
| **4. 缺乏编译期所有权与确定性析构（RAII）** | 依赖引用计数与延迟 GC（`__del__`），在异常 traceback 栈帧捕获、协程取消或循环引用时回收时机不可控；无法编译期约束“只读借用”与“写者覆写”互斥 | 一旦从一次性 SHM 升级为有限容量的复用环形池，沿用现有 `_SharedMemoryLease.__del__`（[`ipc.py#L49`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)）会钉死槽位导致死锁 | **靠工程契约规避**（改为显式 `release()` / `on_consumed` 回调 + 按需溢出回退，不靠 GC） |
| **5. 多进程绕开 GIL 带来的跨进程拷贝与 `fork` 税** | 为规避 GIL 拆成 `API / Coordinator / Stage / Worker` 多进程，引发 `fork` 与 CUDA/ZMQ 冲突、重导入沉重依赖栈、大载荷跨跳序列化复制及会话状态难共享 | LingBot 13.71 MiB 经两跳拷贝现状耗时 **`35.63 ms`**、400 MiB 离线载荷高达 **`1305 ms`**；协调器 `runtime.py#L66` 因 `spawn` 重导入被迫用不安全的 `fork` | **可以基本解决**（GPU `.contiguous()` + 跨两跳 SHM 透传压至 **`0.61–2.81 ms`**；轻量 `zmq`-only `spawn` 协调器） |

**痛点边界结论**　把“Python 固有天花板”和“可由架构/GPU 解决的工程问题”分开，就能避免两个极端：第 4、5 类痛点通过 **纯 Python / GPU 架构重构** 即可拿到 12–58× 收益（见 [视频两跳与离线回放](#fig-35)）；真正倒逼引入 Rust 的，是高并发实时流下直接撞上第 1、2、3 类天花板的热点（见 [全双工单核回放](#fig-34)）。

<a id="why-rust"></a>

### 1.2 为什么选择 Rust 重构？

参考上游 vLLM 的双轨演进实践（见 **[图 5](#fig-30)**：前端 [`vllm-rs`](https://github.com/vllm-project/vllm/tree/main/rust) 与后端内核 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#66862`](https://github.com/vllm-project/vllm/pull/66862)），Rust 在 vLLM-Omni 中承担三类不可替代的价值——**打破 CPU/GIL 天花板**、**原生编译复用上游底座**、以及**终态统一 AR 与 Diffusion 控制面**：

- **进程内整层控制内核与自闭环热点（轨道 B）**　必须把整段热点或整层状态机收进 Rust（无高频逐元素 FFI 穿越、无 Python 镜像可变状态），在输入独占或只读时释放 GIL。上游早期 [`#40459`](https://github.com/vllm-project/vllm/pull/40459) 只用 PyO3 包 `BlockPool` 却把上层协调留在 Python，最终因 FFI 碎片调用被整层下沉的 `#72875` / `#66862` 取代。遵循这一范式，Omni 短期先用几十行 Python/GPU 修复拿走即时收益（P0），再按实测过关顺序将 `omni-audio`（P1）、上游 AR 调度/`vllm-kv-cache` 适配与 `omni-worldkv`（P2）以及 `omni-diffusion-scheduler`/`omni-stage-connector`（P3 终态）整层迁入轨道 B，让后端控制面与主仓彻底统一。
- **与上游 `vllm-rs` 同构的单端口前端与多阶段编排（轨道 A）**　上游已在 2026-12-15 通过 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 将 `VLLM_USE_RUST_FRONTEND` 默认值切为 `auto`，并正在通过 [`#74422`](https://github.com/vllm-project/vllm/pull/74422) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 暴露 `Server::router_extension` 单端口扩展入口，且主干已内置 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) 以及推进中的 `/v1/realtime`（[`#53452`](https://github.com/vllm-project/vllm/issues/53452)）和可插拔多模态处理器（[`#73214`](https://github.com/vllm-project/vllm/pull/73214)）。选用 Rust 才能把上游前端与 Omni 的多模态路由、`Multi-Stage DAG` 编排和集群协调编译进同一个单端口二进制 `vllm-omni-rs`，彻底消除额外代理跳数。
- **明确边界与风险**　Rust 绝不接管 538k 行 PyTorch 模型执行层（`Python Worker & Model Runner` 永久留 Python），也不重复造底层设备与算法轮子（CUDA Graph、Triton、厂商 RDMA、OpenSSL、PyAV/NVENC 继续作为原生库复用）；同时必须将 `panic = "unwind"` 的轨道 B 与 `panic = "abort"` 的轨道 A 物理隔离在两个独立 Cargo Workspace。

| 方案 | 适用阶段与定位 | 需要承担的成本 |
|---|---|---|
| 纯 Python / NumPy / PyTorch / 成熟 C 媒体库 | **P0 即时止损基线**（GPU 连续化、句柄透传、音频缓存、多线程 `hashlib`/`copy_`）与**永久执行层**（`Worker & Model Runner` + 设备库） | 解释器对象分配、高并发 `asyncio` 调度上限与跨语言控制面割裂仍存在 |
| Cython 或 C++ 扩展 | 已有 C/C++ 设备驱动、自定义 GPU/RDMA 算子 | 特定构建链、ABI、手动内存管理与多平台测试 |
| 独立代理服务（如自建 Go / Tokio 网关） | 无状态边缘 L7 代理（**本方案明确放弃**） | 额外网络跳数、端口治理、跨进程打断状态脑裂，与上游 `#74449` 单监听方向冲突 |
| **双轨全 Rust 控制面（轨道 A + 轨道 B）** | **终极目标架构（见图 6）**：复用上游已合入/进行中 Rust 底座，Omni 增量补齐多阶段编排、媒体流、Diffusion 调度、WorldKV 与连接控制面 | 双 Workspace 构建（`abort` vs `unwind`）、Schema 防漂移门禁、差分 fuzzing 与上游同步成本 |

实测（第 1.4 节）用于回答**“先做哪一层 ROI 最高（P0→P1→P2→P3 排序）”**，而双轨全 Rust 架构（第 2 章图 5/6）用于回答**“系统演进到终态如何与主仓保持一致、彻底消除控制面语言割裂”**。

<a id="benefits"></a>

### 1.3 预计收益总览与分阶段落地排序

vLLM-Omni 的端到端重构收益由两部分叠加构成：**直接复用的上游 vLLM Rust 红利（已合入 + 待合入 PR）**，以及 **Omni 专属的多阶段与多模态热路径实测收益**。以下全部上游数据均核自 `vllm-project/vllm` 官方 PR / RFC 实测报告（截至 2026-12-16）。

#### 1.3.1 上游 vLLM 已合入 PR 的实测收益（`vllm@main`，Omni 直接复用）

| 已合入 PR 与组件 | 测试环境与负载 | 上游官方实测收益 | 对 vLLM-Omni 的直接价值 |
|---|---|---|---|
| **Rust 前端核心接入与默认化**<br>[`#40848`](https://github.com/vllm-project/vllm/pull/40848) · [`#43283`](https://github.com/vllm-project/vllm/pull/43283) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769)<br>（基准见 [`#40846`](https://github.com/vllm-project/vllm/issues/40846)） | `Qwen3-0.6B`，DP=4（4×GB200），`c=1024` | ① **Decode 流式**（`32 in / 512 out`）：单 Rust 前端 **`559.79 req/s` / P50 TTFT `50.51 ms`**，相对默认 4 进程 Python（`509.56 req/s` / `165.95 ms`）吞吐 **`+10%`**、TTFT 降 **`3.3×`**，超越 16 进程 Python；<br>② **10K Chat 预处理热路径**（缓存预热）：单 Rust 前端 **`837.00 req/s` / P50 TTFT `596.92 ms`**，相对默认 4 进程 Python（`162.23 req/s` / `6076.09 ms`）吞吐 **`5.16×`**、TTFT 降 **`10.2×`**，单进程超越 **32 进程 Python** | 轨道 A `vllm-omni-rs` 直接编译复用，彻底消除多 API Server 进程扩缩复杂性与前端事件循环瓶颈 |
| **Rust 前端极限吞吐（Mock Engine + `mimalloc`）**<br>[`#43469`](https://github.com/vllm-project/vllm/pull/43469) | GB200 DP=4，Mock 剥离模型计算 & 真实 `Qwen3-0.6B` | ① Mock 前端天花板：单 Rust 前端达 **`2.06M–2.13M out tok/s`（`4015.35 req/s @ c=2048`）**，相对 Python 前端上限（`413k–474k out tok/s`）高 **`4.5–5.0×`**；<br>② 真实模型 `(32, 512)` 吞吐 `663.46` vs `524.84 req/s`（**`+26.4%`**） | 证明上游单端口 Rust 底座具备百万 tok/s 级余量，足够承接 Omni 高并发流式多模态入口 |
| **多模态 SHM 缓存四部曲（`vllm-shm-object-storage` + `vllm-mm-cache` + 命中跳过拉取/解码）**<br>[`#67902`](https://github.com/vllm-project/vllm/pull/67902) · [`#68476`](https://github.com/vllm-project/vllm/pull/68476) · [`#70942`](https://github.com/vllm-project/vllm/pull/70942) · [`#72617`](https://github.com/vllm-project/vllm/pull/72617) · [`#73144`](https://github.com/vllm-project/vllm/pull/73144) | `Qwen3-VL-4B`，1×GB200，`vllm-bench mm-processor`（256² & 720p 混测） | ① **100% 内容哈希命中**：`preprocess_image_ms` 从 `10.159` 降至 **`0.010 ms`**，总预处理 **`17.6×`**（`10.767 → 0.613 ms`）；<br>② **100% UUID 命中**（`#70942` 跳过拉取/Base64/哈希/解码）：`media_fetch_ms` 从 `0.586` 降至 **`0.011 ms`**，总预处理压至 **`0.035 ms`（`~308×`**；单批 `9.9×` 均值 / `73×` 中位），**端到端均值降 `32–33.9 ms`（`-8.4%`）** | Omni 直接复用并扩展该 SHM 环形缓冲与句柄签名语义，支撑跨两跳视频/图像零拷贝与多轮多模态对话缓存 |
| **跳过 Rust 前端下冗余引擎 LRU 缓存**<br>[`#68672`](https://github.com/vllm-project/vllm/pull/68672) | `Qwen3-VL-2B`，GB10，64 张 `1024×1024` 新图 | EngineCore 进程 RSS 增长从 **`+768.6 MiB`** 降至 **`+0.2 MiB`**（消除默认 4 GiB 永不命中的冗余主机内存占用） | 避免 Omni 大媒体载荷在前端和 EngineCore 两侧双份驻留主机内存 |

#### 1.3.2 上游 vLLM 待合入 PR / RFC 的实测收益（开放评审中，Omni 跟踪对齐）

| 待合入 PR / RFC 与组件 | 测试环境与负载 | 上游官方实测收益 | 对 vLLM-Omni 的协同策略 |
|---|---|---|---|
| **Rust `KVCacheManager`（`vllm-kv-cache` + `-py`）**<br>[`RFC #72875`](https://github.com/vllm-project/vllm/issues/72875) · [`PR #72882`](https://github.com/vllm-project/vllm/pull/72882) | 100K 前缀 CPU 微基准（全注意力 / SWA / Mamba / DSV4）& 真实 GPU 服务 | ① **同算法 CPU 微基准**：查找/分配/释放全面加速 **`11.3–44.3×`**（`full` `3373 → 279.6 μs` **12.1×**；`hybrid-mamba` 分配 `1277 → 45.2 μs` **28.2×**；`deepseek-v4` 释放 `320 → 7.2 μs` **44.3×**）；<br>② **端到端 GPU 服务**：默认 `16K c=64 decode` **P99 ITL `-54.7%`**（`95.0 → 43.1 ms`）、吞吐 **`+9.0%`**；64 MiB MQ 对照组 **P99 ITL `-65.9%`**（`125.5 → 42.8 ms`）、吞吐 **`+40.3%`**，`32K c=128` 突发 TTFT P50 **`-23.2%`** | **直接复用不自研**：Omni 清理 `fast_allocate` monkey-patch 即可免费获得离散前缀缓存 10×+ 提速，并沿用其纯核 + 薄 PyO3 + 差分 fuzzing 范式构建 `omni-worldkv` |
| **Rust EngineCore（Scheduler + KV + Connectors）**<br>[`PR #66862`](https://github.com/vllm-project/vllm/pull/66862) | `Qwen3-0.6B`（1×GB200 `c=1024`）& `DSV4.1-Flash TP4 + Mooncake` | ① **核心调度耗时**：1024 并发 sync/async decode 步从 **`8.97 / 10.37 ms`** 降至 **`1.71 / 1.90 ms`（`5.2–5.5×`）**；256 并发 **`2.28 → 0.36 ms`（`6.3×`）**；128K SHA-256 前缀哈希 **`16.4 → 1.7 ms`（`9.6×`）**；Mooncake 查询 **`5.5 → 2.1 ms`（`2.6×`）**；<br>② **端到端服务**：`Qwen3-0.6B` 吞吐 **`+6.1%`**、均值 TTFT **`-17%`**、TPOT **`-4.5%`**；`DSV4.1-Flash + Mooncake` 缓存命中吞吐 **`+8.8%`**、均值/P99 TTFT **`-16% / -9%`** | AR 调度侧（`OmniARScheduler`）去继承化直接复用该底座；Diffusion 侧按同一 Rust EngineCore 契约构建 `omni-diffusion-scheduler` |
| **Rust EngineCore 原生 `xgrammar` 结构化输出**<br>[`PR #66889`](https://github.com/vllm-project/vllm/pull/66889)（基于 `#66862`） | `Qwen3` 分词器，256 路 JSON Schema 请求 | ① `grammar_bitmask` 无投机 **`3.2 → 1.5 ms`（`2.1×`）**，**4 投机 token 从 `119 → 17.6 ms`（`6.8×`）**；<br>② 完整 JSON decode 步从 **`6.29 → 1.45 ms`（`4.3×`）** | 随 `#66862` 一并受益，加速 Thinker / 多模态工具调用的结构化输出阶段 |
| **按需 SHM 溢出替代 ZMQ XPUB 广播**<br>[`PR #73430`](https://github.com/vllm-project/vllm/pull/73430)（Python 传输侧） | `Qwen2.5-VL-7B`（TP=4，4×GB200），`1536²` / `2048²` 图像（54–96 MiB） | ① 多读端（TP=4/8）16–64 MiB 溢出广播提速 **`1.4–3.04×`**（`24.4 MiB @ TP=8`：`35.81 → 11.77 ms`）；<br>② 端到端 `2048×2048` **P99 ITL `-13.7%`**（`379.2 → 327.3 ms`）、Mean TTFT **`-5.3%`**、吞吐 **`+4.2%`**，同时避免预占数 GiB `/dev/shm` | 直接佐证 Omni 离线大载荷与多读端广播应走按需 SHM 溢出，规避静态大槽爆 `/dev/shm` |
| **并行大张量 `ShmTensorArena` 拷贝**<br>[`PR #72064`](https://github.com/vllm-project/vllm/pull/72064)（Python 传输侧） | `2× Intel Xeon 8480+`，`0.13–4.29 GiB` 连续张量写入 | 8 线程切片并发 `copy_` 稳定提速 **`5.2–6.4×`**（`0.13 GiB`：`30.0 → 4.7 ms`；`4.29 GiB`：`950.6 → 159.4 ms`），解除单线程拷贝阻塞 GPU | Omni 本轮在 400 MiB 离线载荷上已复现同等并发增益（`17.7×` 含去二次拷贝），P0 立即可用 |
| **大槽 `ShmTensorArena` 可配参数（反面实证警示）**<br>[`PR #68400`](https://github.com/vllm-project/vllm/pull/68400)（Python 传输侧） | `MiniMax-M3` TP2（MI355X），`512²–2048×1600` 图像 | 默认 `8 × 256 MiB` 下 **67–72%** 大图回退复制；扩至 `128 × 48 MiB`（6 GiB）后端到端吞吐几何均值仅 **`+0.8%`**（落入 1.2% 噪声内），且首请求 `cudaHostRegister` 耗时约 `0.17 s/GiB` | 重要工程警示：禁止盲目扩大固定 SHM 大槽，应采用按需溢出 + 跨两跳句柄透传 |
| **单端口编译扩展与实时多模态扩展契约**<br>[`#74422`](https://github.com/vllm-project/vllm/pull/74422) · [`#74449`](https://github.com/vllm-project/vllm/issues/74449) · [`#53452`](https://github.com/vllm-project/vllm/issues/53452) · [`#53454`](https://github.com/vllm-project/vllm/pull/53454) · [`#69115`](https://github.com/vllm-project/vllm/issues/69115) · [`#73214`](https://github.com/vllm-project/vllm/pull/73214) | 架构扩展接口与协议对齐（能力解阻塞，无独立吞吐微基准） | 提供单二进制单 listener 路由挂载（`run_with_frontend_extension`）、可恢复 WS `/v1/realtime` 会话（目标首帧延迟 ≤1.1× Python P50）与可插拔 `MultimodalProcessorProvider` | **轨道 A 关键解阻塞项**：使 `vllm-omni-rs` 免去额外代理跳数，无损继承上表已合入前端的 `3–10×` 性能红利 |

#### 1.3.3 vLLM-Omni 自身三类场景实测收益

| 场景与热路径 | 实测收益（详见 [1.4.1–1.4.3](#paths)） | 阶段归属（详见 [2.2](#architecture-1) / [3.1](#decision-4)） |
|---|---|---|
| **实时世界模型 · 视频两跳与编码** | 真卡两跳（13.71 MiB）：现状 A `35.63 ms` → **P0 推荐基线 B2（无锁页透传）`2.81 ms`（12.7×）**，可选 B3（锁页直写）`0.61 ms`（58.1×，仅省 2.2 ms 且受 `RLIMIT_MEMLOCK` 约束）；但 API 侧 PyAV `libx264` 占 **`45.6–401.7 ms`** 才是主瓶颈 | **P0** 先拿 B2 `12.7×` + 切 `ultrafast` 编码；**P1/P2** 评估 Worker GPU 侧直连 NVENC 仅传压缩码流；**P2/P3** 收口双向 `omni-shm-protocol` + `omni-diffusion-scheduler` / `omni-worldkv` |
| **全双工语音 · 音频与并发** | PyO3+SIMD 连续流整链融合相对优化 Python 提速 **`6.3–13.8×`**（4T GIL 压测 **`32.3×`**，8T 因短调回抢 GIL 降至 `20.3×`）；单核上限 `A(~45)` → `B(~145)` → `C_audio(~300)` 路（C128 CPU `85.0% → 42.7%`，尚未扣减 `journal` 二次 JSON 税） | **P0** 音频缓存 + `journal` 去重 + `orjson` 补测真实天花板；**P1** 首个 Rust 模块 `omni-audio-core`（放在 `rust-common/`）；**P2** 达标后并入 `omni-media-pipeline` |
| **离线 Diffusion 与冷启动** | ① 400 MiB 两跳按需 SHM + 8T `copy_`：**`1305.1 → 73.9 ms`（17.7×，5.68 GB/s）**；② 81×720p 浮点帧优先 GPU 前移量化（含 213.6 MiB D2H 仅 `155.4 ms`，砍 75% PCIe；CPU Rust 仅比 4T NumPy 快 `1.50×`）；③ 权重并行 SHA-256：**`6.07–8.43 GB/s`（5.7–8.3×）** | **P0** 纯 Python/GPU 拿走 17.7× 与 8.43 GB/s（**权重校验默认保留 P0 线程池，不强制迁 Rust**）；**P3** 仅按一致性门禁收口 `omni-stage-connector`（底层仍调 OpenSSL / RDMA） |
| **前端入口与多阶段编排** | 未扣 `journal` 二次 JSON 前单核在 `C=320` 撞墙：**JSON 42.6% + WS 21.4% + `asyncio` 21.4%**；标准多模态单阶段与离线薄路由可直接复用上游 `vllm-server` / `vllm-mm-cache` | **P0** 轻量 `spawn` 与 `#72769` `auto` 门禁；**P1 前移** `vllm-omni-rs` 先导原型（单阶段/离线薄路由）；**P2→P3** 按上游门控合流全双工与 DAG 编排（绝不另起独立 `omni-gateway`） |

**证据口径**　上游数据核自 `vllm-project/vllm` PR/RFC（2026-12-16）；Omni 数据来自基于 `vllm-omni@1729151118` 的可复现重测（Python 3.12.13 / NumPy 2.2.6 / PyTorch 2.14.0+cu130 / Rust 1.100.1 / PyO3 0.24.2 `-C target-cpu=native`，剔除预热报告 P50/P95/P99，脚本与 JSON 归档于 [`benchmarks/`](https://github.com/amy-why-3459/vllm-omni-rust-design/tree/main/benchmarks)）。两组证据直接决定了 `P0 → P1 → P2 → P3` 的落地排序。

<a id="paths"></a>

### 1.4 三类场景瓶颈与实测证据

以下按**全双工语音、实时世界模型、离线 Diffusion**三大场景逐一呈现「源码痛点 → 实测证据与回放 → 架构拍板」。全部实测均基于 `vllm-omni@1729151118`（Python 3.12.13、NumPy 2.2.6、PyTorch 2.14.0+cu130、Rust 1.100.1 / PyO3 0.24.2 `-C target-cpu=native`），剔除预热报告 P50/P95/P99，复现脚本与原始 JSON 均归档于 [`benchmarks/README.md`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/README.md)。

<a id="measurements"></a>

#### 1.4.1 全双工语音：单核并发摸顶、融合音频与 GIL 压测

**1. 16 路单卡基线与架构反推**　在 MiniCPM-o 4.5 单卡 16 路实测中（[部署配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml)，GPU Busy 65.9%、`audio_rtf = 0.99`），APIServer 仅占 **42.6% CPU**（Stage 0 Thinker 85.5%、Stage 1 Talker 43.7%、Stage 2 Code2Wav 16.5% / 17.0%；Stage 0 未开启[已有增量 Fbank](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L346)），尚远未打满前端。但该基线的 `py-spy` 叶子栈（**图 1**）给出了关键反推：**编排与状态处理占 50.0%、`asyncio` 占 18.4%，而 WebSocket / JSON / Base64 仅占 15.8%**——单独拆出独立网络代理 `omni-gateway` 会新增 IPC 唤醒并破坏同进程原子打断，反而可能总 CPU 不降反升。

<a id="fig-9"></a>

**图 1　16 路 APIServer 的 304 个采样点**（`py-spy` 12 s，100 Hz，反推为何绝不拆独立 `omni-gateway`）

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

**2. 单核 APIServer 并发摸顶压测（`C=16 → 384`）**　为直接测出 Python 前端在多卡共享单入口时的真实天花板，我们将单进程 `FastAPI + Uvicorn` 固定在 **1 个物理核**（关闭 `ws_per_message_deflate`），加载真实的 `DuplexOutputBuffer`、`DuplexEventJournal`、`event_guard` 与每 4 s `delivery.invalidate` 打断逻辑，独立核施加 **50 Hz 入站（20 ms 24 kHz PCM16 Base64 → 16 kHz f32le）+ 4 Hz 出站（250 ms，48 kB PCM → 64 kB Base64 JSON + ACK）**，2 s 预热 + 8 s 稳态采样（[`duplex_server.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_server.py) · [`duplex_saturation.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_saturation.json)）：

| 并发会话数 | A · 现状 Python（逐块重建滤波器） | B · P0 Python（连续流缓存） | C_audio · B + Rust PyO3/SIMD 融合音频 |
|---:|---|---|---|
| **C=16** | CPU `32.6%` · lag P99 `1.1 ms` · 100% 交付 | CPU **`13.1%`** · lag P99 `1.0 ms` · 100% 交付 | CPU **`6.1%`** · lag P99 `1.3 ms` · 100% 交付 |
| **C=32** | CPU `68.2%` · lag P99 `1.4 ms` · 100% 交付 | CPU **`24.7%`** · lag P99 `0.8 ms` · 100% 交付 | CPU **`11.6%`** · lag P99 `1.0 ms` · 100% 交付 |
| **C=64** | **CPU `99.5%` 撞墙** · lag P99 `92.9 ms` · 出站 `79.5%` | CPU **`45.4%`** · lag P99 `0.9 ms` · 99.9% 交付 | CPU **`22.2%`** · lag P99 `0.9 ms` · 100% 交付 |
| **C=128** | （C96 崩溃：出站 `28.3%`，间隔 P99 `1225 ms`） | CPU **`85.0%`** · lag P99 `1.5 ms` · 100% 交付 | CPU **`42.7%`**（腰斩）· lag P99 `1.3 ms` · 100% 交付 |
| **C=192** | — | **CPU `97.8%` 撞墙** · lag P99 `81.0 ms` · 出站 `80.2%` | CPU **`62.1%`** · lag P99 `2.1 ms` · 99.9% 交付 |
| **C=256 / 320 / 384** | — | C256 **`99.6%` 雪崩**（出站 `38.5%`） | C256 **`80.8%`** · C320 **`95.6%` 临界** · C384 **`99.3%` 撞墙** |
| **单核稳态上限** | **~45 路** | **~145 路（P0 提速 3.2×）** | **~300 路（相对 B 再翻倍 2.1×）** |

<a id="fig-34"></a>

**图 2　全双工语音高并发（C=128 单核）Python 痛点与重构后流水线回放**（上区为现状音频/双次 JSON/事件循环饱和掉音痛点，中轴为四阶段改造契约，下区为 P0 + 轨道 B 融合后的低占用平稳回放；独立高清 SVG 渲染）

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

| 撞墙配置（100 Hz 叶子栈采样） | 音频 Base64 + 重采样 | JSON 编解码 | WebSocket 协议帧 | `asyncio` 事件循环 | `journal` / `delivery` 逻辑 |
|---|---:|---:|---:|---:|---:|
| **B（P0 Python）@ C=128 / C=192 撞墙** | **55.0% / 54.0%** | 15.6% / 22.5% | 11.3% / 10.5% | 14.2% / 10.5% | 3.9% / 2.6% |
| **C_audio（B + PyO3 音频）@ C=320 临界** | **10.9%** | **42.6%** | **21.4%** | **21.4%** | 3.6% |

> **附带定位的新 P0 热点与 P2 立项补测门禁**：[`DuplexEventJournal.record()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L120) 每帧对含 64 kB Base64 的完整 dict 调一次 `json_byte_len()`（相邻 [`delivery.py#L136`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L136) 已跳过 `delta` 直接计长），导致上表 `C_audio @ C=320` 中 **42.6% 的 JSON 占比包含了二次 JSON 序列化税**；P0 改 10 行即可立砍该开销。因此在正式动工 P2 全双工迁入轨道 A 之前，必须先补测 **「P0（`journal` 去重 + `orjson`/`uvloop`）+ P1（`omni-audio-py`）」的真实单核/多核上限**，并与 **单机 8 卡 GPU 运行 MiniCPM-o 4.5 的最大并发会话数** 对照——明确“多机共享单前端”与“单机共部署”各自触发轨道 A 全双工迁移的真实并发阈值。

**3. 音频融合核公平对拍与多线程 GIL 压测**　固定单核启用 AVX-512/AVX2/FMA，剔除 50 块预热统计 500 个 20 ms 稳态块（[`audio_bench.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.py) · [`audio_bench.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.json)）。误差 `LSB` 均按 **`int16` 满量程刻度（`1/32768`）** 折算（用于核验 `&[f32]` 连续输出精度及跨块相位连续性）。注：若误用 `ctypes` 标量调用、未开 SIMD，单块会比优化 NumPy 慢 4–28%；改为 **PyO3 零拷贝 + SIMD 整链融合**后结果如下：

| 评测口径（20 ms 块 → 16 kHz） | A · 现状函数 | B · 优化 Python 连续流 | **C · Rust PyO3+SIMD** | C 相对 B 提速 | 误差上限 |
|---|---:|---:|---:|---:|---:|
| 固定分块 · 24 / 44.1 / 48 kHz（均值） | 249.9 / 910.5 / 239.2 μs | 14.83 / 16.36 / 17.03 μs | **5.08 / 7.91 / 8.64 μs** | **2.92× / 2.07× / 1.97×** | ≤ 1 LSB |
| 整链融合 · PCM16 24 kHz（`Base64+FIR`） | 259.92 μs | 50.79 μs（P99 57.0） | **6.19 μs**（P99 8.7） | **8.2×** | 0.012 LSB |
| 整链融合 · PCM16 44.1 kHz（`Base64+FIR`） | 936.75 μs | 56.69 μs（P99 64.5） | **9.03 μs**（P99 14.3） | **6.3×** | 0.008 LSB |
| 整链融合 · G.711 8 kHz（Py3.12 / Py3.13） | 256.68 μs | 48.83 / 59.54 μs | **4.32 μs**（P99 4.8） | **11.3× / 13.8×** | 0.012 LSB |

<a id="fig-28"></a>

**图 3　固定分块 20 ms 音频重采样：优化 NumPy vs Rust PyO3+SIMD**（500 稳态块均值，单位 μs/块，越低越好）

```mermaid
xychart-beta
    title "固定分块 20 ms：优化 NumPy vs Rust PyO3+SIMD"
    x-axis ["24k NumPy", "24k Rust", "44.1k NumPy", "44.1k Rust", "48k NumPy", "48k Rust"]
    y-axis "μs / 块" 0 --> 20
    bar [14.83, 5.08, 16.36, 7.91, 17.03, 8.64]
```

**多线程 GIL 扩展压测（44.1 kHz 连续流入口，`ThreadPoolExecutor`）**：

| 线程数 | Python 连续流（blocks/s） | Python 扩展比 | Rust PyO3 `allow_threads`（blocks/s） | Rust 扩展比 | Rust / Python |
|---:|---:|---:|---:|---:|---:|
| **1T / 2T / 4T** | 17,871 / 14,923 / 12,413 | 1.00× / **0.84×** / **0.69×（负扩展）** | 113,917 / 215,571 / **400,777** | 1.00× / 1.89× / **3.52×** | **6.37× / 14.45× / 32.29×** |
| **8T** | 12,248（~245 路） | 0.69× | 248,499（6–9 μs 短调回抢 GIL，相对 4T 回退 38%） | 2.18× | **20.29×** |

**场景拍板**：P0 音频连续流缓存 + `journal` 去重先将单核扩至 `~145+` 路（并补测叠加 `orjson`/`uvloop` 后的真实上限）；P1 双轨并行推进——轨道 B 交付 `omni-audio-core + -py`（**注意 8T 回抢 GIL 现象**：单核 `asyncio` 场景由事件循环线程直接同步调用，多核卸载须走批处理接口且限制线程池 `≤4` 线程），拿走 `6.3–13.8×`（4T `32.3×`）并将单核翻倍至 `~300+` 路，轨道 A 同步拉起 `vllm-omni-rs` 先导原型与 `omni-wire-schema`；P2 达到补测门槛且上游 `#74422 / #74449 / #53452` 定稿后合流全双工与 `omni-orchestrator`，突破 Python 事件循环上限并保持同进程单主原子打断。

<a id="shm-results"></a>

#### 1.4.2 实时世界模型：两跳拷贝点、真卡实测与编码瓶颈

**1. 源码拷贝点与评测边界**　以 LingBot `/v1/realtime/video`（独立 Diffusion Stage + 多进程 Worker）为例，源码路径存在两处高成本冗余拷贝：

| 路段 | 源码现状 | 改造动作 |
|---|---|---|
| 设备侧布局与 D2H | [`_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378) 在 GPU `.permute(1,2,3,0)` 后**未调 `.contiguous()`** 即 `.cpu().numpy()`，导致 CPU 逐通道交织拷贝 14 MiB | **P0 GPU 修复**：GPU 侧补 `.contiguous()`，直接消灭一次完整 14 MiB CPU 读写拷贝 |
| 第一跳 Worker → Stage | [`payload.video`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2417) 经 [`_ndarray_to_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) 动态建段（1 MiB 阈值，[`enable_registered_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/data.py#L965) 默认关闭），[接收时复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)后释放 | 必须与第二跳合并改造；且复用环形池不能再靠 [`_SharedMemoryLease.__del__`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)，须改显式 `release()` |
| 第二跳 Stage → API | [StageDiffusionProc](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L484) 经 [`_encode_ndarray`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) 调 `arr.tobytes()` 整块过 ZMQ 至 [StageDiffusionClient](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) | **P0 首要改造**：去除 `arr.tobytes()`，改为 **Stage 原样透传 96B 定长 SHM 句柄直达编码端** |
| 编码与显式释放 | [流式编码器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057)（PyAV `libx264` 默认 `crf=18` 耗 401.7 ms）已具备 [`on_consumed`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) / [`release_streaming_output`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625) | **P0** 切 `ultrafast+zerolatency` + 编码结束显式 `release()`；**P1/P2 重点评估 Worker GPU 侧直连 NVENC 硬编仅传压缩码流**（一并消除 13.71 MiB D2H、跨跳 SHM 与 45.6 ms CPU 软编）；跨 Stage SHM 终态统一至双向 `omni-shm-protocol` |

> **评测边界提示**：[LingBot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml#L15) / [ABot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/abot_world_stepwise.yaml#L16) 单副本 Stepwise 配置 [`max_num_seqs=1`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L263)（可保留 2 份会话状态交替隔离，单副本按单路实时出块验收；[`realtime-video CLI`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/cli/benchmark/cli_args.py#L688) 亦限并发 1）；多卡 DP（[`multiproc_executor.py#L539`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539)）、不同解码器（如完整 Wan vs TAEW2.2）与 [`WorldKV`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L670) 需单列评测，传输层按写者分区支持 MPSC。

**2. 真卡三进程两跳实测与 PyAV 编码对照**　在单机真卡同 NUMA 三独立进程实测中，构造真实 LingBot 解码块 `(1, 3, 12, 480, 832)` BF16 → `(12, 480, 832, 3)` `uint8`（`13.71 MiB`），走完真实 POSIX SHM 与 ZMQ `ipc://` 并逐块校验 CRC32，剔除 10 块预热统计 50 块稳态（[`video_twohop.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.py) · [`video_twohop.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.json)）：

| 路径（50 稳态块，CRC 100% 通过） | GPU 布局 + D2H（P50） | 第一跳 Worker→Stage | 第二跳 Stage→API | **总就绪 P50 / P99** | 相对 A 提速 |
|---|---:|---:|---:|---:|---:|
| **A · 现状**（无 `.contiguous()` + 动态 SHM + `tobytes()` ZMQ） | 6.97 ms | 14.59 ms | 14.12 ms | **35.63 / 41.17 ms** | 1.0× |
| **B1 · 仅补 GPU `.contiguous()` + `memoryview`** | **1.31 ms**（-81.2%） | 15.14 ms | 12.66 ms | **29.39 / 33.46 ms** | 1.21× |
| **B2 · P0 推荐基线**（GPU `.contiguous()` + 固定 SHM + Stage 仅透传句柄，**零锁页风险**） | **1.18 ms** | **1.60 ms** | **0.024 ms** | **2.81 / 2.91 ms** | **12.7×** |
| **B3 · 可选增强**（GPU `.contiguous()` + 预注册 pinned SHM 直写 + 透传，受 `RLIMIT_MEMLOCK` 约束） | **0.56 ms** | **0.029 ms** | **0.025 ms** | **0.61 / 0.76 ms** | **58.1×** |

<a id="fig-35"></a>

**图 4　实时世界模型两跳与离线大载荷跨进程流水线回放**（上区为现状三段拷贝空泡 35.63ms 与默认 libx264 阻塞，中轴为纯 Python/GPU 改造总线与 GPU NVENC 演进方向，下区为 B2 默认透传 2.81ms / 可选 B3 锁页 0.61ms 与下一块 GPU 推理满重叠；独立高清 SVG 渲染）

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

**单跳复测与 API 侧 PyAV `FragmentedMP4Muxer` 编码耗时对照**：

| 测量项（同 `13.71 MiB` 块，剔除 10 块预热） | P50 | P95 | P99 | 关键结论 |
|---|---:|---:|---:|---|
| 单跳纯 Python SHM（动态复制 / 固定复制 / 固定借用，50 块） | 14.32 / 2.40 / **1.01 ms** | 17.29 / 3.63 / 1.03 ms | 18.25 / 4.41 / **1.04 ms** | 单跳借用提速 `14.1×`，必须配合跨跳透传 |
| PyAV `FragmentedMP4Muxer`（默认 `crf=18`，30 块） | **401.69 ms** | 412.18 ms | **415.56 ms** | 单核默认软编直接击穿 250 ms 块预算 |
| PyAV `FragmentedMP4Muxer`（`ultrafast + zerolatency`，30 块） | **45.57 ms** | 46.11 ms | **46.91 ms** | 最快 CPU 软编（含 `rgb24→yuv420p`）仍为 B2/B3 传输的 **16–75×** |

**场景拍板**：P0 默认落地 **B2 普通跨跳透传（`35.63 → 2.81 ms`，12.7×，仅占 250 ms 周期 1.1% 且零锁页兼容风险）** 配合 `ultrafast+zerolatency` 编码重叠即可消除传输瓶颈；**B3 锁页直写（`0.61 ms`，相比 B2 仅省 `2.2 ms` ≈ `0.88%`）** 因受容器 `RLIMIT_MEMLOCK`、`cudaHostRegister` 约 `0.17 s/GiB` 首请求税及 NUMA/虚拟化约束，仅作可选增强而不作为默认必选项。端到端主瓶颈已转移至 CPU 软编 `libx264`（`45.57 ms`），**P1/P2 优先评估在 Worker GPU 显存内直接完成 RGB→NV12 + NVENC 硬件编码、仅跨进程传输百 KB 级压缩 H.264 NAL 码流**（详见 [4.3.1](#services-2)）；若需无硬编卡回退原始帧路径，则由双向 `omni-shm-protocol` + 轨道 B `omni-diffusion-scheduler` / `omni-worldkv` 统一承接。

<a id="offline-results"></a>

#### 1.4.3 离线 Diffusion：超大载荷、浮点帧量化与并行权重校验

**1. 源码热点与统计边界**　离线图像/视频（100–600 MiB）需区分[异步输出](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/feature/async_diffusion_output.md)中已与下一请求重叠的搬运和真正阻塞完成的热点。源码锁定三处候选瓶颈：100–400 MiB 跨两跳拷贝、[`video_api_utils.py#L729`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L729) 浮点帧平面打包（及 [Base64 参考视频解码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L355)），以及 [`store.py#L877`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877) 串行大权重 SHA-256 校验（[`offline_diffusion.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.py) · [`offline_diffusion.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.json)）。

**2. 三项实测数据**

- **实测 3A · 超大载荷两跳传输（3 预热 + 12 稳态，对齐上游 `#72064` / `#73430`）**：

| 载荷大小 | A · 现状（动态 SHM + Stage 拷贝 + `tobytes()` ZMQ） | B1 · 按需 SHM 透传（1T `np.copyto`） | **B2 · 按需 SHM 透传 + 8T `torch.copy_`** | B2 相对 A 提速 |
|---|---|---|---|---:|
| **100 MiB** | P50 `321.53 ms` / P99 `335.04 ms`（0.33 GB/s） | P50 `76.13 ms` / P99 `77.86 ms`（1.38 GB/s） | **P50 `18.34 ms` / P99 `20.39 ms`（5.72 GB/s）** | **17.5×** |
| **400 MiB** | P50 `1305.06 ms` / P99 `1350.39 ms`（0.32 GB/s） | P50 `310.93 ms` / P99 `330.85 ms`（1.35 GB/s） | **P50 `73.87 ms` / P99 `84.59 ms`（5.68 GB/s）** | **17.7×** |

- **实测 3B · 离线浮点帧量化打包（Wan 2.2 720p `81 × 720 × 1280 × 3 float32 = 854.3 MiB`，Rust vs NumPy 误差 = `0`）**：

| 实现方案（2 预热 + 8 稳态） | 测量口径 | P50 | P99 | 相对现状 4T | 架构判断 |
|---|---|---:|---:|---:|---|
| `A_1t` / `A_4t` · 现状 NumPy（1T / 4T `_PlanarFrameConverter`） | 纯主机量化（**不含**前置 `854.3 MiB` float32 D2H） | 458.38 / **116.39 ms** | 511.72 / 120.89 ms | 0.25× / 1.00× | NumPy ufunc 释放 GIL，4T 已线性提速 `3.94×`；但整链仍须先搬 `854.3 MiB` float32 过 PCIe |
| `B_GPU` · **前移至 `Model Runner` GPU 量化 + `213.6 MiB` uint8 D2H** | **端到端**（含 GPU 量化 + `213.6 MiB` D2H + PyAV 封装） | **155.37 ms** | 163.40 ms | 同口径端到端更优 | **最优解**：相比 `A_4t` 额外叠加的 `854.3 MiB` float32 D2H，直接砍掉 **75%（`640.7 MiB`）PCIe 流量与主机内存峰值** |
| `C_1t` / `C_4t` · Rust 零拷贝 PyO3 SIMD（1T / 4T） | 纯主机量化（**不含**前置 `854.3 MiB` float32 D2H） | 295.54 / **77.78 ms** | 300.13 / 83.91 ms | 0.39× / **1.50×（仅省 38.6 ms）** | 在 10 s+ 离线作业中占比 `<0.4%`，优先 GPU 量化、不单立 CPU 重写 |

- **实测 3C · 冷启动大权重 SHA-256 并行校验（10 行 `ThreadPoolExecutor` + `hashlib.sha256`，底层 OpenSSL SHA-NI 释放 GIL）**：

| 数据集 | 1 线程（现状串行） | 2 线程 | 4 线程 | 6 / 8 线程 | 线性扩展比 |
|---|---:|---:|---:|---:|---:|
| **6.37 GiB LingBot 6 分片（热缓存）** | 6.405 s（1.07 GB/s） | 3.070 s（2.23 GB/s） | 2.004 s（3.41 GB/s） | **1.127 s（6.07 GB/s，6T）** | **5.68×** |
| **4.0 GiB 本地 `/dev/shm` 8 分片** | 4.206 s（1.02 GB/s） | 2.007 s（2.14 GB/s） | 1.003 s（4.28 GB/s） | **0.510 s（8.43 GB/s，8T）** | **8.25×** |

**场景拍板**：P0 在纯 Python / GPU 侧先拿走全部即时收益——400 MiB 按需 SHM 透传 + 8T `copy_`（**17.7×**）、浮点帧前移至 `Model Runner` GPU 侧量化（砍 75% PCIe）、10 行线程池 SHA-256（**8.43 GB/s**）；**冷启动权重校验默认保留 P0 Python 线程池实现（不作为 P3 强制 Rust 迁移项）**，P3 仅按一致性门禁将跨阶段连接控制面收口至 `omni-stage-connector`（底层继续绑定 OpenSSL / 厂商 RDMA）。

<a id="principles"></a>

### 1.5 设计原则与非目标

参照上游 [`vllm/rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#66862`](https://github.com/vllm-project/vllm/pull/66862) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 的工程铁律，围绕 **[图 5](#fig-30)** 与 **[图 6](#overall)** 收敛为六条硬约束：

1. **终态对齐主仓、双轨门禁分阶段推进**　终极目标是除 `Python Worker & Model Runner`（及薄启动器）外控制面与高频 CPU 数据面全 Rust，与主仓演进方向一致；但立项与验收严格区分**性能驱动门禁（P1/P2 热点须证 `B → C` 显著收益）**与**一致性驱动门禁（P3 收口须证跨语言维护净减负且核心指标零回退）**，绝不跳过 P0 盲目大改。
2. **单主所有权、零镜像可变状态、清晰物理进程边界**　同一份可变状态机只由单一语言、单一进程拥有；明确区分 **EngineCore/Stage 进程**（调度与 KV 控制面）与 **Worker 进程**（多卡执行与 Egress SHM 写端），严禁混淆进程内 PyO3 与跨进程 IPC 边界；轨道 B Rust 内核绝不长期持有 `PyObject` 引用。
3. **显式确定性释放与有界租约回收**　复用型共享内存槽位必须通过显式释放回调（`on_consumed` / `release()`）或 `with` 上下文归还，不得依赖 CPython `__del__`；满池自动回退按需 SHM / 内联，同时具备槽位 TTL、按 `slot_id` 位图回收 / 代次轮换与孤儿 `/dev/shm` 清理，防止单会话异常永久钉死缓冲池。
4. **最大程度复用上游 Rust、禁止双 `.so` 静态冲突**　前端底座、SHM 环形存储、多模态缓存直接复用上游已合入组件；AR 调度（`#66862`）与 `vllm-kv-cache`（`#72882`）通过上游公开钩子组合适配，**绝不在 `vllm-omni-native.so` 中与上游 `vllm` 重复静态链接同一 Rust 内核**；通过 `#43774` / `#74449` 单端口编译进 `vllm-omni-rs`，不另起独立网络代理 `omni-gateway`。
5. **三层源码解耦、双发布 Workspace 隔离、故障爆炸半径可控**　抽离零 Python/无 panic 假设的纯库共享层 **`rust-common/`**，由轨道 A（`rust-frontend/`，`panic = "abort"`）与轨道 B（`rust-native/`，`panic = "unwind"`）单向路径引用，消除双向依赖纠缠；不把重型 C 软编（`libx264`）直接链接进 `panic = "abort"` 前端信令进程；启动期一次性裁决，强制模式 fail-closed。
6. **清晰坚守永久非目标**　**`Python Worker & Model Runner`（538k 行多模态模型定义与设备张量组装）及成熟原生设备库（PyTorch、CUDA Graph、Triton/FlashInfer、厂商 RDMA/NCCL、OpenSSL、PyAV/NVENC）永久不向 Rust 重写**；高频演进的模型算法 Cache 策略（Cache-DiT / TeaCache）保留可扩展钩子不硬编码锁死在 Rust 调度器内；不维护 `3 × 2^7` 细粒度组合开关，不承诺跨 Worker 迁移模型现场。

<a id="architecture"></a>

## 2. 总体目标架构（vLLM 主仓与 vLLM-Omni 的 Python / Rust 边界全景）

<a id="upstream-model"></a>

### 2.1 上游 vLLM 的双轨 Rust 架构与基础设施现状

截至 **2026-12-17**，上游 `vllm-project/vllm` 已形成物理隔离的双轨体系：**前端轨**（`rust/` 独立子进程、`panic = "abort"`、零 PyO3，[`#72769`](https://github.com/vllm-project/vllm/pull/72769) **已合入主干并默认启用 `auto`**）与**内核轨**（`EngineCore` 进程内纯核 + 薄 PyO3、`panic = "unwind"`、单主零镜像状态，[`#66862`](https://github.com/vllm-project/vllm/pull/66862) Draft 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#72882`](https://github.com/vllm-project/vllm/pull/72882) **仍在开放评审中，尚未合入主干**）。需要强调两处上游边界事实：① 上游官方 Q4 2026 Roadmap（[`#61024`](https://github.com/vllm-project/vllm/issues/61024)）与 `#66862` 设计文档均明确**`Python EngineCore loop / Executor` 及 `GPU Worker & Model Runner` 不向 Rust 重写**（MRV2 CPU 优化在 Python/int32 连续数组层完成）；② `#74422` / `#74449` 标题中的 `"supervised worker"` 指被 Python 启动器托管的 Rust 前端子进程，并非 GPU Worker（官方实测收益见 [1.3.1–1.3.2](#benefits)）。

<a id="fig-30"></a>

**图 5　上游 vLLM 双轨 Rust 架构：前端已默认化，后端内核评审中，Worker / Model Runner 永久留 Python**（与图 6 严格 1:1 对称：左列 = 轨道 A Rust 前端子进程，右列上方 = EngineCore 进程内的轨道 B Rust 调度/KV 内核 + Python Executor，右列下方 = 独立/共进程的 Python Worker & Model Runner 与原生设备库；绿色实线 = 已合入 `vllm@main`，橙色虚线 = 开放评审中的 PR / RFC，蓝色 = 保持 Python / GPU）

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

**图 5 三类模块与状态说明（核自 `vllm-project/vllm@main`，2026-12-17）**：

| 颜色分类 | 模块与 PR / RFC | 职责与对 vLLM-Omni 的复用/协同策略 |
|---|---|---|
| **已合入的 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（含 [`#43774`](https://github.com/vllm-project/vllm/pull/43774) `router_extension`）→ `vllm-chat`（`llm-multimodal`）→ `vllm-text` / `vllm-llm` → `vllm-engine-core-client`；以及 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) | 轨道 A 独立子进程（`panic = "abort"`、零 PyO3），遵循 [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) 严格单向分层。注意上游 `vllm-shm-object-storage` 主要用于 **Ingress（前端写 → 后端读）**；Omni 在 [4.4.1](#transport-1) 将其布局抽象进 `rust-common/omni-shm-protocol` 补齐 **Egress（Worker 写 → 前端读）** 双向能力，并在 ZMQ 边界强制字段校验防 [`#68343`](https://github.com/vllm-project/vllm/issues/68343) |
| **开放评审中的 Rust（橙 · 虚线）** | 轨道 A 扩展：[`#74422`](https://github.com/vllm-project/vllm/pull/74422)（`run_with_frontend_extension`）、[`#74449`](https://github.com/vllm-project/vllm/issues/74449)（托管前端子进程单端口 RFC）、[`#73214`](https://github.com/vllm-project/vllm/pull/73214)（`MultimodalProcessorProvider`）、[`#53452`](https://github.com/vllm-project/vllm/issues/53452)（WS `/v1/realtime`）、[`#53454`](https://github.com/vllm-project/vllm/pull/53454)（可恢复流式会话）、[`#69115`](https://github.com/vllm-project/vllm/issues/69115)（STT）；轨道 B 内核：[`#66862`](https://github.com/vllm-project/vllm/pull/66862)（`rust_core` EngineCore & Scheduler，Draft）、[`#72875`](https://github.com/vllm-project/vllm/issues/72875)/[`#72882`](https://github.com/vllm-project/vllm/pull/72882)（`vllm-kv-cache` + `-py`） | 均未合入主干，**P2 演进须采用上游里程碑门控而非强假设固定日期**。轨道 A 延期时以 P1 `#43774` 原型 + Python 全双工兜底；轨道 B 确立了 `panic = "unwind"`、“纯核 + 薄 PyO3”与差分 fuzzing 范式（取代 `#40459`），Omni AR 侧通过公开钩子组合复用（避免跨 `.so` 重复静态链接） |
| **保持为 Python / GPU（蓝 / 灰）** | 薄启动裁决层 `frontend_selection.py`（[`#72769`](https://github.com/vllm-project/vllm/pull/72769) / [`#72401`](https://github.com/vllm-project/vllm/pull/72401) / [`#72400`](https://github.com/vllm-project/vllm/pull/72400)）、**`EngineCore loop / MultiprocExecutor`**、**`Python Worker & Model Runner（MRV2）`**；以及 Python SHM 优化 PR（[`#68400`](https://github.com/vllm-project/vllm/pull/68400)、[`#72064`](https://github.com/vllm-project/vllm/pull/72064)、[`#73430`](https://github.com/vllm-project/vllm/pull/73430)） | 上游明确不重写 `Worker & Model Runner` 与设备算子（MRV2 CPU 开销通过 `#63439` int32 数组扁平化优化）；SHM 实战教训详见 [4.4.2](#transport-3) |

vLLM-Omni 与上游最核心的架构差异在于**后端是 Multi-Stage DAG（Thinker → Talker → Code2Wav，AR/DiT → VAE）加上 Egress 方向跨阶段大媒体载荷流水线**，因此前端直接编译复用上游，把新增研发集中在多阶段编排、双向 SHM 协议、音频/媒体流水线、Diffusion 通用调度与连续位姿 `WorldKV` 上。

<a id="architecture-1"></a>

### 2.2 vLLM-Omni 终极目标架构（按物理进程切分的双轨 Rust + 永久 Python 执行层）

与上游 **[图 5](#fig-30)** 保持 1:1 架构对称，并显式标明**前端进程、EngineCore/Stage 控制进程与多卡 Worker 执行进程**三类物理边界：**除 `Python Executor`、底部 `Python Worker & Model Runner`（538k 行多模态模型 + 成熟原生设备库）与薄启动器外，前端接入、多阶段编排、调度、KV / WorldKV 及跨阶段连接控制面按双轨门禁分阶段收敛为 Rust**（详见 [3.1](#decision-4) 与 [6.1](#delivery-1)）。

<a id="overall"></a>

<a id="fig-12"></a>

**图 6　vLLM-Omni 终极目标架构：前端单端口 + EngineCore/Stage 控制面 + 独立/多卡 Python Worker**（显式区分 EngineCore/Stage 进程与 Worker 进程边界、标注双向 SHM（Ingress/Egress）与多副本协调订阅模式：绿实线 = 复用上游已合入 Rust，绿虚线 = 跟踪上游评审中 Rust，橙实线 = vLLM-Omni 新增 Rust，蓝实线 = 永久 Python / GPU）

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

**图 6 终极目标架构模块归属对照（相比主仓 vLLM：哪些直接复用，哪些 Omni 新增，哪些保留 Python）**：

| 归属分类 | 层级与具体模块 | 物理进程落点 / 演进阶段 | 核心职责与架构边界 |
|---|---|---|---|
| **复用上游已合入 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（`#43774`）、`vllm-chat`（`llm-multimodal`）、`vllm-text → vllm-llm`、`vllm-engine-core-client`、`vllm-shm-object-storage`、`vllm-mm-cache` | 轨道 A 前端进程；直接锁定版本依赖 `vllm@main` | 承接单端口 HTTP/gRPC、标准文本/多模态 Chat、分词与会话管理、ZMQ/Msgpack 通信与主机多模态缓存；上游 SHM 仅覆盖 Ingress，Omni 通过 `rust-common/omni-shm-protocol` 补齐 **Egress 反向写端**与跨两跳句柄透传 |
| **跟踪上游评审中 Rust（绿 · 虚线）** | 轨道 A：`#74422` / `#74449`（托管前端扩展）、`#53452` / `#69115`（Realtime WS & STT）、`#73214`（MM Provider）；轨道 B：`#66862`（AR Scheduler，5.2×）、`#72882`（`vllm-kv-cache`，11.3–44.3×） | 按上游合入里程碑门控对接（P2）；**绝不自研分叉，也不双链 `.so`** | 复用上游单端口生命周期与实时语音入口；AR 调度与离散 `PrefixCache` 清理 `fast_allocate` monkey-patch 后，通过**上游公开钩子/协议接口**组合扩展（避免 `vllm-omni-native.so` 与 `vllm` 重复静态链接产生 Rust ABI 冲突） |
| **共享纯库层（橙 · `rust-common/`）** | `omni-wire-schema`（96B 定长句柄与防 `#68343` 校验）、`omni-shm-protocol`（双向环形 SHM 布局/HMAC/位图回收）、`omni-audio-core`（SIMD 融合音频核） | **无独立发布产物**，零 `libpython` / 无 panic 假设，供轨道 A/B 单向引用 | 彻底消除 `rust-frontend/` 与 `rust-native/` 双向路径纠缠和 `Cargo.lock` 分裂，确保前端读端与 Worker 写端使用 100% 同一份 SHM 布局与 Schema 实现 |
| **Omni 新增 Rust · 前端编排（橙 · 轨道 A）** | `vllm-omni-rs`（单端口装配）、`omni-api-routes`、`omni-media-pipeline`（音频 SIMD 独立阻塞池 + 轻量 fMP4 封装）、`omni-orchestrator` + `omni-coordinator`（单机同进程 / 多副本独立协调节点 + 嵌入式只读订阅端） | 轨道 A 前端进程（P1 先导原型 → P2/P3 门控合流）；**重型视频编码隔离在进程外** | 多模态专属路由、DAG 编排与全双工单主 `journal`/`epoch` 原子打断；音频 SIMD 隔离在有界阻塞池防阻塞 Tokio I/O；**严禁将易崩溃的重 CPU `libx264` 软编直接链接进 `panic = "abort"` 信令进程**；多前端副本下由独立轻量协调服务防脑裂 |
| **Omni 新增 Rust · 后端控制内核（橙 · 轨道 B）** | **EngineCore/Stage 进程**：`omni-ar-adapter`（钩子层）、`omni-worldkv`（需先过 Profile 门禁）、`omni-diffusion-scheduler`（通用队列/热槽/句柄透传）；**Worker 进程**：`omni-stage-connector`（Egress SHM 写端 / 跨机 RDMA 票据） | 轨道 B 伴生包（`panic = "unwind"`）；P2 `WorldKV` → P3 按一致性门禁收口（权重校验默认留 P0 Python） | 显式区分 Stage 进程（调度/KV，多卡经 Executor IPC 下发）与 Worker 进程（Egress 写端）；Diffusion 算法级 Cache 策略（Cache-DiT / TeaCache）保留 Python 策略钩子不锁死在 Rust 内核 |
| **永久保留 Python / GPU（蓝 / 灰）** | `frontend_selection.py`、`EngineCore loop / MultiprocExecutor`、**`Python Worker & Model Runner`（538,562 行模型层）**、设备原生库（PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / **GPU NVENC** / 独立软编池） | 永久边界，不向 Rust 迁移 | 保模型迭代敏捷性与硬件生态；实时世界模型优先推进 **Worker GPU 侧直连 NVENC 硬编仅传压缩码流**，冷启动权重校验保留 10 行 Python 线程池（8.43 GB/s） |

<a id="architecture-2"></a>

#### 2.2.1 跨语言接口与显式所有权

<a id="fig-13"></a>

**图 7　轨道 B 跨语言调用按整批闭环进行，有限资源使用显式释放**

```mermaid
sequenceDiagram
    participant P as Python 调用者
    participant B as 薄 PyO3 边界 (unwind)
    participant R as 纯 Rust 核心 (无 libpython)
    P->>B: 连续只读缓冲区 + 布局 + 上下文
    B->>B: 校验 dtype / 形状 / 边界（不持有 PyObject）
    B->>R: 释放 GIL 后执行整段闭环计算
    R-->>B: 结果或紧凑结构化错误
    B-->>P: 持有 GIL，返回结果或显式句柄
    P->>B: 消费结束显式调用 release() / with 退出
    B->>R: 原子递增 reader_count 或归还槽位
```

跨界遵循上游 `#72875` 四条边界规则：① 跨界前确认输入不可被并发修改，释放 GIL 后绝不访问 Python 对象或逐元素回调；② **Rust 核心绝不长期持有 `PyObject` 引用**，消除非 GC 可追踪循环引用；③ 有限容量的共享内存租约采用**显式 `release()` / `with` 回调归还**（`__del__` 仅作泄漏告警与兜底，不作为正常回收机制）；④ 任何 panic 均以 `unwind` 边界拦截转为 Python 异常，禁止把 CPU 指针接口用于直接读取设备显存地址。

<a id="architecture-3"></a>

### 2.3 三层源码布局：单向共享层 `rust-common/` + 物理隔离双发布 Workspace

因为 Cargo 的 `[profile.*]`（`panic = "abort"` / `"unwind"`、`lto`）及全局 allocator 在单个 Workspace 内全局生效，不能混放 PyO3 `cdylib` 与独立前端二进制；同时，为了避免轨道 A 与轨道 B 互相交叉路径引用导致 `Cargo.lock` 依赖分裂，源码按**“一层无 panic 假设的纯库共享目录 + 两个物理隔离的独立发布 Workspace”**组织，并按 `[P1] → [P2] → [P3]` 门控顺序渐进创建（不预先铺空壳）：

```text
# 共享纯库层：无独立发布产物，零 libpython 依赖，不绑定 panic 策略或全局 allocator（被 A/B 单向引用）
rust-common/
└── crates/
    ├── omni-wire-schema/              [P1 前移] 跨语言控制帧、96B 定长句柄与 Schema 黄金校验（防 #68343）
    ├── omni-shm-protocol/             [P1/P2] 双向环形 SHM 布局（对齐 vllm-shm-object-storage）、HMAC-128 与槽位位图回收
    └── omni-audio-core/               [P1 已过门槛] 纯 Rust 连续流 SIMD 重采样 + Base64 + G.711（6.3–13.8×）

# 轨道 A：全 Rust 单端口前端与编排（独立发布 Workspace，panic = "abort"，零 PyO3，单向引用 rust-common）
rust-frontend/
├── Cargo.toml                         锁定版本依赖上游 vllm-cmd/server/chat/text/llm/client/shm/mm-cache + ../rust-common
└── crates/
    ├── omni-api-routes/               [P1 离线/单阶段薄路由 → P2 全双工 WS] 多模态协议路由（对齐 #43774 / #53452）
    ├── omni-media-pipeline/           [P2] 链接 rust-common/omni-audio-core（独立阻塞池）+ 轻量 fMP4 封装（不含重 C 软编）
    ├── omni-orchestrator/             [P2/P3] Multi-Stage DAG 编排 + 单主全双工状态机（journal/epoch 原子打断）
    ├── omni-coordinator/              [P3] 集群协调服务（独立/单机同进程）+ 嵌入式只读路由客户端 omni-coordinator-client
    └── vllm-omni-rs/                  [P1 先导原型 (#43774) → P2 完整装配 (#74422/#74449)] 单端口统一二进制（零代理跳）

# 轨道 B：后端 Rust 控制内核伴生包（独立发布 Workspace，panic = "unwind"，沿用宿主 allocator，单向引用 rust-common）
rust-native/
├── Cargo.toml                         [profile.release] panic = "unwind"；单向引用 ../rust-common（不静态双链上游 .so）
├── pyproject.toml                     maturin 构建 vllm-omni-native（纯 CPU 伴生包）
└── crates/
    ├── omni-audio-py/                 [P1 已过门槛] 包装 rust-common/omni-audio-core（单核直调 / 批处理 ≤4T）
    ├── omni-worldkv-core/ + -py/      [P2 · 先过 Profile 门禁] Stage 进程 6-DoF 位姿检索 + Rewind + CUDA Event 延迟回收
    ├── omni-diffusion-scheduler/ + -py [P3 · 一致性门禁] Stage 进程通用队列/热槽/CFG·SP/96B 句柄透传（Cache 策略留钩子）
    └── omni-stage-connector/ + -py    [P3 · 一致性门禁] Worker 侧 Egress SHM 写端（复用 omni-shm-protocol）+ 跨机 RDMA 票据
    # 注：① omni-ar-adapter 以纯 Python/上游公开钩子组合适配 #66862/#72882，不在 rust-native 内重复静态链接上游内核；
    #     ② 冷启动权重校验（store.py）默认保留 P0 10 行 Python 线程池（8.43 GB/s OpenSSL SHA-NI），不强制立项 omni-host-runtime。
```

**终态依然严守的四条红线（绝不重复造轮子）**：① 不另起独立代理 `omni-gateway`（统一编译进 `vllm-omni-rs` 单端口二进制，重型视频编码进程外隔离）；② 不自研离散 `PrefixCache` 与 AR 调度内核，且绝不在 `vllm-omni-native.so` 中与上游 `vllm` 重复静态链接同一 Rust 内核；③ 不重写 `Python Worker & Model Runner`（538k 行多模态模型层永久留 Python）；④ 不重写底层计算与原生协议内核（PyTorch / CUDA Graph / Triton / 厂商 RDMA / OpenSSL / GPU NVENC 继续以原生库复用）。

<a id="decision"></a>

## 3. 模块优先级决策矩阵与评测口径

<a id="decision-4"></a>

### 3.1 逐模块决策矩阵（复用上游 vs Omni 新增 × 物理进程 × 双轨门禁）

基于第 1 章实测证据与第 2 章终极目标架构（**[图 5](#fig-30)** / **[图 6](#overall)**），下表对每一个核心模块给出「来源归属 × 物理进程与轨道 × 落地阶段与准入门禁 × 排序依据」的逐行裁决（四阶段排期与退出门禁详见 [6.1](#delivery-1)）：

| 模块 / 能力 | 终态来源归属 | 物理进程 / 所在轨道 | 落地阶段与门禁类型 | 排序依据与架构边界 |
|---|---|---|---|---|
| **视频两跳透传与双向 SHM 数据面** | **复用上游 + 共享纯库**（`vllm-shm-object-storage` + `rust-common/omni-shm-protocol`） | Worker 写端（轨道 B）↔ 前端读端（轨道 A） | **P0 透传（B2 默认）→ P2 双向统一**（性能门禁） | P0 纯 Python/GPU 先拿 **B2 `12.7×`（2.81 ms，默认无锁页）**，可选 B3 `58.1×`；补齐上游缺少的 **Egress 反向写端**与 96B 定长句柄 |
| **实时世界模型视频编码** | **GPU 原生硬件库**（P0 `ultrafast` → P1/P2 **Worker GPU 侧 NVENC**） | Worker GPU 侧（主线）/ 独立软编池（兜底） | **P0 预设止损 → P1/P2 硬编根治**（性能门禁） | PyAV `libx264` 占 `45.6–401.7 ms` 才是端到端真瓶颈；优先推进 GPU 显存内直连 NVENC 仅传百 KB 级压缩码流，**禁止将软编塞入 `abort` 前端** |
| **全双工音频融合热核** | **Omni 新增 Rust**（`rust-common/omni-audio-core` + `rust-native/omni-audio-py`） | P1 Python API 进程（轨道 B）→ P2 轨道 A 独立阻塞池 | **P1（轨道 B 主线）**（性能门禁已过） | 已实测过关（**`6.3–13.8×`**，4T GIL **`32.3×`**），单核直调/批处理 `≤4T` 规避 8T 回抢 GIL；P2 由 `omni-media-pipeline` 零改动单向链接 |
| **单端口前端与多模态协议** | **复用上游 + Omni 新增**（`vllm-cmd/server/chat` + `vllm-omni-rs` / `omni-api-routes` / `omni-media-pipeline` / `omni-wire-schema`） | 轨道 A 前端进程（`abort`） | **P1 先导前移 → P2 全双工合流**（上游门控 + 性能补测门禁） | P1 基于已合入 `#43774` 吃标准多模态单阶段（`3–10×` TTFT / `17.6–308×` 缓存）与离线薄路由；P2 合流全双工前须先完成 `journal` 去重 + `orjson` 补测并与 8 卡 GPU 容量对照 |
| **Multi-Stage DAG 编排与集群协调** | **Omni 新增 Rust**（`omni-orchestrator` + `omni-coordinator` 服务端/订阅端） | 轨道 A（多前端下协调服务端独立部署） | **P2 → P3**（上游门控 + 一致性门禁） | 承接 DAG 编排与单主 `journal`/`epoch` 原子打断；多前端水平扩展时将 `omni-coordinator` 拆为独立轻量服务 + 前端嵌入式只读订阅端，杜绝脑裂 |
| **AR 调度与离散 `PrefixCache`** | **复用上游 Rust**（`#66862` 5.2× + `#72882` 11.3–44.3× + 公开钩子层 `omni-ar-adapter`） | Stage / EngineCore 进程 | **P2**（上游合入门控） | **绝不自研分叉，也不双链 `.so`**；P0 先清 `fast_allocate` monkey-patch，P2 经上游公开扩展钩子组合接入 |
| **连续相机位姿记忆（`WorldKV`）** | **Omni 新增 Rust**（`omni-worldkv-core + -py`） | Stage / EngineCore 进程（轨道 B `unwind`） | **P2**（**先补 Python Profile 过性能门禁**） | 连续 6-DoF 位姿检索与离散前缀缓存正交；立项前先补长时会话 CPU Profile，Rewind 淘汰须绑定 CUDA Event 延迟回收防踩脏在途 GPU kernel |
| **Diffusion 统一通用调度器** | **Omni 新增 Rust**（`omni-diffusion-scheduler`） | Stage / EngineCore 进程（轨道 B `unwind`） | **P3**（一致性门禁） | 仅下沉通用队列、热槽、CFG/SP 分片与 96B 句柄透传；**Cache-DiT / TeaCache 等算法策略保留 Python 策略钩子**，保算法迭代敏捷性 |
| **跨阶段连接控制面与权重校验** | `omni-stage-connector`（Rust 轨道 B）；**权重校验默认保留 P0 Python 线程池** | Worker 进程（Egress 写端 / RDMA 票据） | **P0 Python → P3 连接面收口**（一致性门禁） | 10 行 Python 线程池 SHA-256（OpenSSL SHA-NI）已达 `8.43 GB/s` 无需强迁 Rust；P3 仅收口同机 SHM 写端与跨机 RDMA/Mooncake 租约控制面 |
| **`Python Worker & Model Runner` + Executor + 原生设备库** | **永久保留 Python / GPU**（538k 行模型 + PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / NVENC） | EngineCore Executor + Worker 进程 | **永久不迁移** | 与上游 Q4 2026 Roadmap 及 `#66862` 边界 100% 一致，保模型迭代敏捷性与硬件生态 |

<a id="decision-1"></a>

### 3.2 把算法改进和语言迁移分开（A / B / C 对照与双轨立项门禁）

<a id="fig-10"></a>

**图 8　三组对照各回答一个问题**

```mermaid
flowchart TB
    A["A · 当前 Python 默认路径"] -->|P0：GPU 连续化、跨跳透传、算法与多线程| B["B · 优化后的 Python"]
    B -->|性能驱动门禁 / 一致性驱动门禁| C["C · 终态 Rust 模块"]
    A -.->|A 到 C 为整体方案收益| C
    classDef baseline fill:#e5eef9,stroke:#396b99,color:#163450
    classDef candidate fill:#d8f1ea,stroke:#227969,color:#14392e
    class A,B baseline
    class C candidate
```

- **分阶段归因与关键路径上限**：分别报告 `1 − T_B/T_A`、`1 − T_C/T_B` 与 `1 − T_C/T_A`（两阶段百分比不可直接相加）。按 Amdahl 定律，250 ms 单块中仅优化 1–2 ms 的局部跳数对端到端影响 `<0.7%`，因此必须把 GPU 布局、两跳传输与视频编码（`ultrafast` / GPU NVENC）作为整条关键路径合并削减。
- **双轨立项准入门禁（解决性能与一致性张力）**：
  1. **性能驱动类模块**（`omni-audio-core`、全双工轨道 A、`omni-worldkv`）：必须先在实测基线 `B` 上证明可归因 CPU 瓶颈超过预设阈值，且 `B → C` 达成预先写死的最小有效收益，否则停止迁移并保留 `B`；
  2. **一致性 / 维护驱动类模块**（`omni-diffusion-scheduler` 通用核、`omni-stage-connector`、`omni-coordinator`）：允许单模块微延迟与 `B` 持平，但须证明消除多语言胶水/统一 `omni-wire-schema` 带来可量化的维护净减负，且全部保护指标（尾延迟、内存、模型迭代敏捷度）零回退；若实测纯 Python 10 行已跑满硬件上限（如权重 SHA-256 `8.43 GB/s`），则默认停在 `B` 不做为迁而迁的重写。
- **统计与等价门禁**：固定硬件、拓扑与输入，**剔除预热后报告 P50/P95/P99 与 Max**；参考上游 `#66862` / `#72882`，状态机类 Rust 迁移须通过确定性种子**差分 fuzzing** 证明逐位等价；架构变更（如迁入 `vllm-omni-rs`）按全进程组核秒评测。

| 对照链路 | A · 现有路径 | B · P0 优化后 Python/GPU | C · 终态方案（Rust / GPU 硬编） | 门禁类型与核心验收指标 |
|---|---|---|---|---|
| 视频两跳、编码与 Diffusion 调度 | 非连续 D2H + 动态 SHM + `tobytes()` + 默认软编 `401.7 ms` | GPU `.contiguous()` + B2 96B 句柄透传（`2.81 ms`）+ `ultrafast` 软编（`45.6 ms`） | P1/P2 **GPU 侧 NVENC 压缩流** + 双向 `omni-shm-protocol` + `omni-diffusion-scheduler`（通用核） | 性能（编码/传输）+ 一致性（调度）；客户端首块、稳态 P50/P99、`/dev/shm` 峰值与差分对拍 |
| 全双工音频处理 | 逐块建滤波器 + 分散编解码 | 连续流多相 FIR 缓存 | `rust-common/omni-audio-core`（P1）→ `omni-media-pipeline`（独立阻塞池） | 性能门禁；核秒/音频秒、误差 ≤ 1 LSB（`int16` 刻度）、掉音数 |
| 离线媒体与权重校验 | 浮点帧 CPU 拷贝；串行 SHA-256 | GPU 量化 + 10 行线程池 `hashlib`（`8.43 GB/s`） | **默认保持 B（GPU 量化 + Python 线程池）**，跨阶段句柄走 `omni-stage-connector` | 性能门禁；NVMe 带宽、PCIe 削减 75% 与就绪时间 |
| 前端编排与协调器 | FastAPI + `journal` 二次 JSON + `fork` 协调 | 单主去重 + `orjson` 补测 + 轻量 `spawn` 协调 | 轨道 A `vllm-omni-rs` + `omni-orchestrator` + `omni-coordinator`（多副本独立服务） | 性能补测门禁 + 上游门控；核秒/音频秒、打断残留音频归零、重连与多前端路由一致性 |
| AR 调度与 KV / WorldKV | Python 子类覆写 + `fast_allocate` patch | 清理内部 monkey-patch 解耦 + 补 `WorldKV` Profile | 钩子复用 `#66862` / `#72882` + `omni-worldkv`（含 CUDA Event 延迟回收） | 上游门控 + 性能 Profile；逐位等价（bitwise parity）、差分 fuzzing 零差异 |

<a id="modules"></a>

## 4. 核心模块详细设计（原结构 → 重构目标对比）

> **阅读导引**：本章把每个核心模块拆成 **「原来是什么结构（现有源码与痛点） → 预期重构为什么结构（目标形态与变更点） → 复用上游 `vllm` 还是 `vllm-omni` 新建」** 三栏直接对照。顺着一条请求的流转顺序阅读：**4.1 全局拓扑与跨语言边界对比 → 4.2 前端与编排重构 → 4.3 后端调度、KV 与视频编码重构 → 4.4 进程间共享内存与序列化重构**。分阶段落地排期见 [第 6 章](#delivery)，上游版本兼容见 [第 8 章](#upstream)；底层字节布局与审计清单收在各节折叠块中按需展开。

<a id="cross-lang"></a>

### 4.1 全局结构对比：从“全 Python 紧耦合多进程”到“3 类分层进程 + 3 类清晰边界”

先从整条链路看“改之前”和“改之后”的宏观结构变化：

| 结构维度 | 原来的结构（当前 `vllm-omni` 现状） | 预期重构为的结构（目标形态） | 核心变化收益 |
|---|---|---|---|
| **物理进程分层** | 前端 FastAPI/WS、音频处理、视频软编、`OmniOrchestrator` 全混在前端 Python 进程；再 `fork` 出 Python `OmniCoordinator`；后端 Stage 与 Worker 间各自维护独立 IPC | 收敛为 **3 类核心进程**：① **纯 Rust 前端 `vllm-omni-rs`**；② **Stage 控制进程（Python 壳 + Rust 调度/KV 核）**；③ **Worker 执行进程（Python 模型 + 薄 Rust 写端 + 原生设备库）**；仅多前端时独立部署 `omni-coordinator`，仅无 NVENC 卡时启用独立软编池 | 彻底消除前端单核 GIL 混跑与 `fork` 耦合，故障隔离清晰 |
| **前端与编排** | `entrypoints/openai/api_server.py` + `entrypoints/duplex/` + `engine/orchestrator.py` 全跑在单核 Python `asyncio`；`journal` 二次 JSON 序列化；音频逐块重采样且多线程受 GIL 倒退 | 单端口纯 Rust 前端组合上游 `vllm-rs`，内嵌 `omni-orchestrator`（控制星型 + 数据直连）、独立有界音频阻塞池与单主原子 `journal/epoch`；**前端内部 100% 纯 Rust 零 FFI** | 解除单核 ~300 路撞墙上限，打断残留音频归零 |
| **后端调度与模型** | AR 调度通过 `omni_ar_scheduler.py` 子类继承 + `fast_allocate.py` monkey-patch 侵入上游内部；Diffusion 调度与 Cache-DiT 策略混在 Python；538k 行 PyTorch 模型在 Worker | **模型层永久留 Python**；AR 调度清理 patch 后经上游公开钩子复用 `#66862`/`#72882`（**不双链 `.so`**）；Diffusion 稳定通用核下沉 Rust，算法策略（Cache-DiT / TeaCache）留 Python 钩子；视频按有/无 NVENC 硬件分流 | 不与上游分叉、不牺牲算法迭代速度，同时拿下调度与硬编收益 |
| **跨进程大张量传输** | **两套不兼容的 SHM**（`diffusion/ipc.py` 每块现建临时段 + `shm_connector.py` 锁文件拷贝），Stage 拆包后再 `arr.tobytes()` 整块塞 ZMQ（单块拷贝 4 次，`35.63 ms`） | 统一到 **双向共享内存 + 96B 句柄透传**（Ingress 复用上游 `vllm-shm-object-storage`，Egress 单源 `rust-common/omni-shm-protocol`）；Worker 写 1 次、Stage 不拆包透传、终点显式 `release()` | 13.71 MiB 视频两跳 `35.63 → 2.81 ms`（12.7×），消灭双轨 SHM 漂移 |
| **跨语言交互边界** | 纯 Python 零散调用 NumPy / SciPy / PyAV / OpenSSL / ZMQ，无统一跨语言 Schema 校验，易隐式拷贝与字段静默错位 | 严格收敛为 **3 类边界**：① 跨进程 ZMQ/UDS + 96B 句柄（`omni-wire-schema` 强校验）；② 同进程批级 PyO3（`panic = "unwind"` 释 GIL）；③ 永久原生 C++/CUDA/OpenSSL/RDMA | 语言边界可审计、可差分 fuzzing，杜绝高频小块 FFI 与协议漂移 |

重构后的 **3 类核心进程与 3 类跨语言边界** 全景见 **[图 9](#fig-37)**：

<a id="fig-37"></a>

**图 9　全系统 3 类核心进程与 3 类跨语言边界全景图**（按线条颜色一眼区分不同语言交互：紫 = 同进程 PyO3，蓝 = 跨进程消息 ZMQ/UDS，绿虚线 = 零拷贝共享内存 / RDMA；独立高清 SVG 渲染）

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

**重构后 3 类跨语言边界速查（记住这 3 条铁律即可读懂全系统）**：

| 跨语言边界 | 发生在哪里 | 怎么交互 | 一条铁律 |
|---|---|---|---|
| **① 跨进程消息（Rust ↔ Python / C）** | 前端 ↔ Stage 控制进程；前端 ↔ 独立视频软编池 | ZMQ / UDS 控制帧 + 双向共享内存 **96 字节句柄** | 大张量永远不进消息拷贝，只传 96B 句柄；双向 Schema 字段数严格校验 |
| **② 同进程函数调用（Python ↔ Rust）** | Stage 调 Rust 调度/KV；Worker 调 Rust 连接器写端 | 薄 PyO3 边界（`panic = "unwind"`），释放 GIL | **按整批/整块调一次**，禁止逐 token 穿越；Rust 绝不长期持有 `PyObject` |
| **③ 底层原生调用（Python/Rust → C++ / CUDA）** | Worker 执行模型、硬编、权重校验与跨机传输 | PyTorch / CUDA / NVENC / OpenSSL / 厂商 RDMA | **永久保留原生生态**，绝不用 Rust 重写算子、密码学或 RDMA 驱动 |

<details>
<summary>展开查看：重构后全系统 12 条跨模块/跨语言交互完整清单（研发对接用）</summary>

| # | 调用方（语言 · 进程） | 被调方（语言 · 进程） | 边界类型 | 交互机制与数据 | 关键约束 |
|---:|---|---|---|---|---|
| 1 | `frontend_selection.py`（Python 启动器） | `vllm-omni-rs`（Rust 前端） | Python → Rust 启动 | `subprocess` + stdin 配置 + 32B 会话密钥 fd | 启动期一次性执行，严禁经环境变量传密钥 |
| 2 | `vllm-omni-rs`（Rust 前端） | Stage 0/1 `Executor`（Python） | Rust ↔ Python IPC | ZMQ + `omni-wire-schema`（Msgpack + 96B 句柄） | 星型控制面；未知/缺失字段 fail-fast（防 `#68343`） |
| 3 | `vllm-omni-rs`（Rust 前端） | Worker 进程（Python） | Rust → Python SHM | 上游 `vllm-shm-object-storage`（Ingress 写输入图/视频） | 兼容 macOS ≤30B SHM 名 |
| 4 | Worker `omni-stage-connector`（Rust 写端） | 前端（Rust 读端）或独立软编池（C/PyAV） | Rust → Rust/C SHM | `omni-shm-protocol`（Egress 写生成帧，96B 句柄透传） | 显式 `release()` + 位图回收 + TTL 代次轮换 |
| 5 | `vllm-omni-rs`（Rust 前端） | 独立视频软编池（C `libx264` / PyAV） | Rust ↔ C/Py UDS | UDS 传 96B 句柄 ↔ 回传百 KB H.264 NAL | 仅 A100/H100/H200/B200 无 NVENC 卡启用；故障不击穿前端 |
| 6 | 前端 `coord-client`（Rust） | `omni-coordinator-server`（Rust） | Rust ↔ Rust ZMQ | ZMQ PUB/SUB 版本化成员快照 | 单机可同进程，多前端独立部署防脑裂 |
| 7 | P1 过渡期 Python APIServer | `omni-audio-py`（Rust 伴生包） | Python ↔ Rust PyO3 | `decode_..._into(..., out: &mut [f32])` 释放 GIL | 单核直调 / 批处理 ≤4T；**P2 合入前端后此 FFI 消灭** |
| 8 | Stage 0 Python `Executor` + `omni-ar-adapter` | 上游 `vllm._rust_core` / `vllm._rust_kv_cache` | Python ↔ Rust 公开钩子 | 通过上游预编译扩展的公开钩子组合 | **禁止在 `vllm-omni-native.so` 中静态双链上游内核** |
| 9 | Stage 1 Python `Executor` + Cache 钩子 | `omni-diffusion-scheduler` / `omni-worldkv` | Python ↔ Rust PyO3 | 批级 `BatchPlan` / 扁平 `PoseQuery` + 单调水位 | 两个 Rust 核在进程内纯 Rust 互调；Cache-DiT 策略留 Python 回调 |
| 10 | Stage Python `MultiprocExecutor` | 多卡 Worker 子进程（Python） | Python ↔ Python IPC | ZMQ / SHM 广播 `BatchPlan` ↔ 回传 96B 句柄与水位 | 单卡 `UniProc` 退化为同进程直调 |
| 11 | Worker Python `Model Runner` | `omni-stage-connector-py`（Rust） | Python ↔ Rust PyO3 | 申请 Egress SHM 槽位 / 签发 96B 句柄 / RDMA 租约 | 仅操作主机连续缓冲与租约元数据，不碰 GPU 指针 |
| 12 | Worker `Model Runner` / `connector` | PyTorch / CUDA / NVENC / OpenSSL / RDMA | Py/Rust → C++/CUDA | 算子计算、显存直编、多线程 SHA-256、跨机 P2P 传输 | 永久原生边界；权重校验保持 P0 Python 线程池（8.43 GB/s） |

</details>

顺着两条最典型的高压请求走一遍重构后的全流程（**[图 10](#fig-38)**）：

<a id="fig-38"></a>

**图 10　重构后两类核心场景的端到端跨语言交互时序**（上：多阶段语音 DAG，控制星型 + 数据 P2P 直连；下：实时世界模型视频）

```mermaid
sequenceDiagram
    participant FE as 前端进程 (纯 Rust)
    participant S0 as Stage 0 · AR (Python+Rust)
    participant S1 as Stage 1 · 后续阶段 (Python+Rust)
    participant WK as Worker 进程 (Python+CUDA)
    participant ENC as 独立软编池 (C · 仅无 NVENC 卡)

    Note over FE,WK: 场景 A · 多阶段流式语音（控制走前端，大张量在 Stage 间直传）
    FE->>S0: [ZMQ] 下发请求 (epoch=k)
    S0->>S0: [PyO3 钩子] 调上游 Rust 调度 + 生成隐状态
    S0-->>S1: [P2P 直连] 同机 SHM 96B 句柄 / 跨机 RDMA (不绕前端)
    S1->>FE: [ZMQ] 回传音频块 → 前端单主校验 epoch 后发出
    FE->>S0: [ZMQ] 用户打断：广播 Cancel(epoch=k)
    FE->>S1: [ZMQ] 用户打断：广播 Cancel(epoch=k)，下游记 min_valid_epoch

    Note over FE,ENC: 场景 B · 实时世界模型视频（区分有/无 NVENC 硬件卡）
    FE->>S1: [ZMQ] 提交动作
    S1->>S1: [PyO3] Rust 调度器 + WorldKV 生成 BatchPlan
    S1->>WK: [Py IPC] 下发 BatchPlan
    WK->>WK: [CUDA] 推理 + GPU 转 YUV420p (6.86 MiB) / 或有卡直出 NVENC 压缩流
    WK-->>S1: [Py IPC] 回传 96B 句柄 + 完成水位 (驱动 WorldKV 释放旧槽)
    S1-->>FE: [ZMQ] Stage 原样透传 96B 句柄 (零拷贝)
    FE->>ENC: [UDS] 无 NVENC 卡转交独立软编池编码
    ENC-->>FE: [UDS] 返回 H.264 NAL → 前端封装 fMP4 并 release() 退槽
```

---

<a id="services"></a>

### 4.2 前端与编排重构：从“单核 FastAPI 混跑”到“纯 Rust 前端 `vllm-omni-rs`”

**一句话对比**：原来把 HTTP/WS 路由、入站音频重采样、全双工 `journal`、多阶段编排甚至视频软编全都塞进单核 Python `uvicorn/asyncio` 进程；重构后将前端升级为**直接编译组合上游 `vllm-rs` 的单端口 Rust 二进制（`panic = "abort"`）**，绝不另拆独立代理 `omni-gateway`，且把重型 C 视频软编彻底隔离到独立子进程。

| 前端子模块 | 原来的结构（现有代码与痛点） | 预期重构为的结构（目标实现） | 复用 vLLM / Omni 新建 |
|---|---|---|---|
| **HTTP / WS 协议接入** | `vllm_omni/entrypoints/openai/api_server.py`（172 KB）+ `serving_chat.py` / `serving_speech.py` / `serving_video.py` + `entrypoints/duplex/websocket.py`：单核 Python 事件循环同时扛 JSON（42.6%）+ WS（21.4%）+ `asyncio`（21.4%），~300 路撞墙 | 单端口纯 Rust **`vllm-omni-rs`**（`vllm-server` + `omni-api-routes`），同一端口承接标准文本/Chat 与多模态 `/v1/images/*`、`/v1/videos/*`、`/v1/realtime`；P0 过渡期仅由薄 `frontend_selection.py` 裁决启用 | **复用上游**：`vllm-cmd` / `vllm-server` / `vllm-chat` / `router_extension`（`#43774`）、Realtime WS（`#53452`）<br>**Omni 新建**：`omni-api-routes`（多模态路由） |
| **入站实时音频处理**（[4.2.1](#services-1)） | 分散在 `entrypoints/duplex/audio_encoding.py`、`engine/duplex/audio.py`、`entrypoints/openai/live/audio.py`：逐块建滤波器边界失真 2652 LSB；Python 3.13 移除 `audioop` 后纯 NumPy 再慢 22%；多线程受 GIL 倒退 30.5% | `rust-common/omni-audio-core` 单次融合 `Base64 → G.711/PCM16 → f32 → SIMD 多相 FIR`，跨块保留延迟线（误差 ≤ 1 LSB），跑在前端**独立有界 CPU 阻塞池**不占 Tokio I/O；P1 过渡期经薄 PyO3 给 Python 调用 | **Omni 新建**：`omni-audio-core`（无 Python 依赖）+ P1 过渡壳 `omni-audio-py` |
| **多阶段 DAG 编排与打断**（[4.2.2](#services-4)） | `engine/orchestrator.py` + `engine/duplex_orchestrator.py` + `engine/duplex/delivery.py`：`journal` 与事件经二次 JSON 序列化；打断与乱序旧块清理缺乏统一水位约束；部分大载荷中转回前端 | 前端内嵌纯 Rust **`omni-orchestrator`**（声明式 `StageGraph`）：**控制星型 + Stage 间大张量 P2P 直连**；单主进程独占 `journal` + 原子 `epoch`，配 `≤ 2` 块 in-flight 流控与下游 `min_valid_epoch` | **Omni 新建**：`omni-orchestrator`（上游无多阶段 DAG 编排与全双工 `journal`） |
| **集群路由协调**（[4.2.2](#services-4)） | `distributed/omni_coordinator/omni_coordinator.py` + `omni_coord_client_for_{hub,stage}.py`：前端 Python `fork` 派生，多前端部署易脑裂，且受前端重启拖累 | **`omni-coordinator`** 拆分为协调服务端（ZMQ PUB/SUB 广播版本化成员快照）+ 前端只读订阅端（无锁 `ArcSwap` 本地路由表）；单机可同进程，多前端独立部署防脑裂 | **Omni 新建**：`omni-coordinator`（替换现有 Python 协调进程） |

<a id="services-1"></a>

#### 4.2.1 音频实时处理核（`omni-audio-core`）：从“逐块重建”到“有状态整链融合”

- **原来怎么做（痛点）**：每路每秒入站 50 个 20 ms 音频块，旧实现逐块解码、反复分配临时 `bytes`/`ndarray` 并重新构造重采样滤波器，实测 1 秒 24 kHz 正弦波按 20 ms 分块重采样至 16 kHz 时边界失真高达 **2652 LSB**（按 `int16` 刻度 `1/32768`），且在 128 路下吃掉单核 54–55% CPU。
- **预期重构为（**[图 11](#fig-20)**）**：
  1. **显式有状态连续流**：提供 `AudioStreamResampler`（跨块保留延迟线，`reset()` 打断清状态、`flush_into()` 流结束补尾），实测误差降为 **0 LSB**（验收门禁 ≤ 1 LSB）；
  2. **调用方供缓冲的零分配融合接口**：单次调用融合 `Base64 → G.711/PCM16 → f32 → SIMD 多相 FIR`（`decode_base64_and_resample_into` / `decode_pcm_and_resample_into(..., out: &mut [f32]) -> Result<usize>`）。核心放 `rust-common/` 无 Python 依赖：P1 过渡期经 PyO3 供 Python 调用（单核直调或批处理 `≤ 4` 线程防回抢 GIL），P2 直接由前端独立阻塞池原生调用并消灭这层 FFI。

<a id="fig-20"></a>

**图 11　音频重采样的结构对比：旧逐块重建 vs 重构跨块保留历史**（实时流必须走右侧路径）

```mermaid
flowchart TB
    A["同一段连续 PCM 输入"] --> B["旧结构 · 分块独立重建"]
    A --> C["重构目标 · 跨块保留延迟线"]
    B --> D["每块重建并补尾 → 边界失真 2652 LSB"]
    C --> E["复用全局只读系数表与延迟线，仅流结束 flush → 误差 ≤ 1 LSB"]
    classDef aim fill:#d9f1eb,stroke:#167966,color:#103c35
    class C,E aim
```

<details>
<summary>展开查看：4 类输入采样率的多相滤波器参数与核内优化细则</summary>

按仓库现有公式（约分后取 `20 × max(up, down) + 1` 抽头，目标 16 kHz），滤波器系数表首次构造后全局 `Arc` 只读共享：

| 输入采样率 | 约分后 up / down | 总抽头数 | 实现要点 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 融合 `Base64 + G.711 (μ-law/A-law) + FIR`，单块 `4.32 μs`，误差 ≤ 1 LSB |
| 24 kHz | 2 / 3 | 61 | 全双工主链路（20 ms 块），单块 `6.19 μs`，支持显式 `flush_into()` |
| 44.1 kHz | 160 / 441 | 8821 | 大表全局只读共享，避免每会话重复分配与拷贝，单块 `9.03 μs` |
| 48 kHz | 1 / 3 | 61 | 整数 3:1 降采样专用 SIMD 快路径，零多余插零分支 |

输出样本数确定上界：`ceil(in_samples * up / down) + max_delay`。

</details>

<a id="services-3"></a><a id="orchestrator-design"></a><a id="coordinator-design"></a>
<a id="services-4"></a>

#### 4.2.2 多阶段编排、全双工打断与协调：从“二次序列化 + `fork`”到“单主原子临界区”

- **原来怎么做（痛点）**：`engine/duplex/delivery.py` 与 `entrypoints/duplex/serving.py` 在 Python 侧对事件与 `journal` 做多轮 JSON 编解码；未限制单连接未确认出站音频窗口，用户打断后内核 TCP 缓冲仍会吐出旧音频；`OmniCoordinator` 由前端 `fork` 派生，多前端部署下状态分裂。
- **预期重构为（**[图 12](#fig-21)**）**：
  1. **控制星型 + 数据 P2P 直连**：`omni-orchestrator` 按声明式 `StageGraph`（如 `Thinker → Talker → Code2Wav`、`DiT → VAE`）管控制指令、取消与超时；**Stage 间大张量经 SHM/RDMA 直传，绝不绕回前端**；
  2. **单主原子 `journal / epoch` + 3 条并发防坑约束**：回放日志与单调代次由前端同进程独占；① 下游 Stage 持久记 **`min_valid_epoch`** 丢弃迟到旧块；② 单连接未确认出站音频限流 **`≤ 2` 块（500 ms）** 防 TCP 缓冲积压残留旧音；③ 断线重连亲和回原实例，按令牌与租约代次重放 `journal`（重放中途来新打断则立即终止切新 `epoch`）；
  3. **去 `fork` 的无锁路由协调**：`omni-coordinator` 服务端用 ZMQ PUB/SUB 推版本化成员快照，前端订阅端用 `ArcSwap` 无锁读，多前端升级重启互不脑裂。

<a id="fig-21"></a>

**图 12　单主原子语义下的全双工语音请求、打断与回放路径**（`journal` 与 `invalidate` 始终在前端同一进程内完成）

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

---

<a id="services-5"></a>

### 4.3 后端重构：从“耦合调度与主机软编”到“Stage / Worker 分层 + 硬件分流”

**一句话对比**：后端最核心的原则是 **“把纯 CPU 调度账本沉进 Stage 的 Rust 核，把 538k 行模型和算法策略永久留在 Python，把视频编码按卡型交给 GPU 硬编或独立子进程”**——彻底解开原来 `OmniARScheduler` 侵入上游内部、Cache-DiT 与调度混写、以及 API 进程跑主机软编拖垮事件循环的死结（**[图 13](#fig-36)**）。

<a id="backend-ar"></a>
<a id="backend-diffusion"></a>
<a id="backend-worldkv"></a>
<a id="backend-connector"></a>

| 后端模块 | 所在进程 | 原来的结构（现有代码与痛点） | 预期重构为的结构（目标实现） | 复用 vLLM / 留 Python / Omni 新建 |
|---|---|---|---|---|
| **AR 调度与离散 KV** | Stage 进程 | `core/sched/omni_ar_scheduler.py`（8.4k 行）+ `omni_cfg_ar_scheduler.py` + `fast_allocate.py`：**靠子类覆写与 monkey-patch 侵入上游内部**，随上游 Rust 演进必然断裂 | 先清理 `fast_allocate` monkey-patch，通过薄适配层 **`omni-ar-adapter`** 经上游公开钩子组合调用（**绝不在 `vllm-omni-native.so` 中静态双链上游 Rust 核**，防双 `.so` ABI 冲突） | **复用上游**：`#66862`（AR Scheduler，5.2×）+ `#72882`（`vllm-kv-cache`，11.3–44.3×）<br>**Omni 新建**：薄钩子适配 `omni-ar-adapter` |
| **Diffusion 调度与缓存策略** | Stage 进程 | `diffusion/sched/step_scheduler.py` / `request_scheduler.py` 与 `diffusion/cache/`（`cachedit` / `teacache` / `magcache` / `seacache`）全在 Python 耦合，热会话槽与算法策略缠在一起 | **稳定通用核下沉 Rust**（`omni-diffusion-scheduler`：热会话槽、Tick/离线微批队列、CFG/SP 分片、96B 句柄透传）；**高频演进算法策略永久保留 Python 策略钩子**，不因接新论文反复改 Rust 重发 wheel | **Omni 新建**：`omni-diffusion-scheduler`（稳定通用核）<br>**永久保留 Python**：`diffusion/cache/*` 策略层 |
| **连续位姿记忆（WorldKV）** | Stage 进程 | `experimental/ar_diffusion/worldkv.py` + `diffusion/diffusion_kv/manager.py` 纯 Python 检索与淘汰；Stage 不持有 CUDA Context，物理槽释放与 Worker 计算流同步易踩脏 | 独立成核 **`omni-worldkv`**（先过长时会话 CPU Profile 门禁）：6-DoF 相机位姿近邻检索 + 滑动窗口淘汰 + Rewind；淘汰物理槽挂入延迟队列，等 Worker 完成后捎带单调 **`completed_step_watermark: u64`** 触发安全释放 | **Omni 新建**：`omni-worldkv`（沿用 `#72882` 纯核 + 差分 fuzzing 范式，与离散前缀缓存正交） |
| **模型前向与权重校验** | Worker 进程 | 538k 行 PyTorch 模型与 `Model Runner`；冷启动权重 SHA-256 串行校验耗时 | **538k 行模型层与算子永久保留 Python + CUDA**（与上游 `#61024` 一致）；权重校验仅改为 **P0 10 行 Python 线程池调 OpenSSL SHA-NI（`8.43 GB/s`）**，不强迁 Rust | **永久保留 Python + 原生设备生态**（仅 10 行小改） |
| **跨阶段连接控制面** | Worker 进程 | `diffusion/ipc.py` 与 `distributed/omni_connectors/connectors/`（`shm_connector.py`、`mooncake_*`、`nixl_connector.py`）多套协议并存，缺统一租约回收 | 统一到薄 Rust 写端 **`omni-stage-connector`**：同机复用 `omni-shm-protocol` 签发 96B 句柄；跨机走 **`RdmaTransferLease` + `AckRelease` + 心跳/超时自动回收**，大张量在 Stage 间 P2P 直传 | **调用原生**：Mooncake / NIXL / RDMA 传输引擎<br>**Omni 新建**：`omni-stage-connector` 统一租约控制面 |

<a id="fig-36"></a>

**图 13　重构后后端 Stage 控制进程与 Worker 执行进程的清晰物理分层**（单卡可共进程，多卡 TP/SP/CFG 必然分属独立子进程）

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

#### 4.3.1 实时视频编码重构：从“API 进程主机软编”到“按 GPU 硬件能力分流”

世界模型每块 12 帧 `480×832` 原始 RGB 占 `13.71 MiB`。由于 **A100 / H100 / H200 / B200 数据中心主力卡没有 NVENC 硬编引擎**（只有 L4 / L20 / L20X / L40S / RTX 具备），视频后处理与编码不能“一刀切”，重构对照如下：

| 场景 / 硬件环境 | 原来的结构（现状与瓶颈） | 预期重构为的结构（目标路线） | 核心收益 |
|---|---|---|---|
| **有 NVENC 硬编卡**<br>（L4 / L20 / L40S / RTX） | `lingbot_world/pipeline.py#_uint8_frames` 非连续 D2H（`6.97 ms`）→ 跨两跳传 13.71 MiB → API 进程内 `video_api_utils.py` + `media_utils.py` 调 PyAV `libx264` 软编（默认 `401.7 ms` / `ultrafast` `45.6 ms`） | Worker 在 **GPU 显存内直接完成 RGB→NV12 + NVENC 硬编**，跨进程只传百 KB 级 H.264 NAL 压缩码流，前端纯 Rust 轻量封装 fMP4（上线前核查并发 NVENC 会话配额） | 一举消灭 `13.71 MiB` D2H、大 SHM 搬运与主机 CPU 软编 |
| **无 NVENC 主力卡**<br>（A100 / H100 / H200 / B200） | 同上：13.71 MiB RGB 全量拷进主机并在 API 进程里做 `libswscale` 色彩转换 + `libx264` 软编，CPU 抖动直接拖垮所有在线连接 | ① Worker 先在 **GPU 侧做 `RGB24 → YUV420p`**；② 经 96B SHM 句柄交由**独立软编子进程池**（多线程 `libx264 slice-threads`）输出 H.264 NAL；③ UDS 回传前端封装 fMP4 并 `release()` 退槽 | GPU 转 YUV420p 立砍 **50% 带宽**（`13.71 → 6.86 MiB`）并消灭 CPU `libswscale`；独立子进程彻底隔离软编 segfault，保护 `abort` 前端 |
| **离线浮点帧视频**<br>（Wan / Flux） | Worker 传 `float32` 帧到 CPU（854 MiB）后再在主机做量化与后处理 | 统一在 Worker 的 **GPU 侧直接量化为 `uint8`**，经按需 SHM + 8 线程 `torch.copy_` 透传 | 砍掉 **75% PCIe 流量**（`854 → 214 MiB`）与主机内存峰值，无需 CPU Rust 重写 |

---

<a id="transport"></a>

### 4.4 进程间共享内存与序列化重构：从“4 次拷贝双轨 SHM”到“1 次写入 + 96B 句柄透传”

**拿一块 13.71 MiB 视频块看清“原来怎么传” vs “重构后怎么传”**：

- **原来的结构（4 次拷贝 + 两套 SHM，纯传输实测 `35.63 ms`）**：
  1. **Worker**：`pipeline.py#_uint8_frames` 非连续 `.cpu().numpy()` 后在 CPU 循环做 3 通道交织（`6.97 ms`）→ `diffusion_worker.py` 调 `ipc.py#pack_diffusion_output_shm` **每块现建一个临时 `/dev/shm` 段并拷贝**（`14.59 ms`）；
  2. **Stage**：`multiproc_executor.py` 强制 `unpack_diffusion_output_shm` 把 13.71 MiB 拷回内存并删掉 SHM → `stage_diffusion_proc.py` 调 `serialization.py#_encode_ndarray` 执行 **`arr.tobytes()` 整块塞进 ZMQ**（`14.12 ms`）；
  3. **API 与跨 Stage**：`stage_diffusion_client.py` 反序列化整块字节送编码器，`_SharedMemoryLease` 靠不可控的 Python `__del__` 回收；同时跨 Stage 另维护一套锁文件拷贝的 `shm_connector.py`（双轨不统一）。

- **预期重构为的结构（1 次写入 + 96B 透传句柄，P0 B2 `2.81 ms` / 离线 400 MiB `73.9 ms`）**：
  1. **Worker 写 1 次**：GPU 补 `.contiguous()`（无 NVENC 卡进一步转 `YUV420p`），一次写入共享内存（≤32 MiB 实时小块走**预分配固定环槽**，>32 MiB 离线大块走**按需 SHM + 8 线程 `torch.copy_`**），ZMQ 只发 **96 字节句柄**；
  2. **Stage 纯透传不拆包**：`multiproc_executor.py` 识别透传标记直接**跳过 `unpack`**，原样经 ZMQ 转发这 96 字节（耗时 `0.024 ms`，零像素拷贝）；小数组内联路径去 `arr.tobytes()` 改零拷贝 `memoryview`；
  3. **消费端零拷贝只读 + 显式归还**：消费端（P0 Python `StageDiffusionClient` → 终态纯 Rust 前端 / 独立软编池）验签后 `mmap` 为**只读零拷贝视图**，编码结束在 `finally` 里借 `_QueuedChunk.on_consumed` 显式调 `release()` 归还槽位；后期将 `shm_connector.py` 与 `ipc.py` 收口到同一套协议（**[图 14](#fig-15)**）。

<a id="transport-1"></a>

#### 4.4.1 现有代码改造清单与「复用上游 vLLM vs Omni 新建」对照

<a id="fig-15"></a>

**图 14　重构后跨两跳句柄透传与双向共享内存（Egress 路径示意）**（Stage 进程纯透传 96B 提货单，零像素拷贝；单通道复用 ZMQ，零 `eventfd`，SHM 名严格 ≤ 30B 兼容 macOS）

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

**1）现有 `vllm-omni` 代码具体改造映射（按数据流顺序，P0 纯 Python 即可先拿 12.7× 收益）**：

| 现有源码位置 | 原来怎么做的（痛点） | 预期怎么改 | 落地阶段 |
|---|---|---|---|
| `diffusion/models/lingbot_world/pipeline.py`（`_uint8_frames`） | 非连续张量直接 `.cpu().numpy()`，再在 CPU 手写 3 通道交织循环（`6.97 ms`） | GPU 侧补 `.contiguous()`（无 NVENC 卡可进一步 GPU 转 `YUV420p`），删除 CPU 交织循环 | P0 |
| `diffusion/ipc.py`（`_SharedMemoryLease`、`pack/unpack_diffusion_output_shm`）+ `diffusion_worker.py` | 每块临时 `SharedMemory(create=True)` 拷贝；`_SharedMemoryLease` 靠 `__del__` 回收 | 小块复用固定环槽、大块走按需 SHM + 8 线程 `torch.copy_`；句柄增加透传/签名元信息；以显式 `release()` 取代 `__del__` | P0 → P1/P2 |
| `diffusion/executor/multiproc_executor.py` + `stage_diffusion_proc.py` + `omni_connectors/utils/serialization.py` | `multiproc_executor` 强制 `unpack`；`_encode_ndarray` 调 `arr.tobytes()` 整块塞 ZMQ（`14.12 ms`） | `multiproc_executor` 识别透传句柄跳过 `unpack` 原样转发；`serialization.py` 新增句柄标记，内联小数组改 `memoryview(arr)` | P0 |
| `diffusion/stage_diffusion_client.py` + `video_api_utils.py` + `diffusion/utils/media_utils.py` | 接收 ZMQ 整块字节反序列化；`FragmentedMP4Muxer` 默认软编 `401.7 ms` | 零拷贝只读 `mmap` 视图（`writeable=False`）；将 `lease.release` 接入已预留的 `_QueuedChunk.on_consumed` 并在编码 `finally` 归还槽位；默认软编切低延迟或转硬编/软编池 | P0 → P1/P2 |
| `omni_connectors/connectors/shm_connector.py` + `mooncake_*` / `nixl_connector.py` | 与 `ipc.py` 维护两套 SHM，锁文件 + `_write_bytes` 整块拷贝；跨机缺统一租约回收 | 统一收口到 `omni-shm-protocol`（同机）与 `omni-stage-connector`（跨机显式 RDMA 租约） | P2/P3 |

**2）上游 `vllm` 直接复用 vs `vllm-omni` 必须新建边界（基于上游主分支源码实查）**：

| 传输能力 | 能否直接复用上游 `vllm`？ | 实查依据与架构落点 |
|---|---|---|
| **Ingress（前端写用户图/视频 → 后端读）** | **直接复用** | 上游 Rust [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) + `vllm-mm-cache` 与 Python `shm_object_storage.py` 已覆盖完整 Ingress 路径，不重造轮子 |
| **P0 Python 侧环形缓冲与大张量优化模式** | **直接复用 / 遵循** | 上游 Python `vllm/distributed/device_communicators/shm_object_storage.py` 已实现双向读写 + HMAC + `reader_count`；同时沿用 `#72064`（8T `torch.copy_`）、`#73430`（按需 SHM 溢出）、`#68400`（控容量） |
| **Egress Rust 读端（Worker 写生成帧 → 前端读）** | **必须新建（或向上游 PR 补齐）** | **实查上游源码缺口**：上游 Rust `vllm-shm-object-storage` 目前**仅实现 Rust 写端**（`create / allocate_buf / put`），**没有 Rust 读端**与 PyO3 写端绑定。Omni 抽入 `rust-common/omni-shm-protocol` 补齐双向单源实现，彻底消除写端与读端布局漂移 |
| **两跳无解包句柄透传 + 严格线协议校验** | **必须新建** | 上游仅前端↔引擎一跳且经 `MsgpackSerde` 打包对象；Omni 在 `rust-common/omni-wire-schema` 新建定长 96B `ShmTensorHandle`（保 `shape/dtype/bfloat16` 原始视图）+ 字段数强校验（防 `#68343`） |
| **位图非阻塞回收 / TTL 代次轮换 / 孤儿清扫** | **必须新建** | 上游环形缓冲为严格 FIFO（单慢读者卡全环）；Omni 多路流式并发需 `64B SlotHeader` 位图回收、硬 TTL 代次轮换与按需 SHM sweeper |
| **同机 SHM + 跨机 RDMA 多阶段编排** | **必须新建** | 上游无多 Stage 异构数据流转；由 `omni-stage-connector` 统一同机 96B 句柄与跨机 `RdmaTransferLease` + `AckRelease` |

<a id="transport-3"></a>
<a id="transport-2"></a>

#### 4.4.2 防泄漏、防卡死与容量治理（对比原 `__del__` 与静态大槽风险）

原来每块建临时段靠 `__del__` 释放，既慢又容易在异常退出后留下孤儿 `/dev/shm`；如果简单改成按最大 600 MB 视频预留固定槽位，4 通道 × 8 槽就会把 `/dev/shm` 撑爆到 **19.2 GB**（**[图 16](#fig-18)**，上游 `#68400` 同类教训）。重构后用 **4 条兜底机制** 根治泄漏、卡死与爆内存（**[图 15](#fig-16)**）：

1. **显式 `release()` 取代 `__del__`**：消费端在 `finally` 中显式归还槽位；若下游库需要长期持有数据，在边界拷一份私有副本后立即 `release()`。
2. **位图回收 + 满池平滑降级**：按 `slot_id` 位图分配空闲槽（消除上游 FIFO 单槽卡死整条环的问题）；池满或超大离线载荷（100–600 MiB）自动切**按需一次性 SHM**，不拖垮健康会话。
3. **硬 TTL 代次轮换（自愈单协程泄漏）**：即使读者进程活着但某个异步任务漏调了 `release()`，槽位卡死超过硬 TTL（如 30 s）后，写者新建 **`generation + 1`** 新段切换，旧段排空后安全 `munmap`/`unlink`（严禁对活跃映射 `ftruncate` 防 `SIGBUS`）。
4. **按需 SHM 孤儿清理 + 容量分离预算**：按需段命名 `omni_<pid>_<seq>`，读者 `shm_open` 后立即 `unlink`，后台低频 sweeper 清理崩溃残留；实时流固定小环形区与离线超大按需段分离预算。

<a id="fig-16"></a>

**图 15　重构后共享内存槽位生命周期与代次自愈状态机**（慢消费自动溢出回退，漏释放超 TTL 自动轮换新代次）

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

<a id="fig-18"></a>

**图 16　固定大槽方案对 `/dev/shm` 容量的敏感度警示**（4 通道 × 每槽 600 MB；超大离线视频必须走按需段）

```mermaid
xychart-beta
    title "若按最大载荷预留固定槽位的内存膨胀"
    x-axis ["1 槽", "2 槽", "4 槽", "8 槽"]
    y-axis "十进制 GB" 0 --> 21
    bar [2.4, 4.8, 9.6, 19.2]
```

<a id="transport-4"></a>

#### 4.4.3 线协议与跨语言防漂移（`rust-common/omni-wire-schema`）

原来 Python 侧用动态 `dict` + Msgpack 裸传字段，一旦双端增删字段极易像上游 [`#68343`](https://github.com/vllm-project/vllm/issues/68343) 一样静默丢字段。重构后所有跨语言控制帧与句柄统一由 `rust-common/omni-wire-schema` 单源定义，守住三条底线：
- **严格字段校验**：帧头携带魔数、协议版本、字段数与 Schema 指纹；遇到未知或缺失关键字段立刻 fail-fast 报错，CI 跑双向黄金字节回归。
- **句柄防伪防越界**：96B 句柄附带全字段覆盖的截断 **HMAC-SHA256-128**（32B 密钥经启动握手 fd 分发，绝不走环境变量），读端强校验维数乘法不溢出、偏移不越界且与槽头 `monotonic_id` 一致。
- **元数据修补零拷贝**：末阶段仅更新标量元数据时只改小控制帧，原样透传大张量句柄。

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
| 写者超时、设备 DMA 状态未知 | 保留源 Tensor、目标映射与设备事件，不签发句柄（未确认设备停止访问前禁止复用或取消映射） | 清理失败则隔离该段，待 Worker 安全重启 |
| 读者取消、崩溃或存活进程单协程漏 `release()` | 新块自动回退按需 SHM / 内联；超硬 TTL 后触发**代次轮换（`generation + 1`）** | 不覆写旧段、不阻塞健康会话；旧段排空后 `munmap`/`unlink` |
| 按需 SHM 打开窗口期对端崩溃 | 读者 `shm_open` 后立即 `unlink`；sweeper 按 `omni_<pid>_<seq>` 存活与 TTL 清理孤儿 | 长期运行无 `/dev/shm` 孤儿残留 |
| 陈旧句柄、重复确认或跨代误读 | 校验全字段 HMAC-128、`generation` 与 `monotonic_id`，拒绝无效句柄 | 旧确认不得影响新代次数据 |

</details>

<a id="release"></a>

## 5. 构建、打包与多平台 CI/CD 落地策略

<a id="release-1"></a>

### 5.1 双轨独立制品、工具链与 ABI 边界

现有[构建配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1)使用 setuptools，支持 Python 3.11–3.14。[安装脚本](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43)按设备选择依赖。保留主包为纯 Python `py3-none-any.whl`，双轨 Rust 制品严格物理分离：

<a id="fig-24"></a>

**图 17　双轨构建产物与启动期一次性选择**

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

| 制品 / 层级 | 独立 Workspace 与构建配置 | 发布形态与兼容约束 |
|---|---|---|
| 共享纯库层 `rust-common/` | 无独立发布制品，零 `libpython`，不绑定 panic 策略或全局 allocator | 承载 `omni-wire-schema`、`omni-shm-protocol`（双向 SHM）与 `omni-audio-core`，被轨道 A / 轨道 B **单向路径引用**，CI 校验共享依赖版本一致，消除双向纠缠 |
| 纯 Python 主包 | `setuptools`（`py3-none-any.whl`） | 承载 `Python Worker & Model Runner`、538k 行模型层、`Executor`、`omni-ar-adapter`（上游公开钩子层）、P0 权重并行校验与薄启动器 `frontend_selection.py`；不装 Rust 工具链时可完整运行 P0 Python 回退路径 |
| 轨道 B · `vllm-omni-native` | `rust-native/`，`maturin`，**`panic = "unwind"`**，不替换宿主 allocator | 按 P1→P2→P3 渐进收录 `omni-audio-py`、`omni-worldkv`、`omni-diffusion-scheduler`（通用核）与 `omni-stage-connector`（Worker Egress 写端）；**严禁静态双链上游 `rust_core`/`vllm-kv-cache` 防双 `.so` ABI 冲突**；Linux x86_64 / aarch64 评估 `abi3-py311`，**明确注明 `abi3` wheel 不兼容 Python 3.13t / 3.14t free-threaded（no-GIL）构建**，no-GIL 环境走独立 wheel 或回退 Python |
| 轨道 A · `vllm-omni-rs` | `rust-frontend/`，**`panic = "abort"`**，对齐上游 [`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）与上游 MSRV（如 Rust 1.95+） | 锁定上游 `vllm` 版本 tag 与 `Cargo.lock`（CI 每日漂移探测）；P1 基于已合入 `#43774` 跑通单阶段多模态与离线薄路由原型；P2 待 `#74422/#74449` 定稿装配完整单端口二进制（音频 SIMD 隔离在独立阻塞池、**不链接 C 视频软编**），验证单端口监听、`--dry-run`、信号与退出 |

纯 CPU 伴生包只管理主机缓冲区和纯算法，绝不链接 CUDA/ROCm/NPU 运行时；首期打包原型必须实测缓冲区输入、显式释放与 `unwind` 异常转译。

<a id="release-2"></a>

### 5.2 启动期一次性裁决与防漂移门禁（对齐上游 `#72401` 与 `#68343`）

采用对齐上游 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 的粗粒度启动期裁决模型（不维护 `3 × 2^7` 细粒度组合开关，不做运行中按请求动态降级）：

| 开关 | 启动期行为（全进程组一次性裁决） | 运行中行为 |
|---|---|---|
| `VLLM_OMNI_NATIVE=0`（默认起步） | 轨道 B 进程内扩展全部走 Python 路径 | 打印单行决策日志记录后端及原因 |
| `VLLM_OMNI_NATIVE=auto` | 启动期一次性校验版本、ABI（含 free-threaded 检查）与 Schema 指纹，将裁决结果 `0` 或 `1` 写死给所有子进程 | **不做运行中静默回退**，确保多副本/多 Worker 行为严格一致 |
| `VLLM_OMNI_NATIVE=1` | 强制启用；缺失伴生包或探针失败直接**拒绝启动（fail-closed）** | 防止 CI 或压测静默落回 Python 掩盖故障 |
| `VLLM_USE_RUST_FRONTEND={0,auto,1}` | 沿用上游 `#72401` / `#72769` 机制，通过 `--dry-run` 与插件规则在启动期裁决轨道 A 前端 | 单进程生命周期内不中途切换前端 |

<a id="fig-25"></a>

**图 18　实例级灰度与安全回滚**（启动期锁定后端，异常时按实例摘流回滚而非请求中途切协议）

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

**Schema 防漂移硬门禁**　所有跨越 Python 与 Rust 的协议结构体，CI 强制执行双向黄金字节测试与**字段数严格相等校验**（未知/缺失字段立即报错），杜绝上游 `#68343` 式的静默丢字段缺陷。

<a id="delivery"></a>

## 6. 分阶段演进路线图与验收标准

<a id="delivery-1"></a>

### 6.1 四阶段演进路线图（上游里程碑门控 + 双轨验收）

**当前进度**　已完成源码核对、上游双轨边界核查（[图 5](#fig-30)）与全场景实测（[1.4 节](#paths)）。由于 P2/P3 涉及多项上游开放 PR/RFC（`#74449/#53452/#66862/#72882`），演进采用**「上游里程碑 + 实测门槛」事件门控（Gate-driven）**而非强绑固定日历周数，同时列出研发工作量参考：

<a id="fig-26"></a>

**图 19　从 P0 纯 Python / GPU 止损到图 6 终极双轨 Rust 架构的门控四阶段演进**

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

| 阶段 | 启动门控与参考工作量 | 建议参与角色 | 核心交付与退出门禁 |
|---|---|---|---|
| **阶段 0（P0）· 纯 Python/GPU 止损与补测基线** | 立即启动（约 2–3 周工作量） | 性能、音视频、运行时 | 落地 GPU `.contiguous()`、去 `tobytes()`、**B2 普通跨两跳 SHM 透传（默认 `12.7×`，可选 B3 锁页）**、显式释放与 `ultrafast` 编码预设、音频连续流缓存、`journal` 去重 + `orjson`/`uvloop` 补测（对照 8 卡 GPU 并发上限）、轻量 `spawn` 协调器、10 行线程池 SHA-256（`8.43 GB/s`，默认长期保留）与 `bisect` 池；补齐 **`WorldKV` 长时会话 CPU Profile**，清理 `OmniARScheduler` 的 `fast_allocate` monkey-patch，落地 `#72769` `auto` 三入口回归门禁 |
| **阶段 1（P1）· `rust-common` 与双轨并行起跑 + NVENC 评估** | P0 退出门禁通过（约 3–4 周工作量） | 音视频、前端、运行时、CI | ① **`rust-common/` + 轨道 B 主线**：建立 `rust-common/` 与 `rust-native/`（`unwind`），交付 **`omni-audio-core + -py`**（单核直调 / 批处理 `≤4T`，误差 ≤ 1 LSB `int16` 刻度），打通 `maturin`、`abi3`/free-threaded 回退；② **轨道 A 前移**：建立 `rust-frontend/`（`abort`，锁定上游版本 tag）与 **`omni-wire-schema`（96B 定长句柄）**，基于已合入 `#43774` 跑通 **`vllm-omni-rs` 先导原型**承接标准多模态单阶段 Chat 与离线薄路由；③ **视频硬编验证**：完成 **Worker GPU 侧直连 NVENC 压缩码流方案** PoC（对比 B2+`ultrafast` 端到端延迟与会话配额） |
| **阶段 2（P2）· 上游里程碑门控合流（全双工 / AR·KV / WorldKV）** | **上游门控**：`#74449/#53452` 与 `#66862/#72882` 定稿 + 性能补测达标（研发约 4–6 周） | 前端、调度、KV、多模态 | ① **轨道 A 合流（若上游延期则以 P1 原型 + Python 全双工兜底）**：在 `vllm-omni-rs` 合入全双工 WS、`omni-media-pipeline`（独立阻塞池链接 `omni-audio-core` + 轻量 fMP4 封装，**不含 C 软编**）与 `omni-orchestrator`；② **轨道 B 扩展**：经上游公开钩子适配 `#66862` / `#72882`（**不双链 `.so`**）；`omni-worldkv` 在 P0 Profile 过门槛后交付（含 CUDA Event 延迟回收与差分 fuzzing 验收）；③ 视 P1 PoC 结果落地 **GPU 侧 NVENC 推流**（无硬编卡回退独立软编池） |
| **阶段 3（P3）· 一致性门禁收口** | **一致性门禁**：证明跨语言维护净减负且保护指标零回退（研发约 4–6 周） | 调度、分布式、发布 | 将 **`omni-diffusion-scheduler`**（通用队列/热槽/CFG·SP/96B 透传；Cache-DiT 策略保留 Python 钩子）、**`omni-stage-connector`**（Worker 侧 Egress `omni-shm-protocol` 写端 + 跨机 RDMA 租约生命周期）及 **`omni-coordinator`**（多前端独立协调服务 + 嵌入式只读订阅端）收口入双轨 Rust；冷启动权重校验默认维持 P0 Python 线程池；完成全套 CI 双向门禁与实例级灰度回滚演练 |

每一阶段均按对应门禁（性能门禁或一致性门禁）、双向 Schema 黄金测试与确定性种子差分 fuzzing 验收退出；前一阶段收益未固化或上游前置未合入前不强行铺开后续重型重写。

<a id="delivery-2"></a>

### 6.2 性能实验与业务指标

| 业务场景 | 首轮配置 | 主要业务指标 | 必须一起报告 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，在可复现提交上实测 C16 / C32 / C64 与单机 8 卡最大会话数 | 首段音频时间、掉音、停顿、**打断后残留音频**、帧间隔 P99、稳定输出会话数 | 扣 `journal` 二次 JSON + `orjson` 后核秒/音频秒、队列深度、GIL 等待、GPU Busy、Fbank 开关 |
| 世界模型 | LingBot Stepwise 单请求，固定分辨率、轨迹、种子、解码器与块数 | 客户端首块、稳态相邻块间隔 P50/P95/P99、动作到首个受影响画面的时间 | 剔除预热块数、B2 vs B3 对比、**PyAV `ultrafast` vs GPU NVENC 对比**、画质（PSNR/SSIM）、SHM 回退与代次轮换率 |
| 多实例实时服务 | 多前端副本 + 多独立后端，固定后端数与总设备数 | 每实例及合计有效帧率、尾延迟、公平性与中断恢复 | 分开标记“多前端共享协调服务”和“单实例多请求”；验证前端滚动升级零路由脑裂 |
| 离线 Diffusion | Wan2.2 完整视频与 Flux2 图像分别测试，指定输出格式及进程拓扑 | 端到端完成时间、单位时间成功请求、峰值内存与 `/dev/shm` | 去噪、VAE、854 MiB float32 vs 214 MiB uint8 同口径 D2H、跨跳透传与编码重叠 |
| 控制面与冷启动 | P0 轻量 `spawn` 协调器、`WorldKV` Profile 与线程池 SHA-256 → P3 连接面/协调器 | 启动到就绪、注册到可路由、故障到摘除、校验吞吐 | 广播触发方式、文件缓存状态（冷/热）、`WorldKV` 长时帧数 CPU 占比 |

<a id="fig-27"></a>

**图 20　世界模型端到端测量点**（控制事件与下一块可能错位，需要记录真正应用的块号）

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

- 让客户端在同一时钟上计算 `t7 − t0`。跨主机用各段本地单调时钟记录时长，未校时不得直接相减。设备计算使用设备事件，避免为每段人为增加全局同步。
- **所有稳态统计必须剔除预热块并输出 P50 / P95 / P99 / Max**。将首块、稳态、尾部 flush 分开；不把控制包或空片段当作可播放画面。
- 主机内存报告进程 RSS、可得 PSS、唯一 `/dev/shm` 占用、溢出回退次数、代次轮换次数、峰值锁页量及显存，不直接相加多进程 RSS。

<a id="delivery-3"></a>

### 6.3 开发与验收检查表

| 检查 | 通过条件 |
|---|---|
| 正确性 | 同语义输出按黄金样本对拍。状态机类 Rust 候选须像上游 `#66862` / `#72882` 一样通过确定性种子**差分 fuzzing**。音频误差 ≤ 1 LSB（`int16` 刻度 `1/32768`，含块间相位连续性），视频帧序与画质达标 |
| 协议与防漂移 | 96B `ShmTensorHandle` 精确自然对齐且全字段覆盖 HMAC-SHA256-128（密钥经握手 fd 分发）；Python/Rust 双向黄金字节与**字段数严格相等校验**通过（防 `#68343`）；非法或截断帧 fail-fast |
| 生命周期与故障隔离 | 模拟对端崩溃、存活进程单协程漏 `release()`、慢消费者与环形区满：显式 `release()` 后引用归零；槽位 TTL + 代次轮换（`generation+1`）自愈无永久退化；按需 SHM 经 sweeper 无 `/dev/shm` 孤儿残留；跨机 RDMA 租约超时自动回收；无死锁、无 `SIGBUS` |
| 并发、隔离与 GPU 同步 | `rust-common/` 纯核通过单测与 loom/Miri（轨道 A/B 单向依赖零环）；`unwind` 拦截测试确保 panic 不杀宿主 Worker；前端音频 SIMD 跑在独立阻塞池不阻塞 Tokio I/O，**无 C 视频软编链接进 `abort` 前端**；`omni-worldkv` 过 CUDA Event 异步回收压测；状态模块通过 24 小时长稳 |
| 双轨准入门禁 | **性能驱动模块**（音频、全双工、WorldKV）：剔除预热后 `B → C` 达到预设最小有效收益，否则保留 `B`；**一致性驱动模块**（P3 通用调度/连接面/协调器）：证明消除跨语言胶水净减负且尾延迟、内存、模型迭代敏捷度零回退 |
| 发布与上游兼容 | 纯 Python 主包独立安装、无双 `.so` 静态链接冲突、严格模式 fail-closed、free-threaded 回退、上游 `#72769` `auto` 回归与实例级回滚演练全部通过 |

<a id="risks"></a>

## 7. 工程风险与缓解矩阵

| 风险 | 实现约束 | 失败验证 |
|---|---|---|
| 单 Workspace 混用 `abort` / `unwind` 或双向路径纠缠 | 抽离纯库层 `rust-common/`，物理拆分 `rust-native/`（`unwind`）与 `rust-frontend/`（`abort`）单向引用 | 注入 Rust panic 验证宿主 Worker 转异常不崩；CI 校验无反向路径依赖与锁文件分裂 |
| 轨道 B 与上游 `vllm` 双 `.so` 静态链接冲突 / 上游 PR 延期 | `omni-ar-adapter` 经上游公开钩子组合接入（不双链 `rust_core`）；`rust-frontend/` 锁定上游 tag + 每日漂移探测；P2 采上游门控，延期时 P1 原型 + Python 全双工平稳兜底 | 在标准 `pip install vllm` + `vllm-omni-native` 共存环境验证零符号冲突；模拟上游关闭 `#74449` 验证降级路径完整可用 |
| `vllm-omni-rs`（`abort`）全合一爆炸半径与多前端协调脑裂 | 音频 SIMD 跑独立阻塞池；**严禁重型 C 软编链接进 `abort` 前端**（走 Worker GPU NVENC 或独立软编池）；多前端副本部署独立轻量 `omni-coordinator-server` + 前端嵌入式只读订阅端 | 注入畸形视频流验证不击穿全双工会话；滚动重启部分前端实例验证集群路由零脑裂 |
| 跨进程 `mmap` UB / `Stalled` 永久泄漏 / 孤儿 SHM | 显式 `release()` + 位图回收 + 硬 TTL 代次轮换（`generation+1`）+ 按需 SHM sweeper + 密钥握手 fd 分发；macOS 严守 30B 名与单次 `ftruncate` | 模拟存活进程单协程漏 `release()`、慢消费者阻塞、打开前 `SIGKILL` 验证池自愈且 `/dev/shm` 零残留 |
| `WorldKV` Host 侧淘汰踩脏在途 GPU kernel | Rewind / 淘汰槽位进入 `free_after_event` 延迟队列，确认 CUDA Stream 事件完成后才归还空闲表 | 高频交互 Rewind + 异步 CUDA Stream 压测验证输出零数值损坏 |
| Python/Rust 双 Schema 静默漂移（上游 `#68343`）与 Egress 协议分裂 | `rust-common/omni-wire-schema` 与 `omni-shm-protocol` 单源定义，双向黄金字节与字段数严格校验 | 故意增删字段或篡改 96B 句柄 `offset` 确认 CI 与运行期立即报错 |
| 碎片化 FFI（`#40459`）、8T 短调回抢 GIL 与算法迭代僵化 | 整层状态机下沉；`omni-audio-py` 单核直调 / 批处理 `≤4T`；Cache-DiT / TeaCache 保留 Python 策略钩子 | 核查 4T/8T 吞吐与新增 Cache 算法无需重编 Rust wheel |
| 上游 `#72769` 默认 `auto` 误切与 ABI / no-GIL 不兼容 | 验证 `vllm-omni` 插件触发 `auto` 回退；`abi3-py311` 对 Python 3.13t/3.14t 自动回退 | 升级上游必跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口与 no-GIL 回归 |

追踪使用 `request_id / session_id / chunk_index / stage_id / replica_id` 关联事件。高基数 ID 只进入受控追踪或日志，不作为 Prometheus 标签。不记录原始音视频、密钥和恢复令牌。

<a id="upstream"></a>

## 8. 与上游 vLLM 双轨 Rust 的升级兼容、双栈治理与回退门禁

上游 PR 收益与复用模块映射分别以 [1.3.1–1.3.2](#benefits) 和 [2.1–2.2](#upstream-model) 为唯一信源；本章聚焦**跨仓升级兼容、过渡期双栈治理与回退门禁**：

- **入口适配与跨仓依赖锁定**：所有对 `vllm.entrypoints.*` 的调用收敛在适配层，跟进上游 [`#52131`](https://github.com/vllm-project/vllm/pull/52131) 及 [`#47454`](https://github.com/vllm-project/vllm/pull/47454) / [`#65546`](https://github.com/vllm-project/vllm/pull/65546) 的 `EndpointPlugin` 演化；`rust-frontend/` 通过固定上游 `vllm` 版本 tag / `Cargo.lock` 隔离主干高频重构，并配合夜间 CI 编译探测提前暴露上游内部 crate 签名变更。
- **过渡期双栈维护治理（P1→P3 Python 与 Rust 并存防双写漂移）**：
  1. **单一真相收口**：模型定义、后处理与高频演进算法策略（Cache-DiT / TeaCache）始终唯一留在 Python `Model Runner` 与策略钩子中，避免新模型接入时同步修改两套控制面；
  2. **协议先行、特性分级**：跨阶段新增字段一律先合入 `rust-common/omni-wire-schema` 生成双向黄金测试；P1–P2 期间未合流至 `vllm-omni-rs` 的实验性路由只在 Python 侧单点迭代，达到稳定契约后再按批次迁移，严禁长期对同一路由双写维护。
- **`#72769` 默认 `auto` 回归门禁**：上游已于 2026-12-15 合入 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 将 `VLLM_USE_RUST_FRONTEND` 默认切为 `auto`（追踪见 [`#68784`](https://github.com/vllm-project/vllm/issues/68784)）。按 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 规则，检测到 `general_plugins` / `endpoint_plugins` 时 `auto` 自动回退 Python 前端。每次升级上游须必跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口回归，防止静默切进尚不支持 Omni 路由的前端。

<a id="fig-14"></a>

**图 21　上游 `auto` 默认化与单端口扩展回退策略**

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

**分层升级验证顺序**：普通 `vllm serve` → Omni Python 插件回退 → `rust-common` 双向 Schema / SHM 测试 → 轨道 B 伴生包（`omni-audio-py` / 上游 `#66862`·`#72882` 公开钩子适配 / `omni-worldkv` / `omni-diffusion-scheduler`）→ 轨道 A 单端口二进制 `vllm-omni-rs`。

<a id="evidence"></a>

## 附录　复核索引与证据限制

Omni 源码核对基于 `vllm-omni@1729151118ce95b3afc69bbd3cee8d4f0759d5b9`；上游 vLLM 核对基于 `vllm-project/vllm@main`（2026-12-17，含 Q4 2026 Roadmap `#61024` 与 MRV2 CPU 优化 `#63439`）。以下链接固定在核对版本，供评审与复现使用。

| 主题 | 入口与参考 |
|---|---|
| 并发限制、KV 容量和交替会话 | [拒绝多序列配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_engine_routing.py#L216) · [两份 KV 容量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_kv_cache.py#L518) · [LingBot 像素布局](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L348-L378) · [多卡 DP 并发](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539) |
| 视频服务、显式释放与第二跳 | [实时接口](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/api_server.py#L2110) · [显式消费释放](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) · [`arr.tobytes()` 拷贝点](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) · [压测参数限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/benchmarks/test_realtime_video_serve.py#L250) |
| 全双工原子打断与音频 | [运行时设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/fullduplex.md) · [`event_guard` 原子校验](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) · [`invalidate` 失效语义](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) · [音频流式测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai_api/test_audio_format.py#L151) |
| 控制面 P0 证据与终态迁移对象 | [协调器 spawn TODO](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68) · [串行权重 SHA-256](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877-L909) · [153 行内存池](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45) · [Diffusion 调度器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214) · [WorldKV 传输](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_worldkv_transfers.py) |
| 上游 vLLM Rust 主干与关键 PR/RFC | [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) · [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) · [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) · [`#61024`](https://github.com/vllm-project/vllm/issues/61024) · [`#63439`](https://github.com/vllm-project/vllm/issues/63439) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769) · [`#74422`](https://github.com/vllm-project/vllm/pull/74422) · [`#74449`](https://github.com/vllm-project/vllm/issues/74449) · [`#53452`](https://github.com/vllm-project/vllm/issues/53452) · [`#73214`](https://github.com/vllm-project/vllm/pull/73214) · [`#72875`](https://github.com/vllm-project/vllm/issues/72875) · [`#66862`](https://github.com/vllm-project/vllm/pull/66862) · [`#68343`](https://github.com/vllm-project/vllm/issues/68343) · [`#68400`](https://github.com/vllm-project/vllm/pull/68400) · [`#72064`](https://github.com/vllm-project/vllm/pull/72064) · [`#73430`](https://github.com/vllm-project/vllm/pull/73430) |

**下一次评审关注四个闭环验证点。** ① P0 合入 `journal` 去重 + `orjson`/`uvloop` 及 B2 透传 + `ultrafast` 后，全双工单核真实上限（对照 8 卡 GPU 最大会话数）与 `WorldKV` 长时 CPU Profile 分别落在什么区间？② P1 完成 **Worker GPU 侧直连 NVENC 硬编** PoC 后，压缩码流直传相对 B2 + 独立软编池的端到端收益与并发会话配额如何？③ P2 对接上游 `#74449 / #66862 / #72882` 时，公开钩子组合（零双 `.so` 冲突）、96B 句柄双向 Schema 校验、SHM 代次轮换与 `WorldKV` CUDA Event 延迟回收是否全部零回归？④ P3 按一致性门禁推进通用 `omni-diffusion-scheduler`（算法 Cache 留钩子）、`omni-stage-connector` 与多副本 `omni-coordinator` 时，是否验证了维护净减负与滚动升级零脑裂？每项结论均须附可复现配置、剔除预热的 P50/P95/P99 数据与差分对拍日志。
