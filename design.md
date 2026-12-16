# vLLM-Omni 双轨 Rust 架构重构设计文档

**架构设计稿 · 2026-12-16（v4 · 对齐主仓双轨终态架构与三类场景实测）**　｜　Omni 基准 `1729151118`　｜　对齐上游 vLLM 主干（含 `#72769` / `#74449` / `#66862` / `#72875` / `vllm-shm-object-storage`）

模型完成一次推理，用户还要等多久才能听到下一段音频、看到下一组画面？这段等待取决于 CPU 处理、进程间传输、调度控制面与客户端消费速度。本设计以 **[图 5（上游 vLLM 双轨架构）](#fig-30)** 与 **[图 6（vLLM-Omni 终极目标架构）](#overall)** 为核心蓝图，系统划定 Python、Rust 与设备原生库的长期边界，并给出基于实测 ROI 的分阶段演进路线。

**总体方案（终态一致 + 分阶段演进）**　为与上游 vLLM 终态保持架构一致性并彻底消除多阶段流水线（AR + Diffusion）的 Python 控制面割裂与 GIL 尾延迟，**终极目标架构收敛为“除 `Python Worker & Model Runner`（538k 行多模态模型 + 设备原生库）与薄启动插件入口外，其余控制面与数据面全 Rust 物理双轨”**：① **轨道 A（`rust-frontend/`，`panic = "abort"`）** 直接编译组合上游 `vllm-cmd/server/chat/text/llm/client/shm/mm-cache`，并在同一单端口二进制内叠加 Omni 新增的多模态路由、媒体流管线、`Multi-Stage DAG` 编排、全双工单主状态机与集群协调器（不另起独立代理 `omni-gateway`）；② **轨道 B（`rust-native/`，`panic = "unwind"`）** 在后端统一接管控制内核——AR 侧直接复用上游 `#66862`（`rust_core` 调度）与 `#72882`（`vllm-kv-cache`）去继承适配，Omni 新增 `omni-diffusion-scheduler`、`omni-worldkv`、`omni-stage-connector` 与 `omni-audio`，通过薄 PyO3 / 句柄驱动底部 `Python Worker & Model Runner`。工程落地坚持实证排序：**P0 先用纯 Python / GPU 止损基线立拿 58× / 17.7× / 8.4 GB/s 即时收益 → P1 双轨并行（轨道 B 落地已过门槛的 `omni-audio`，轨道 A 前移建起 `vllm-omni-rs` 单端口先导原型与 `omni-wire-schema` 率先吃单阶段/离线薄路由红利）→ P2 合流全双工与多阶段编排（`#74422/#74449/#53452`）及后端 AR 调度/KV（`#66862/#72882`）与 `omni-worldkv` → P3 终态收口统一 Diffusion 调度、跨阶段连接控制面与协调器**。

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
| **实时世界模型 · 视频两跳** | 真卡两跳（13.71 MiB）：现状 A `35.63 ms` → 纯 Python/GPU 透传 `B2` **`2.81 ms`（12.7×）**，锁页直写 `B3` **`0.61 ms`（58.1×）**；PyAV `libx264` 占 `45.6–401.7 ms` | **P0** 先拿 58×；**P2/P3** 复用扩展 `vllm-shm-object-storage` + 新增 `omni-diffusion-scheduler` / `omni-worldkv` |
| **全双工语音 · 音频与并发** | PyO3+SIMD 连续流整链融合相对优化 Python 提速 **`6.3–13.8×`**（4T GIL 压测 **`32.3×`**）；单核上限 `A(~45)` → `B(~145)` → `C_audio(~300)` 路（C128 CPU `85.0% → 42.7%`） | **P0** 音频缓存 + `journal` 去重；**P1** 首个 Rust 模块 `omni-audio-core`；**P2** 并入 `omni-media-pipeline` |
| **离线 Diffusion 与冷启动** | ① 400 MiB 两跳按需 SHM + 8T `copy_`：**`1305.1 → 73.9 ms`（17.7×，5.68 GB/s）**；② 81×720p 浮点帧 PyO3 SIMD 相对 4T NumPy 仅 **`1.50×`**（优先 GPU 前移量化砍 75% PCIe）；③ 权重并行 SHA-256：**`6.07–8.43 GB/s`（5.7–8.3×）** | **P0** 纯 Python/GPU 拿走 17.7× 与 8.43 GB/s；**P3** 并入 `omni-stage-connector + omni-host-runtime`（底层仍调 OpenSSL / RDMA） |
| **前端入口与多阶段编排** | 削掉音频后单核在 `C=320` 撞墙新瓶颈：**JSON 42.6% + WS 21.4% + `asyncio` 21.4%**；标准多模态单阶段与离线薄路由可直接复用上游 `vllm-server` / `vllm-mm-cache` | **P0** 轻量 `spawn` 与 `#72769` `auto` 门禁；**P1 前移** `vllm-omni-rs` 先导原型（单阶段/离线薄路由）；**P2→P3** 合流全双工与 DAG 编排（绝不另起独立 `omni-gateway`） |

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

> **附带定位的新 P0 热点**：[`DuplexEventJournal.record()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L120) 每帧对含 64 kB Base64 的完整 dict 调一次 `json_byte_len()`（相邻 [`delivery.py#L136`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L136) 已跳过 `delta` 直接计长），导致二次 JSON 序列化；P0 改 10 行即可立砍该部分 JSON 税。

**3. 音频融合核公平对拍与多线程 GIL 压测**　固定单核启用 AVX-512/AVX2/FMA，剔除 50 块预热统计 500 个 20 ms 稳态块（[`audio_bench.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.py) · [`audio_bench.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio_bench.json)）。注：若误用 `ctypes` 标量调用、未开 SIMD，单块会比优化 NumPy 慢 4–28%；改为 **PyO3 零拷贝 + SIMD 整链融合**后结果如下：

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
| **8T** | 12,248（~245 路） | 0.69× | 248,499（9 μs 短调回抢 GIL） | 2.18× | **20.29×** |

**场景拍板**：P0 音频连续流缓存 + `journal` 去重先将单核扩至 `~145` 路；P1 双轨并行推进——轨道 B 交付 `omni-audio-core + -py` 拿走 `6.3–13.8×`（4T `32.3×`）并将单核翻倍至 `~300` 路，轨道 A 同步拉起 `vllm-omni-rs` 先导原型与 `omni-wire-schema`；P2 待上游 `#74422 / #74449 / #53452` 定稿后直接合流全双工与 `omni-orchestrator`，彻底消除 `JSON + WS + asyncio`（85%）天花板并保持同进程单主原子打断。

<a id="shm-results"></a>

#### 1.4.2 实时世界模型：两跳拷贝点、真卡实测与编码瓶颈

**1. 源码拷贝点与评测边界**　以 LingBot `/v1/realtime/video`（独立 Diffusion Stage + 多进程 Worker）为例，源码路径存在两处高成本冗余拷贝：

| 路段 | 源码现状 | 改造动作 |
|---|---|---|
| 设备侧布局与 D2H | [`_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378) 在 GPU `.permute(1,2,3,0)` 后**未调 `.contiguous()`** 即 `.cpu().numpy()`，导致 CPU 逐通道交织拷贝 14 MiB | **P0 GPU 修复**：GPU 侧补 `.contiguous()`，直接消灭一次完整 14 MiB CPU 读写拷贝 |
| 第一跳 Worker → Stage | [`payload.video`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2417) 经 [`_ndarray_to_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) 动态建段（1 MiB 阈值，[`enable_registered_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/data.py#L965) 默认关闭），[接收时复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)后释放 | 必须与第二跳合并改造；且复用环形池不能再靠 [`_SharedMemoryLease.__del__`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)，须改显式 `release()` |
| 第二跳 Stage → API | [StageDiffusionProc](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L484) 经 [`_encode_ndarray`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) 调 `arr.tobytes()` 整块过 ZMQ 至 [StageDiffusionClient](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) | **P0 首要改造**：去除 `arr.tobytes()`，改为 **Stage 原样透传 64B SHM 句柄直达编码端** |
| 编码与显式释放 | [流式编码器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057)已具备 [`on_consumed`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) / [`release_streaming_output`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625) | 编码结束显式 `release()` 归还槽位（详见 [4.1.2](#transport-2)）；跨 Stage 的 [`SharedMemoryConnector`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/connectors/shm_connector.py#L300) 终态统一对齐上游 `vllm-shm-object-storage` |

> **评测边界提示**：[LingBot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml#L15) / [ABot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/abot_world_stepwise.yaml#L16) 单副本 Stepwise 配置 [`max_num_seqs=1`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L263)（可保留 2 份会话状态交替隔离，单副本按单路实时出块验收；[`realtime-video CLI`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/cli/benchmark/cli_args.py#L688) 亦限并发 1）；多卡 DP（[`multiproc_executor.py#L539`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539)）、不同解码器（如完整 Wan vs TAEW2.2）与 [`WorldKV`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L670) 需单列评测，传输层按写者分区支持 MPSC。

**2. 真卡三进程两跳实测与 PyAV 编码对照**　在单机真卡同 NUMA 三独立进程实测中，构造真实 LingBot 解码块 `(1, 3, 12, 480, 832)` BF16 → `(12, 480, 832, 3)` `uint8`（`13.71 MiB`），走完真实 POSIX SHM 与 ZMQ `ipc://` 并逐块校验 CRC32，剔除 10 块预热统计 50 块稳态（[`video_twohop.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.py) · [`video_twohop.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.json)）：

| 路径（50 稳态块，CRC 100% 通过） | GPU 布局 + D2H（P50） | 第一跳 Worker→Stage | 第二跳 Stage→API | **总就绪 P50 / P99** | 相对 A 提速 |
|---|---:|---:|---:|---:|---:|
| **A · 现状**（无 `.contiguous()` + 动态 SHM + `tobytes()` ZMQ） | 6.97 ms | 14.59 ms | 14.12 ms | **35.63 / 41.17 ms** | 1.0× |
| **B1 · 仅补 GPU `.contiguous()` + `memoryview`** | **1.31 ms**（-81.2%） | 15.14 ms | 12.66 ms | **29.39 / 33.46 ms** | 1.21× |
| **B2 · P0 完整透传**（GPU `.contiguous()` + 固定 SHM + Stage 仅透传句柄） | **1.18 ms** | **1.60 ms** | **0.024 ms** | **2.81 / 2.91 ms** | **12.7×** |
| **B3 · P0 锁页直写透传**（GPU `.contiguous()` + 预注册 pinned SHM 直写 + 透传） | **0.56 ms** | **0.029 ms** | **0.025 ms** | **0.61 / 0.76 ms** | **58.1×** |

<a id="fig-35"></a>

**图 4　实时世界模型两跳与离线大载荷跨进程流水线回放**（上区为现状三段拷贝空泡 35.63ms 与默认 libx264 阻塞，中轴为改造总线，下区为锁页直写透传 0.61ms 与下一块 GPU 推理满重叠；独立高清 SVG 渲染）

```mermaid
flowchart TB
    subgraph BeforeV["Before · 现状两跳拷贝与软编阻塞"]
        V1["GPU 非连续 CPU 交织 7.0ms"] --> V2["第一跳动态 SHM 14.6ms"] --> V3["Stage 解包 + tobytes ZMQ 14.1ms（总 35.6ms）"] --> V4["默认 libx264 401.7ms 击穿 250ms 节拍"]
    end
    subgraph AfterV["After · P0 透传满重叠 + 终态 SHM 统一"]
        W1["GPU .contiguous() + Pinned DMA 0.56ms"] --> W2["Stage 零解包透传 64B 句柄 0.05ms（总 0.61ms · 58×）"] --> W3["API 借用视图 + ultrafast 45.6ms 与下块 GPU 满重叠 + release()"]
    end
    BeforeV -->|"P0 跨跳透传（离线 400MiB 17.7× · SHA-256 8.4GB/s）"| AfterV
```

**单跳复测与 API 侧 PyAV `FragmentedMP4Muxer` 编码耗时对照**：

| 测量项（同 `13.71 MiB` 块，剔除 10 块预热） | P50 | P95 | P99 | 关键结论 |
|---|---:|---:|---:|---|
| 单跳纯 Python SHM（动态复制 / 固定复制 / 固定借用，50 块） | 14.32 / 2.40 / **1.01 ms** | 17.29 / 3.63 / 1.03 ms | 18.25 / 4.41 / **1.04 ms** | 单跳借用提速 `14.1×`，必须配合跨跳透传 |
| PyAV `FragmentedMP4Muxer`（默认 `crf=18`，30 块） | **401.69 ms** | 412.18 ms | **415.56 ms** | 单核默认软编直接击穿 250 ms 块预算 |
| PyAV `FragmentedMP4Muxer`（`ultrafast + zerolatency`，30 块） | **45.57 ms** | 46.11 ms | **46.91 ms** | 最快软编仍为 B2/B3 传输的 **16–75×** |

**场景拍板**：P0 用纯 Python + GPU 跨两跳句柄透传即可将两跳总就绪从 `35.63 ms` 压至 **`0.61–2.81 ms`（12.7–58.1×）**，主机侧真瓶颈随即转为 `libx264` 预设调优与硬件编码（NVENC）；P2/P3 终态将跨跳透传协议统一收口至上游 `vllm-shm-object-storage` 扩展，并由轨道 B `omni-diffusion-scheduler` 与 `omni-worldkv` 统一承接调度与长时位姿记忆。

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

| 实现方案（2 预热 + 8 稳态） | P50 | P99 | 相对现状 4T | 架构判断 |
|---|---:|---:|---:|---|
| `A_1t` / `A_4t` · 现状 NumPy（1T / 4T `_PlanarFrameConverter`） | 458.38 / **116.39 ms** | 511.72 / 120.89 ms | 0.25× / 1.00× | NumPy ufunc 释放 GIL，4T 已线性提速 `3.94×` |
| `B_GPU` · **前移至 `Model Runner` GPU 量化 + `213.6 MiB` uint8 D2H** | **155.37 ms** | 163.40 ms | —（含 214 MiB D2H） | **最优解：同时砍掉 75%（640.7 MiB）PCIe 流量与主机内存峰值** |
| `C_1t` / `C_4t` · Rust 零拷贝 PyO3 SIMD（1T / 4T） | 295.54 / **77.78 ms** | 300.13 / 83.91 ms | 0.39× / **1.50×（仅省 38.6 ms）** | 在 10 s+ 离线作业中占比 `<0.4%`，优先 GPU 量化、不单立 CPU 重写 |

- **实测 3C · 冷启动大权重 SHA-256 并行校验（10 行 `ThreadPoolExecutor` + `hashlib.sha256`，底层 OpenSSL SHA-NI 释放 GIL）**：

| 数据集 | 1 线程（现状串行） | 2 线程 | 4 线程 | 6 / 8 线程 | 线性扩展比 |
|---|---:|---:|---:|---:|---:|
| **6.37 GiB LingBot 6 分片（热缓存）** | 6.405 s（1.07 GB/s） | 3.070 s（2.23 GB/s） | 2.004 s（3.41 GB/s） | **1.127 s（6.07 GB/s，6T）** | **5.68×** |
| **4.0 GiB 本地 `/dev/shm` 8 分片** | 4.206 s（1.02 GB/s） | 2.007 s（2.14 GB/s） | 1.003 s（4.28 GB/s） | **0.510 s（8.43 GB/s，8T）** | **8.25×** |

**场景拍板**：P0 在纯 Python / GPU 侧先拿走全部即时收益——400 MiB 按需 SHM 透传 + 8T `copy_`（**17.7×**）、浮点帧前移至 `Model Runner` GPU 侧量化（砍 75% PCIe）、10 行线程池 SHA-256（**8.43 GB/s**）；P3 终态由轨道 B `omni-stage-connector + omni-host-runtime` 统一承接跨阶段连接控制面与并行权重元数据校验调度（底层继续绑定 OpenSSL / 厂商 RDMA，绝不重复造密码学和设备驱动轮子）。

<a id="principles"></a>

### 1.5 设计原则与非目标

参照上游 [`vllm/rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#66862`](https://github.com/vllm-project/vllm/pull/66862) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 的工程铁律，围绕 **[图 5](#fig-30)** 与 **[图 6](#overall)** 收敛为六条硬约束：

1. **终态对齐主仓、落地按实测 ROI 排序**　终极目标是除 `Python Worker & Model Runner`（及薄启动器）外控制面全 Rust，与主仓保持统一范式；但实施严格按 **`P0（纯 Python/GPU 即时止损）→ P1（过关热点）→ P2（对齐上游前后端 Rust）→ P3（终态一致性收口）`** 分步推进，绝不跳过 P0 盲目大改。
2. **单主所有权、零镜像可变状态**　同一份可变状态机只由单一语言、单一进程拥有。禁止把 `journal` 重放日志与 `delivery.invalidate` 打断判定拆到两个进程；轨道 B 的调度器、KV 与连接内核整层接管状态，Rust 内核绝不长期持有 `PyObject` 引用。
3. **显式确定性释放，不靠 GC 托管有限池**　复用型共享内存槽位必须通过显式释放回调（`on_consumed` / `release()`）或 `with` 上下文归还，不得依赖 CPython `__del__` 回收；溢出或满池自动回退按需 SHM / 内联。
4. **最大程度复用上游 Rust，不重复造轮子**　前端底座、SHM 环形存储、多模态缓存、AR 调度内核（`#66862`）与离散 `vllm-kv-cache`（`#72882`）全部对齐复用上游，绝不自研分叉；通过 `#74422` / `#74449` 单端口编译进 `vllm-omni-rs`，绝不另起独立网络代理 `omni-gateway`。
5. **双轨物理隔离、启动期一次裁决**　轨道 A 单端口前端与编排二进制（`rust-frontend/`，`panic = "abort"`）与轨道 B 后端控制内核伴生包（`rust-native/`，`panic = "unwind"`）分属独立 Cargo Workspace。后端模式效仿 `#72401` 仅在启动期一次性探针裁决并锁定，强制模式 fail-closed，不做运行中静默降级。
6. **清晰坚守永久非目标**　**`Python Worker & Model Runner`（538k 行多模态模型定义与设备张量组装）及成熟原生设备库（PyTorch、CUDA Graph、Triton/FlashInfer、厂商 RDMA/NCCL、OpenSSL、PyAV/NVENC）永久不向 Rust 重写**；不维护 `3 × 2^7` 细粒度组合开关，不承诺跨 Worker 迁移模型现场。

<a id="architecture"></a>

## 2. 总体目标架构（vLLM 主仓与 vLLM-Omni 的 Python / Rust 边界全景）

<a id="upstream-model"></a>

### 2.1 上游 vLLM 的双轨 Rust 架构与基础设施现状

截至 **2026-12-16**，上游 `vllm-project/vllm` 已形成物理隔离的双轨体系：**前端轨**（`rust/` 独立子进程、`panic = "abort"`、零 PyO3，[`#72769`](https://github.com/vllm-project/vllm/pull/72769) 已默认启用 `auto`）与**内核轨**（进程内纯核 + 薄 PyO3、`panic = "unwind"`、单主零镜像状态，[`#66862`](https://github.com/vllm-project/vllm/pull/66862) / [`#72882`](https://github.com/vllm-project/vllm/pull/72882) 推进中），最终形态同样指向**除 `Python Worker & Model Runner` 外控制面全 Rust**（官方实测收益见 [1.3.1–1.3.2](#benefits)）。

<a id="fig-30"></a>

**图 5　上游 vLLM 双轨 Rust 架构：除 Worker / Model Runner 外趋向全 Rust**（与图 6 严格 1:1 对称：左列 = 轨道 A Rust 前端子进程，右列上方 = 轨道 B Rust EngineCore / Scheduler / KV 内核，右列下方 = 永久保留 Python 的 Worker / Model Runner 与原生设备库；绿色实线 = 已合入 `vllm@main` 的 Rust，橙色虚线 = 进行中的 Rust PR / RFC，蓝色 = 保持 Python / GPU）

```mermaid
flowchart TB
    L["Python 薄启动与裁决 · auto + --dry-run (#72401/#72769)"] -.-> R["vllm-cmd / vllm-server (已合入 Rust, panic=abort)"]
    EXT["下游单端口扩展入口 (#74422/#74449, 计划合入 Rust)"] -.-> R
    R --> C["vllm-chat · llm-multimodal + #73214 Provider"]
    C --> T["vllm-text → vllm-llm + #53454 流式会话"]
    T --> Z["vllm-engine-core-client · ZMQ / Msgpack"]
    C -.-> M["vllm-shm-object-storage + vllm-mm-cache (已合入可复用)"]
    Z <-->|ZMQ 控制帧 + SHM 句柄| K["轨道 B · rust_core (#66862) + vllm-kv-cache (#72882) (进行中 Rust, unwind)"]
    K -->|薄 PyO3 / 指令 + 句柄| E["Python Worker & Model Runner (永久留 Python)"]
    M <-.->|单写多读 POSIX SHM| E
    E --> D["原生设备库 · PyTorch / CUDA Graph / Triton / FlashInfer / NCCL·NIXL"]
    classDef rs fill:#e3f6ef,stroke:#168773,color:#0d4b40
    classDef wip fill:#fff4e0,stroke:#d97706,stroke-dasharray:5 3,color:#854607
    classDef py fill:#e8f3fe,stroke:#2563eb,color:#15436e
    classDef hw fill:#eef2f6,stroke:#64748b,color:#334155
    class R,C,T,Z,M rs
    class EXT,K wip
    class L,E py
    class D hw
```

**图 5 三类模块与状态说明（核自 `vllm-project/vllm@main`，2026-12-16）**：

| 颜色分类 | 模块与 PR / RFC | 职责与对 vLLM-Omni 的复用/协同策略 |
|---|---|---|
| **已合入的 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（含 [`#43774`](https://github.com/vllm-project/vllm/pull/43774) `router_extension`）→ `vllm-chat`（`llm-multimodal`）→ `vllm-text` / `vllm-llm` → `vllm-engine-core-client`；以及 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) | 轨道 A 独立子进程（`panic = "abort"`、零 PyO3），遵循 [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) 严格单向分层。Omni 直接复用其网络/会话/SHM/多模态缓存底座，并在 ZMQ/Msgpack 边界强制字段校验防 [`#68343`](https://github.com/vllm-project/vllm/issues/68343)（详见 [4.1.4](#transport-4)） |
| **计划合入 / 进行中的 Rust（橙 · 虚线）** | 轨道 A 扩展：[`#74422`](https://github.com/vllm-project/vllm/pull/74422)（`run_with_frontend_extension`）、[`#74449`](https://github.com/vllm-project/vllm/issues/74449)（单端口单二进制 RFC）、[`#73214`](https://github.com/vllm-project/vllm/pull/73214)（`MultimodalProcessorProvider`）、[`#53452`](https://github.com/vllm-project/vllm/issues/53452)（WS `/v1/realtime`）、[`#53454`](https://github.com/vllm-project/vllm/pull/53454)（可恢复流式会话）、[`#69115`](https://github.com/vllm-project/vllm/issues/69115)（STT）；轨道 B 内核：[`#66862`](https://github.com/vllm-project/vllm/pull/66862)（`rust_core` EngineCore & Scheduler）、[`#72875`](https://github.com/vllm-project/vllm/issues/72875)/[`#72882`](https://github.com/vllm-project/vllm/pull/72882)（`vllm-kv-cache` + `-py`） | 轨道 A 接口待定稿后由 `vllm-omni-rs` 直接编译组合（不另起独立代理 `omni-gateway`）；轨道 B 确立了 `panic = "unwind"`、“纯核 + 薄 PyO3”、零镜像状态与差分 fuzzing 范式（取代 `#40459` 碎片 FFI），Omni 复用其 AR Scheduler / KV 底座并沿用同一范式建设 Diffusion 调度与 `WorldKV` |
| **保持为 Python / GPU（蓝 / 灰）** | 薄启动裁决层 `frontend_selection.py`（[`#72769`](https://github.com/vllm-project/vllm/pull/72769) / [`#72401`](https://github.com/vllm-project/vllm/pull/72401) / [`#72400`](https://github.com/vllm-project/vllm/pull/72400)）、**`Python Worker & Model Runner`**；以及过渡期 Python SHM 优化 PR（[`#68400`](https://github.com/vllm-project/vllm/pull/68400)、[`#72064`](https://github.com/vllm-project/vllm/pull/72064)、[`#73430`](https://github.com/vllm-project/vllm/pull/73430)） | 上游终态下 `Worker & Model Runner` 与设备算子永久留在 Python / GPU；SHM 实战教训详见 [4.1.3](#transport-3) |

vLLM-Omni 与上游最核心的架构差异在于**后端是 Multi-Stage DAG（Thinker → Talker → Code2Wav，AR/DiT → VAE）加上跨阶段大媒体载荷流水线**，因此前端直接编译复用上游，把新增研发集中在多阶段编排、媒体流管线、Diffusion 调度与连续位姿 `WorldKV` 上。

<a id="architecture-1"></a>

### 2.2 vLLM-Omni 终极目标架构（除 Worker / Model Runner 外全 Rust，与主仓对齐）

与上游 **[图 5](#fig-30)** 保持 1:1 架构一致：**除底部的 `Python Worker & Model Runner`（538k 行多模态模型 + 成熟原生设备库）与薄启动器外，前端接入、多阶段编排、集群协调、AR / Diffusion 双调度器、KV / WorldKV 及跨阶段连接控制面全部统一为 Rust 双轨体系**（按 `P0 → P1 → P2 → P3` 分阶段收敛，详见 [3.1](#decision-4) 与 [6.1](#delivery-1)）。

<a id="overall"></a>

<a id="fig-12"></a>

**图 6　vLLM-Omni 终极目标架构：除 Worker / Model Runner 外全 Rust（与图 5 上游 vLLM 1:1 前后端同构对照）**（严格按物理进程切分、零重复模块：绿实线 = 复用上游已合入 Rust，绿虚线 = 复用上游进行中 Rust，橙实线 = vLLM-Omni 新增 Rust 模块，蓝实线 = 保持 Python / GPU 的薄启动与 Worker / Model Runner）

```mermaid
flowchart TB
    U["[对齐上游] Python 薄启动器 · frontend_selection / 插件注册 (保持 Python)"]
    A0["[Omni 新增] vllm-omni-rs 单端口编译装配 · 组合上游 #74449 (Rust, abort)"]
    U --> V1
    A0 -.->|编译组合| V1
    subgraph FE["轨道 A · 全 Rust 前端与多阶段编排进程 (panic=abort · 零 Python)"]
        V1["[复用] vllm-cmd / vllm-server (已合入 Rust)"]
        O1["[Omni 新增] omni-api-routes · TTS/图像/视频/全双工 WS (Rust)"]
        V2["[复用] vllm-chat / llm-multimodal (已合入 Rust)"]
        O2["[Omni 新增] omni-media-pipeline · SIMD 音频 + fMP4/PCM (Rust)"]
        V3["[复用] vllm-text → vllm-llm (已合入 Rust)"]
        O3["[Omni 新增] omni-orchestrator + coordinator · Multi-Stage DAG / 原子打断 / 协调 (Rust)"]
        V4["[复用] vllm-engine-core-client · ZMQ/Msgpack (已合入 Rust)"]
        O4["[Omni 新增] omni-wire-schema · 强 Schema 校验防 #68343 (Rust)"]
        M1["[复用+扩展] vllm-shm-object-storage · 跨两跳句柄透传 + 大载荷溢出 (已合入 Rust)"]
        M2["[复用] vllm-mm-cache · 多模态主机缓存 (已合入 Rust)"]
        V1 --> V2 --> V3 --> V4
        O1 --> O2 --> O3 --> O4
    end
    subgraph BE["后端多阶段执行域（轨道 B 全 Rust 控制内核 + Python Worker / Model Runner）"]
        S1["[复用上游] Rust AR Scheduler · 对齐 #66862 rust_core (进行中 Rust)"]
        S2["[Omni 新增] omni-diffusion-scheduler · Stepwise/Tick/离线/CFG·SP/透传句柄 (Rust)"]
        K1["[复用上游] vllm-kv-cache · 对齐 #72882 离散前缀缓存 (进行中 Rust)"]
        K2["[Omni 新增] omni-worldkv · 连续位姿检索/Rewind 回滚 (Rust)"]
        C1["[Omni 新增] omni-stage-connector + omni-host-runtime · SHM/RDMA 路由 + 权重校验调度 (Rust)"]
        W["Python Worker & Model Runner · 538k 行多模态模型 / GPU .contiguous() / Pinned DMA (永久留 Python)"]
        D["设备与成熟原生库 · PyTorch / CUDA Graph / Triton / 厂商 RDMA / OpenSSL / PyAV·NVENC"]
        S1 --> W
        S2 --> W
        K1 --> W
        K2 --> W
        C1 --> W
        W --> D
    end
    V4 <-->|ZMQ 控制 + 64B 句柄| S1
    O4 <-->|ZMQ 控制 + 64B 句柄| S2
    M1 <-.->|跨跳 SHM 零拷贝| W
    classDef rs fill:#e3f6ef,stroke:#168773,color:#0d4b40
    classDef rswip fill:#ecfaf5,stroke:#168773,stroke-dasharray:5 3,color:#0d4b40
    classDef omni fill:#fff4e0,stroke:#d97706,color:#854607
    classDef py fill:#e8f3fe,stroke:#2563eb,color:#15436e
    classDef hw fill:#eef2f6,stroke:#64748b,color:#334155
    class V1,V2,V3,V4,M1,M2 rs
    class S1,K1 rswip
    class A0,O1,O2,O3,O4,S2,K2,C1 omni
    class U,W py
    class D hw
```

**图 6 终极目标架构模块归属对照（相比主仓 vLLM：哪些直接复用，哪些 Omni 新增，哪些保留 Python）**：

| 归属分类 | 层级与具体模块 | 与主仓关系 / 演进阶段 | 核心职责与架构边界 |
|---|---|---|---|
| **复用上游已合入 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（`#43774`）、`vllm-chat`（`llm-multimodal`）、`vllm-text → vllm-llm`、`vllm-engine-core-client`、`vllm-shm-object-storage`、`vllm-mm-cache` | 直接编译依赖 `vllm@main`（零重复造轮子） | 承接单端口 HTTP/gRPC、标准文本/多模态 Chat、分词与会话管理、ZMQ/Msgpack 通信、跨进程单写多读环形 SHM 与主机多模态缓存；Omni 在 `vllm-shm-object-storage` 语义上扩展跨两跳句柄透传与按需大载荷溢出 |
| **复用上游进行中 Rust（绿 · 虚线）** | `#74422` / `#74449`（单端口编译扩展）、`#53452` / `#69115`（Realtime WS & Audio）、`#73214`（MM Provider）、`#66862`（`rust_core` AR Scheduler）、`#72882`（`vllm-kv-cache` 离散前缀缓存） | 持续跟踪对齐，**绝不自研分叉**（P2 对接） | 复用上游单端口生命周期与实时语音入口；**AR 调度器（原 `OmniARScheduler`）与离散 `PrefixCache` 不自研 Rust**，待 `#72882` / `#66862` 定稿后去继承化适配并清理 `fast_allocate` monkey-patch，通过扩展点注入 Omni 多模态字段 |
| **Omni 新增 Rust · 前端编排（橙 · 轨道 A）** | `vllm-omni-rs`（单端口装配）、`omni-api-routes`（TTS/图/视频/全双工 WS）、`omni-media-pipeline`（SIMD 融合音频 + fMP4/PCM）、`omni-orchestrator + coordinator`（Multi-Stage DAG / 全双工原子打断 / 集群协调）、`omni-wire-schema`（强 Schema 门禁） | 主仓无对应能力，Omni 专属新增（P1 先行音频核与 `vllm-omni-rs` 先导原型，P2→P3 合流全双工与编排） | 解决主仓单阶段纯文本前端无法覆盖的 Omni 特有诉求：多模态专属协议路由、实测 `6.3–13.8×` 连续流音频核、Thinker→Talker→Code2Wav / DiT→VAE 跨阶段 DAG 编排、单主 `journal` 与 `delivery.invalidate` 原子打断、集群 Stage 路由协调及防 `#68343` 字段漂移强校验 |
| **Omni 新增 Rust · 后端控制内核（橙 · 轨道 B）** | `omni-diffusion-scheduler`（Diffusion 统一 Rust 调度器）、`omni-worldkv`（连续位姿记忆）、`omni-stage-connector + omni-host-runtime`（跨阶段连接路由 / 内存池 / 权重校验调度） | 主仓无对应能力，Omni 专属新增（P2 `WorldKV` → P3 调度与连接面终态统一） | 与 AR Scheduler 保持统一 Rust EngineCore 范式：`omni-diffusion-scheduler` 接管 Stepwise / Tick / 离线批队列、CFG & 序列并行协调、热会话槽位隔离、步级缓存调度与 64B SHM 句柄零拷贝透传；`omni-worldkv` 承接连续相机位姿检索与 Rewind 回滚；`omni-stage-connector` 统一管理 SHM / RDMA / Mooncake 路由与内存池控制面 |
| **永久保留 Python / GPU（蓝 / 灰）** | `frontend_selection.py`（薄启动与插件入口）、**`Python Worker & Model Runner`（538,562 行多模态模型层）**、设备与成熟原生库（PyTorch / CUDA Graph / Triton / FlashInfer / 厂商 RDMA·NCCL / OpenSSL / PyAV·NVENC） | 永久边界，不向 Rust 迁移 | 58.4% 代码量的模型定义高度依赖 PyTorch 动态图与快速模型迭代；`Model Runner` 负责张量组装、GPU `.contiguous()`、Pinned DMA 与设备事件流；算子、RDMA 传输内核、SHA-256 汇编与硬件视频编解码全部复用成熟生态 |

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

### 2.3 物理隔离的双 Workspace 目录规划（终态模块版图 + 分阶段创建顺序）

因为 Cargo 的 `[profile.*]`（`panic = "abort"` / `"unwind"`、`lto`）及全局 allocator 在单个 Workspace 内全局生效，不能混放 PyO3 `cdylib` 与独立前端二进制。终极目标架构按物理隔离拆分为**两个独立 Workspace**，所有 crate 按“纯核心 + 薄绑定”与“单向分层”组织，并按 `[P1] → [P2] → [P3 终态]` 顺序渐进落地（不预先铺空壳）：

```text
# 轨道 A：全 Rust 前端与多阶段编排（独立 Workspace，与上游一致 panic = "abort"，零 PyO3）
rust-frontend/
├── Cargo.toml                         直接依赖上游 vllm-cmd / vllm-server / vllm-chat / vllm-text /
│                                      vllm-llm / vllm-engine-core-client / vllm-shm-object-storage / vllm-mm-cache
└── crates/
    ├── omni-wire-schema/              [P1 前移] 跨语言共享控制帧、64B 句柄与 Schema 黄金校验（防 #68343）
    ├── omni-api-routes/               [P1 离线/单阶段薄路由 → P2 全双工 WS] 多模态协议路由（对齐 #43774 / #53452）
    ├── omni-media-pipeline/           [P2 直接复用 P1 omni-audio-core] SIMD 音频热核 + fMP4/PCM 流封装适配
    ├── omni-orchestrator/             [P2/P3] Multi-Stage DAG 编排 + 单主全双工状态机（journal/原子打断）
    ├── omni-coordinator/              [P3 终态] 集群 Stage 副本发现、健康检查与多阶段路由协调
    └── vllm-omni-rs/                  [P1 先导原型 (#43774) → P2 完整装配 (#74422/#74449)] 单端口统一二进制（零代理跳）

# 轨道 B：后端全 Rust 控制内核与进程内热点（独立 Workspace，强制 panic = "unwind"，沿用宿主 allocator）
rust-native/
├── Cargo.toml                         [profile.release] panic = "unwind"；对齐上游 rust_core / vllm-kv-cache
├── pyproject.toml                     maturin 构建 vllm-omni-native（纯 CPU 伴生包，薄 PyO3 驱动 Worker）
└── crates/
    ├── omni-audio-core/ + -py/        [P1 已过门槛] 连续流 SIMD 重采样 + Base64 + G.711（6.3–13.8×）
    ├── omni-ar-adapter/               [P2 对齐上游] 复用上游 #66862 AR Scheduler 与 #72882 vllm-kv-cache 的 Omni 扩展层
    ├── omni-worldkv-core/ + -py/      [P2] 连续相机位姿检索 + Rewind 回滚 + 长时世界记忆槽（与 PrefixCache 解耦）
    ├── omni-diffusion-scheduler/      [P3 终态] Diffusion 统一 Rust 调度器（Stepwise/Tick/离线/CFG·SP/透传句柄） + -py
    └── omni-stage-connector/          [P3 终态] 跨阶段 SHM/RDMA/Mooncake 路由控制面、内存池与并行权重校验调度 + -py
```

**终态依然严守的四条红线（绝不重复造轮子）**：① 不另起独立代理 `omni-gateway`（统一编译进 `vllm-omni-rs` 单端口二进制）；② 不自研离散 `PrefixCache` 与 AR 调度内核（直接复用上游 `#72882` / `#66862`）；③ 不重写 `Python Worker & Model Runner`（538k 行多模态模型层永久留 Python）；④ 不重写底层计算与原生协议内核（PyTorch / CUDA Graph / Triton / 厂商 RDMA / OpenSSL / PyAV·NVENC 继续以原生库复用）。

<a id="decision"></a>

## 3. 模块优先级决策矩阵与评测口径

<a id="decision-4"></a>

### 3.1 逐模块决策矩阵（复用上游 vs Omni 新增 × 优先级排序）

基于第 1 章实测证据与第 2 章终极目标架构（**[图 5](#fig-30)** / **[图 6](#overall)**），下表对每一个核心模块给出「来源归属 × 物理轨道 × 落地阶段 × 排序依据」的逐行裁决（四阶段排期与退出门禁详见 [6.1](#delivery-1)）：

| 模块 / 能力 | 终态来源归属 | 所在轨道 | 落地阶段 | 排序依据与架构边界 |
|---|---|---|---|---|
| **视频两跳透传与 SHM 数据面** | **复用上游 + 扩展**（`vllm-shm-object-storage` / `vllm-mm-cache`） | 轨道 A / 共享区 | **P0 透传 → P2 统一** | P0 纯 Python/GPU 先拿 **58.1×**（`35.63→0.61 ms`）；终态统一到上游单写多读环形 SHM，消除仓库内多套 SHM 协议割裂 |
| **全双工音频融合热核** | **Omni 新增 Rust**（`omni-audio-core + -py`） | 轨道 B → 轨道 A | **P1（轨道 B 主线）** | 已实测过关（**`6.3–13.8×`**，4T GIL **`32.3×`**），直接把单核全双工上限从 `~145` 翻倍至 `~300` 路；纯核无 PyO3 依赖，P2 零改动并入 `omni-media-pipeline` |
| **单端口前端与多模态协议** | **复用上游 + Omni 新增**（`vllm-cmd/server/chat` + `vllm-omni-rs` / `omni-api-routes` / `omni-media-pipeline` / `omni-wire-schema`） | 轨道 A（`abort`） | **P1 先导前移 → P2 全双工合流** | **分步提优**：上游 `vllm-rs` 与 `#43774` / `#72769` 已合入，P1 先拉起 `vllm-omni-rs` 脚手架与 `omni-wire-schema`，率先吃标准多模态单阶段（`3–10×` TTFT / `17.6–308×` 缓存）与离线薄路由红利并卡位 `#74422/#74449`；P2 待 `#74422/#53452` 定稿后合流全双工突破 `>300 路/核`（**绝不另起独立 `omni-gateway`**） |
| **Multi-Stage DAG 编排与全双工状态机** | **Omni 新增 Rust**（`omni-orchestrator`） | 轨道 A（`abort`） | **P2 → P3** | 承接 Thinker→Talker→Code2Wav / DiT→VAE 编排与单主 `journal` / 原子打断，与前端同进程零额外 IPC 唤醒 |
| **AR 调度与离散 `PrefixCache`** | **复用上游 Rust**（`#66862 rust_core` + `#72882 vllm-kv-cache` + 薄适配 `omni-ar-adapter`） | 轨道 B（`unwind`） | **P2** | **绝不自研分叉**；P0 清理 `fast_allocate` monkey-patch，P2 去继承化直接继承上游 `5.2–44×` KV 与 AR 调度红利 |
| **连续相机位姿记忆（`WorldKV`）** | **Omni 新增 Rust**（`omni-worldkv-core + -py`） | 轨道 B（`unwind`） | **P2** | 连续位姿检索 + Rewind 回滚语义与离散前缀缓存截然不同，上游不提供；严格沿用 `#72875` 纯核 + 薄 PyO3 + 差分 fuzzing 范式 |
| **Diffusion 统一调度器** | **Omni 新增 Rust**（`omni-diffusion-scheduler`） | 轨道 B（`unwind`） | **P3（终态统一）** | 单步算力重、短期非瓶颈；P3 迁入 Rust 与 AR 调度共用同一 EngineCore 契约及 64B 句柄透传，彻底消除混合控制面语言割裂 |
| **跨阶段连接控制面与集群协调** | **Omni 新增 Rust**（`omni-stage-connector + omni-host-runtime`、`omni-coordinator`） | 轨道 B + 轨道 A | **P0 Python → P3 统一** | P0 先用轻量 `spawn`、`bisect` 池与 10 行线程池 SHA-256（`8.43 GB/s`）拿即时收益；P3 统一收口控制面（底层仍调 OpenSSL / 厂商 RDMA） |
| **`Python Worker & Model Runner` + 原生设备库** | **永久保留 Python / GPU**（538k 行模型 + PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / NVENC） | 后端执行层 | **永久不迁移** | 保持模型迭代敏捷性与成熟算子/硬件生态，执行层边界与上游 [图 5](#fig-30) 保持 100% 一致 |

<a id="decision-1"></a>

### 3.2 把算法改进和语言迁移分开（A / B / C 三组对照）

<a id="fig-10"></a>

**图 8　三组对照各回答一个问题**

```mermaid
flowchart TB
    A["A · 当前 Python 默认路径"] -->|P0：GPU 连续化、跨跳透传、算法与多线程| B["B · 优化后的 Python"]
    B -->|固定语义、整段闭环| C["C · 终态 Rust 模块"]
    A -.->|A 到 C 为整体方案收益| C
    classDef baseline fill:#e5eef9,stroke:#396b99,color:#163450
    classDef candidate fill:#d8f1ea,stroke:#227969,color:#14392e
    class A,B baseline
    class C candidate
```

- **分阶段归因与关键路径上限**：分别报告 `1 − T_B/T_A`、`1 − T_C/T_B` 与 `1 − T_C/T_A`（两阶段百分比不可直接相加）。按 Amdahl 定律，250 ms 单块中仅优化 1–2 ms 的局部跳数对端到端影响 `<0.7%`，因此必须把 GPU 布局、两跳传输与编码作为整条关键路径合并削减。
- **统计与等价门禁**：固定硬件、拓扑与输入，**剔除预热后报告 P50/P95/P99 与 Max**；参考上游 `#66862` / `#72882`，状态机类 Rust 迁移须通过确定性种子**差分 fuzzing** 证明逐位等价；架构变更（如迁入 `vllm-omni-rs`）按全进程组核秒评测。

| 对照链路 | A · 现有路径 | B · P0 优化后 Python/GPU | C · 终态 Rust 模块 | 核心验收指标 |
|---|---|---|---|---|
| 视频两跳与 Diffusion 调度 | 非连续 D2H + 动态 SHM + `tobytes()` | GPU `.contiguous()` + 64B 句柄透传 | `vllm-shm-object-storage` 扩展 + `omni-diffusion-scheduler` | 客户端首块、稳态 P50/P99、`/dev/shm` 峰值与差分对拍 |
| 全双工音频处理 | 逐块建滤波器 + 分散编解码 | 连续流多相 FIR 缓存 | `omni-audio-core`（P1）→ `omni-media-pipeline` | 核秒/音频秒、误差 ≤ 1 LSB、掉音数 |
| 离线媒体与权重校验 | 浮点帧 CPU 拷贝；串行 SHA-256 | GPU 量化 + 线程池 `hashlib`（8.43 GB/s） | `omni-host-runtime` 并发调度（底层仍调 OpenSSL） | NVMe 带宽、PCIe 削减与就绪时间 |
| 前端编排与协调器 | FastAPI + `journal` 二次 JSON + `fork` 协调 | 单主去重 + 轻量 `spawn` 协调 | 轨道 A `vllm-omni-rs` + `omni-orchestrator` + `omni-coordinator` | 核秒/音频秒、打断残留音频归零、重连对拍 |
| AR 调度与 KV / WorldKV | Python 子类覆写 + `fast_allocate` patch | 清理内部 monkey-patch 解耦 | 复用 `#66862` / `#72882` + 新增 `omni-worldkv` | 逐位等价（bitwise parity）、差分 fuzzing 零差异 |

<a id="modules"></a>

## 4. 核心模块详细设计

本章按 **[图 6](#overall)** 的物理分层与 **[3.1 决策矩阵](#decision-4)** 的 `P0 → P1 双轨并行 → P2 → P3` 落地顺序，展开四组核心模块的接口契约、状态机与安全不变量：**`4.1` 跨进程数据面与 `omni-wire-schema`（P0/P1 基座）**、**`4.2` P1 音频热核与 P1→P2 轨道 A 单端口前端**、**`4.3` 轨道 A 多阶段 DAG 编排与集群协调**、**`4.4` 轨道 B 后端统一控制面与极薄 PyO3 执行边界**。

<a id="transport"></a>

### 4.1 跨阶段数据传输、共享内存与序列化

<a id="transport-1"></a>

#### 4.1.1 跨两跳句柄透传与单写多读环形缓冲（对齐上游 `vllm-shm-object-storage`）

跨进程大载荷传输聚焦**消除真实两跳拷贝瓶颈**，直接复用并扩展上游 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) 与 [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) 的单写多读模型（不引入仅限 Linux 的 `eventfd + SCM_RIGHTS + 无锁队列` 双通道）：

- **两跳透传优先**：同机下 Worker 将连续 `uint8` 数组写入共享区，把轻量句柄经第一跳交给 Stage；**Stage 识别为透传大载荷句柄时，直接沿第二跳 ZMQ 控制帧原样转发给 API / 编码端**，不解包、不调用 `tobytes()`。多卡 DP 并发（MPSC）下按写者各自拥有独立单写多读环形缓冲（或写者 ID 分区），无需多写者锁争用。
- **单通知通道、零 `eventfd`**：直接复用现有 ZMQ / UDS 控制帧传递 `(shm_name, address, monotonic_id, hmac_sig, shape, dtype, nbytes)`。对 200–300 ms 间隔的 14 MiB 视频块，省略独立 `eventfd` / `SCM_RIGHTS` 可消除 Linux 专有 FD 传递与双队列状态分裂，并天然兼容 macOS（遵循上游 `vllm-mm-cache` 的 ≤ 30 字节 SHM 名称规范以适配 macOS 31 字节限制）。
- **单写多读回收与校验**：每个共享块载荷头保留 4 字节原子 `reader_count`，句柄附带共享段密钥签名的 HMAC-SHA256 防伪与防陈旧；所有预定读者显式消费完毕并递增 `reader_count >= handouts * n_readers` 后，写者按 FIFO 回收空间。超过单块上限或缓冲满时**自动回退为控制帧内联/按需 SHM 溢出**（对齐上游 `#73430`）。

<a id="fig-15"></a>

**图 9　跨两跳句柄透传与单写多读环形缓冲**（复用现有 ZMQ 控制帧传签名句柄，零 `eventfd`，Stage 不解包复制）

```mermaid
flowchart TB
    subgraph Ring["同机共享区"]
        K["段密钥与环形元数据"]
        D["块载荷 · 4B reader_count + 对齐数组字节"]
    end
    W["Worker（写者）"] -->|写入连续数据| D
    W -->|现有控制帧：签名句柄| S["Stage（透传）"]
    S -->|原样转发句柄（不解包）| R["API / 编码端（最终读者）"]
    R -->|校验 HMAC 并零拷贝读取| D
    R -->|显式 release：原子 +1| D
    W -->|检查 reader_count 与 FIFO 回收| K
    classDef mem fill:#d9f1eb,stroke:#167966,color:#103c35
    class K,D mem
```

<a id="transport-2"></a>

#### 4.1.2 显式释放生命周期、内存安全与故障隔离

**最关键的安全条件是，任何共享字节被覆写前，旧写者、设备 DMA 和所有读者都已结束访问；同时不能让单个异常会话拖垮整条通道。**

- **显式释放取代 `__del__`**：对齐仓库已有的 [`_QueuedChunk(on_consumed)`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) 和 [`release_streaming_output`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625)，消费端在编码/写出结束后于 `finally` 中显式调用 `release()` 递增 `reader_count`。Python 异常 traceback 或循环引用不再钉死槽位；若下游库需要长期持有或可写数组，在边界复制一份私有副本后立即 `release()`。
- **跨进程 `mmap` 的 Rust 安全与防 `SIGBUS`**：轨道 A/B 的 Rust 读取端禁止将可能被他进程并发写入的共享内存构造成长生命周期 `&[u8]`（避免 Rust aliasing UB），须采用原子屏障保护下的受控拷贝或只读边界视图；**严禁对仍被读者映射的后备文件执行 `ftruncate` 缩容**，避免触发 `SIGBUS` 击穿前端或 Worker 进程。
- **低爆炸半径的溢出回退**：当环形缓冲头部被慢消费者或异常会话暂占导致空间不足时，不排空重建整池，而是令新块**自动降级走按需一次性 SHM（[`#73430`](https://github.com/vllm-project/vllm/pull/73430) 风格）或内联通道**，隔离慢会话并记录告警，绝不阻塞健康会话，也不覆盖未读数据。

<a id="fig-16"></a>

**图 10　显式释放与溢出回退的槽位状态机**（慢消费者触发按需回退，不拖垮整条通道）

```mermaid
stateDiagram-v2
    direction TB
    [*] --> Free
    Free --> Writing: 写者分配环形区间
    Writing --> Published: 写入与设备事件完成，签发句柄
    Published --> Consuming: 最终读者校验 HMAC 并借用
    Consuming --> Free: 显式 release() 满足 reader_count
    Writing --> Fallback: 写超时或设备异常（保留映射）
    Published --> Stalled: 队列满或读者失联
    Consuming --> Stalled: 慢消费者超时未释放
    Stalled --> Free: 读者恢复并显式释放 / 进程退出回收
    Stalled --> Fallback: 新块自动切按需 SHM 或内联，隔离慢会话
    Fallback --> [*]
```

| 异常 | 必须执行的动作 | 恢复与隔离边界 |
|---|---|---|
| 写者超时，设备 DMA 状态未知 | 保留源 Tensor、目标映射与设备事件，不签发句柄（沿用 [`ipc.py#L40`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L40) 保护） | 设备清理失败时标记该段不可复用，待 Worker 安全重启 |
| 读者取消、崩溃或慢消费阻塞环头 | 触发超时告警并记录滞留会话；**新请求自动回退按需一次性 SHM / 内联** | 不排空健康会话；对端连接断开或进程退出后按代次轮换新段 |
| 陈旧句柄、重复确认或进程重启 | 校验段密钥 HMAC 与 `monotonic_id`，拒绝无效句柄 | 旧确认不得影响新周期数据 |
| 单块超出环形缓冲最大对象上限 | 直接走按需一次性 SHM（参考上游 `#73430`） | 避免为极少数 600 MB 离线视频预占数 GB 固定 `/dev/shm` |

<a id="fig-17"></a>

**图 11　设备直写的时序约束**（仅在普通跨跳透传确认不足后作为后续可选路径）

```mermaid
sequenceDiagram
    participant W as Python Worker
    participant D as 设备复制流
    participant P as 共享区
    participant R as 最终读者
    W->>P: 申请已注册的写区间
    W->>D: 等待计算完成并提交 D2H
    alt 复制完成
        D-->>W: 完成事件
        W->>P: 写入元数据并签发句柄
        P-->>R: 经控制帧透传句柄
        R-->>P: 显式 release() 递增 reader_count
    else 超时或设备状态未知
        W->>P: 隔离该区并保留映射
        Note over D,P: 未确认设备停止访问前禁止复用或取消映射
    end
```

<a id="transport-3"></a>

#### 4.1.3 容量预算、锁页约束与运行期水位治理

按通道计算 `池容量 = Σ（实时流环形区大小）+ 元数据与对齐开销`，锁页量仅对确有设备直写收益的区域单独计账。结合 **[1.3.2 节](#benefits)** 已核实的三大上游实战教训（[`#68400`](https://github.com/vllm-project/vllm/pull/68400) 固定大槽高回退且收益 `<1%`、[`#72064`](https://github.com/vllm-project/vllm/pull/72064) 8 MiB 多线程切片 `copy_`、[`#73430`](https://github.com/vllm-project/vllm/pull/73430) 超大突发按需 SHM 溢出），容量设计执行**实时环形区与离线按需段分离预算**，严禁按 600 MB 离线视频上限预留固定槽位。

<a id="fig-18"></a>

**图 12　固定大槽方案对 `/dev/shm` 容量的敏感度警示**（示例为 4 个独立通道，每槽 600 MB，未含元数据）

```mermaid
xychart-beta
    title "若按最大载荷预留固定槽位的内存膨胀"
    x-axis ["1 槽", "2 槽", "4 槽", "8 槽"]
    y-axis "十进制 GB" 0 --> 21
    bar [2.4, 4.8, 9.6, 19.2]
```

1. **启动期探测**：校验 `/dev/shm` 余量、容器内存上限与可锁页额度，实时流环形区按单路 14 MiB 视频块合理设小，超大离线载荷一律走按需建段、消费后立即 `unlink`。
2. **持续水位观测**：上报 `活跃字节 / 环形水位 / 溢出回退率 / 最老未释放句柄年龄`；一旦回退率偏高，先排查慢消费者释放延迟或调优环形区大小，不盲目堆固定槽。
3. **差异化背压**：离线任务有界排队；实时流按播放与取消协议处置积压，控制事件与关键帧不得静默丢弃。

<a id="transport-4"></a>

#### 4.1.4 线协议与跨语言 Schema 防漂移（`omni-wire-schema`）

P0 先修复 [`serialization.py#L109`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109) 的 `arr.tobytes()`（改用 `memoryview` 并透传 SHM 句柄描述符）；**P1 随轨道 A 先导原型前置落地 `omni-wire-schema`**，作为轨道 A 与轨道 B 的唯一跨语言线协议定义源，并将上游 **[`#68343`](https://github.com/vllm-project/vllm/issues/68343)（Python 9 字段 vs Rust 7 字段导致 NIXL 指标静默丢失）** 的教训固化为编译期与运行期双保险：

```text
WireEnvelope { magic: u32, proto_ver: u16, field_count: u16, schema_hash: u64, req_id, stage_id, epoch, payload }
ShmTensorHandle (64B 控制帧定长描述符) {
    shm_name: [u8; 30],          // 兼容 macOS 31B POSIX SHM 限制（对齐 vllm-mm-cache）
    offset: u64, nbytes: u64,    // 环形区对齐偏移与连续字节长度
    monotonic_id: u64,           // 防 ABA / 进程重启陈旧句柄
    hmac_tag: [u8; 16],          // 共享段密钥签名（防伪与防跨代误读）
    dtype: u8, ndim: u8,         // 附带连续 shape 数组，保留 bfloat16 位模式与空张量语义
}
```

<a id="fig-19"></a>

**图 13　同一元数据协议的三种载荷承载方式**

```mermaid
flowchart TB
    A["控制帧 · 版本、Schema 指纹、请求与块标识"] --> B["Msgpack · 类型、形状与范围"]
    B --> C{"同机能力与载荷大小"}
    C -->|小对象| D["内联 memoryview 数据"]
    C -->|同机共享区| E["HMAC 签名句柄（可跨 Stage 原样透传）"]
    C -->|跨机或环形区溢出| F["按需 SHM / 分帧字节流 / 现有 RDMA"]
    D --> G["严格 Schema 校验后构造目标对象"]
    E --> G
    F --> G
```

| 字段组 | 拟定规则 |
|---|---|
| 头部与防漂移 | 魔数、协议版本、**Schema 摘要/字段数校验**与明确上限。**禁止静默忽略未知或缺失关键字段**（fail-fast 防止 `#68343` 类静默丢指标），由单一定义文件生成或通过 CI 双向黄金字节测试锁死 |
| Tensor 描述符 | ID、dtype、字节序、shape、offset、byte_len、句柄引用。只允许连续布局，非连续输入优先在 GPU 侧 `.contiguous()` |
| 解码校验 | 检查维数和尺寸乘法溢出、字节数一致性、HMAC 签名与对齐。保留 `bfloat16` 位模式、空张量和标量语义 |
| 元数据修补 | [末阶段标量更新](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/async_engine_utils.py#L236)只改小元数据帧，原样透传大载荷句柄 |
| OpenPI | 保留[现有解析器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/protocol/numpy_msgpack.py#L128)的 64 MiB 载荷上限、容器预算、重复键及 dtype 校验 |

<a id="services"></a>

### 4.2 全双工音频融合核、媒体管线与轨道 A 单端口前端

<a id="services-1"></a>

#### 4.2.1 P1 首个 Rust 热点：`omni-audio-core + omni-audio-py` 与分块语义

**1. 两种分块语义与数值红线**　仓库中[实时 PCM 工具](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/protocol/realtime/audio.py#L41)按块独立结束，而[流式重采样器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L21)与 [Realtime Connection](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/realtime/connection.py#L1685) 按流跨块保留延迟线。实测 1 秒 24 kHz 正弦波（分 50 个 20 ms 块重采样至 16 kHz）显示：跨块连续处理与整段一次处理误差为 **0 LSB**，而每块独立结束的边界失真高达 **2652 LSB**（877 个样本超 1 LSB）。因此 Rust 核心必须显式区分无状态单块与有状态连续流接口，绝不混用。

<a id="fig-20"></a>

**图 14　同一个流的两种分块语义**

```mermaid
flowchart TB
    A["同一段连续 PCM 输入"] --> B["分块独立处理"]
    A --> C["跨块保留历史"]
    B --> D["每块独立初始化并补齐尾部"]
    C --> E["复用系数和延迟线，仅在流结束时补齐"]
    D --> F["按相同分块与旧实现对拍"]
    E --> G["按完整波形与一次性处理对拍"]
    classDef aim fill:#d9f1eb,stroke:#167966,color:#103c35
    class F,G aim
```

按[现有滤波器设计公式](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L49)（约分后取 `20 × max(up, down) + 1` 抽头，目标 16 kHz），四类典型输入规格与核内实现要点如下：

| 输入采样率 | 约分后 up / down | 总抽头数 | 核内实现与验收红线 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 支持 `Base64 + G.711 (μ-law/A-law) + FIR` 融合单调；误差 ≤ 1 LSB |
| 24 kHz | 2 / 3 | 61 | 全双工主链路（`20 ms` 块）；按 `(src_sr, dst_sr)` 缓存只读多相系数，支持显式 `flush()` |
| 44.1 kHz | 160 / 441 | 8821 | 系数表首次构造后全局只读共享（`Arc`），避免每会话重复计算与大表拷贝 |
| 48 kHz | 1 / 3 | 61 | 整数 3:1 降采样专用 SIMD 快路径，零多余插零分支 |

**2. `omni-audio-core + omni-audio-py` 模块契约（纯核 + 薄 PyO3，`panic = "unwind"`）**　作为 P1 首个落地的 Rust 模块（[1.4.1](#measurements) 已实测整链融合提速 **`6.3–13.8×`**、4 核 GIL 扩展 **`32.3×`**），其架构严格遵循“纯核零 Python 依赖 + 薄绑定零拷贝 + 轨道 A 直接复用”：

| 分层 | 职责与核心接口契约 | 关键工程约束 |
|---|---|---|
| **纯 Rust 核心** `omni-audio-core` | 封装只读全局滤波器缓存 `PolyphaseFilterCache` 与单会话状态机 `AudioStreamResampler`；提供单次融合闭环方法 `decode_and_resample(b64_or_bytes, codec) -> &[f32]`、`flush()`（流结束补尾）与 `reset()`（打断清延迟线） | 零 `libpython` / `PyObject` 依赖；单次调用内融合 `Base64 → G.711/PCM16 → f32 → AVX2/AVX-512/NEON 多相 FIR`，消灭所有中间临时缓冲；P2 阶段由轨道 A `omni-media-pipeline` 直接链接复用，零重复实现 |
| **薄 PyO3 绑定** `omni-audio-py` | 通过 `PyBuffer` / `PyBytes` 只读借用输入切片，写入预分配连续输出缓冲；在计算热段调用 `py.allow_threads(...)` 释放 GIL | 处于 `rust-native/` Workspace（`panic = "unwind"`），边界统一 `catch_unwind` 转译 Python 异常；单会话只绑定单个 `AudioStreamResampler` 实例，随会话关闭显式释放 |

<a id="services-2"></a>

#### 4.2.2 视频与多模态输入管线（GPU 前移 + `omni-media-pipeline`）

| 路径 | P0 纯 Python / GPU 改造 | 终态 Rust 轨道 A / 上游协同 | 正确性与性能检查 |
|---|---|---|---|
| 已是 `uint8` 的实时视频 | **`lingbot` GPU 侧补 `.contiguous()`** + Stage 句柄透传 + 显式释放回调 | 复用扩展上游 `vllm-shm-object-storage` 实现跨两跳零拷贝句柄透传，`omni-media-pipeline` 负责 fMP4 分片封装调度（编码继续调 NVENC/FFmpeg） | 帧数、顺序、时间戳、首段可解码、关闭和撤销顺序 |
| 浮点帧离线输出 | **前移至 `Model Runner` 的 GPU 侧量化**（同时砍 75% PCIe 与主机内存峰值） | 保持 GPU 侧量化（实测 CPU SIMD 仅快 1.50×，不重复造 CPU 浮点帧量化核），输出句柄走 `vllm-shm-object-storage` | 范围、舍入、通道顺序、色彩空间、步幅、奇数尺寸与像素误差 |
| 参考视频与图像 | 先验证 Python 内存流输入与解码上限 | 复用上游 `vllm-chat (llm-multimodal)` 与 [`#73214`](https://github.com/vllm-project/vllm/pull/73214) `MultimodalProcessorProvider` | 文件、内存输入一致，压缩大小与展开像素设上限 |
| 多视角 RGB、LiDAR、OpenPI | 保留现有安全上限校验并消除多余 `tobytes()` | 在 `omni-media-pipeline` 与 `omni-wire-schema` 统一做零拷贝元数据解析与上限门禁 | 视角顺序、时间对齐、数组 shape 与非法输入拒绝 |

单会话的 `ThreadPoolExecutor(max_workers=1)` 维护编码顺序，不能直接推断编码器内部线程数或实际 GIL 占比。迁移前分别记录排队、CPU 编码、封装和网络等待。

<a id="services-3"></a>

#### 4.2.3 轨道 A 单端口前端挂载（`vllm-omni-rs`，P1 前移 → P2 合流）与全双工单主状态机

**1. 单进程单主红线（不拆独立 `omni-gateway`）**　结合 **图 1**（编排占 APIServer 50.0%，WS/JSON/Base64 仅占 15.8%）、[`session_attachment.py#L312`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) 的同进程原子锁 `event_guard()` 与上游 [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 单端口架构，本设计**明确禁止拆出独立网络代理进程**：拆进程不仅增加一跳 IPC 唤醒导致 CPU 收益倒挂、把实时视频拉长为三跳拷贝，还会割裂 `journal` 记录与 [`delivery.py#L191`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) `invalidate(response_id, through_epoch)` 的原子临界区，恶化打断后残留音频。

**2. `vllm-omni-rs` 两步式单端口编译挂载（P1 先导前移 → P2 全双工合流）**　由于上游 `vllm-rs` 主体、[`#43774`](https://github.com/vllm-project/vllm/pull/43774)（`serve_with_router_extension`）与 [`#72769`](https://github.com/vllm-project/vllm/pull/72769)（默认 `auto`）已经合入，而托管生命周期扩展 [`#74422`](https://github.com/vllm-project/vllm/pull/74422) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 与 WebSocket `/v1/realtime` [`#53452`](https://github.com/vllm-project/vllm/issues/53452) 仍在评审中，前端重构拆成**零分叉的两步平滑演进**：
- **P1 先导原型（与轨道 B `omni-audio` 并行）**：建立 `rust-frontend/`（`panic = "abort"`）与 `omni-wire-schema`，直接基于已合入的 `#43774` 挂接标准多模态单阶段 Chat（立刻复用上游 `vllm-server` `3–10×` TTFT 与 `vllm-mm-cache` `17.6–308×` 预处理缓存红利）以及离线生成薄路由（`/v1/images/*`、`/v1/videos/*`）；CLI 与信号生命周期采用极薄适配器封装（不复制上游 `vllm-cmd` 源码），同步向 `#74422 / #74449` 反向校准接口。此期间全双工流量由 Python 单主进程 + P1 `omni-audio-py` 承载（单核 `~300` 路，多实例亲和交给标准 L7 代理）。
- **P2 全双工合流**：待 `#74422 / #74449 / #53452` 定稿后，将薄封装切换为 `run_with_frontend_extension`，在同一个 `vllm-omni-rs` 二进制内合入全双工 `/v1/realtime`、`/v1/realtime/video`、`omni-media-pipeline`（直接链接 P1 `omni-audio-core`）与同进程 `omni-orchestrator`，保持单主原子性的同时彻底突破 Python `asyncio` / JSON（85%）的 `~300 路/核` 天花板：

| 路由族群 | 落地阶段 | 承载模块与上游挂接点 | 同进程零拷贝衔接路径 |
|---|---|---|---|
| `/v1/chat/completions`、`/v1/completions`、`/metrics` | **P1 直接复用** | **直接复用上游** `vllm-cmd / vllm-server / vllm-chat`（P2 跟进 `#73214` MM Provider） | 沿上游标准链路直达 `vllm-engine-core-client` 与 `vllm-mm-cache` |
| `/v1/images/*`、`/v1/videos/*`、`/v1/audio/*`、OpenPI | **P1 离线薄路由 → P2 完整编排** | **`omni-api-routes`**（P1 经 `#43774` 挂载）+ **`omni-wire-schema`** | 请求上限门禁与参数归一化；P1 薄转发至后端 Stage，P2 接入 `omni-orchestrator` 全量 DAG 与 SHM 句柄直传 |
| `/v1/realtime`、`/v1/realtime/video` | **P2 全双工合流** | **`omni-api-routes`** 经 `#74422 / #74449` 挂载进上游单端口 `axum` 与 `#53452` WS 框架 | 入站进程内直调 `omni-media-pipeline`（复用 P1 `omni-audio-core`）与 `omni-orchestrator` 单主状态机；出站实时视频接收 64B SHM 句柄直达封装端 |

<a id="fig-21"></a>

**图 15　单主原子语义下的全双工语音请求、打断与回放路径**（`journal` 与 `invalidate` 始终处于同一进程原子临界区内）

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 单主服务进程（API + 编排 + journal + event_guard）
    participant W as 模型 Stage / Worker
    C->>S: WebSocket 音频与控制（打断 / 会话事件）
    S->>S: 进程内音频融合（P1 omni-audio-py → P2 omni-media-pipeline）
    S->>W: 提交模型输入或取消指令
    W-->>S: 音频结果（附 response_id 与 epoch）
    S->>S: 原子临界区：校验 event_guard() 未失效 → 写入 journal
    S-->>C: 按序发送音频或文本事件
    C->>S: 确认已消费序号（ACK）
    S->>S: 按确认水位回收日志
```

<a id="fig-22"></a>

**图 16　重连请求的成功边界**

```mermaid
flowchart TB
    A["收到重连与最后确认序号"] --> B{"身份与令牌有效？"}
    B -->|否| X["拒绝且不修改已有会话"]
    B -->|是| C{"原后端状态可用？"}
    C -->|否| Y["返回状态丢失，按协议重新开始"]
    C -->|是| D{"日志覆盖缺失事件？"}
    D -->|否| Z["返回回放缺口，显式重新同步"]
    D -->|是| E["亲和路由至原实例，校验租约代次"]
    E --> F["轮换令牌，按序重放，恢复实时发送"]
    classDef ok fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef err fill:#fbe7e4,stroke:#b96050,color:#642e24
    class F ok
    class X,Y,Z err
```

| 故障或操作 | 首期承诺 | 尚需独立设计的能力 |
|---|---|---|
| 客户端断线，原实例仍在 | 令牌有效、日志完整时重连和回放，保持原子打断语义 | 过期或超限后的重新同步 |
| 多 Worker 水平扩展 | 通过标准 L7 代理按会话亲和路由回原实例 | 跨 Worker 推理现场迁移 |
| 同时重连、旧连接迟到关闭 | 用连接代次和引擎租约隔离；激活失败按[现有逻辑](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L449)回滚 | 多实例共享一致租约与持久化日志 |
| 原 Worker 退出或世界模型状态丢失 | 终止旧会话并明确返回原因 | 一致快照、KV 与 VAE 恢复及确定性验证 |

<a id="services-4"></a>

### 4.3 多阶段 DAG 编排（`omni-orchestrator`）与集群协调（`omni-coordinator`）

对应 **[图 6](#overall)** 左列 L3，多阶段 DAG 编排（Thinker → Talker → Code2Wav、AR/DiT → VAE）与集群 Stage 副本协调是 vLLM-Omni 相比主仓单阶段推理最核心的新增前端控制面能力，两者均作为 Rust crates 编译进轨道 A `vllm-omni-rs`（不另起独立守护进程 `omni-coordd` 造成双进程打包与 IPC 税）。

<a id="orchestrator-design"></a>

#### 4.3.1 多阶段 DAG 编排与全双工状态机（`omni-orchestrator`）

`omni-orchestrator` 作为 `vllm-omni-rs` 进程内的核心编排 crate，同时托管多阶段流水线与全双工单主状态机，由四个正交组件组成：

| 核心抽象 | 职责与运行契约 | 消除的现网痛点与硬不变量 |
|---|---|---|
| **`StageGraph`（声明式 DAG 拓扑）** | 定义 `Thinker → Talker → Code2Wav`、`AR/DiT → VAE` 的阶段节点、依赖边与并发/路由策略，消费同进程 `omni-coordinator` 发布的原子路由快照 | 避免跨阶段静态写死节点地址；支持单阶段直通（退化为上游标准路径）与多阶段异构混部 |
| **`EdgePayload`（流式 / 全量双模边）** | 区分**流式增量边**（逐 token / 20 ms 音频 / Stepwise 视频块）与**全量汇总边**（离线 DiT→VAE）；大张量边在编排器内**仅透传 64B `ShmTensorHandle`**，标量与事件元数据走 `omni-wire-schema` 内联 | 严禁编排层解包大张量像素或触发 `tobytes()`，实时视频严格维持两跳零拷贝 |
| **`DuplexSessionState`（单主 `journal + epoch`）** | 进程内单主持有 `journal` 有界回放日志与单调递增 `epoch`；所有出站音频/文本帧入账前在同进程原子检查 `epoch` 有效性，用户 barge-in 打断时原子递增 `epoch` 并沿 `StageGraph` 向全部活跃下游广播 `Cancel(req_id, epoch)` | 消除跨进程状态分裂，保证打断后残留音频归零；出站按单一预估算字节计数，彻底杜绝 `journal` 二次 JSON 序列化 |
| **`EventLoop & Backpressure`（零轮询背压）** | P0 先消除[结果轮询](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/orchestrator.py#L1715) 1 ms 空转与 [Diffusion 发送端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L380) 100 ms 重试；P2 迁入 Tokio async channel + ZMQ 事件通知，按客户端 ACK 水位回收 `journal` 并联动下游显式 `release()` | 阶段间队列按字节与块数双阈值设界，慢消费者不反压击穿健康会话 |

<a id="coordinator-design"></a>

#### 4.3.2 集群 Stage 副本协调与版本化成员快照（`omni-coordinator`）

- **P0 轻量止损 → P3 编译内嵌**：[Coordinator 启动代码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68)目前优先 `fork`（注释 L66 指出 `spawn` 会导入沉重模型栈），[广播端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/omni_coordinator.py#L65)存在 100 ms 硬编码节流，[成员管理器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/membership_controller.py#L42)有 500 ms 轮询周期。P0 先将其拆为仅 `import zmq` 的轻量 `spawn`-safe Python 入口并将成员增删改为事件立即推送；P3 终态由 `omni-coordinator` crate 承接 Stage 副本注册、健康探活、版本化成员快照广播与多卡路由表原子更新，直接向同进程 `omni-orchestrator` 交付路由快照。

<a id="fig-23"></a>

**图 17　成员变化与路由快照的可观测时间点**（P0 轻量事件推送 → P3 终态 `omni-coordinator` 内嵌于轨道 A）

```mermaid
flowchart LR
    A["Stage 副本注册或状态变化"] --> B["更新版本化成员表"]
    B --> C["关键变更立即推送 / 负载合并"]
    C --> D["omni-orchestrator 收到快照"]
    D --> E["Multi-Stage 路由表原子生效"]
```

订阅者启动、重连、检测到版本缺口时拉取完整快照，按启动代次和版本幂等应用，确保取消、超时与子进程死亡信号在跨阶段 DAG 中可靠传播。

<a id="services-5"></a>

### 4.4 后端轨道 B 统一控制面详细设计（调度、KV / WorldKV 与连接面）

对应 **[图 6](#overall)** 右列轨道 B，后端全部控制面统一运行于独立的 `rust-native/` Workspace（纯核心 + 薄 PyO3，`panic = "unwind"`，零 `PyObject` 长期引用），与底部永久保留 Python 的 `Worker & Model Runner` 之间只保留**单次批级扁平计划下发与句柄回传**一条极薄边界（模块优先级与分期归属见 [3.1](#decision-4)）：

<a id="fig-36"></a>

**图 18　后端轨道 B 统一 Rust 控制面与 `Python Worker & Model Runner` 的极薄执行边界**

```mermaid
flowchart TB
    IN["轨道 A · vllm-omni-rs 控制帧（ZMQ + omni-wire-schema + 64B SHM 句柄）"]
    subgraph TB_CTRL["轨道 B · 后端统一 Rust 控制面（rust-native/ · panic = unwind · 零 PyObject）"]
        AR["AR 调度与离散 KV · 复用 #66862 / #72882 + omni-ar-adapter"]
        DIFF["Diffusion 统一调度 · omni-diffusion-scheduler（Stepwise / Tick / 离线）"]
        WKV["连续相机位姿记忆 · omni-worldkv-core（位姿检索 + Rewind 回滚）"]
        CONN["连接控制面与宿主权重 · omni-stage-connector + omni-host-runtime"]
    end
    FFI["单次批级薄 PyO3 边界 · 下发不可变 BatchPlan / 块号 / SHM 票据（catch_unwind）"]
    subgraph PY_EXEC["后端执行层（永久保留 Python / GPU）"]
        WK["Python Worker & Model Runner · 538k 行多模态模型 / VAE / GPU .contiguous()"]
        DEV["成熟原生设备库 · PyTorch / CUDA Graph / Triton / RDMA / OpenSSL / NVENC"]
    end
    IN --> AR
    IN --> DIFF
    IN --> CONN
    DIFF <--> WKV
    AR --> FFI
    DIFF --> FFI
    WKV --> FFI
    CONN --> FFI
    FFI --> WK
    WK --> DEV
    CONN -.->|"仅调度控制面 · 底层直绑"| DEV
    classDef reuse fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef omni fill:#fff1d3,stroke:#b78120,color:#583e12
    classDef py fill:#e5eef9,stroke:#396b99,color:#163450
    class AR reuse
    class DIFF,WKV,CONN omni
    class WK,DEV py
```

**轨道 B 跨语言极薄边界契约总览（所有模块共享同一三条铁律：单次批级下发、零 `PyObject` 长期持有、`catch_unwind` 边界转译）**：

| 后端控制模块 | Rust 核心独占状态 | 下发给 `Python Worker` 的扁平契约 | 验收与安全不变量 |
|---|---|---|---|
| **AR 调度与离散 KV**（`#66862` / `#72882` + `omni-ar-adapter`） | 请求队列、离散 KV 物理块表、前缀哈希树 | `ArBatchPlan + ArStepExtension`（token/block 扁平数组 + 跨阶段隐状态句柄标记） | 零 Python 镜像块表；确定性种子**差分 fuzzing 逐位等价** |
| **Diffusion 统一调度**（`omni-diffusion-scheduler`） | Stepwise 热会话槽、Tick/离线队列、Cache-DiT 状态机 | `DiffusionBatchPlan`（`req_ids / step_idx / session_slot / cfg_sp_plan / cache_flags / shm_write_ticket`） | 出块经 64B `ShmTensorHandle` 原样透传；动作生效块号精确打标 |
| **连续相机位姿记忆**（`omni-worldkv-core + -py`） | 6-DoF 位姿索引、逻辑帧→物理槽映射、Rewind 版本栈 | 输入扁平 `PoseQuery` 数组 → 输出 `Vec<PhysicalBlockId>` 与淘汰列表 | 与离散 `PrefixCache` 彻底正交；纯核脱离 `libpython` 过 Miri 与差分 fuzzing |
| **跨阶段连接与权重调度**（`omni-stage-connector + omni-host-runtime`） | SHM/RDMA/Mooncake 路由表、有序块池、分片校验队列 | `TransferTicket(ShmHandle \| RdmaDesc)` 与分片并发执行计划 | 显式 `release()` 归还块池；底层密码学与传输直绑 OpenSSL / 厂商 RDMA |

<a id="backend-ar"></a>

#### 4.4.1 AR 调度与离散 `PrefixCache` 复用边界（`omni-ar-adapter` + 上游 `#66862` / `#72882`）

- **P0 解耦前置（消除继承链断裂风险）**：当前 `OmniARScheduler`（~8.4k 行）以 Python 深度子类覆写上游 `Scheduler`，并包含 `fast_allocate` 等针对上游内部 KV 结构的 monkey-patch。P0 阶段须先剥离所有对上游私有字段/方法的 monkey-patch，将 Omni 特有扩展收敛到显式钩子数据结构。
- **P2 组合复用设计**：不自研分叉版 AR Rust 调度器，而是直接链接上游 **[`#66862` `rust_core`](https://github.com/vllm-project/vllm/pull/66862)** 与 **[`#72882` `vllm-kv-cache`](https://github.com/vllm-project/vllm/pull/72882)**，在边界以薄层 **`omni-ar-adapter`** 注入多模态扩展字段（如跨阶段输出路由标记、Thinker→Talker 隐状态 SHM 句柄与音频/视觉占位 token 区间）。
- **零镜像与等价验证**：离散块表与请求队列单一由上游 Rust 内核持有（消除双份可变状态）；每次上游版本同步均通过确定性种子**差分 fuzzing** 验收逐位等价（bitwise parity）。

<a id="backend-diffusion"></a>

#### 4.4.2 统一 Diffusion Rust 调度器（`omni-diffusion-scheduler`）

为与 AR 控制面保持 100% 同构的 Rust EngineCore 范式，P3 将原 Python [`BaseScheduler` / `StepScheduler`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214)（~1.8k 行）整层迁入轨道 B 纯 Rust 核，与 AR 共用同一 `omni-wire-schema` 控制帧协议：

- **三类工作模式统一调度**：
  1. **Stepwise 实时世界模型（LingBot / ABot）**：维护单副本热会话槽位交替隔离（2 份活跃状态切换）、用户动作注入与生效块号打标（精确支撑 [6.2](#delivery-2) `t2` 延迟归因）以及即时取消；
  2. **Tick 流式与离线批处理队列**：按分辨率、去噪步数与优先级编排微批，统一管理 CFG（Classifier-Free Guidance）拆分与序列并行（SP）分片元信息；
  3. **步级缓存与句柄零拷贝透传**：托管 Cache-DiT / TeaCache 的步级复用状态机；Worker 完成 VAE 与 GPU `.contiguous()` 写出后，调度器沿 ZMQ 控制帧**原样透传 64B SHM 句柄**（零解包、零 `tobytes()`）。
- **极薄批级下发契约**：每次调度迭代仅经薄 PyO3 向 `Python Worker & Model Runner` 下发不可变扁平结构 `DiffusionBatchPlan`（含 `req_ids`、`step_idx`、`session_slot`、`cfg_sp_plan`、`cache_flags`、`shm_write_ticket`），模型计算、CUDA Graph 与设备 DMA 100% 留在 Python / GPU 执行层。

<a id="backend-worldkv"></a>

#### 4.4.3 连续相机位姿记忆（`omni-worldkv-core + omni-worldkv-py`）

- **与离散 `PrefixCache` 彻底正交**：上游 `#72882` 面向离散 token 哈希前缀匹配，而 [`WorldKV`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L670) 面向世界模型长时空间一致性，需支持**连续 6-DoF 相机位姿近邻检索、滑动窗口淘汰与交互式 Rewind（回滚到历史帧位姿状态）**，两者严格解耦，不互相污染接口。
- **双 crate 纯核范式（严格对齐上游 `#72875`）**：
  - `omni-worldkv-core`（纯 Rust、零 `libpython` 依赖）：托管位姿索引结构、逻辑帧到物理 KV 槽位的映射表、Rewind 版本栈及跨会话显存槽位配额；脱离 Python 即可运行纯 `cargo test` 确定性种子差分 fuzzing 与 Miri 内存安全验证；
  - `omni-worldkv-py`（薄 PyO3、`panic = "unwind"`）：仅接收扁平位姿数组并返回命中的物理块索引列表，**绝不在 Rust 侧持有任何 `PyObject` 或 GPU `Tensor` 引用**，实际显存 gather/scatter 由 `Python Worker` 依据返回索引在设备侧执行。

<a id="backend-connector"></a>

#### 4.4.4 跨阶段连接控制面与宿主权重运行时（`omni-stage-connector + omni-host-runtime`）

- **控制面统一收口**：P0 先以 10 行 Python `ThreadPoolExecutor + hashlib.sha256`（实测 `8.43 GB/s`）与 `bisect` 内存池拿到即时收益；P3 统一迁入轨道 B Rust，收口三项控制面职责：
  - **跨阶段多传输路由（`omni-stage-connector`）**：统一治理同机 `vllm-shm-object-storage` 签名句柄透传与跨机 Mooncake / NIXL / RDMA 描述符编排，消除不同传输后端之间的控制面胶水割裂；
  - **有序块内存池**：以零 GIL 的 Rust 有序空闲块分配器替代原 Python [`memory_pool.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45)，严格绑定显式 `release()` 归还；
  - **宿主权重并行调度（`omni-host-runtime`）**：承接多阶段分片权重清单解析、NUMA/NVMe 并发调度与校验状态机（替代 [`store.py#L877`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877) 串行流程）。
- **硬性原生库边界**：密码学哈希与网络/设备传输**绝不在 Rust 中重写底层算法与驱动**——继续通过薄绑定直接调用 **OpenSSL (SHA-NI)** 与厂商 **RDMA / NCCL / Mooncake** 原生库。

<a id="release"></a>

## 5. 构建、打包与多平台 CI/CD 落地策略

<a id="release-1"></a>

### 5.1 双轨独立制品、工具链与 ABI 边界

现有[构建配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1)使用 setuptools，支持 Python 3.11–3.14。[安装脚本](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43)按设备选择依赖。保留主包为纯 Python `py3-none-any.whl`，双轨 Rust 制品严格物理分离：

<a id="fig-24"></a>

**图 19　双轨构建产物与启动期一次性选择**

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

| 制品 | 独立 Workspace 与构建配置 | 发布形态与兼容约束 |
|---|---|---|
| 纯 Python 主包 | `setuptools`（`py3-none-any.whl`） | 承载 `Python Worker & Model Runner`、538k 行模型层与薄启动器 `frontend_selection.py`；不装 Rust 工具链时可完整运行 P0 Python 回退路径 |
| 轨道 B · `vllm-omni-native` | `rust-native/`，`maturin`，**`panic = "unwind"`**，不替换宿主 allocator | 按 P1→P2→P3 渐进收录 `omni-audio`、`omni-ar-adapter`（对齐 `#66862/#72882`）、`omni-worldkv`、`omni-diffusion-scheduler` 与 `omni-stage-connector`；Linux x86_64 / aarch64 评估 `abi3-py311`，**明确注明 `abi3` wheel 不兼容 Python 3.13t / 3.14t free-threaded（no-GIL）构建**，no-GIL 环境走独立 wheel 或回退 Python |
| 轨道 A · `vllm-omni-rs` | `rust-frontend/`，**`panic = "abort"`**，对齐上游 [`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）与上游 MSRV（如 Rust 1.95+） | P1 起建独立 Workspace，基于已合入 `#43774` 跑通标准多模态单阶段与离线薄路由先导原型；随上游 `#74422`/`#74449` 定稿于 P2 装配完整单端口二进制（叠加 `omni-media-pipeline` / `omni-orchestrator` / `omni-coordinator`），验证单端口监听、`--dry-run`、信号与退出 |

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

**图 20　实例级灰度与安全回滚**（启动期锁定后端，异常时按实例摘流回滚而非请求中途切协议）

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

### 6.1 四阶段演进路线图（从 P0 止损收敛至图 6 终极全 Rust 架构）

**当前进度**　已完成源码核对、上游双轨分析（[图 5](#fig-30)）与全场景实测（[1.4 节](#paths)），后续按以下四阶段收敛至终极架构（[图 6](#overall)）：

<a id="fig-26"></a>

**图 21　从 P0 纯 Python / GPU 止损到图 6 终极全 Rust 架构的四阶段演进**

```mermaid
flowchart TB
    A["阶段 0（P0）· 纯 Python/GPU 止损基线 + #72769 auto 门禁"] --> A1["视频 · GPU 连续化 + 跨两跳 SHM 透传 (58×)"]
    A --> A2["语音 · 连续流缓存 + journal 去重 + 轻量 spawn"]
    A --> A3["离线 · 400MiB 8T copy_ (17.7×) + 并行 SHA-256 (8.4GB/s)"]
    A1 --> B1["阶段 1A（P1 · 轨道 B）· omni-audio-core + -py (6.3–13.8×)"]
    A2 --> B1
    A3 --> B2["阶段 1B（P1 · 轨道 A 前移）· vllm-omni-rs 先导原型 (#43774) + omni-wire-schema"]
    A2 --> B2
    B1 --> C["阶段 2（P2）· 全双工与 DAG 合流 (#74422/#53452) + 复用 AR/KV (#66862/#72882) + omni-worldkv"]
    B2 --> C
    C --> D["阶段 3（P3 终态）· 架构一致性收口：omni-diffusion-scheduler + omni-stage-connector + omni-coordinator"]
    D --> E["终极目标达成 · 除 Python Worker / Model Runner 外控制面全 Rust + 实例级灰度"]
    classDef aim fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef mid fill:#fff1d3,stroke:#b78120,color:#583e12
    class B1,B2,C,D mid
    class E aim
```

| 阶段 | 建议节奏 | 建议参与角色 | 核心交付与退出门禁 |
|---|---|---|---|
| **阶段 0（P0）· 纯 Python/GPU 止损基线** | 2–3 周 | 性能、音视频、运行时 | 落地 GPU `.contiguous()`、去 `tobytes()`、跨两跳 SHM 句柄透传与显式释放、音频连续流缓存、`journal` 去重、轻量 `spawn` 协调器、线程池 SHA-256 与 `bisect` 内存池；固化剔除预热的 P50/P95/P99 硬基线 `B`，清理 `OmniARScheduler` 的 `fast_allocate` monkey-patch，并落地 `#72769` `auto` 三入口回归门禁 |
| **阶段 1（P1）· 双轨并行起跑（音频核 + 前端先导原型）** | 3–4 周 | 音视频、前端、运行时、CI | ① **轨道 B 主线**：建立 `rust-native/`（`panic = "unwind"`），交付 **`omni-audio-core` + `omni-audio-py`**（单核全双工上限 `145→300` 路，误差 ≤ 1 LSB），打通 `maturin`、`abi3`/free-threaded 回退与显式释放门禁；<br>② **轨道 A 前移**：建立 `rust-frontend/`（`panic = "abort"`）与 **`omni-wire-schema`**，基于已合入 `#43774` 跑通最小单端口 **`vllm-omni-rs` 先导原型**，率先承接标准多模态单阶段 Chat（复吃上游 `3–10×` TTFT / `17.6–308×` 缓存红利）与离线生成薄路由（`/v1/images/*`、`/v1/videos/*`），同步向 `#74422 / #74449` 反向校准扩展契约 |
| **阶段 2（P2）· 全双工编排合流与后端 AR/KV/WorldKV** | 4–6 周 | 前端、调度、KV、多模态 | ① **轨道 A 合流**：随上游 `#74422/#74449/#53452` 定稿，在 P1 已跑通的 `vllm-omni-rs` 上合入 **`omni-api-routes`（全双工 WS）+ `omni-media-pipeline`（直接链接 P1 `omni-audio-core`）+ `omni-orchestrator`（单主 `journal` 与原子打断）**，突破 `>300 路/核` Python `asyncio`/JSON 天花板；<br>② **轨道 B 扩展**：后端去继承化接入上游 **`#66862`（AR Scheduler）** 与 **`#72882`（`vllm-kv-cache`）**（薄层 `omni-ar-adapter`），并独立交付 **`omni-worldkv-core + -py`**（差分 fuzzing 验收） |
| **阶段 3（P3 终态）· 全 Rust 控制面一致性收口** | 4–6 周 | 调度、分布式、发布 | 将 **`omni-diffusion-scheduler`**（统一 AR/Diffusion Rust EngineCore 契约）、**`omni-stage-connector + omni-host-runtime`**（SHM/RDMA/Mooncake 路由与并行校验调度）及 **`omni-coordinator`** 收口入双轨 Rust；完成全套 CI Schema 双向门禁与实例级灰度回滚演练，达成 **[图 6](#overall)** 终极形态 |

每一阶段均以可复现端到端基准、双向 Schema 黄金测试与确定性种子差分 fuzzing 为退出门禁；前一阶段收益未固化前不跳级铺开后续模块。

<a id="delivery-2"></a>

### 6.2 性能实验与业务指标

| 业务场景 | 首轮配置 | 主要业务指标 | 必须一起报告 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，在可复现提交上实测 C16 / C32 / C64 与 CPU 配额 | 首段音频时间、掉音、停顿、**打断后残留音频**、帧间隔 P99、稳定输出会话数 | 全进程组核秒/音频秒、队列深度、GIL 等待、GPU Busy、实际接纳率、Fbank 开关 |
| 世界模型 | LingBot Stepwise 单请求，固定分辨率、轨迹、种子、解码器与块数 | 客户端首块、稳态相邻块间隔 P50/P95/P99、动作到首个受影响画面的时间 | 剔除预热块数、GPU `.contiguous()` 前后对比、两跳透传耗时、VAE 与编码占比、SHM 回退率 |
| 多实例实时服务 | 各独立后端保持单路生成，固定后端数与总设备数 | 每实例及合计有效帧率、尾延迟、公平性与中断恢复 | 分开标记“多实例共享前端”和“单实例多请求” |
| 离线 Diffusion | Wan2.2 完整视频与 Flux2 图像分别测试，指定输出格式及进程拓扑 | 端到端完成时间、单位时间成功请求、峰值内存与 `/dev/shm` | 去噪、VAE、跨跳透传、CPU 浮点帧命中率、封装与重叠 |
| 控制面与冷启动 | P0 轻量 `spawn` 协调器与并行 SHA-256 → P3 `omni-coordinator` / `omni-host-runtime` | 启动到就绪、注册到可路由、故障到摘除、校验吞吐 | 广播触发方式、文件缓存状态（冷/热）与存储带宽利用率 |

<a id="fig-27"></a>

**图 22　世界模型端到端测量点**（控制事件与下一块可能错位，需要记录真正应用的块号）

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as 单端口入口与编排
    participant S as Stage（透传句柄）
    participant W as Worker
    C->>A: t0 提交动作，附事件 ID
    A->>S: t1 接纳并转发
    S->>W: t2 在指定块应用动作
    W->>W: t3 推理、GPU 连续化与 D2H 就绪
    W-->>S: t4 写入共享区并交付签名句柄
    S-->>A: t5 透传句柄到达编码端（零像素复制）
    A->>A: t6 编码封装完成并显式 release()
    A-->>C: t7 客户端收到对应画面
```

- 让客户端在同一时钟上计算 `t7 − t0`。跨主机用各段本地单调时钟记录时长，未校时不得直接相减。设备计算使用设备事件，避免为每段人为增加全局同步。
- **所有稳态统计必须剔除预热块并输出 P50 / P95 / P99 / Max**。将首块、稳态、尾部 flush 分开；不把控制包或空片段当作可播放画面。
- 主机内存报告进程 RSS、可得 PSS、唯一 `/dev/shm` 占用、溢出回退次数、峰值锁页量及显存，不直接相加多进程 RSS。

<a id="delivery-3"></a>

### 6.3 开发与验收检查表

| 检查 | 通过条件 |
|---|---|
| 正确性 | 同语义输出按黄金样本对拍。状态机类 Rust 候选须像上游 `#66862` / `#72882` 一样通过确定性种子**差分 fuzzing**。音频误差 ≤ 1 LSB，视频帧序与像素一致 |
| 协议与防漂移 | 旧/新版本、Python/Rust 双向黄金字节与**字段数严格相等校验**通过（防 `#68343`）；非法或截断帧 fail-fast，不静默忽略 |
| 生命周期 | 随机终止生产者或消费者、慢消费者阻塞、设备延迟、取消和环形区满时：显式 `release()` 后引用归零；溢出平滑回退按需 SHM/内联，无死锁、无 `SIGBUS`、无错误覆写 |
| 并发与隔离 | 轨道 B 纯核通过单元测试、loom/Miri；`unwind` 拦截测试确保 Rust panic 不会杀死宿主 Python Worker；状态模块通过 24 小时长稳 |
| 性能门槛 | 预先写死主指标与最小有效收益；剔除预热后 `B → C` 达标且保护指标不越界，否则停止迁移并保留 B |
| 发布与上游兼容 | 纯 Python 主包独立安装、严格模式 fail-closed、free-threaded 回退、上游 `#72769` `auto` 默认化回归与实例级回滚演练全部通过 |

<a id="risks"></a>

## 7. 工程风险与缓解矩阵

| 风险 | 实现约束 | 失败验证 |
|---|---|---|
| 单 Workspace 混用 `abort` / `unwind` | 物理拆分为 `rust-native/`（`unwind`，沿用宿主 allocator）与 `rust-frontend/`（`abort`） | 注入 Rust panic 验证宿主 Python Worker 转为异常而不崩溃退出 |
| 跨进程 `mmap` UB / `SIGBUS` 与池死锁 | 显式 `release()` 回调取代 `__del__`；禁止 `ftruncate` 活跃映射；满池自动回退按需 SHM/内联 | 模拟异常 traceback 挂起、慢消费者阻塞、对端进程 `SIGKILL` |
| Python/Rust 双 Schema 静默漂移（上游 `#68343`） | 单一 Schema 源 + CI 双向黄金字节与字段数严格校验，未知/缺失字段 fail-fast | 故意增删一个字段确认 CI 与启动期立即报错 |
| 全双工跨进程打断状态脑裂 | `journal` 与 `delivery.invalidate` 严格单主同进程原子临界区，不拆独立代理 | 高频 barge-in 压测统计打断后残留音频字节数（目标归零） |
| 碎片化 FFI（上游 `#40459` 教训）与组合开关爆炸 | 轨道 B 按整层状态机/闭环模块迁入（调度/KV/音频/连接面），仅保留启动期粗粒度开关与 fail-closed | 对比每阶段 `B → C` 收益与差分 fuzzing；核查 CI 覆盖全部合法启动组合 |
| 上游 `#72769` 默认 `auto` 导致入口误切 | 显式验证 `vllm-omni` 插件触发 `auto` 回退及未来 `#74449` 单端口挂载 | 升级上游后自动跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` |
| ABI 与工具链不兼容 | 升级 Rust MSRV 对齐上游；明确 `abi3-py311` 对 free-threaded（3.13t/3.14t）自动回退 | 在标准 Python 3.11–3.14 与 no-GIL 构建分别验证导入与回退 |

追踪使用 `request_id / session_id / chunk_index / stage_id / replica_id` 关联事件。高基数 ID 只进入受控追踪或日志，不作为 Prometheus 标签。不记录原始音视频、密钥和恢复令牌。

<a id="upstream"></a>

## 8. 与上游 vLLM 双轨 Rust 的升级兼容与回退门禁

上游 PR 收益与复用模块映射分别以 [1.3.1–1.3.2](#benefits) 和 [2.1–2.2](#upstream-model) 为唯一信源；本章聚焦**升级上游版本时的兼容适配与回退门禁**：

- **入口适配边界**：所有对 `vllm.entrypoints.*` 的调用收敛在适配层，跟进上游 [`#52131`](https://github.com/vllm-project/vllm/pull/52131)（迁出 `openai/api_server.py`）及 [`#47454`](https://github.com/vllm-project/vllm/pull/47454) / [`#65546`](https://github.com/vllm-project/vllm/pull/65546) 的 `EndpointPlugin` 演化。
- **`#72769` 默认 `auto` 回归门禁**：上游已于 2026-12-15 合入 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 将 `VLLM_USE_RUST_FRONTEND` 默认切为 `auto`（追踪见 [`#68784`](https://github.com/vllm-project/vllm/issues/68784)）。按 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 规则，检测到 `general_plugins` / `endpoint_plugins` 时 `auto` 自动回退 Python 前端。每次升级上游须必跑 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口回归，防止静默切进尚不支持 Omni 路由的前端。

<a id="fig-14"></a>

**图 23　上游 `auto` 默认化与单端口扩展回退策略**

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

**分层升级验证顺序**：普通 `vllm serve` → Omni Python 插件回退 → 轨道 B 伴生包（`omni-audio` / 上游 `#66862`·`#72882` AR 适配 / `omni-worldkv` / `omni-diffusion-scheduler`）→ 轨道 A 单端口二进制 `vllm-omni-rs`。

<a id="evidence"></a>

## 附录　复核索引与证据限制

Omni 源码核对基于 `vllm-omni@1729151118ce95b3afc69bbd3cee8d4f0759d5b9`；上游 vLLM 核对基于 `vllm-project/vllm@main`（2026-12-16）。以下链接固定在核对版本，供评审与复现使用。

| 主题 | 入口与参考 |
|---|---|
| 并发限制、KV 容量和交替会话 | [拒绝多序列配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_engine_routing.py#L216) · [两份 KV 容量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_kv_cache.py#L518) · [LingBot 像素布局](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L348-L378) · [多卡 DP 并发](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539) |
| 视频服务、显式释放与第二跳 | [实时接口](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/api_server.py#L2110) · [显式消费释放](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) · [`arr.tobytes()` 拷贝点](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) · [压测参数限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/benchmarks/test_realtime_video_serve.py#L250) |
| 全双工原子打断与音频 | [运行时设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/fullduplex.md) · [`event_guard` 原子校验](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) · [`invalidate` 失效语义](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) · [音频流式测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai_api/test_audio_format.py#L151) |
| 控制面 P0 证据与终态迁移对象 | [协调器 spawn TODO](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68) · [串行权重 SHA-256](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877-L909) · [153 行内存池](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45) · [Diffusion 调度器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214) · [WorldKV 传输](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_worldkv_transfers.py) |
| 上游 vLLM Rust 主干与关键 PR/RFC | [`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) · [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) · [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) · [`#72769`](https://github.com/vllm-project/vllm/pull/72769) · [`#74422`](https://github.com/vllm-project/vllm/pull/74422) · [`#74449`](https://github.com/vllm-project/vllm/issues/74449) · [`#53452`](https://github.com/vllm-project/vllm/issues/53452) · [`#73214`](https://github.com/vllm-project/vllm/pull/73214) · [`#72875`](https://github.com/vllm-project/vllm/issues/72875) · [`#66862`](https://github.com/vllm-project/vllm/pull/66862) · [`#68343`](https://github.com/vllm-project/vllm/issues/68343) · [`#68400`](https://github.com/vllm-project/vllm/pull/68400) · [`#72064`](https://github.com/vllm-project/vllm/pull/72064) · [`#73430`](https://github.com/vllm-project/vllm/pull/73430) |

**下一次评审关注三个问题。** ① 阶段 0（P0 纯 Python / GPU 优化）全部合入后，多卡真实 GPU 端到端基线 `B` 还有多少可归因 CPU 瓶颈？② 阶段 1 `omni-audio-core` 与阶段 2 对齐上游 `#74449` / `#66862` / `#72882` 落地后，跨语言 Schema 门禁与确定性种子差分 fuzzing 是否全部零回归？③ 阶段 3 将 `omni-diffusion-scheduler`、`omni-stage-connector` 与 `omni-coordinator` 统一迁入双轨 Rust 时，AR 与 Diffusion 共用控制面契约的边界是否足够薄且对底部 `Python Worker & Model Runner` 零侵入？每项结论均须附可复现配置、剔除预热的 P50/P95/P99 数据与差分对拍日志。
