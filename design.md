# vLLM-Omni 双轨 Rust 架构重构设计文档

**架构设计稿 · 2026-12-16（v4 · 对齐主仓双轨终态架构与三类场景实测）**　｜　Omni 基准 `1729151118`　｜　对齐上游 vLLM 主干（含 `#72769` / `#74449` / `#66862` / `#72875` / `vllm-shm-object-storage`）

模型完成一次推理，用户还要等多久才能听到下一段音频、看到下一组画面？这段等待取决于 CPU 处理、进程间传输、调度控制面与客户端消费速度。本设计以 **[图 19（上游 vLLM 双轨架构）](#fig-30)** 与 **[图 20（vLLM-Omni 终极目标架构）](#overall)** 为核心蓝图，系统划定 Python、Rust 与设备原生库的长期边界，并给出基于实测 ROI 的分阶段演进路线。

**总体方案（终态一致 + 分阶段演进）**　为与上游 vLLM 终态保持架构一致性并彻底消除多阶段流水线（AR + Diffusion）的 Python 控制面割裂与 GIL 尾延迟，**终极目标架构收敛为“除 `Python Worker & Model Runner`（538k 行多模态模型 + 设备原生库）与薄启动插件入口外，其余控制面与数据面全 Rust 物理双轨”**：① **轨道 A（`rust-frontend/`，`panic = "abort"`）** 直接编译组合上游 `vllm-cmd/server/chat/text/llm/client/shm/mm-cache`，并在同一单端口二进制内叠加 Omni 新增的多模态路由、媒体流管线、`Multi-Stage DAG` 编排、全双工单主状态机与集群协调器（不另起独立代理 `omni-gateway`）；② **轨道 B（`rust-native/`，`panic = "unwind"`）** 在后端统一接管控制内核——AR 侧直接复用上游 `#66862`（`rust_core` 调度）与 `#72882`（`vllm-kv-cache`）去继承适配，Omni 新增 `omni-diffusion-scheduler`、`omni-worldkv`、`omni-stage-connector` 与 `omni-audio`，通过薄 PyO3 / 句柄驱动底部 `Python Worker & Model Runner`。工程落地坚持实证排序：**P0 先用纯 Python / GPU 收口立拿 58× / 17.7× 即时收益 → P1 落地已过实测门槛的 `omni-audio` → P2 对齐上游 `#74449/#66862/#72882` 装配前端与后端核心 → P3 终态收口统一 Diffusion 调度、跨阶段连接控制面与协调器**。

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

<a id="fig-31"></a>

**图 1　设计要解决的问题：三类场景痛点、解法与共用接口契约**（上方分列三类业务的现状痛点、改造解法与用户指标，下方收敛为三项共用接口契约）

```mermaid
flowchart TB
    subgraph V["全双工语音 · MiniCPM-o 4.5"]
        V1["现状痛点：逐块重建滤波器耗 CPU；慢连接积压；跨进程拆日志破坏打断原子性"]
        V2["改造解法：连续流系数缓存 + 同进程单主 event_guard 原子临界区"]
        V3["用户指标：首段音频 · 掉音 · 打断残留 · 稳定会话"]
        V1 --> V2 --> V3
    end
    subgraph W["实时世界模型 · LingBot / ABot"]
        W1["现状痛点：GPU 未连续化致 CPU 交织；两跳重复拷贝；固定池靠 __del__ 易死锁"]
        W2["改造解法：GPU 连续化前置 + Stage 透传 SHM 句柄 + 显式 release()"]
        W3["用户指标：首块 · 稳态块间隔 · 动作到画面生效"]
        W1 --> W2 --> W3
    end
    subgraph D["离线 Diffusion · Wan / Flux"]
        D1["现状痛点：大结果推高主机与 SHM 峰值；重叠与阻塞混淆；串行校验权重慢"]
        D2["改造解法：分离重叠与阻塞 + 按需 SHM 溢出 + 线程池并发 SHA-256"]
        D3["用户指标：同等质量完成时间 · 吞吐 · 峰值内存"]
        D1 --> D2 --> D3
    end
    V3 --> BASE
    W3 --> BASE
    D3 --> BASE
    BASE["三类路径共用接口契约：① 连续数据格式与强 Schema　② 单主所有权与原子临界区　③ 显式 release() 与按需溢出回退"]
    classDef pain fill:#fff5e8,stroke:#d79a49,color:#6b3b09
    classDef sol fill:#e5f6f0,stroke:#4ea58b,color:#124d42
    classDef base fill:#d9f1eb,stroke:#167966,color:#103c35
    class V1,W1,D1 pain
    class V2,W2,D2 sol
    class BASE base
```

<a id="python-pain"></a>

#### Python 语言与 CPython 运行时的五大痛点

在把架构与算法欠账（如逐块重建滤波器、GPU 漏 `.contiguous()`、重复拷贝）收口之后，vLLM-Omni 在多模态高并发实时场景下依然会撞上 **Python 语言本身与 CPython 运行时的五类结构性痛点**：

| Python / CPython 痛点 | 底层机理 | vLLM-Omni 实测与源码证据 | 能否在纯 Python 内彻底绕开？ |
|---|---|---|---|
| **1. GIL 导致 CPU 密集多路“负扩展”** | CPython 全局解释器锁令多线程字节码与小临时对象创建互斥争抢，线程越多反而越慢 | 44.1 kHz 连续流音频入口用 `ThreadPoolExecutor`：**2 线程吞吐倒退 16.5%，4 线程倒退 30.5%**（`17.9k → 12.4k blocks/s`），而 Rust PyO3 释放 GIL 后 4 线程达 **`32.3×`**（[1.5.7](#measurements)） | **不能**（除非切多进程承担 IPC/状态分裂税，或下沉至释放 GIL 的原生扩展） |
| **2. 单核 `asyncio` 事件循环天花板与雪崩** | WebSocket 收发、JSON 编解码、会话状态机与日志全挤在单一事件循环线程；一旦逼近 90% CPU 无法借用空闲核，微小同步阻塞即引发全量连接掉音雪崩 | 单核全双工摸顶（[1.5.6](#duplex-saturation)）：即使做完 P0 连续流缓存，`C=192` 仍打满 `97.8%` 撞墙（lag P99 `81.0 ms`）；卸载音频后，`C=320` 依然被 **JSON (42.6%) + WS (21.4%) + `asyncio` (21.4%)** 封顶在 ~300 路/核 | **局部缓解后仍有绝对上限**（单核约 300 路；突破需多 Worker 亲和路由或轨道 A 原生事件循环） |
| **3. 高频小块的解释器分发与临时对象税** | 即使核心计算落在 NumPy/C，每个 20 ms 块仍需反复穿过解释器并分配多个短生命周期 `bytes` / `ndarray` / `dict`，放大 CPU 与 GC/RSS 抖动 | 128 路 × 50 Hz = 6,400 次/秒音频入站下，优化后 Python 连续流仍吃掉单核 **54–55% CPU**；Python 3.13 移除 `audioop` 后 G.711 退回纯 NumPy 多轮临时数组分配，单块再增 **+22%**（[1.5.7](#measurements)） | **难以消除**（需整链融合成单次原生零分配调用，即轨道 B `omni-audio-core`） |
| **4. 缺乏编译期所有权与确定性析构（RAII）** | 依赖引用计数与延迟 GC（`__del__`），在异常 traceback 栈帧捕获、协程取消或循环引用时回收时机不可控；无法编译期约束“只读借用”与“写者覆写”互斥 | 一旦从一次性 SHM 升级为有限容量的复用环形池，沿用现有 `_SharedMemoryLease.__del__`（[`ipc.py#L49`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)）会钉死槽位导致死锁 | **靠工程契约规避**（改为显式 `release()` / `on_consumed` 回调 + 按需溢出回退，不靠 GC） |
| **5. 多进程绕开 GIL 带来的跨进程拷贝与 `fork` 税** | 为规避 GIL 拆成 `API / Coordinator / Stage / Worker` 多进程，引发 `fork` 与 CUDA/ZMQ 冲突、重导入沉重依赖栈、大载荷跨跳序列化复制及会话状态难共享 | LingBot 13.71 MiB 经两跳拷贝现状耗时 **`35.63 ms`**、400 MiB 离线载荷高达 **`1305 ms`**；协调器 `runtime.py#L66` 因 `spawn` 重导入被迫用不安全的 `fork` | **可以基本解决**（GPU `.contiguous()` + 跨两跳 SHM 透传压至 **`0.61–2.81 ms`**；轻量 `zmq`-only `spawn` 协调器） |

**痛点边界结论**　把“Python 固有天花板”和“可由架构/GPU 解决的工程问题”分开，就能避免两个极端：第 4、5 类痛点通过 **纯 Python / GPU 架构重构** 即可拿到 12–58× 收益（见 [视频两跳与离线回放](#fig-35)）；真正倒逼引入 Rust 的，是高并发实时流下直接撞上第 1、2、3 类天花板的热点（见 [全双工单核回放](#fig-34)）。

<a id="fig-1"></a>

**图 2　从用户体验反推第一轮工作**

```mermaid
flowchart TB
    A["用户感受到的延迟或容量限制"] --> B["语音 · 首包慢或掉音"]
    A --> C["世界模型 · 画面或动作滞后"]
    A --> D["离线生成 · 完成慢或内存高"]
    B --> E["测流式重采样、编排与发送等待"]
    C --> F["测 GPU 布局、两跳透传与编码重叠"]
    D --> G["测大张量、媒体处理与并行校验"]
    E --> H{"纯 Python / GPU 优化后仍受限？"}
    F --> H
    G --> H
    H -->|是| I["按单域双 crate 做最小 Rust 原型并对拍"]
    H -->|否| J["保留 Python 优化并记录结论"]
    classDef focus fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef check fill:#fff1d3,stroke:#b78120,color:#583e12
    class H check
    class I,J focus
```

<a id="workloads"></a>

#### 频率、单次载荷和并发各自影响什么

本文将进程间通信简称 IPC，共享内存简称 SHM，设备到主机的数据传输简称 D2H。下文的“块”指一次流式交付的音频或视频数据，一个视频块可以包含多帧。

**频率**是每路每秒实际产生的块数。**单次载荷**是一个块在指定传输边界上的字节数。**并发度**要区分连接数、保留状态的会话数、正在执行的请求数和同一批次的请求数。一个连接可以连续产生很多块。

各路速率相近时，某一跳的有效载荷速率约为 `实际出块的路数 × 每路块频率 × 平均每块字节数`。精确值取观察窗口内该跳所有有效字节之和除以时间。内存复制读写流量、协议开销与压缩后网络流量另外统计。本文 MB 按 10⁶ 字节，MiB 按 2²⁰ 字节计算。

| 单路计算示例 | 出块间隔 | 每秒块数 | 每块载荷 | 平均载荷速率 |
|---|---:|---:|---:|---:|
| 全双工 PCM | 250 ms | 4 | 48 kB | 0.192 MB/s |
| 离线视频结果 | 10 s | 0.1 | 400 MB | 40 MB/s |
| 实时世界模型 | 250 ms | 4 | 10 MB | 40 MB/s |

<a id="fig-2"></a>

**图 3　相同的平均带宽可以对应完全不同的传输节奏**（10 秒示例）

```mermaid
flowchart LR
    A["离线视频"] --> B["1 次 × 400 MB"] --> C["400 MB"]
    D["实时世界模型"] --> E["40 次 × 10 MB"] --> F["400 MB"]
    C --> G["平均 40 MB/s"]
    F --> G
    classDef same fill:#d9f1eb,stroke:#167966,color:#103c35
    class G same
```

如果每次都要创建内存段，第二种负载每 10 秒触发 40 次创建。固定开销出现得更频繁，单次延迟和端到端影响仍要分别测量。每 200–300 ms 一块对应约 3.3–5 块/秒。播放帧率、模型每块的去噪步数与出块频率是三个不同量。

**估算载荷要从张量形状开始。** 以 480 × 832、RGB、12 帧为例，连续 `uint8` 数据为 14,376,960 字节，约 13.71 MiB。相同形状的 `float32` 为 54.84 MiB。编码后的 fMP4 大小还取决于内容和编码参数。不能把浮点张量大小直接用作 WebSocket 网络流量。

<a id="why-rust"></a>

### 1.2 为什么选择 Rust 重构？

参考上游 vLLM 的双轨演进实践（见 **[图 19](#fig-30)**：前端 [`vllm-rs`](https://github.com/vllm-project/vllm/tree/main/rust) 与后端内核 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#66862`](https://github.com/vllm-project/vllm/pull/66862)），Rust 在 vLLM-Omni 中承担三类不可替代的价值——**打破 CPU/GIL 天花板**、**原生编译复用上游底座**、以及**终态统一 AR 与 Diffusion 控制面**：

- **进程内整层控制内核与自闭环热点（轨道 B）**　必须把整段热点或整层状态机收进 Rust（无高频逐元素 FFI 穿越、无 Python 镜像可变状态），在输入独占或只读时释放 GIL。上游早期 [`#40459`](https://github.com/vllm-project/vllm/pull/40459) 只用 PyO3 包 `BlockPool` 却把上层协调留在 Python，最终因 FFI 碎片调用被整层下沉的 `#72875` / `#66862` 取代。遵循这一范式，Omni 短期先用几十行 Python/GPU 修复拿走即时收益（P0），再按实测过关顺序将 `omni-audio`（P1）、上游 AR 调度/`vllm-kv-cache` 适配与 `omni-worldkv`（P2）以及 `omni-diffusion-scheduler`/`omni-stage-connector`（P3 终态）整层迁入轨道 B，让后端控制面与主仓彻底统一。
- **与上游 `vllm-rs` 同构的单端口前端与多阶段编排（轨道 A）**　上游已在 2026-12-15 通过 [`#72769`](https://github.com/vllm-project/vllm/pull/72769) 将 `VLLM_USE_RUST_FRONTEND` 默认值切为 `auto`，并正在通过 [`#74422`](https://github.com/vllm-project/vllm/pull/74422) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 暴露 `Server::router_extension` 单端口扩展入口，且主干已内置 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) 以及推进中的 `/v1/realtime`（[`#53452`](https://github.com/vllm-project/vllm/issues/53452)）和可插拔多模态处理器（[`#73214`](https://github.com/vllm-project/vllm/pull/73214)）。选用 Rust 才能把上游前端与 Omni 的多模态路由、`Multi-Stage DAG` 编排和集群协调编译进同一个单端口二进制 `vllm-omni-rs`，彻底消除额外代理跳数。
- **明确边界与风险**　Rust 绝不接管 538k 行 PyTorch 模型执行层（`Python Worker & Model Runner` 永久留 Python），也不重复造底层设备与算法轮子（CUDA Graph、Triton、厂商 RDMA、OpenSSL、PyAV/NVENC 继续作为原生库复用）；同时必须将 `panic = "unwind"` 的轨道 B 与 `panic = "abort"` 的轨道 A 物理隔离在两个独立 Cargo Workspace。

| 方案 | 适用阶段与定位 | 需要承担的成本 |
|---|---|---|
| 纯 Python / NumPy / PyTorch / 成熟 C 媒体库 | **P0 即时止损基线**（GPU 连续化、句柄透传、音频缓存、多线程 `hashlib`/`copy_`）与**永久执行层**（`Worker & Model Runner` + 设备库） | 解释器对象分配、高并发 `asyncio` 调度上限与跨语言控制面割裂仍存在 |
| Cython 或 C++ 扩展 | 已有 C/C++ 设备驱动、自定义 GPU/RDMA 算子 | 特定构建链、ABI、手动内存管理与多平台测试 |
| 独立代理服务（如自建 Go / Tokio 网关） | 无状态边缘 L7 代理（**本方案明确放弃**） | 额外网络跳数、端口治理、跨进程打断状态脑裂，与上游 `#74449` 单监听方向冲突 |
| **双轨全 Rust 控制面（轨道 A + 轨道 B）** | **终极目标架构（见图 20）**：复用上游已合入/进行中 Rust 底座，Omni 增量补齐多阶段编排、媒体流、Diffusion 调度、WorldKV 与连接控制面 | 双 Workspace 构建（`abort` vs `unwind`）、Schema 防漂移门禁、差分 fuzzing 与上游同步成本 |

实测（第 1.5 节）用于回答**“先做哪一层 ROI 最高（P0→P1→P2→P3 排序）”**，而双轨全 Rust 架构（第 3 章图 19/20）用于回答**“系统演进到终态如何与主仓保持一致、彻底消除控制面语言割裂”**。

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

#### 1.3.3 vLLM-Omni 自身三类场景实测收益与分阶段落地排序

| 重构方向 | 本轮实测与源码证据（`H200-why` · Xeon 8480C + NVIDIA L20X） | 落地节奏（P0 即时收益 → P1–P3 终态收敛） | 仍需验证 |
|---|---|---|---|
| **实时世界模型 · 视频两跳与 Diffusion 调度** | 真卡两跳实测（13.71 MiB，剔除 10 块预热）：现状 A 总就绪 P50 **`35.63 ms`**（GPU+D2H 6.97 + 第一跳 14.59 + 第二跳 `tobytes()` ZMQ 14.12）；**纯 Python/GPU** 透传 `B2` 压至 **`2.81 ms`（12.7×）**，锁页直写透传 `B3` 压至 **`0.61 ms`（58.1×）**；PyAV `libx264` 软编占 **`45.6–401.7 ms`** | **P0 先拿 58× 收益**：GPU `.contiguous()` + 去 `tobytes()` + 透传句柄 + NVENC 编码调优；**P2/P3 终态统一**：传输底座复用上游 `vllm-shm-object-storage` 并扩展跨跳透传，Diffusion 调度与长时记忆由 `omni-diffusion-scheduler` + `omni-worldkv` 统一收进轨道 B Rust | 多卡 DP MPSC 并发、慢消费者回退率与 LingBot 完整客户端 WebSocket 到达 P99 |
| **全双工语音 · 音频与高并发** | 修正旧 `ctypes` 标量偏差后，**`PyO3 + -C target-cpu=native`（AVX-512/AVX2）** 固定分块反超优化 NumPy **`2.0–2.9×`**（44.1 kHz `16.36 → 7.91 μs`）；真实连续流整链融合（Base64+G.711/PCM16+FIR）相对 Python 连续流提速 **`6.3–13.8×`**，4 线程 GIL 压测达 **`32.3×`**；真实单核 APIServer 摸顶：`A` 在 C64 撞墙（上限 ~45 路），`B` 扩至 ~145 路（C192 撞墙，`py-spy` 示音频仍占 **54–55%**），`C_audio` 将 C128 CPU 腰斩（`85.0% → 42.7%`）并扩至 **~300 路** | **P0 落地 Python 连续流缓存 + 消除 `journal` 重复 JSON 序列化**；**P1 首个 Rust 模块 `omni-audio-core` 立项落地**（已通过 `B → C` 门槛），终态并入轨道 A `omni-media-pipeline` | 8 卡共享单前端的真实 MiniCPM-o 多实例并发、端到端打断残留音频与 `audio_rtf` |
| **离线 Diffusion、跨阶段连接与冷启动** | 补齐三项实测：① `400 MiB` 两跳经纯 Python 按需 SHM 透传 + 8 线程 `torch.copy_` 从 **`1305.1 ms` 降至 `73.9 ms`（17.7×，5.68 GB/s）**；② 81 帧 720p 浮点帧（854.3 MiB）零拷贝 PyO3 SIMD 仅比 4 线程 NumPy 快 **`1.50×`**（`116.4 → 77.8 ms`，仅省 `38.6 ms`）；③ 6.37 GiB 真实权重 + 4 GiB 本地分片用 Python `ThreadPoolExecutor` + `hashlib.sha256` 跑出 **`6.07–8.43 GB/s`（5.7–8.3× 线性扩展）** | **P0 先在 Python/GPU 拿走 17.7× 与 8.43 GB/s**：大载荷按需 SHM 透传 + 多线程 `copy_`、浮点帧前移 GPU 量化（砍 75% PCIe）；**P3 终态收口**：由 `omni-stage-connector + omni-host-runtime` 统一承接 SHM/RDMA/Mooncake 路由、内存池与权重校验调度（底层仍调 OpenSSL / 厂商 RDMA，不重写密码学和设备驱动） | 真实离线作业中异步输出重叠占比与冷盘首次读取带宽 |
| **前端接入、多阶段编排与集群协调** | 单核摸顶 `py-spy` 显示：用 Rust 削掉音频后，在 `C=320` 撞墙的新瓶颈为 **JSON 编解码 `42.6%`（含 `DuplexEventJournal` 二次 `json_byte_len`）+ WebSocket 协议 `21.4%` + `asyncio` 循环 `21.4%`**；协调器 `runtime.py#L66` 已有轻量 `spawn` TODO | **绝不另起独立代理 `omni-gateway`**：P0 短期修 `journal` 重复 JSON 估算并拆轻量 `spawn` 协调器；**P2→P3 终态并入轨道 A 单端口二进制 `vllm-omni-rs`**（组合上游 `#74449` + 新增 `omni-api-routes` / `omni-orchestrator` / `omni-coordinator` / `omni-wire-schema`） | 上游 `#74449` / `#53452` 稳定进度及 C32/C64/C128 真实 GPU 多实例全链路 profile |

**证据口径**　上游主仓数据直接引用对应 PR / RFC 的实测基准（截至 2026-12-16）；vLLM-Omni 自身数据全部来自 **`H200-why`（Intel Xeon Platinum 8480C + NVIDIA L20X 143,771 MiB）** 上基于 `vllm-omni@1729151118` 的可复现重测（Python 3.12.13、NumPy 2.2.6、PyTorch 2.14.0+cu130、Rust 1.100.1 / PyO3 0.24.2 `-C target-cpu=native`），所有稳态统计均剔除预热并报告 P50/P95/P99，原始探针与 JSON 全部归档于 [`benchmarks/`](https://github.com/amy-why-3459/vllm-omni-rust-design/tree/main/benchmarks)。两组证据共同支撑了我们的分阶段排序：**先在 P0/P1 拿走 Omni 自身 58× / 17.7× / 13.8× 最大即时收益，再在 P2 随上游定稿直接继承主仓前端（3–10×）与内核调度/KV（5–44×）红利，最后在 P3 完成 Diffusion 调度与跨阶段连接面的全 Rust 一致性收口**。

<a id="scale"></a>

### 1.4 代码库体量与热路径分布

在 `vllm-omni@1729151118` 中，按 Git 跟踪的 `vllm_omni/` 下全部 `.py` 文件统计物理行，含空行与注释，不含测试、文档和外部依赖。下表按目录互斥分组，并映射到 **[图 20](#overall)** 的终态归属：

| 模块目录 | 文件数 | 物理行数 | 终极目标架构归属与落地阶段 |
|---|---:|---:|---|
| `diffusion/models`、`model_executor/models` | 1,476 | 538,562 | 占 **58.4%**，**永久保留在 `Python Worker & Model Runner`**（含 GPU `.contiguous()`、Pinned DMA 等设备侧优化） |
| `entrypoints`、`protocol` | 195 | 61,496 | **终态迁入轨道 A Rust**（复用上游 `vllm-cmd/server/chat` + 新增 `omni-api-routes` / `omni-media-pipeline` / `omni-wire-schema`，P1→P2）；仅留薄启动器 `frontend_selection.py` |
| `engine` | 82 | 50,329 | **终态迁入轨道 A `omni-orchestrator`**（Multi-Stage DAG 与单主全双工状态机，P2→P3）；P0 先打通跨跳透传与 `journal` 去重 |
| `distributed/omni_connectors`、`distributed/omni_coordinator` | 35 | 15,574 | **终态迁入 Rust**（传输底座复用扩展上游 `vllm-shm-object-storage`，控制面迁入 `omni-stage-connector` 与 `omni-coordinator`，P3）；P0 先做轻量 Python `spawn` 与 `bisect` 池 |
| `core/sched`、`core/prefix_cache`、`diffusion/sched`、`host_weight_runtime` | 36+ | 16,850+ | **终态全部迁入轨道 B Rust**：AR 调度与离散 `PrefixCache` 复用上游 `#66862` / `#72882`（P2）；新增 `omni-worldkv`（P2）、`omni-diffusion-scheduler` 与 `omni-host-runtime` 校验调度（P3，底层仍调 OpenSSL） |
| 其余目录（Runner/Executor/工具） | 840 | 238,670 | `Worker` / `Model Runner` / GPU 执行器留 Python，纯控制与协议工具随双轨逐步收敛至 Rust |
| **合计** | **2,664** | **921,481** | **58.4% 模型层永久留 Python，其余控制与编排层在终态全部与主仓对齐收口至 Rust** |

<a id="paths"></a>

### 1.5 全双工基线与三类场景的瓶颈分析

先确认系统允许的并发方式和数据实际走过的进程，再用历史采样与本轮对照判断哪些问题应先用纯 Python / GPU 修复、哪些才需要进入 Rust 候选评估。[直接查看本轮实测结果](#measurements)。

<a id="workloads-2"></a>

#### 1.5.1 世界模型可以同时做什么

下表限定于仓库所列部署方案。Stepwise 指一个请求持续产生多个块，Tick 指一次请求推进一个块。一个 rollout 是从开始到结束的一段连续生成。

| 能力 | 当前证据 | 对评估的影响 |
|---|---|---|
| 同时接入多个 WebSocket | [视频处理器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/serving_video_output_stream.py#L171)为每条连接创建状态和队列 | 建立连接不能证明后台已开始生成 |
| 同时保留两份会话状态 | [LingBot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L887) 与 [ABot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/abot_world/pipeline_abot_world.py#L619) 声明上限为 2，实际还受可用显存限制 | 可以验证状态隔离、内存占用与交替执行 |
| 同一副本执行两个 Paged KV 请求 | [初始化](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L263)限制 `max_num_seqs=1`，[逐步执行](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L763)再次检查 | 单副本 Stepwise 按单路生成验收，后续请求可能排队 |
| 同一请求使用多张卡 | 例如 [Hy-Nomas AR](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/hy_nomas_ar.yaml#L8) 使用两卡序列并行，仍配置一个请求；另需考虑多卡 DP 并发（[multiproc_executor.py#L539](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/executor/multiproc_executor.py#L539)） | 单请求并行度与用户并发数分别报告，传输层不能锁死单写者 |
| 多副本与多种 KV 后端 | [Tick Consumer](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/consumer.py#L112)要求一个副本。[Noisy KV](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L702)有独立批处理分支 | 限制按入口和后端说明，不能推广到所有 Diffusion 模型 |
| 实时视频压测 | [realtime-video CLI](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/cli/benchmark/cli_args.py#L688)要求 `--max-concurrency 1` | 多实例实验需另设流量发生器，并记录每路实际出块时间 |

<a id="fig-3"></a>

**图 4　两个客户端接入同一个 Stepwise 副本时的典型顺序**（假定请求均被接收，未发生取消或抢占）

```mermaid
sequenceDiagram
    participant A as 客户端 A
    participant S as 调度器
    participant W as 单副本 Runner
    participant B as 客户端 B
    A->>S: 开始生成 A
    S->>W: 运行 A 的 rollout
    W-->>A: 经服务端返回 A0
    B->>S: B 已连接并提交
    Note over S,W: 当前唯一运行名额仍由 A 占用
    W-->>A: A1、A2 等后续块
    W-->>S: A 结束并释放名额
    S->>W: 调度 B
    W-->>B: 经服务端返回 B0
```

[调度器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/sched/base_scheduler.py#L214)优先调度运行中的请求，再按剩余容量从等待队列取请求。[LingBot Stepwise 配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/lingbot_world_v2_stepwise.yaml#L15)和 [ABot 配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/abot_world_stepwise.yaml#L16)均只给一个运行名额。曾验证的 `A0 → B0 → A1 → B1` 交替执行证明了会话隔离，不能据此承诺两路同时实时出块。

<a id="workloads-3"></a>

#### 1.5.2 同一个模型也要区分部署配置

<a id="fig-4"></a>

**图 5　ABot 历史记录中的解码器差异**（H200 单卡，BF16，512 × 832，单位 ms，数值越低越快）

```mermaid
xychart-beta
    title "ABot Stepwise 历史 CPU 就绪时间"
    x-axis ["Wan 首块", "TAE 首块", "Wan 稳态", "TAE 稳态"]
    y-axis "毫秒" 0 --> 950
    bar [606.3, 870.7, 611.9, 295.3]
```

[2026-09-21 的 ABot 记录](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/recipes/ACVLab/ABot-World.md#L264)中，完整 Wan 解码器首块为 606.3 ms，稳态中位数为 611.9 ms。TAEW2.2 首块为 870.7 ms，稳态为 295.3 ms。换用轻量解码器后，首块更慢、稳态更快。这是历史 CPU 就绪口径，不能代替当前版本的客户端到达时间，更不能据此估算 IPC 占比。

[WorldKV](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L670)也要单列。当前 LingBot Stepwise 配置未设置 `model_config.worldkv`。开启检索时需记录 `bank_bytes`、检索帧数、注意力并行方式及回访轨迹。Hy-Nomas 回滚和 Cosmos3 多传感器处理各自建立用例，避免把几个模型的可选功能合并成一条默认路径。

<a id="paths-1"></a>

#### 1.5.3 世界模型的两次进程间传输与两个立即可修的拷贝点

下面以 LingBot 的 `/v1/realtime/video`、常规像素输出、独立 Diffusion Stage 子进程和多进程 Worker 为例。核对源码后可以看到，在动任何 Rust 代码之前，路径上已有**两处高成本冗余拷贝**：一是 Worker 在 GPU 上 `.permute()` 后未 `.contiguous()`，落主机后在 CPU 上逐通道拷贝 14 MiB；二是 Stage 不消费像素却把数组从 SHM 读出后，又在第二跳经 `arr.tobytes()` 整块拷贝进 ZMQ。

<a id="fig-5"></a>

**图 6　LingBot 单块视频的现状拷贝点与透传目标**（蓝色为设备侧，橙色为现状拷贝热点，绿色为目标跨跳透传路径）

```mermaid
flowchart TB
    A["Worker · DiT 与 VAE"] --> B["设备侧量化 uint8（补 .contiguous() 免 CPU 交织）"]
    B --> C["D2H 到主机缓冲区"]
    C --> D["第一跳 · 写入共享区，发小句柄"]
    D --> E["Stage · 仅透传句柄，不解包像素"]
    E -.->|现状瓶颈：tobytes + ZMQ 整块拷贝| F["第二跳 · 元数据 + 句柄经 ZMQ 转发"]
    D -.->|目标：跨两跳直达消费端| G["API 进程 · 校验句柄、编码封装并显式释放"]
    F --> G
    G --> H["WebSocket 发送，客户端接收"]
    classDef device fill:#ddecfb,stroke:#3974a3,color:#123b60
    classDef hop fill:#fff0d9,stroke:#bd7825,color:#693e10
    classDef pass fill:#d9f1eb,stroke:#167966,color:#103c35
    class A,B device
    class D,F hop
    class E,G pass
```

| 路段 | 当前代码行为 | 直接影响设计的优化结论 |
|---|---|---|
| 解码与设备搬运 | [`_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L361-L378) 在 GPU 上 `.permute(1, 2, 3, 0)` 后**未调用 `.contiguous()`** 即 `.cpu().numpy()`，随后在 CPU 上用 3 次通道循环整块拷贝交织 14 MiB 数组 | **P0 纯 GPU 修复**：在 GPU 侧补 `.contiguous()`（或让编码器直接消费 planar），先消灭一次完整 14 MiB CPU 读写拷贝，无需 Rust |
| Worker → Stage（第一跳） | 常规像素以 [`payload.video`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2417) 返回。大数组经 [`_ndarray_to_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) 动态建段，[接收时复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)后释放 | 若第一跳优化后在 Stage 边界又被迫整块复制进第二跳，第一跳借用收益将被抵消；必须按两跳整体设计 |
| Stage → 编排进程（第二跳） | [StageDiffusionProc](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L484) 经 `OmniMsgpackEncoder` 发送，[`_encode_ndarray`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109-L118) 调用 `arr.tobytes()`（而旁边 `_encode_tensor` 已用 `memoryview`），再整块经 ZMQ 拷贝至 [StageDiffusionClient](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) | **P0 首要任务**：修掉 `arr.tobytes()`，并优先验证同机下 **Stage 透传 SHM 句柄直达 API 编码端**；单阶段同机部署亦应评估是否需要三进程链 |
| 封装与发送 | [流式编码器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057)接受 `uint8`，[`media_utils.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/utils/media_utils.py#L29-L43) 与 [`stage_diffusion_proc.py`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L625) 已有显式消费释放回调（`on_consumed` / `release_streaming_output`） | 编码完成时通过**显式释放回调**归还共享区槽位，不依赖 Python `__del__` / GC；并禁止在实时视频前再加独立网关造成三跳。[真卡两跳与编码实测见 1.5.8](#shm-results) |

<a id="paths-2"></a>

#### 1.5.4 大于 1 MB 的对象到底走哪条路

<a id="fig-6"></a>

**图 7　现有 `diffusion/ipc.py` 的简化分支**（仅展示支持的数组和张量）

```mermaid
flowchart TB
    A["数值数组或 Tensor"] --> B{"超过阈值？"}
    B -->|否| C["内联，必要时先转 CPU"]
    B -->|是| D{"可注册直写？"}
    D -->|普通数组或其他张量| E["普通主机路径，必要时 D2H"]
    D -->|已启用且满足全部条件| I["注册 SHM 并由设备写入"]
    E --> F["复制到普通 SHM"]
    F --> J["接收端复制后释放映射"]
    I --> K["接收端借用视图，保留映射"]
    classDef active fill:#dcf3e9,stroke:#218169,color:#164b3b
    classDef option fill:#fff1d3,stroke:#b78120,color:#583e12
    class E,F,J active
    class I,K option
```

- **阈值**取自 [IPC 常量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L35)。张量比较视图与底层 storage 字节数的较大值，数值数组比较 `nbytes`。对象数组不走原始字节共享。
- **注册条件**由[传输配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/data.py#L965)、[Worker 异步输出线程](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/worker/diffusion_worker.py#L1995)和[设备检查](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L255)共同决定。`enable_registered_shm` 默认关闭，且只对选定视频张量生效。常规 [Stepwise 同步返回](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/worker/diffusion_worker.py#L1948)未传该选项。
- **借用机制的适用边界**：现有 `_SharedMemoryLease.__del__`（[`ipc.py#L49`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L49)）之所以不会死锁，是因为每次创建的一次性 SHM 已 `unlink`、不存在固定槽位上限。一旦改为有限容量的复用池，就不能再靠 `__del__` 归还槽位，必须改为显式释放。
- **现有异步能力**见[异步输出设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/feature/async_diffusion_output.md)。请求模式可将计算结束与输出就绪分开。已经和下一次计算重叠的工作，不能再次作为可全部节省的时间。
- **另一个共享内存入口**是跨 Stage 的 [SharedMemoryConnector](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/connectors/shm_connector.py#L300)。它与 Worker 结果通道协议不同，后续演进应统一对照上游 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) 的单写多读环形缓冲语义，避免在仓库内维护多套互不兼容的 SHM 协议。

<a id="paths-3"></a>

#### 1.5.5 离线 Diffusion 的统计边界

离线图像、完整视频、分阶段 DiT 和 VAE 的传输次数不同。按模型、部署拓扑、输出类型和分辨率组织样本。100–600 MB 可作为压力测试区间，各类样本的占比按实际请求分布设定。

<a id="fig-7"></a>

**图 8　端到端等待时间与后台工作如何重叠**（示意顺序，各段宽度没有时间含义）

```mermaid
sequenceDiagram
    participant G as GPU Worker
    participant O as 输出线程
    participant S as Stage
    participant A as API
    G->>O: 请求 A 计算完成，交付完成事件
    par 设备可以继续工作
        G->>G: 若可调度则计算 B
    and 主机继续处理 A
        O->>O: 等待事件并搬运、打包
        O-->>S: A 的输出就绪
        S-->>A: 传递 A 的结果
        A->>A: 转换、编码和封装
    end
```

第一轮分别测冷启动、首个请求、热态生成、结果返回。对大权重校验，源码 [`store.py#L877`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877) 只是串行遍历文件调用 `_sha256_fd`——由于 CPython 的 `hashlib.sha256` 底层是 OpenSSL C/SHA-NI 且在缓冲 ≥ 2048 字节时释放 GIL，用 Python `ThreadPoolExecutor` 按分片并行校验即可吃满存储带宽，无需 Rust。对视频记录 [Base64 参考视频解码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L355) 与[浮点帧平面转换](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L729)是否实际命中。去噪主体留在现有执行栈。[离线大载荷、浮点帧与权重 SHA-256 实测见 1.5.9](#offline-results)。

<a id="paths-4"></a>

#### 1.5.6 全双工语音基线与单核并发摸顶压测

历史 MiniCPM-o 4.5 实验采用 16 路实时会话、单卡、CUDA MPS、[部署配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml)，已移除历史张量反复拼接及 WebSocket deflate 干扰。

**实机核实与原基线局限**　经在 `H200-why` 实机复核，`NVIDIA L20X（143,771 MiB，驱动 570.133.20）` 即为该机真实 GPU 报告名，原始 trace 亦保留于实验机本地（非采集错位）。但该 16 路历史样本存在更本质的决策局限：**APIServer 仅消耗 `42.6%` 单核 CPU，根本尚未打到 Python 前端瓶颈**，无法据此判断多卡共享单入口（C64–C256）时的真实天花板。

| 进程 | CPU 占用 | 60 s RSS 增量 | 20 s 内 GIL 持有 / 等待 |
|---|---:|---:|---:|
| APIServer 与编排 | 42.6% | 20.8 MiB | 4103 / 665 ms |
| Stage 0 · Thinker | 85.5% | 289.7 MiB | 6311 / 887 ms |
| Stage 1 · Talker | 43.7% | 118.1 MiB | 3760 / 2011 ms |
| Stage 2 · Code2Wav 两个副本 | 16.5% / 17.0% | 79.7 / 26.3 MiB | 2533–2751 / 167–185 ms |

<a id="fig-8"></a>

**图 9　16 路语音各进程 CPU 占用**（`H200-why` 单卡 `/proc` 采样 62 s，APIServer 远未打满）

```mermaid
xychart-beta
    title "CPU 占用 · 16 路单卡基线"
    x-axis ["API", "Thinker", "Talker", "Wav 0", "Wav 1"]
    y-axis "百分比" 0 --> 100
    bar [42.6, 85.5, 43.7, 16.5, 17]
```

<a id="fig-9"></a>

**图 10　16 路 APIServer 的 304 个采样点**（`py-spy` 12 s，100 Hz，按该进程样本数计算）

```mermaid
pie showData
    title APIServer 样本分布（16 路单卡）
    "编排与状态处理" : 152
    "asyncio 事件循环" : 56
    "WebSocket、JSON 与 Base64" : 48
    "输出处理" : 28
    "ZMQ 与序列化" : 20
```

**对架构拆分的关键反推**　图 10 恰恰说明了为什么**不应把 WebSocket 单独拆成独立代理 `omni-gateway`**：编排与状态处理占 **50.0%**，`asyncio` 占 **18.4%**，而 WebSocket / JSON / Base64 仅占 **15.8%**（其中 Base64 占 30 样本 ≈ 9.9%）。如果只把这 15.8% 拆进独立 Rust 进程，占 50% 的编排仍留在 Python，Python 编排进程依然要在每个音频块上被新增的 UDS/TCP IPC 唤醒，极可能出现**总 CPU 不降反升**，同时打断原进程内的原子失效保护。

- Stage 0 的 741 个样本中，设备执行与模型封装 317 个，采样路径 282 个，音频特征提取 102 个，调度器 38 个，IPC 2 个。该配置未启用[已有增量 Fbank](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L346)。
- Stage 1 热点涉及采样与小算子发射。Stage 2 的大量样本处于轮询或等待。等待占比不能直接折算为加速空间。
- 20 s GPU Busy 为 65.90%（CUPTI 时间并集），NVML 均值为 65.23%，`audio_rtf` 为 0.99。GPU 空闲受实时节拍、阶段依赖和模型行为影响，不能全归因于 GIL。`audio_rtf` 与 `busy_rtf` 分开报告。

<a id="duplex-saturation"></a>

**本轮新增 · 全双工 APIServer 单核并发摸顶压测（真正打到 Python 瓶颈）**　为剥离 GPU 算力上限、直接测出 Python 前端在何处撞墙，我们在 `H200-why` 上将单进程 `FastAPI + Uvicorn` 固定在 **1 个物理核（Xeon 8480C CPU 32，关闭 `ws_per_message_deflate` 排除 zlib 干扰）**，直接加载 `vllm-omni@1729151118` 真实的 `DuplexOutputBuffer`、`DuplexSessionAttachmentRegistry`、`DuplexEventJournal`、`event_guard` 与每 4 秒 `delivery.invalidate` 打断逻辑，独立核（CPU 0–31）运行客户端施加 **50 Hz 入站（20 ms 24 kHz PCM16 Base64 → 16 kHz f32le）+ 4 Hz 出站（250 ms，48 kB PCM → 64 kB Base64 JSON + 序列 ACK）**，2 s 预热 + 8 s 稳态采样，逐档从 `C=16` 拉到 `C=384`（[`duplex_server.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_server.py) · [`duplex_saturation.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/duplex_saturation.json)）：

| 并发会话数 | A · 现状 Python（逐块重建滤波器） | B · P0 Python（连续流缓存） | C_audio · B + Rust PyO3/SIMD 融合音频 |
|---:|---|---|---|
| **C=16** | CPU `32.6%` · lag P99 `1.1 ms` · 100% 交付 | CPU **`13.1%`** · lag P99 `1.0 ms` · 100% 交付 | CPU **`6.1%`** · lag P99 `1.3 ms` · 100% 交付 |
| **C=32** | CPU `68.2%` · lag P99 `1.4 ms` · 100% 交付 | CPU **`24.7%`** · lag P99 `0.8 ms` · 100% 交付 | CPU **`11.6%`** · lag P99 `1.0 ms` · 100% 交付 |
| **C=64** | **CPU `99.5%` 撞墙** · lag P99 `92.9 ms` · 出站掉至 `79.5%`（间隔 P99 `626 ms`） | CPU **`45.4%`** · lag P99 `0.9 ms` · 99.9% 交付 | CPU **`22.2%`** · lag P99 `0.9 ms` · 100% 交付 |
| **C=128** | （C96 已崩溃：出站仅 `28.3%`，间隔 P99 `1225 ms`） | CPU **`85.0%`** · lag P99 `1.5 ms` · 100% 交付 | CPU **`42.7%`**（腰斩）· lag P99 `1.3 ms` · 100% 交付 |
| **C=192** | — | **CPU `97.8%` 撞墙** · lag P99 `81.0 ms` · 出站掉至 `80.2%`（间隔 P99 `612 ms`） | CPU **`62.1%`** · lag P99 `2.1 ms` · 99.9% 交付 |
| **C=256** | — | **CPU `99.6%` 雪崩** · lag P99 `589 ms` · 出站掉至 `38.5%` | CPU **`80.8%`** · lag P99 `7.5 ms` · 99.9% 交付 |
| **C=320** | — | — | **CPU `95.6%` 临界** · lag P99 `13.0 ms` · 99.2% 交付 |
| **C=384** | — | — | **CPU `99.3%` 撞墙** · lag P99 `52.8 ms` · 出站掉至 `90.7%` |
| **单核稳态上限** | **~45 路** | **~145 路（P0 提速 3.2×）** | **~300 路（相对 B 再翻倍 2.1×）** |

<a id="fig-32"></a>

**图 11　单核全双工 APIServer 在 C64 与 C128 下的 CPU 占用对比**（`ws_per_message_deflate=False`，单位 %，越低越充裕）

```mermaid
xychart-beta
    title "单核 APIServer CPU 占用（%）"
    x-axis ["A · C64(撞墙)", "B · C64", "C · C64", "B · C128", "C · C128"]
    y-axis "CPU 占用（%）" 0 --> 110
    bar [99.5, 45.4, 22.2, 85.0, 42.7]
```

<a id="fig-34"></a>

**图 12　全双工语音高并发（C=128 单核）Python 痛点与重构后流水线回放**（上区为现状音频/双次 JSON/事件循环饱和掉音痛点，中轴为四阶段改造契约，下区为 P0 + 轨道 B 融合后的低占用平稳回放；独立高清 SVG 渲染）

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

**撞墙点 `py-spy` 叶子栈归因（回答“Python 到底死在哪”）**：

| 撞墙配置（100 Hz 叶子栈采样） | 音频 Base64 + 重采样 | JSON 编解码 | WebSocket 协议帧 | `asyncio` 事件循环 | `journal` / `delivery` 逻辑 |
|---|---:|---:|---:|---:|---:|
| **B（P0 Python）@ C=128（620 样本）** | **55.0%** | 15.6% | 11.3% | 14.2% | 3.9% |
| **B（P0 Python）@ C=192 撞墙（698 样本）** | **54.0%** | 22.5% | 10.5% | 10.5% | 2.6% |
| **C_audio（B + PyO3 音频）@ C=320 临界（687 样本）** | **10.9%** | **42.6%** | **21.4%** | **21.4%** | 3.6% |

**三条直接决定架构的硬结论**：
1. **P0 纯 Python 连续流缓存拿走第一段 3× 扩容（~45 → ~145 路/核）**，并顺手暴露出一个新 P0 热点：[`DuplexEventJournal.record()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L120) 每帧都对含 64 kB Base64 音频的完整 dict 调一次 `json_byte_len()`（而相邻 [`delivery.py#L136`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L136) 已跳过 `delta` 直接计长），导致 `json.encoder.iterencode` 重复序列化两次。先在 Python 侧补齐这一刀（10 行），可立刻再砍掉相当比例的 JSON 开销。
2. **轨道 B 融合音频（`omni-audio-core`）在高并发下具备真实、决定性的端到端收益**：即便做了 P0 连续流缓存，音频仍吃掉单核 APIServer 的 **54–55% CPU**；换成 Rust PyO3+SIMD 融合内核后，`C=128` CPU 从 `85.0%` 腰斩至 `42.7%`，单核安全上限翻倍到 **~300 路**。
3. **轨道 A 单端口 Rust 前端（`vllm-omni-rs`）的真实触发边界现已量化**：用 Rust 音频把单核推到 ~300 路后，新瓶颈 85% 集中在 `JSON (42.6%) + WebSocket (21.4%) + asyncio (21.4%)`。若单机仅 16–64 路（如单卡部署），P0 Python 绰绰有余；只有 **多卡共享单入口或单进程需突破 >300 路/核** 时，才有必要推进轨道 A 上游 `#74449` 单端口 Rust 前端。

<a id="measurements"></a>

#### 1.5.7 本轮实测一 · 高频音频公平对拍、整链融合与 GIL 瓶颈

**问题**　初版探针里 Rust 慢于优化 NumPy 6–33%，究竟是语言上限还是探针写法偏差？在真实连续流融合入口与多线程 GIL 竞争下，Python 和 Rust 的真实差距有多大？

在 `H200-why`（Intel Xeon Platinum 8480C，支持 AVX-512F / AVX2 / FMA）上固定 CPU 32，剔除 **50 块预热**后统计 **500 个 20 ms 稳态块**（Python 3.12.13、NumPy 2.2.6、Rust 1.100.1 + PyO3 0.24.2 `RUSTFLAGS="-C target-cpu=native"`，`panic="unwind"`）。

**对照 A · 修正偏差后的固定分块 20 ms 重采样（单核 P50 / Mean，单位 μs/块，越低越好）**：

| 输入 → 16 kHz | A · 现状函数 | B1 · 复用滤波器 | B2 · 预计算 NumPy | C_old · 旧 `ctypes` 标量 | **C_new · PyO3 + SIMD 无分支** | C_new 相对 B2 提速 |
|---|---:|---:|---:|---:|---:|---:|
| **24 kHz** | 248.75 / 249.85 | 77.31 / 80.12 | 14.67 / 14.83 | 15.31 / 15.42（+4.0%） | **5.02 / 5.08**（≤1 LSB） | **2.92×** |
| **44.1 kHz** | 917.21 / 910.47 | 83.93 / 84.43 | 16.20 / 16.36 | 20.67 / 20.81（+27.2%） | **7.82 / 7.91**（≤1 LSB） | **2.07×** |
| **48 kHz** | 234.51 / 239.17 | 64.68 / 64.98 | 16.92 / 17.03 | 21.69 / 21.80（+28.0%） | **8.58 / 8.64**（≤1 LSB） | **1.97×** |

<a id="fig-28"></a>

**图 13　修正 SIMD 与 PyO3 后，优化 NumPy 与 Rust 原型耗时对比**（500 稳态块均值，单位 μs/块，越低越好）

```mermaid
xychart-beta
    title "固定分块 20 ms：优化 NumPy vs Rust PyO3+SIMD"
    x-axis ["24k NumPy", "24k Rust", "44.1k NumPy", "44.1k Rust", "48k NumPy", "48k Rust"]
    y-axis "μs / 块" 0 --> 20
    bar [14.83, 5.08, 16.36, 7.91, 17.03, 8.64]
```

**对照 B · 真实连续流入口整链融合（`Base64 + PCM16/G.711 μ-law + 连续流多相 FIR → f32le`，对照 `audio.py#L171`）**：

| 真实入口格式（20 ms 块） | A · 现状 `convert_input_audio` | B · Python 连续流（`audioop` / Py3.13 纯 NumPy） | **C · Rust PyO3+SIMD 整链融合** | C 相对 B 提速 | 连续波形最大误差 |
|---|---:|---:|---:|---:|---:|
| **PCM16 24 kHz → 16 kHz** | 259.92 μs | 50.79 μs（P99 57.0） | **6.19 μs**（P99 8.7） | **8.2×** | 0.012 LSB |
| **PCM16 44.1 kHz → 16 kHz** | 936.75 μs | 56.69 μs（P99 64.5） | **9.03 μs**（P99 14.3） | **6.3×** | 0.008 LSB |
| **G.711 μ-law 8 kHz → 16 kHz** | 256.68 μs | 48.83 μs（Py3.13 无 `audioop` 回退 **59.54 μs**） | **4.32 μs**（P99 4.8） | **11.3×（Py3.13 达 13.8×）** | 0.012 LSB |

**对照 C · 多线程并发 GIL 竞争压测（44.1 kHz 连续流入口，NUMA 0 多核 `ThreadPoolExecutor`）**：

| 工作线程数 | Python 连续流吞吐（blocks/s） | Python 扩展比 | Rust PyO3 `allow_threads`（blocks/s） | Rust 扩展比 | Rust / Python 倍数 |
|---:|---:|---:|---:|---:|---:|
| **1 线程** | 17,871（~357 路） | 1.00× | 113,917（~2,278 路） | 1.00× | **6.37×** |
| **2 线程** | 14,923（~299 路） | **0.84×（GIL 负扩展）** | 215,571（~4,311 路） | 1.89× | **14.45×** |
| **4 线程** | 12,413（~248 路） | **0.69×（GIL 严重退化）** | **400,777（~8,016 路）** | **3.52×** | **32.29×** |
| **8 线程** | 12,248（~245 路） | 0.69× | 248,499（~4,970 路） | 2.18×（9 μs 短调用回抢 GIL） | **20.29×** |

**结论**　初版 Rust 输给 NumPy 确由 `ctypes` 调用开销、未启用 AVX2/AVX-512 及内层逐字节越界分支导致。修正为 **PyO3 + `-C target-cpu=native` + 无分支连续流整链融合**后，不仅单核反超 NumPy `2.0–2.9×`、真实整链提速 **`6.3–13.8×`**，而且在多线程下彻底甩开 CPython GIL 负扩展（4 线程 **`32.3×`**），并在 1.5.6 真实 APIServer 压测中验证了单核并发上限翻倍（`145 → 300` 路）。同时 8 线程结果也印证了“避免高频超短 FFI 穿越”的边界原则：单次计算仅 `9 μs` 时，超过 4 线程回抢 GIL 分配 `PyBytes` 同样会遇到争用，因此生产集成应按会话批/异步回调收敛，而非 16 线程高频碎调。

<a id="shm-results"></a>

#### 1.5.8 本轮实测二 · 实时世界模型真卡两跳与 PyAV 编码

**问题**　在真实 GPU 上补齐 LingBot 完整两跳（GPU 布局 + D2H + Worker → Stage → API）并剔除预热后，纯 Python / GPU 优化到底能压到多低？视频数据面还需要 Rust 吗？

在 `H200-why`（**NVIDIA L20X 143,771 MiB** + Xeon 8480C，Worker 固定 CPU 32、Stage CPU 34、API CPU 36，同 NUMA 0）上，构造真实 LingBot 解码块 `(1, 3, 12, 480, 832)` BF16 → `(12, 480, 832, 3)` `uint8`（`14,376,960 B = 13.71 MiB`），经真实 POSIX SHM 与 ZMQ `ipc://` 走完 3 个独立 OS 进程并逐块校验 CRC32。**全部剔除前 10 块预热，统计 50 块稳态 P50 / P95 / P99**（[`video_twohop.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.py) · [`video_twohop.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/video_twohop.json)）：

**真卡端到端两跳实测（`GPU → Worker → Stage → API 就绪`，全部纯 Python / GPU，零 Rust）**：

| 路径（50 稳态块，全部 CRC 100% 通过） | GPU 布局 + D2H（P50） | 第一跳 Worker→Stage（P50） | 第二跳 Stage→API（P50） | **总就绪 P50 / P99** | 相对 A 提速 |
|---|---:|---:|---:|---:|---:|
| **A · 现状**（无 `.contiguous()` + 动态 SHM + `tobytes()` ZMQ） | 6.97 ms | 14.59 ms | 14.12 ms | **35.63 / 41.17 ms** | 1.0× |
| **B1 · 仅补 GPU `.contiguous()` + `memoryview`** | **1.31 ms**（-81.2%） | 15.14 ms | 12.66 ms | **29.39 / 33.46 ms** | 1.21× |
| **B2 · P0 完整透传**（GPU `.contiguous()` + 固定 SHM + Stage 仅透传句柄） | **1.18 ms** | **1.60 ms** | **0.024 ms** | **2.81 / 2.91 ms** | **12.7×** |
| **B3 · P0 锁页直写透传**（GPU `.contiguous()` + 预注册 pinned SHM 直写 + 透传） | **0.56 ms** | **0.029 ms** | **0.025 ms** | **0.61 / 0.76 ms** | **58.1×** |

<a id="fig-29"></a>

**图 14　LingBot 13.71 MiB 视频块真卡两跳总就绪耗时**（剔除 10 块预热，50 块稳态 P50，单位 ms/块，四组均未写 Rust）

```mermaid
xychart-beta
    title "GPU → Worker → Stage → API 总就绪 P50（ms）"
    x-axis ["A · 现状两跳", "B1 · 仅修连续+mv", "B2 · 跨跳SHM透传", "B3 · 锁页直写透传"]
    y-axis "ms / 块（P50）" 0 --> 40
    bar [35.63, 29.39, 2.81, 0.61]
```

<a id="fig-35"></a>

**图 15　实时世界模型两跳与离线大载荷跨进程流水线回放**（上区为现状三段拷贝空泡 35.63ms 与默认 libx264 阻塞，中轴为纯 Python/GPU 零 Rust 改造总线，下区为锁页直写透传 0.61ms 与下一块 GPU 推理满重叠；独立高清 SVG 渲染）

```mermaid
flowchart TB
    subgraph BeforeV["Before · 现状两跳拷贝与软编阻塞"]
        V1["GPU 非连续 CPU 交织 7.0ms"] --> V2["第一跳动态 SHM 14.6ms"] --> V3["Stage 解包 + tobytes ZMQ 14.1ms（总 35.6ms）"] --> V4["默认 libx264 401.7ms 击穿 250ms 节拍"]
    end
    subgraph AfterV["After · 纯 Python/GPU 透传满重叠（零 Rust）"]
        W1["GPU .contiguous() + Pinned DMA 0.56ms"] --> W2["Stage 零解包透传 64B 句柄 0.05ms（总 0.61ms · 58×）"] --> W3["API 借用视图 + ultrafast 45.6ms 与下块 GPU 满重叠 + release()"]
    end
    BeforeV -->|"纯 Python/GPU 改造（离线 400MiB 17.7× · SHA-256 8.4GB/s）"| AfterV
```

**补充对照 · 单跳 SHM 剔除预热复测与 API 侧 PyAV `FragmentedMP4Muxer` 编码实测**：

| 测量项（同 `12 × 480 × 832 × 3 uint8`，剔除 10 块预热） | P50 | P95 | P99 | 说明 |
|---|---:|---:|---:|---|
| 单跳纯 Python SHM · 动态分配并复制（50 块） | 14.32 ms | 17.29 ms | 18.25 ms | 剔除冷启动后复核，与初版一致 |
| 单跳纯 Python SHM · 固定单槽 + 复制（50 块） | 2.40 ms | 3.63 ms | 4.41 ms | 消除初版前 2 块冷缺页偏差 |
| 单跳纯 Python SHM · 固定单槽 + 借用（50 块） | **1.01 ms** | 1.03 ms | **1.04 ms** | 纯 Python 提速 `14.1×` |
| API 侧 PyAV `FragmentedMP4Muxer`（默认 `crf=18`，30 块） | **401.69 ms** | 412.18 ms | **415.56 ms** | 单核 `libx264` 默认档直接超出 250 ms 块预算 |
| API 侧 PyAV `FragmentedMP4Muxer`（`ultrafast + zerolatency`，30 块） | **45.57 ms** | 46.11 ms | **46.91 ms** | 即使切最快软编，仍为 B2/B3 传输的 **16–75×** |

**结论**　这组真卡数据直接为实时世界模型的数据面拍板：① 现状两跳白烧 **`35.63 ms` P50（占 250 ms 块 14.3%）**，且只修 GPU `.contiguous()` 不改跨跳透传仅降到 `29.39 ms`；② 用**纯 Python + GPU 跨两跳句柄透传**即可将总就绪压至 **`2.81 ms`（12.7×）**，叠加启动期一次性 `cudaHostRegister` 锁页直写可逼近物理 PCIe DMA 极限 **`0.61 ms`（58.1×，仅占 250 ms 块 0.24%）**；③ **视频传输完全不需要重写 Rust**，P0 完成后主机侧真正决定实时流畅度的是 **`libx264` 预设调优与硬件编码（NVENC）**。

<a id="offline-results"></a>

#### 1.5.9 本轮实测三 · 离线 Diffusion 大载荷、浮点帧量化与权重并行校验

**问题**　补齐离线 Diffusion（Wan / Flux）此前缺失的三项关键实测：100–400 MiB 超大载荷传输、81 帧 720p 浮点帧转 PyAV `gbrp` 平面（验证浮点帧量化是留在 CPU SIMD 还是前移 GPU），以及 `store.py` 权重 SHA-256 多线程校验（验证校验并行度瓶颈在语言还是调度）。原始数据见 [`offline_diffusion.py`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.py) · [`offline_diffusion.json`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/offline_diffusion.json)。

**实测 3A · 超大载荷两跳跨进程传输（3 预热 + 12 稳态，全部纯 Python，对齐上游 `#72064`）**：

| 载荷大小 | A · 现状（动态 SHM + Stage 拷贝 + `tobytes()` ZMQ） | B1 · 按需 SHM 透传（单线程 `np.copyto`） | **B2 · 按需 SHM 透传 + 8 线程 `torch.copy_`** | B2 相对 A 提速 |
|---|---:|---:|---:|---:|
| **100 MiB** | P50 `321.53 ms` / P99 `335.04 ms`（0.33 GB/s） | P50 `76.13 ms` / P99 `77.86 ms`（1.38 GB/s） | **P50 `18.34 ms` / P99 `20.39 ms`（5.72 GB/s）** | **17.5×** |
| **400 MiB** | P50 `1305.06 ms` / P99 `1350.39 ms`（0.32 GB/s） | P50 `310.93 ms` / P99 `330.85 ms`（1.35 GB/s） | **P50 `73.87 ms` / P99 `84.59 ms`（5.68 GB/s）** | **17.7×** |

<a id="fig-33"></a>

**图 16　400 MiB 离线视频两跳跨进程传输耗时**（剔除 3 块预热，12 块稳态 P50，单位 ms，三组均未写 Rust）

```mermaid
xychart-beta
    title "400 MiB 离线载荷两跳传输 P50（ms）"
    x-axis ["A · 现状两跳", "B1 · 按需透传(1T)", "B2 · 透传+8T copy_"]
    y-axis "ms / 400 MiB（P50）" 0 --> 1400
    bar [1305.1, 310.9, 73.9]
```

**实测 3B · 离线浮点帧量化与 GBR 平面打包（Wan 2.2 720p `81 × 720 × 1280 × 3 float32 = 854.3 MiB`，对照 `video_api_utils.py#L729`）**：

| 实现方案（2 预热 + 8 稳态，Rust vs NumPy 最大像素误差 = `0`） | P50 | P99 | 相对现状 4 线程加速 | 关键架构判断 |
|---|---:|---:|---:|---|
| `A_1t` · 现状 `video_api_utils.py#_build_frame`（NumPy 1 线程） | 458.38 ms | 511.72 ms | 0.25× | 5 遍数组操作，串行偏慢 |
| `A_4t` · 现状 `_PlanarFrameConverter`（NumPy 4 线程） | **116.39 ms** | 120.89 ms | 1.00×（基准） | NumPy C ufunc 释放 GIL，4 线程已线性提速 3.94× |
| `B_GPU` · **前移至 GPU 量化 + `213.6 MiB` uint8 D2H + 包装 PyAV** | **155.37 ms** | 163.40 ms | —（含 214 MiB D2H） | **同时砍掉 75%（640.7 MiB）PCIe D2H 流量与主机内存峰值** |
| `C_1t` · Rust 零拷贝 PyO3 `PyBuffer` + SIMD 单遍直写 PyAV（1 线程） | 295.54 ms | 300.13 ms | 0.39× | 单线程相对 `A_1t` 仅快 1.55× |
| `C_4t` · Rust 零拷贝 PyO3 SIMD（4 线程释放 GIL） | **77.78 ms** | 83.91 ms | **1.50×（仅省 38.6 ms）** | **在 10 s+ 离线视频作业中占比 <0.4%，不达 Rust 门槛，止损降级** |

**实测 3C · 冷启动大权重 SHA-256 校验（对照 `host_weight_runtime/filesystem/store.py#L877`）**：

| 数据集与校验方式（10 行 Python `ThreadPoolExecutor` + `hashlib.sha256`） | 1 线程（现状串行） | 2 线程 | 4 线程 | 6 / 8 线程 | 线性扩展比 |
|---|---:|---:|---:|---:|---:|
| **真实 6.37 GiB LingBot 6 分片 `.safetensors`（热缓存）** | 6.405 s（1.07 GB/s） | 3.070 s（2.23 GB/s） | 2.004 s（3.41 GB/s） | **1.127 s（6.07 GB/s，6T）** | **5.68×** |
| **本地 `/dev/shm` 4.0 GiB 8 分片（纯 SHA-NI CPU 上限）** | 4.206 s（1.02 GB/s） | 2.007 s（2.14 GB/s） | 1.003 s（4.28 GB/s） | **0.510 s（8.43 GB/s，8T）** | **8.25×** |

**结论**　三项实测明确了离线 Diffusion 与权重校验的**落地优先级边界**：① 400 MiB 大载荷在 P0 阶段用纯 Python 按需 SHM 透传 + 8 线程 `torch.copy_` 即可达 `5.68 GB/s`（**17.7×**），终态再并入 `vllm-shm-object-storage` 与 `omni-stage-connector` 统一治理；② 浮点帧量化在 CPU 侧用 PyO3 SIMD 仅比 4 线程 NumPy 快 **`1.50×`（仅省 38.6 ms）**，应优先在 **`Model Runner` 的 GPU 侧前移量化**（同时砍 75% PCIe），不再单立 `omni-media-core` 浮点帧 CPU 重写项；③ 权重 SHA-256 校验用 Python 线程池 + `hashlib.sha256` 已在 SHA-NI 硬件上 **8.25× 线性扩展至 `8.43 GB/s`**，P0 直接用 10 行 Python 收口，终态仅将**并发元数据与校验调度**并入 `omni-host-runtime`（底层仍复用 OpenSSL / SHA-NI 原生库，不自写密码学实现）。

以上三类场景全部实测使用 Python 3.12.13、NumPy 2.2.6、PyTorch 2.14.0+cu130 与 Rust 1.100.1 / PyO3 0.24.2（`-C target-cpu=native`），复现脚本与原始 JSON 均见 [`benchmarks/README.md`](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/README.md)。

<a id="principles"></a>

### 1.6 设计原则与非目标

参照上游 [`vllm/rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md) 与 [`#72875`](https://github.com/vllm-project/vllm/issues/72875) / [`#66862`](https://github.com/vllm-project/vllm/pull/66862) / [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 的工程铁律，围绕 **[图 19](#fig-30)** 与 **[图 20](#overall)** 收敛为六条硬约束：

1. **终态对齐主仓、落地按实测 ROI 排序**　终极目标是除 `Python Worker & Model Runner`（及薄启动器）外控制面全 Rust，与主仓保持统一范式；但实施严格按 **`P0（纯 Python/GPU 即时止损）→ P1（过关热点）→ P2（对齐上游前后端 Rust）→ P3（终态一致性收口）`** 分步推进，绝不跳过 P0 盲目大改。
2. **单主所有权、零镜像可变状态**　同一份可变状态机只由单一语言、单一进程拥有。禁止把 `journal` 重放日志与 `delivery.invalidate` 打断判定拆到两个进程；轨道 B 的调度器、KV 与连接内核整层接管状态，Rust 内核绝不长期持有 `PyObject` 引用。
3. **显式确定性释放，不靠 GC 托管有限池**　复用型共享内存槽位必须通过显式释放回调（`on_consumed` / `release()`）或 `with` 上下文归还，不得依赖 CPython `__del__` 回收；溢出或满池自动回退按需 SHM / 内联。
4. **最大程度复用上游 Rust，不重复造轮子**　前端底座、SHM 环形存储、多模态缓存、AR 调度内核（`#66862`）与离散 `vllm-kv-cache`（`#72882`）全部对齐复用上游，绝不自研分叉；通过 `#74422` / `#74449` 单端口编译进 `vllm-omni-rs`，绝不另起独立网络代理 `omni-gateway`。
5. **双轨物理隔离、启动期一次裁决**　轨道 A 单端口前端与编排二进制（`rust-frontend/`，`panic = "abort"`）与轨道 B 后端控制内核伴生包（`rust-native/`，`panic = "unwind"`）分属独立 Cargo Workspace。后端模式效仿 `#72401` 仅在启动期一次性探针裁决并锁定，强制模式 fail-closed，不做运行中静默降级。
6. **清晰坚守永久非目标**　**`Python Worker & Model Runner`（538k 行多模态模型定义与设备张量组装）及成熟原生设备库（PyTorch、CUDA Graph、Triton/FlashInfer、厂商 RDMA/NCCL、OpenSSL、PyAV/NVENC）永久不向 Rust 重写**；不维护 `3 × 2^7` 细粒度组合开关，不承诺跨 Worker 迁移模型现场。

<a id="decision"></a>

## 2. 模块优先级、复用/新增边界与演进排序

<a id="decision-4"></a>

### 2.1 分阶段演进矩阵（从 P0 止损走向图 20 终极全 Rust 架构）

本表把 **[图 20](#overall)** 中的所有模块按 **实测 ROI + 上游依赖成熟度** 排入四个阶段，既保证短期快速见效，又确保长期收敛到“除 Worker / Model Runner 外全 Rust”的一致架构：

| 阶段 | 归属轨道与模块 | 来源（复用 vs 新增） | 实测依据与阶段目标 |
|---|---|---|---|
| **P0 · 即时止损基线（Python / GPU）** | 视频两跳透传 + GPU `.contiguous()`、离线 400 MiB 按需 SHM + 8T `copy_`、音频连续流缓存、`journal` 去重 JSON、轻量 `spawn` 协调器、线程池 SHA-256、`bisect` 内存池 | Omni P0 局部修补（不跨语言先拿大头） | 立刻拿走已实测的即时收益：视频两跳 `35.63 → 0.61 ms`（**58.1×**）、400 MiB `1305 → 73.9 ms`（**17.7×**）、全双工单核 `~45 → ~145` 路、权重校验 **`8.43 GB/s`**，形成干净的基线 `B` |
| **P1 · 首个 Rust 热点（轨道 B）** | `omni-audio-core` + `omni-audio-py` | **Omni 新增 Rust** | **已过 `B → C` 门槛**：PyO3 + SIMD 连续流融合相对 Python 连续流提速 **`6.3–13.8×`**，4 线程 GIL 压测达 **`32.3×`**，单核全双工上限翻倍至 **`~300` 路**（C128 CPU `85.0% → 42.7%`）；验证轨道 B 构建、释放 GIL 与显式资源边界 |
| **P2 · 前后端核心对接上游（轨道 A + B）** | **轨道 A**：`vllm-omni-rs`、`omni-api-routes`、`omni-media-pipeline`、`omni-wire-schema`、`omni-orchestrator`（一期）；<br>**轨道 B**：`omni-ar-adapter`（复用 `#66862` AR Scheduler & `#72882` `vllm-kv-cache`）、`omni-worldkv` | **绿 = 复用上游**（`vllm-cmd/server/chat/text/llm/client/shm/mm-cache`、`#74449`、`#66862`、`#72882`）；<br>**橙 = Omni 新增** | 突破单核 `>300` 路/核的 JSON（42.6%）+ WS（21.4%）+ `asyncio`（21.4%）天花板；AR 侧清理 `fast_allocate` monkey-patch 并去继承化接入上游 Rust KV（5.2×）与 AR Scheduler；`omni-worldkv` 独立承接连续相机位姿记忆 |
| **P3 · 终态一致性收口（轨道 A + B）** | **轨道 B**：**`omni-diffusion-scheduler`**、**`omni-stage-connector + omni-host-runtime`**；<br>**轨道 A**：**`omni-coordinator`** 与完整 `omni-orchestrator` | **Omni 新增 Rust**（复用扩展 `vllm-shm-object-storage`） | 实现 **[图 20](#overall)** 终极形态：Diffusion 与 AR 共用同一套 Rust EngineCore 调度契约与 64B SHM 句柄零拷贝透传，统一 SHM/RDMA/Mooncake 路由控制面与集群协调，**彻底消除混合多阶段控制面的双语言割裂与 GIL 抖动** |
| **永久保留 Python / GPU（四条不重写红线）** | ① `Python Worker & Model Runner`（538k 行多模态模型）；② 原生设备库（PyTorch / CUDA Graph / Triton / FlashInfer / 厂商 RDMA·NCCL / OpenSSL / PyAV·NVENC）；③ 薄启动器 `frontend_selection.py`；④ **绝不自建**独立代理 `omni-gateway`、自研 AR 调度或离散 `PrefixCache` | 永久边界（与图 19 上游一致） | 保持模型迭代敏捷性，直接吃上游 Rust 红利与硬件/算子生态红利，绝不重复造轮子 |

<a id="decision-1"></a>

### 2.2 把算法改进和语言迁移分开

<a id="fig-10"></a>

**图 17　三组对照各回答一个问题**

```mermaid
flowchart TB
    A["A · 当前 Python 默认路径"] -->|P0：GPU 连续化、跨跳透传、算法与多线程| B["B · 优化后的 Python"]
    B -->|固定语义、整段闭环| C["C · 窄边界 Rust 候选"]
    A -.->|A 到 C 为整体方案收益| C
    classDef baseline fill:#e5eef9,stroke:#396b99,color:#163450
    classDef candidate fill:#d8f1ea,stroke:#227969,color:#14392e
    class A,B baseline
    class C candidate
```

- 对耗时，分别报告 `1 − T_B/T_A`、`1 − T_C/T_B` 和 `1 − T_C/T_A`。对吞吐使用 `Q_C/Q_B` 等比值。两个阶段的百分比不能直接相加。
- 固定模型与权重、输入轨迹、输出质量、请求节奏、硬件、线程数、CPU 配额、拓扑、预热块数与采样窗口。**必须剔除预热阶段并报告样本数、P50、P95、P99 与最大值**，避免冷启动拉偏均值。
- 参考上游 [`#66862`](https://github.com/vllm-project/vllm/pull/66862) 与 [`#72882`](https://github.com/vllm-project/vllm/pull/72882) 的立项标准：进入生产的 Rust 状态机候选，必须在固定算法语义下给出可复现的 `B → C` 显著收益及差分 fuzzing 对拍证据；若实测无显著收益（如上游 `#68400` 测出固定槽位 SHM 池仅 `+0.8%`），明确标注“无性能收益”并停止迁移。
- 无法在 B 和 C 间保持相同架构时（如迁移至上游 `vllm-rs` 单端口前端扩展），单列为端到端架构实验，全进程组计核秒。

| 实验 | A · 现有路径 | B · P0 优化后的 Python / GPU | C · 终态 Rust 对应模块 | 验收关注点 |
|---|---|---|---|---|
| 视频两跳与 Diffusion 调度 | GPU 非连续 `.cpu()` + 第一跳动态 SHM + 第二跳 `tobytes()` ZMQ | GPU `.contiguous()` + 跨两跳 SHM 句柄透传 + 显式释放 | 复用扩展 `vllm-shm-object-storage` + `omni-diffusion-scheduler`（P3） | 客户端首块、稳态间隔 P50/P99、两跳总耗时、`/dev/shm` 峰值与差分对拍 |
| 音频处理（全双工） | 逐块构造滤波器 + 分散 Base64/G.711 | 连续流缓存多相 FIR 系数与延迟线 | **`omni-audio-core`（P1，PyO3 + SIMD）**，终态并入 `omni-media-pipeline` | 每秒音频核秒、与整段参考误差 ≤ 1 LSB、高并发首包与掉音 |
| 离线媒体与权重校验 | 浮点帧多次 NumPy 拷贝；串行循环 SHA-256 | GPU 侧量化 + `ThreadPoolExecutor` 并行 `hashlib.sha256`（8.43 GB/s） | `omni-host-runtime` 统一并行元数据调度（底层仍调 OpenSSL + GPU 量化） | NVMe 带宽利用率、PCIe D2H 流量削减与冷启动就绪时间 |
| 前端编排与协调器 | Python FastAPI / uvicorn + 多阶段编排 + `fork` 协调器 | 同进程单主编排 + `journal` 去重 + 轻量 `spawn` 协调器 | **轨道 A `vllm-omni-rs`（`#74449`）+ `omni-orchestrator` + `omni-coordinator`** | 全进程组核秒/音频秒、打断后残留音频归零、稳定会话数与重连成功率 |
| AR 调度与 KV / WorldKV | Python 子类覆写 `OmniARScheduler` + `fast_allocate` patch | 清理内部 monkey-patch 与边界解耦 | **复用上游 `#66862` / `#72882` + 新增 `omni-worldkv`** | 与 Python 逐位等价（bitwise parity）、差分 fuzzing 零差异与单步调度延迟 |

<a id="decision-2"></a>

### 2.3 用关键路径估算收益上限

假设一个块需要 250 ms，待优化部分完全串行，且耗时降为原来的三分之一。若该部分耗时为 `t`，新总耗时为 `250 − t + t/3`。已有重叠时，使用真正阻塞下一步的部分重算。

<a id="fig-11"></a>

**图 18　同样的 IPC 三倍加速，对端到端延迟的影响**（计算示例，横轴为优化前串行 IPC 耗时）

```mermaid
xychart-beta
    title "250 ms 单块的耗时降幅"
    x-axis ["2 ms", "5 ms", "10 ms", "30 ms", "60 ms"]
    y-axis "端到端降幅（%）" 0 --> 18
    bar [0.53, 1.33, 2.67, 8, 16]
```

| 原 IPC 耗时 | 占原总耗时 | 新总耗时 | 端到端耗时下降 |
|---:|---:|---:|---:|
| 2 ms | 0.8% | 248.7 ms | 0.53% |
| 5 ms | 2.0% | 246.7 ms | 1.33% |
| 10 ms | 4.0% | 243.3 ms | 2.67% |
| 30 ms | 12.0% | 230.0 ms | 8.00% |
| 60 ms | 24.0% | 210.0 ms | 16.00% |

这也是决定优先级的依据。如果仅把第一跳 2.61 ms 优化到 1.04 ms（差值 1.57 ms），在 250 ms 块上连 0.7% 都不到；只有把 GPU 布局拷贝、第一跳、第二跳 `tobytes()` + ZMQ 整块拷贝以及编码等待作为一个整体关键路径来削减，才具备端到端意义。

<a id="decision-3"></a>

### 2.4 性能目标与验证口径

下表按“先验 P0 纯 Python / GPU，再逐阶段验 B → C 增量与终态差分对拍”的口径定义核心验收目标：

| 验证方向 | 需要先回答的问题 | 报告口径 |
|---|---|---|
| 视频跨两跳传输 | 加上 GPU `.contiguous()` 与 Stage 句柄透传后，两跳总耗时还剩多少？高并发大张量下池回退率是多少（对照上游 `#68400`）？ | 剔除预热后分列 GPU 布局、D2H、两跳总耗时、客户端到达 P50/P95/P99、回退率与 `/dev/shm` 峰值 |
| 音频融合处理 | Python 连续流缓存后，音频/Base64/G.711 在 C32–C64 下占全进程组 CPU 多少？PyO3 + SIMD 融合版相对 B 提升多少？ | 连续流误差（≤ 1 LSB）、每秒有效音频核秒、首包与掉音数 |
| 离线媒体与冷启动 | 浮点帧转换在真实业务中命中率是多少？Python `ThreadPoolExecutor` 并行 SHA-256 后是否已打满磁盘带宽？ | 路径命中率、校验带宽与模型就绪总时间 |
| 全双工高并发与单端口前端 | 在可复现提交下 C16/C32/C64 的真实瓶颈在编排还是在网络 I/O？单端口上游扩展能否保持打断零残留？ | 全进程组核秒/音频秒、打断后残留音频字节数、出站 P99 与重连对拍结果 |

<a id="architecture"></a>

## 3. 总体目标架构（vLLM 主仓与 vLLM-Omni 的 Python / Rust 边界全景）

<a id="upstream-model"></a>

### 3.1 上游 vLLM 的双轨 Rust 架构与基础设施现状

截至 **2026-12-16**，上游 `vllm-project/vllm` 的 Rust 重构已经形成清晰且物理隔离的**双轨体系**，并沉淀了多项可直接复用或引以为戒的基础组件：

1. **前端轨（`rust/` 独立子进程、`panic = "abort"`、零 PyO3）**
   - 分层自底向上严格单向依赖（[`rust/AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/rust/AGENTS.md)）：`vllm-cmd` → `vllm-server`（HTTP `axum` + gRPC `tonic`）→ `vllm-chat` → `vllm-text` → `vllm-llm` → `vllm-engine-core-client`（纯 Rust `zeromq 0.7` + MessagePack）。
   - **默认启用与启动期裁决**：[`#72400`](https://github.com/vllm-project/vllm/pull/72400)（`vllm-rs frontend --dry-run`）、[`#72401`](https://github.com/vllm-project/vllm/pull/72401)（`VLLM_USE_RUST_FRONTEND=auto`）与 **[`#72769`](https://github.com/vllm-project/vllm/pull/72769)（2026-12-15 已合入，正式将默认切为 `auto`）** 在启动期一次性决策并写回环境变量锁定全进程组，不搞运行中动态降级。
   - **下游单端口扩展契约**：[`#43774`](https://github.com/vllm-project/vllm/pull/43774)（`Server::router_extension`）、[`#74422`](https://github.com/vllm-project/vllm/pull/74422)（`vllm_cmd::run_with_frontend_extension`）与 [`RFC #74449`](https://github.com/vllm-project/vllm/issues/74449) 明确反对“再套一层 HTTP 代理”或复制 CLI，要求下游编译组合为**单一 listener、单一二进制**。
   - **已有共享内存与多模态/实时组件**：主干已合入 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)（单写多读 POSIX SHM 环形缓冲 + 4 字节 `reader_count` + HMAC 句柄 + 溢出回退内联）与 [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache)；`vllm-chat` 已接入 `llm-multimodal`，并推进 [`#73214`](https://github.com/vllm-project/vllm/pull/73214)（`MultimodalProcessorProvider`）、[`#53452`](https://github.com/vllm-project/vllm/issues/53452)（WebSocket `/v1/realtime` + `#53454` 可恢复流式输入）与 [`#69115`](https://github.com/vllm-project/vllm/issues/69115)（音频 API）。
2. **内核轨（进程内 PyO3、`panic = "unwind"`、单主零镜像状态）**
   - [`RFC #72875`](https://github.com/vllm-project/vllm/issues/72875) / [`PR #72882`](https://github.com/vllm-project/vllm/pull/72882)（`vllm-kv-cache` 纯核 + `vllm-kv-cache-py` 薄绑定）与 [`PR #66862`](https://github.com/vllm-project/vllm/pull/66862)（Rust EngineCore）验证了三条准则：先在同算法下拿出 5× 级实测收益（8.97 → 1.71 ms）与差分 fuzzing；整层接管可变状态（Python 零镜像状态、Rust 零 Python 引用）；用纯核 + 薄绑定拆 crate，取代碎片化包装（`#40459`）。
3. **Python SHM 与构建教训**
   - Python 侧 `ShmTensorArena`（[`#68400`](https://github.com/vllm-project/vllm/pull/68400) / [`#72064`](https://github.com/vllm-project/vllm/pull/72064)）与 `MessageQueue` 按需 SHM 溢出（[`#73430`](https://github.com/vllm-project/vllm/pull/73430)）揭示了固定大槽的高回退风险与多线程切片 `copy_` 的实用性；[`#68343`](https://github.com/vllm-project/vllm/issues/68343)（`NixlStats` 9 字段 vs 7 字段导致指标静默丢失）警示了跨语言 Schema 漂移必须 fail-fast。

<a id="fig-30"></a>

**图 19　上游 vLLM 双轨 Rust 架构：除 Worker / Model Runner 外趋向全 Rust**（与图 20 严格 1:1 对称：左列 = 轨道 A Rust 前端子进程，右列上方 = 轨道 B Rust EngineCore / Scheduler / KV 内核，右列下方 = 永久保留 Python 的 Worker / Model Runner 与原生设备库；绿色实线 = 已合入 `vllm@main` 的 Rust，橙色虚线 = 进行中的 Rust PR / RFC，蓝色 = 保持 Python / GPU）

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

**图 19 三类模块与状态说明（核自 `vllm-project/vllm@main`，2026-12-16）**：

| 颜色分类 | 模块与 PR / RFC | 职责与对 vLLM-Omni 的复用/协同策略 |
|---|---|---|
| **已合入的 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（含 [`#43774`](https://github.com/vllm-project/vllm/pull/43774) `router_extension`）→ `vllm-chat`（`llm-multimodal`）→ `vllm-text` / `vllm-llm` → `vllm-engine-core-client`；以及 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) | 轨道 A 独立子进程（`panic = "abort"`、零 PyO3），遵循 `rust/AGENTS.md` 严格单向分层。Omni 直接对齐/复用 `vllm-shm-object-storage`（单写多读环形 SHM、4B `reader_count`、HMAC 句柄、满池回退内联）与 `vllm-mm-cache`（≤30B 命名兼容 macOS），并在 ZMQ/Msgpack 边界强制字段数校验以防 [`#68343`](https://github.com/vllm-project/vllm/issues/68343)（`NixlStats` 9 vs 7 字段静默丢指标） |
| **计划合入 / 进行中的 Rust（橙 · 虚线）** | 轨道 A 扩展：[`#74422`](https://github.com/vllm-project/vllm/pull/74422)（`run_with_frontend_extension`）、[`#74449`](https://github.com/vllm-project/vllm/issues/74449)（单端口单二进制 RFC）、[`#73214`](https://github.com/vllm-project/vllm/pull/73214)（`MultimodalProcessorProvider`）、[`#53452`](https://github.com/vllm-project/vllm/issues/53452)（WS `/v1/realtime`）、[`#53454`](https://github.com/vllm-project/vllm/pull/53454)（可恢复流式会话）、[`#69115`](https://github.com/vllm-project/vllm/issues/69115)（STT）；轨道 B 内核：[`#66862`](https://github.com/vllm-project/vllm/pull/66862)（`rust_core` EngineCore & Scheduler）、[`#72875`](https://github.com/vllm-project/vllm/issues/72875)/[`#72882`](https://github.com/vllm-project/vllm/pull/72882)（`vllm-kv-cache` + `-py`） | 轨道 A 的单端口扩展与 Realtime 接口待定稿后由 `vllm-omni-rs` 直接编译组合（不另起独立代理 `omni-gateway`）；轨道 B 确立了 `panic = "unwind"`、“纯核 + 薄 PyO3”、单主零镜像状态、零 `PyObject` 引用与差分 fuzzing 范式（取代早期 `#40459` 碎片 FFI），Omni 直接复用其 AR Scheduler / KV 底座，并沿用同一范式建设 `omni-diffusion-scheduler`、`omni-worldkv` 与 `omni-audio` |
| **保持为 Python / GPU（蓝 / 灰）** | 薄启动裁决层 `frontend_selection.py`（[`#72769`](https://github.com/vllm-project/vllm/pull/72769) 默认 `auto` / [`#72401`](https://github.com/vllm-project/vllm/pull/72401) / [`#72400`](https://github.com/vllm-project/vllm/pull/72400)）、**`Python Worker & Model Runner`**（位于后端最底层，驱动 PyTorch / CUDA Graph / Triton / FlashInfer / NCCL·NIXL）；以及过渡期 Python 侧 SHM 优化 PR（[`#68400`](https://github.com/vllm-project/vllm/pull/68400) `ShmTensorArena`、[`#72064`](https://github.com/vllm-project/vllm/pull/72064) 并行切片 `copy_`、[`#73430`](https://github.com/vllm-project/vllm/pull/73430) 按需 SHM 溢出） | 上游终态下 `Worker & Model Runner` 与设备算子永久留在 Python / GPU，控制面逐步由上方轨道 B Rust 接管；Omni 同步遵守该边界，并直接吸收上游 SHM 实战教训——避开 `#68400` 固定大槽高回退（67–72% 回退、端到端仅 +0.8%），复用 `#72064` 并发拷贝与 `#73430` 按需溢出策略 |

vLLM-Omni 与上游最核心的架构差异不是“需要一套不同的 HTTP 服务器”，而是**后端是 Multi-Stage DAG（如 Thinker → Talker → Code2Wav，或 AR/DiT → VAE）加上跨阶段大媒体载荷流水线**。因此前端入口应通过 `#74449` 单端口挂载并与上游合并，把独有投入集中在多阶段编排、跨跳 SHM 透传与实测确认的纯 CPU 多模态热点上。

<a id="architecture-1"></a>

### 3.2 vLLM-Omni 终极目标架构（除 Worker / Model Runner 外全 Rust，与主仓对齐）

为与上游 vLLM 的长期演进保持**架构一致性**并彻底消除混合多阶段流水线（AR + Diffusion）中的控制面割裂与 GIL 尾延迟，本节给出 vLLM-Omni 的**终极目标架构（End-State Architecture）**：**除 `Python Worker & Model Runner`（538k 行多模态模型层 + PyTorch / CUDA Graph / Triton / 成熟原生设备库）与薄启动插件入口外，其余前端接入、多阶段编排、全局协调、AR 与 Diffusion 双调度器、KV / WorldKV 记忆管理及跨阶段连接控制面全部统一重构为 Rust 物理双轨体系**。

> **终态蓝图 vs 分阶段落地**：图 20 描绘的是终极目标形态；实际工程实施仍遵循第 1–2 章与第 6 章的实测 ROI 排序——**P0 先用纯 Python / GPU 止损拿走 58× / 17.7× 即时收益 → P1 落地已过门槛的 `omni-audio` → P2 随上游 `#74449` / `#72882` / `#66862` 定稿装配 `vllm-omni-rs`、复用上游 Rust AR 调度与 KV 并推进 `omni-orchestrator` / `omni-worldkv` → P3 终态收口将 `omni-diffusion-scheduler`、`omni-stage-connector` 与 `omni-coordinator` 统一迁入 Rust**。

- **轨道 A · 全 Rust 前端与多阶段编排进程（`rust-frontend/`，`panic = "abort"`，零 PyO3）**：直接编译组合上游 `vllm-cmd` / `vllm-server` / `vllm-chat` / `vllm-text` / `vllm-llm` / `vllm-engine-core-client` / `vllm-shm-object-storage` / `vllm-mm-cache`，在同一单端口二进制内叠加 Omni 新增的多模态路由、媒体流封装、Multi-Stage DAG 编排、单主全双工状态机与集群协调器，不再另起独立代理 `omni-gateway`。
- **轨道 B · 全 Rust 后端 EngineCore / 统一调度 / KV 与连接控制面（`rust-native/`，`panic = "unwind"`，纯核 + 薄 PyO3）**：AR 侧直接复用上游 `#66862`（`rust_core` 调度底座）与 `#72882`（`vllm-kv-cache` 离散前缀缓存）并去继承化适配；Omni 新增 `omni-diffusion-scheduler`（统一 Diffusion 与 AR 的 Rust 调度范式）、`omni-worldkv`（连续位姿记忆）与 `omni-stage-connector`（跨阶段 SHM / RDMA / Mooncake 控制面与并行权重元数据校验调度）。
- **唯一永久保留 Python / GPU 的核心执行域**：`Python Worker & Model Runner` 承载 538,562 行多模态模型定义与设备调度，底层继续复用 PyTorch、CUDA Graph、Triton / FlashInfer、厂商 RDMA / NCCL、OpenSSL 与 PyAV / NVENC 硬件编解码器，不重复造设备与算子轮子。

<a id="overall"></a>

<a id="fig-12"></a>

**图 20　vLLM-Omni 终极目标架构：除 Worker / Model Runner 外全 Rust（与图 19 上游 vLLM 1:1 前后端同构对照）**（严格按物理进程切分、零重复模块：绿实线 = 复用上游已合入 Rust，绿虚线 = 复用上游进行中 Rust，橙实线 = vLLM-Omni 新增 Rust 模块，蓝实线 = 保持 Python / GPU 的薄启动与 Worker / Model Runner）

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

**图 20 终极目标架构模块归属对照（相比主仓 vLLM：哪些直接复用，哪些 Omni 新增，哪些保留 Python）**：

| 归属分类 | 层级与具体模块 | 与主仓关系 / 演进阶段 | 核心职责与架构边界 |
|---|---|---|---|
| **复用上游已合入 Rust（绿 · 实线）** | `vllm-cmd` / `vllm-server`（`#43774`）、`vllm-chat`（`llm-multimodal`）、`vllm-text → vllm-llm`、`vllm-engine-core-client`、`vllm-shm-object-storage`、`vllm-mm-cache` | 直接编译依赖 `vllm@main`（零重复造轮子） | 承接单端口 HTTP/gRPC、标准文本/多模态 Chat、分词与会话管理、ZMQ/Msgpack 通信、跨进程单写多读环形 SHM 与主机多模态缓存；Omni 在 `vllm-shm-object-storage` 语义上扩展跨两跳句柄透传与按需大载荷溢出 |
| **复用上游进行中 Rust（绿 · 虚线）** | `#74422` / `#74449`（单端口编译扩展）、`#53452` / `#69115`（Realtime WS & Audio）、`#73214`（MM Provider）、`#66862`（`rust_core` AR Scheduler）、`#72882`（`vllm-kv-cache` 离散前缀缓存） | 持续跟踪对齐，**绝不自研分叉**（P2 对接） | 复用上游单端口生命周期与实时语音入口；**AR 调度器（原 `OmniARScheduler`）与离散 `PrefixCache` 不自研 Rust**，待 `#72882` / `#66862` 定稿后去继承化适配并清理 `fast_allocate` monkey-patch，通过扩展点注入 Omni 多模态字段 |
| **Omni 新增 Rust · 前端编排（橙 · 轨道 A）** | `vllm-omni-rs`（单端口装配）、`omni-api-routes`（TTS/图/视频/全双工 WS）、`omni-media-pipeline`（SIMD 融合音频 + fMP4/PCM）、`omni-orchestrator + coordinator`（Multi-Stage DAG / 全双工原子打断 / 集群协调）、`omni-wire-schema`（强 Schema 门禁） | 主仓无对应能力，Omni 专属新增（音频 P1 先行，前端编排 P2→P3 收口） | 解决主仓单阶段纯文本前端无法覆盖的 Omni 特有诉求：多模态专属协议路由、实测 `6.3–13.8×` 连续流音频核、Thinker→Talker→Code2Wav / DiT→VAE 跨阶段 DAG 编排、单主 `journal` 与 `delivery.invalidate` 原子打断、集群 Stage 路由协调及防 `#68343` 字段漂移强校验 |
| **Omni 新增 Rust · 后端控制内核（橙 · 轨道 B）** | `omni-diffusion-scheduler`（Diffusion 统一 Rust 调度器）、`omni-worldkv`（连续位姿记忆）、`omni-stage-connector + omni-host-runtime`（跨阶段连接路由 / 内存池 / 权重校验调度） | 主仓无对应能力，Omni 专属新增（P2 `WorldKV` → P3 调度与连接面终态统一） | 与 AR Scheduler 保持统一 Rust EngineCore 范式：`omni-diffusion-scheduler` 接管 Stepwise / Tick / 离线批队列、CFG & 序列并行协调、热会话槽位隔离、步级缓存调度与 64B SHM 句柄零拷贝透传；`omni-worldkv` 承接连续相机位姿检索与 Rewind 回滚；`omni-stage-connector` 统一管理 SHM / RDMA / Mooncake 路由与内存池控制面 |
| **永久保留 Python / GPU（蓝 / 灰）** | `frontend_selection.py`（薄启动与插件入口）、**`Python Worker & Model Runner`（538,562 行多模态模型层）**、设备与成熟原生库（PyTorch / CUDA Graph / Triton / FlashInfer / 厂商 RDMA·NCCL / OpenSSL / PyAV·NVENC） | 永久边界，不向 Rust 迁移 | 58.4% 代码量的模型定义高度依赖 PyTorch 动态图与快速模型迭代；`Model Runner` 负责张量组装、GPU `.contiguous()`、Pinned DMA 与设备事件流；算子、RDMA 传输内核、SHA-256 汇编与硬件视频编解码全部复用成熟生态 |

<a id="architecture-2"></a>

#### 3.2.1 跨语言接口与显式所有权

<a id="fig-13"></a>

**图 21　轨道 B 跨语言调用按整批闭环进行，有限资源使用显式释放**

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

### 3.3 物理隔离的双 Workspace 目录规划（终态模块版图 + 分阶段创建顺序）

因为 Cargo 的 `[profile.*]`（`panic = "abort"` / `"unwind"`、`lto`）及全局 allocator 在单个 Workspace 内全局生效，不能混放 PyO3 `cdylib` 与独立前端二进制。终极目标架构按物理隔离拆分为**两个独立 Workspace**，所有 crate 按“纯核心 + 薄绑定”与“单向分层”组织，并按 `[P1] → [P2] → [P3 终态]` 顺序渐进落地（不预先铺空壳）：

```text
# 轨道 A：全 Rust 前端与多阶段编排（独立 Workspace，与上游一致 panic = "abort"，零 PyO3）
rust-frontend/
├── Cargo.toml                         直接依赖上游 vllm-cmd / vllm-server / vllm-chat / vllm-text /
│                                      vllm-llm / vllm-engine-core-client / vllm-shm-object-storage / vllm-mm-cache
└── crates/
    ├── omni-wire-schema/              [P2] 跨语言共享控制帧、64B 句柄与 Schema 黄金校验（防 #68343）
    ├── omni-api-routes/               [P2] 多模态协议路由（TTS / 图像 / 视频 / 全双工 WS，对齐 #53452）
    ├── omni-media-pipeline/           [P1/P2] 复用 omni-audio-core SIMD 音频热核 + fMP4/PCM 流封装适配
    ├── omni-orchestrator/             [P2/P3] Multi-Stage DAG 编排 + 单主全双工状态机（journal/原子打断）
    ├── omni-coordinator/              [P3 终态] 集群 Stage 副本发现、健康检查与多阶段路由协调
    └── vllm-omni-rs/                  [P2] 单端口统一二进制（调用上游 #74422/#74449 扩展契约，零代理跳）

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

<a id="modules"></a>

## 4. 核心模块详细设计

<a id="transport"></a>

### 4.1 跨阶段数据传输、共享内存与序列化

<a id="transport-1"></a>

#### 4.1.1 跨两跳句柄透传与单写多读环形缓冲（对齐上游 `vllm-shm-object-storage`）

放弃初版中仅支持 Linux、仅支持 SPSC、且在 ZMQ 之外另起 `eventfd + SCM_RIGHTS + SHM 无锁队列` 的双通道方案。新设计聚焦**解决真实两跳瓶颈**并直接对齐上游 [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage) 与 [`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache) 的成熟模型：

- **两跳透传优先**：同机下 Worker 将连续 `uint8` 数组写入共享区，把轻量句柄经第一跳交给 Stage；**Stage 识别为透传大载荷句柄时，直接沿第二跳 ZMQ 控制帧原样转发给 API / 编码端**，不解包、不调用 `tobytes()`。多卡 DP 并发（MPSC）下按写者各自拥有独立单写多读环形缓冲（或写者 ID 分区），无需多写者锁争用。
- **单通知通道、零 `eventfd`**：直接复用现有 ZMQ / UDS 控制帧传递 `(shm_name, address, monotonic_id, hmac_sig, shape, dtype, nbytes)`。对 200–300 ms 间隔的 14 MiB 视频块，省略独立 `eventfd` / `SCM_RIGHTS` 可消除 Linux 专有 FD 传递与双队列状态分裂，并天然兼容 macOS（遵循上游 `vllm-mm-cache` 的 ≤ 30 字节 SHM 名称规范以适配 macOS 31 字节限制）。
- **单写多读回收与校验**：每个共享块载荷头保留 4 字节原子 `reader_count`，句柄附带共享段密钥签名的 HMAC-SHA256 防伪与防陈旧；所有预定读者显式消费完毕并递增 `reader_count >= handouts * n_readers` 后，写者按 FIFO 回收空间。超过单块上限或缓冲满时**自动回退为控制帧内联/按需 SHM 溢出**（对齐上游 `#73430`）。

<a id="fig-15"></a>

**图 22　跨两跳句柄透传与单写多读环形缓冲**（复用现有 ZMQ 控制帧传签名句柄，零 `eventfd`，Stage 不解包复制）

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
- **跨进程 `mmap` 的 Rust 安全与防 `SIGBUS`**：若未来引入 Rust 侧读取实现，禁止把可能被他进程写入的共享内存直接构造为长生命周期 `&[u8]`（避免 Rust aliasing UB），须采用受控拷贝或原子屏障下的只读边界访问；**严禁对仍被读者映射的后备文件执行 `ftruncate` 缩容**，避免触发 `SIGBUS` 击穿 API 进程。
- **低爆炸半径的溢出回退**：取代初版“槽位泄漏 → 整池排空重建”的高爆炸半径做法——当环形缓冲头部被慢消费者或异常会话暂占导致空间不足时，新块**自动降级走按需一次性 SHM（[`#73430`](https://github.com/vllm-project/vllm/pull/73430) 风格）或内联通道**，隔离慢会话并记录告警，绝不阻塞健康会话，也不覆盖未读数据。

<a id="fig-16"></a>

**图 23　显式释放与溢出回退的槽位状态机**（慢消费者触发按需回退，不拖垮整条通道）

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

**图 24　设备直写的时序约束**（仅在普通跨跳透传确认不足后作为后续可选路径）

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

#### 4.1.3 容量、锁页与上游 `ShmTensorArena` 的实战教训

按通道计算 `池容量 = Σ（环形区大小）+ 元数据与对齐开销`，锁页量仅对确有设备直写收益的区域单独计账。设计容量预算时，必须直接吸收上游 vLLM 在生产压测中已经验证的三条教训：

1. **固定大槽容易高回退且收益有限（上游 [`#68400`](https://github.com/vllm-project/vllm/pull/68400)）**：上游默认 `8 × 256 MiB` 固定槽在多图负载下有 **67%–72%** 的张量落回复制路径；即便扩到 `128 × 48 MiB`（6 GiB），端到端收益也仅 `+0.8%`（落在 `1.2%` 噪声内）。因此不能把固定大槽位池当成银弹，更不能用 600 MB 离线视频规格去给实时路径预留空间。
2. **大块主机拷贝瓶颈先用多线程切片解决（上游 [`#72064`](https://github.com/vllm-project/vllm/pull/72064)）**：`EngineCore` 默认单线程 `copy_` 只有 3–5 GB/s，上游用惰性 `ThreadPoolExecutor` 按 8 MiB 切片并发调用释放 GIL 的 PyTorch `copy_` 即显著提速，无需为此重写 Rust。
3. **超大突发载荷走按需 SHM 溢出（上游 [`#73430`](https://github.com/vllm-project/vllm/pull/73430)）**：容器 `/dev/shm` 通常受限，常态环形区按实时流合理设小，超大离线块走按需建段并在消费后立即 `unlink`。

<a id="fig-18"></a>

**图 25　固定大槽方案对 `/dev/shm` 容量的敏感度警示**（示例为 4 个独立通道，每槽 600 MB，未含元数据）

```mermaid
xychart-beta
    title "若按最大载荷预留固定槽位的内存膨胀"
    x-axis ["1 槽", "2 槽", "4 槽", "8 槽"]
    y-axis "十进制 GB" 0 --> 21
    bar [2.4, 4.8, 9.6, 19.2]
```

1. 启动时探测 `/dev/shm` 余量、容器内存上限与可锁页额度。实时流环形区与离线超大按需段分离预算。
2. 持续上报 `活跃字节 / 环形水位 / 溢出回退率 / 最老未释放句柄年龄`；一旦回退率偏高，先调优环形区大小或透传路径，而非盲目堆固定槽。
3. 离线任务有界排队；实时流按现有播放与取消协议处置积压，控制事件与关键帧不得静默丢弃。

<a id="transport-4"></a>

#### 4.1.4 线协议与跨语言 Schema 防漂移

P0 先修复 [`serialization.py#L109`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109) 的 `arr.tobytes()`（改用 `memoryview` 并支持透传 SHM 句柄描述符）。后续若在轨道 A/B 引入 `omni-wire` 控制帧，必须把上游 **[`#68343`](https://github.com/vllm-project/vllm/issues/68343)（Python `NixlKVConnectorStats` 9 个字段 vs Rust `NixlStats` 7 个字段导致 NIXL 指标静默丢失）** 的教训写进协议铁律：

<a id="fig-19"></a>

**图 26　同一元数据协议的三种载荷承载方式**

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

### 4.2 全双工实时入口、单主状态与音视频管线

<a id="services-1"></a>

#### 4.2.1 音频的分块语义与融合优化

[实时 PCM 工具](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/protocol/realtime/audio.py#L41)按调用创建重采样器并结束当前块。[已有流式实现](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L21)与 [Realtime Connection](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/realtime/connection.py#L1685) 支持按流复用。先确认具体调用方是否每块重建，不能把一条路径推广至所有音频接口。

<a id="fig-20"></a>

**图 27　同一个流的两种分块语义**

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

**滤波器长度与采样率有关。** [当前设计公式](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L49)先用最大公约数约分，再取 `20 × max(up, down) + 1`。下表取目标采样率 16 kHz。

| 输入 | 约分后 up / down | 总抽头数 | 实验要求 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 包含 G.711 解码与单独重采样两个口径 |
| 24 kHz | 2 / 3 | 61 | 检查常见语音分块与尾部 flush |
| 44.1 kHz | 160 / 441 | 8821 | 分开记录首次构造、复用后的卷积成本 |
| 48 kHz | 1 / 3 | 61 | 检查整数降采样路径 |

**已有 CPU 数值对照**　取 1 秒单声道 PCM16，输入 24 kHz，样本为 `round(16384 × sin(2π × 440 × n / 24000))`，分为 50 个 20 ms 块，目标 16 kHz，输出均为 16,000 个样本。

| 输出比较 | 最大绝对误差 | 误差超过 1 LSB 的样本数 |
|---|---:|---:|
| 跨块连续处理 vs 整段一次处理 | 0 LSB | 0 |
| 跨块连续处理 vs 每块独立结束 | 2652 LSB | 877 |

**实测结论与演进衔接**　P0 先在 Python 侧缓存只读多相 FIR 系数并按流维护历史状态（单核全双工上限从 ~45 路扩至 ~145 路）。本轮实测（[1.5.6](#duplex-saturation) 与 [1.5.7](#measurements)）已确认：**一次 PyO3 调用融合 Base64 解码 + G.711 查表 + AVX2/AVX-512 连续流重采样（释放 GIL）**相对优化 Python 连续流提速 **`6.3–13.8×`**（误差 ≤ 0.012 LSB），并将真实单核 APIServer 上限翻倍至 **~300 路**；因此 `omni-audio-core` + `omni-audio-py` 作为 **P1 首个落地 Rust 模块**优先交付，并在 P2 轨道 A 落地时复用同一 `omni-audio-core` 并入 `omni-media-pipeline`（对应 **[图 20](#overall)** 左列 L2）。

<a id="services-2"></a>

#### 4.2.2 视频与多模态输入

| 路径 | P0 纯 Python / GPU 改造 | 终态 Rust 轨道 A / 上游协同 | 正确性与性能检查 |
|---|---|---|---|
| 已是 `uint8` 的实时视频 | **`lingbot` GPU 侧补 `.contiguous()`** + Stage 句柄透传 + 显式释放回调 | 复用扩展上游 `vllm-shm-object-storage` 实现跨两跳零拷贝句柄透传，`omni-media-pipeline` 负责 fMP4 分片封装调度（编码继续调 NVENC/FFmpeg） | 帧数、顺序、时间戳、首段可解码、关闭和撤销顺序 |
| 浮点帧离线输出 | **前移至 `Model Runner` 的 GPU 侧量化**（同时砍 75% PCIe 与主机内存峰值） | 保持 GPU 侧量化（实测 CPU SIMD 仅快 1.50×，不重复造 CPU 浮点帧量化核），输出句柄走 `vllm-shm-object-storage` | 范围、舍入、通道顺序、色彩空间、步幅、奇数尺寸与像素误差 |
| 参考视频与图像 | 先验证 Python 内存流输入与解码上限 | 复用上游 `vllm-chat (llm-multimodal)` 与 [`#73214`](https://github.com/vllm-project/vllm/pull/73214) `MultimodalProcessorProvider` | 文件、内存输入一致，压缩大小与展开像素设上限 |
| 多视角 RGB、LiDAR、OpenPI | 保留现有安全上限校验并消除多余 `tobytes()` | 在 `omni-media-pipeline` 与 `omni-wire-schema` 统一做零拷贝元数据解析与上限门禁 | 视角顺序、时间对齐、数组 shape 与非法输入拒绝 |

单会话的 `ThreadPoolExecutor(max_workers=1)` 维护编码顺序，不能直接推断编码器内部线程数或实际 GIL 占比。迁移前分别记录排队、CPU 编码、封装和网络等待。

<a id="services-3"></a>

#### 4.2.3 实时接入、单主状态归属与重连边界（放弃独立 `omni-gateway` 代理）

原稿曾计划将 WebSocket、Base64 与重放日志拆到独立 Rust 进程 `omni-gateway`，把 `DuplexOrchestrator` 与打断失效判定留在 Python。结合源码核对与上游路线，**该拆分方案被明确否决**，原因有三：
1. **CPU 收益倒挂**：图 10 显示编排占 APIServer 50.0%，WS/JSON/Base64 仅占 15.8%；拆进程新增一跳 UDS/TCP 帧收发与 Python 事件循环唤醒，可能吃掉大半节省。
2. **破坏打断原子语义**：现有 [`session_attachment.py#L312`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L312) 在记入 `journal` 前通过同进程锁 `event_guard()` **原子检查** [`delivery.py#L191`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L191) 的 `invalidate(response_id, through_epoch)`。跨进程拆开后，已在管道在途的旧音频会被记入网关日志并发给客户端，直接恶化“打断后残留音频”。
3. **实时视频变成三跳且与上游冲突**：视频将变成 `Worker → Stage → Python 编排 → 网关` 三跳；同时上游 [`#74449`](https://github.com/vllm-project/vllm/issues/74449) 明确反对额外 HTTP/WS 代理，主张 `Server::router_extension` 单端口组合。

**修订后的单主演进路径（P0/P1 → 终态轨道 A）**：
- **P0 / P1 过渡阶段（Python 单主进程 + 轨道 B 音频核）**：`API 入口 + journal + delivery.invalidate + DuplexOrchestrator` 保持在同一 Python 进程原子临界区内；P0 消除 `journal` 二次 JSON 序列化，P1 接入 `omni-audio-py` 卸掉 55% 音频 CPU；多实例亲和路由交给标准无状态 L7 代理（Nginx / Envoy sticky session）。
- **P2 / P3 终极目标（轨道 A 单端口全 Rust 进程 `vllm-omni-rs`）**：随上游 `#74422` / `#74449`（单端口编译扩展）与 `#53452`（WebSocket `/v1/realtime`）稳定，将 **`omni-api-routes` + `omni-media-pipeline` + `omni-orchestrator`（含 `journal` 与原子打断状态机）** 整体编译进上游 `vllm-rs` 单端口进程——仍然保持单进程单主原子性，彻底突破 `>300 路/核` Python `asyncio` / JSON 天花板，且实时视频通过跨跳 SHM 句柄直达编码端，严禁三跳。

<a id="fig-21"></a>

**图 28　单主原子语义下的全双工语音请求、打断与回放路径**（`journal` 与 `invalidate` 始终处于同一进程原子临界区内）

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 单主服务进程（API + 编排 + journal + event_guard）
    participant W as 模型 Stage / Worker
    C->>S: WebSocket 音频与控制（打断 / 会话事件）
    S->>S: 进程内音频/格式处理（可选轨道 B 扩展）
    S->>W: 提交模型输入或取消指令
    W-->>S: 音频结果（附 response_id 与 epoch）
    S->>S: 原子临界区：校验 event_guard() 未失效 → 写入 journal
    S-->>C: 按序发送音频或文本事件
    C->>S: 确认已消费序号（ACK）
    S->>S: 按确认水位回收日志
```

<a id="fig-22"></a>

**图 29　重连请求的成功边界**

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

### 4.3 多阶段编排（`omni-orchestrator`）与集群协调（`omni-coordinator`）

对应 **[图 20](#overall)** 左列 L3，多阶段 DAG 编排（Thinker → Talker → Code2Wav、AR/DiT → VAE）与集群 Stage 副本协调是 vLLM-Omni 相比主仓单阶段推理最核心的新增前端/控制面能力，演进按 **P0 先止损 → P2/P3 并入轨道 A 全 Rust** 推进：

- **P0 短期止损（轻量 Python `spawn` + 事件驱动）**：[Coordinator 启动代码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54-L68)目前优先 `fork`（注释 L66 指出 `spawn` 会导入沉重模型栈），[广播端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/omni_coordinator.py#L65)存在 100 ms 硬编码节流，[成员管理器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/membership_controller.py#L42)有 500 ms 轮询周期。P0 先将其拆为仅 `import zmq` 的轻量 `spawn`-safe Python 入口，并将成员增删改为事件立即推送，同时消除 [Diffusion 发送端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L380)的 100 ms 重试与[结果轮询](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/orchestrator.py#L1715)的 1 ms 休眠空转。
- **P2 / P3 终态收口（并入轨道 A `vllm-omni-rs` 的 Rust crates）**：不再另起独立守护进程 `omni-coordd` 造成双进程打包税，而是将 **`omni-orchestrator`**（Multi-Stage DAG 拓扑调度、跨阶段流式桥接、单主全双工 `journal` 与原子打断）和 **`omni-coordinator`**（Stage 副本注册、版本化成员快照广播、健康检查与路由分发）直接作为 Rust crates 编译进轨道 A `vllm-omni-rs`，与上游 `vllm-engine-core-client` 和 `omni-wire-schema` 零拷贝衔接，彻底消除 Python `asyncio` 事件循环与多进程 `fork/spawn` 隐患。

<a id="fig-23"></a>

**图 30　成员变化与路由快照的可观测时间点**（P0 轻量事件推送 → P3 终态 `omni-coordinator` Rust 化）

```mermaid
flowchart LR
    A["Stage 副本注册或状态变化"] --> B["更新版本化成员表"]
    B --> C["关键变更立即推送 / 负载合并"]
    C --> D["omni-orchestrator 收到快照"]
    D --> E["Multi-Stage 路由表原子生效"]
```

订阅者启动、重连、检测到版本缺口时拉取完整快照，按启动代次和版本幂等应用，确保取消、超时与子进程死亡信号在跨阶段 DAG 中可靠传播。

<a id="services-5"></a>

### 4.4 后端统一 Rust 调度、KV / WorldKV 与跨阶段连接控制面

对应 **[图 20](#overall)** 右列轨道 B，终极目标架构下**后端所有控制面内核均统一至 Rust（纯核心 + 薄 PyO3，`panic = "unwind"`），唯一保留在下方的是 `Python Worker & Model Runner` 与成熟原生设备库**。相比上游 **[图 19](#fig-30)**，各模块严格区分“复用上游”与“Omni 新增”：

| 模块 | 来源归属与落地阶段 | 架构设计与演进边界 |
|---|---|---|
| **AR EngineCore & Scheduler**（原 `OmniARScheduler`，~8.4k 行） | **复用上游 `#66862` `rust_core`**（P2）+ `omni-ar-adapter` | **不自研 AR Rust 调度器**：清理 `OmniARScheduler` 对上游内部实现的 monkey-patch（如 `fast_allocate`），随上游 `#66862` 推进从“Python 深度子类覆写”重构为“复用上游 Rust 调度底座 + 边界注入 Omni 多模态/多阶段字段”，通过差分 fuzzing 验收逐位等价 |
| **`omni-diffusion-scheduler`**（原 `BaseScheduler` / `StepScheduler`，~1.8k 行） | **Omni 新增 Rust**（P3 终态统一） | 为与 AR 保持完全一致的 Rust EngineCore 控制面范式，将 Diffusion 调度整层迁入轨道 B 纯 Rust 核：统一承接 Stepwise / Tick / 离线批处理队列、热会话槽位隔离（LingBot / ABot）、CFG 与序列并行（SP）协调、步级缓存控制（Cache-DiT / TeaCache）及 **64B SHM 句柄零拷贝透传**；下方薄 PyO3 仅向 `Python Worker & Model Runner` 下发批执行指令 |
| **离散 `PrefixCache`**（`core/prefix_cache`） | **复用上游 `#72882` `vllm-kv-cache`**（P2） | **与 `WorldKV` 彻底解耦、不重复造轮子**：直接复用上游纯核 + 薄 PyO3 的 `vllm-kv-cache`（同算法实测 `8.97 → 1.71 ms`，**5.2×**），零 Python 镜像状态 |
| **`omni-worldkv`**（`ar_diffusion/worldkv.py`） | **Omni 新增 Rust**（P2） | 承接上游不会提供的**连续相机位姿检索 + Rewind 回滚 + 长时世界记忆槽位管理**；沿用 `#72875` 双 crate 范式（`omni-worldkv-core` + `-py`），纯核不持有 `PyObject` 引用并配套差分 fuzzing |
| **`omni-stage-connector + omni-host-runtime`**（`omni_connectors` / `memory_pool` / `host_weight_runtime`） | **Omni 新增 Rust**（P0 先行 Python 收口 → P3 终态统一） | P0 阶段先用 10 行 Python `ThreadPoolExecutor` + `hashlib.sha256`（实测 **`8.43 GB/s`**）与 `bisect` 内存池拿到即时收益；P3 终态统一迁入轨道 B Rust，集中治理跨阶段 SHM / RDMA / Mooncake 路由表、有序块内存池与并行权重元数据/校验调度——**底层密码学与 RDMA 传输仍直接绑定 OpenSSL / SHA-NI 与厂商 RDMA/NCCL 库，绝不重写底层算法与驱动** |

<a id="release"></a>

## 5. 构建、打包与多平台 CI/CD 落地策略

<a id="release-1"></a>

### 5.1 双轨独立制品、工具链与 ABI 边界

现有[构建配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1)使用 setuptools，支持 Python 3.11–3.14。[安装脚本](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43)按设备选择依赖。保留主包为纯 Python `py3-none-any.whl`，双轨 Rust 制品严格物理分离：

<a id="fig-24"></a>

**图 31　双轨构建产物与启动期一次性选择**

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
| 轨道 A · `vllm-omni-rs` | `rust-frontend/`，**`panic = "abort"`**，对齐上游 [`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）与上游 MSRV（如 Rust 1.95+） | 随上游 `#74422`/`#74449` 定稿后启用，单端口二进制装配上游前端与 `omni-api-routes` / `omni-media-pipeline` / `omni-orchestrator` / `omni-coordinator` / `omni-wire-schema`；验证单端口监听、`--dry-run`、信号与退出 |

纯 CPU 伴生包只管理主机缓冲区和纯算法，绝不链接 CUDA/ROCm/NPU 运行时；首期打包原型必须实测缓冲区输入、显式释放与 `unwind` 异常转译。

<a id="release-2"></a>

### 5.2 启动期一次性裁决与防漂移门禁（对齐上游 `#72401` 与 `#68343`）

放弃初版 `3 × 2^7`（128 种组合）的细粒度模块开关和“运行中按请求动态回退”，全面对齐上游 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 的简洁模型：

| 开关 | 启动期行为（全进程组一次性裁决） | 运行中行为 |
|---|---|---|
| `VLLM_OMNI_NATIVE=0`（默认起步） | 轨道 B 进程内扩展全部走 Python 路径 | 打印单行决策日志记录后端及原因 |
| `VLLM_OMNI_NATIVE=auto` | 启动期一次性校验版本、ABI（含 free-threaded 检查）与 Schema 指纹，将裁决结果 `0` 或 `1` 写死给所有子进程 | **不做运行中静默回退**，确保多副本/多 Worker 行为严格一致 |
| `VLLM_OMNI_NATIVE=1` | 强制启用；缺失伴生包或探针失败直接**拒绝启动（fail-closed）** | 防止 CI 或压测静默落回 Python 掩盖故障 |
| `VLLM_USE_RUST_FRONTEND={0,auto,1}` | 沿用上游 `#72401` / `#72769` 机制，通过 `--dry-run` 与插件规则在启动期裁决轨道 A 前端 | 单进程生命周期内不中途切换前端 |

<a id="fig-25"></a>

**图 32　实例级灰度与安全回滚**（启动期锁定后端，异常时按实例摘流回滚而非请求中途切协议）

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

### 6.1 四阶段演进路线图（从 P0 止损收敛至图 20 终极全 Rust 架构）

**当前进度**　已完成源码核对、上游 vLLM 双轨 Rust 主干对齐分析（[图 19](#fig-30)），以及 **`H200-why` 上覆盖全部三类场景的第二轮可复现重测**（含单核全双工并发摸顶 `C16→C384`、PyO3+SIMD 音频融合与 GIL 扩展、真卡 LingBot 两跳与 PyAV 编码、离线 `100/400 MiB` 传输、81×720p 浮点帧零拷贝 SIMD 与 6.37 GiB 权重并行 SHA-256）。实施遵循**“先拿最大 ROI，再随上游里程碑分步收敛至终极架构（[图 20](#overall)）”**的四阶段路线：

<a id="fig-26"></a>

**图 33　从 P0 纯 Python / GPU 止损到图 20 终极全 Rust 架构的四阶段演进**

```mermaid
flowchart TB
    A["阶段 0（P0）· 纯 Python/GPU 止损基线"] --> A1["视频 · GPU 连续化 + 跨两跳 SHM 透传 (58×)"]
    A --> A2["语音 · 连续流缓存 + journal 去重 + 轻量 spawn"]
    A --> A3["离线 · 400MiB 8T copy_ (17.7×) + 并行 SHA-256 (8.4GB/s)"]
    A1 --> B["阶段 1（P1）· 轨道 B 首个过关热点：omni-audio-core + -py (6.3–13.8×)"]
    A2 --> B
    A3 --> B
    B --> C["阶段 2（P2）· 对齐上游双轨：vllm-omni-rs (#74449) + 复用 AR 调度/KV (#66862/#72882) + omni-worldkv"]
    C --> D["阶段 3（P3 终态）· 架构一致性收口：omni-diffusion-scheduler + omni-stage-connector + omni-coordinator"]
    D --> E["终极目标达成 · 除 Python Worker / Model Runner 外控制面全 Rust + 实例级灰度"]
    classDef aim fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef mid fill:#fff1d3,stroke:#b78120,color:#583e12
    class B,C,D mid
    class E aim
```

| 阶段 | 建议节奏 | 建议参与角色 | 核心交付与退出门禁 |
|---|---|---|---|
| **阶段 0（P0）· 纯 Python/GPU 止损基线** | 2–3 周 | 性能、音视频、运行时 | 落地 GPU `.contiguous()`、去 `tobytes()`、跨两跳 SHM 句柄透传与显式释放、音频连续流缓存、`journal` 去重、轻量 `spawn` 协调器、线程池 SHA-256 与 `bisect` 内存池；固化剔除预热的 P50/P95/P99 硬基线 `B`，并清理 `OmniARScheduler` 中针对上游 KV 的内部 monkey-patch |
| **阶段 1（P1）· 轨道 B 首个 Rust 热点** | 3–4 周 | 音视频、运行时、CI | 建立独立 `rust-native/` Workspace（`panic = "unwind"`），交付已实测过关的 **`omni-audio-core` + `omni-audio-py`**（单核全双工上限 `145→300` 路，误差 ≤ 1 LSB），打通 `maturin` 打包、`abi3`/free-threaded 回退与显式释放门禁 |
| **阶段 2（P2）· 对齐上游双轨核心** | 4–6 周 | 前端、调度、KV、多模态 | ① 建立 `rust-frontend/`（`panic = "abort"`），随上游 `#74422/#74449/#53452` 装配 **`vllm-omni-rs`** + `omni-api-routes` + `omni-media-pipeline` + `omni-wire-schema` + `omni-orchestrator`（一期）；② 后端去继承化接入上游 **`#66862`（AR Scheduler）** 与 **`#72882`（`vllm-kv-cache`）**；③ 独立交付 **`omni-worldkv-core + -py`**（差分 fuzzing 验收） |
| **阶段 3（P3 终态）· 全 Rust 控制面一致性收口** | 4–6 周 | 调度、分布式、发布 | 将 **`omni-diffusion-scheduler`**（统一 AR/Diffusion Rust EngineCore 契约）、**`omni-stage-connector + omni-host-runtime`**（SHM/RDMA/Mooncake 路由与并行校验调度）及 **`omni-coordinator`** 收口入双轨 Rust；完成 `#72769` `auto` 兼容矩阵、CI Schema 双向门禁与实例级灰度回滚演练，达成 **[图 20](#overall)** 终极形态 |

每一阶段均以可复现端到端基准、双向 Schema 黄金测试与确定性种子差分 fuzzing 为退出门禁；前一阶段收益未固化前不跳级铺开后续模块。

<a id="delivery-2"></a>

### 6.2 性能实验与业务指标

| 业务场景 | 首轮配置 | 主要业务指标 | 必须一起报告 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，在可复现提交上实测 C16 / C32 / C64 与 CPU 配额 | 首段音频时间、掉音、停顿、**打断后残留音频**、帧间隔 P99、稳定输出会话数 | 全进程组核秒/音频秒、队列深度、GIL 等待、GPU Busy、实际接纳率、Fbank 开关 |
| 世界模型 | LingBot Stepwise 单请求，固定分辨率、轨迹、种子、解码器与块数 | 客户端首块、稳态相邻块间隔 P50/P95/P99、动作到首个受影响画面的时间 | 剔除预热块数、GPU `.contiguous()` 前后对比、两跳透传耗时、VAE 与编码占比、SHM 回退率 |
| 多实例实时服务 | 各独立后端保持单路生成，固定后端数与总设备数 | 每实例及合计有效帧率、尾延迟、公平性与中断恢复 | 分开标记“多实例共享前端”和“单实例多请求” |
| 离线 Diffusion | Wan2.2 完整视频与 Flux2 图像分别测试，指定输出格式及进程拓扑 | 端到端完成时间、单位时间成功请求、峰值内存与 `/dev/shm` | 去噪、VAE、跨跳透传、CPU 浮点帧命中率、封装与重叠 |
| 控制面与冷启动 | 轻量 Python `spawn` 协调器与线程池并行 SHA-256 | 启动到就绪、注册到可路由、故障到摘除、校验吞吐 | 广播触发方式、文件缓存状态（冷/热）与存储带宽利用率 |

<a id="fig-27"></a>

**图 34　世界模型端到端测量点**（控制事件与下一块可能错位，需要记录真正应用的块号）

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

<a id="delivery-4"></a>

### 6.4 端到端验收记录模板

此表用于阶段 0 → 阶段 1 准入决策，建议先填满 LingBot 单路两跳（含 GPU `.contiguous()` 与 Stage 句柄透传）。数字留空标“待测”。

| 记录项 | A · 现状实现 | B · P0 Python/GPU 透传 | C · Rust 候选（过关后填） |
|---|---|---|---|
| 仓库 SHA、上游 vLLM 版本、设备、拓扑与预热块数 | 待记录 | 与 A 对齐 | 与 B 对齐 |
| 输出形状、dtype、字节、轨迹、稳态样本数 | 待记录 | 同一输入 | 同一输入 |
| GPU 布局、D2H、第一跳、第二跳（透传/拷贝）耗时 | 待测 | 待测 | 待测 |
| 编码封装、客户端首块、稳态 P50 / P95 / P99、动作生效 | 待测 | 待测 | 待测 |
| 进程组核秒、`/dev/shm` 峰值、SHM 溢出回退率、显存 | 待测 | 待测 | 待测 |
| 正确性、显式释放归零、故障注入与日志位置 | 待记录 | 待验证 | 待验证 |
| 结论 | 基准 | 记录 `A → B` | 记录 `B → C`，明确保留、暂缓或止损 |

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

## 8. 与上游 vLLM 双轨 Rust（前端 + 后端内核）的兼容与架构协同

对照 **[图 19](#fig-30)** 与 **[图 20](#overall)**，vLLM-Omni 与主仓的协同横跨**前端轨（轨道 A）**与**后端内核轨（轨道 B）**：标准文本、通用 Chat、工具调用、分词、多模态缓存、SHM 环形缓冲、AR 调度底座与离散前缀缓存全部优先复用上游；vLLM-Omni 的专属 Rust 增量严格聚焦在**多阶段 DAG 编排（`omni-orchestrator`）、集群协调（`omni-coordinator`）、多模态协议与媒体流（`omni-api-routes` / `omni-media-pipeline`）、Diffusion 调度（`omni-diffusion-scheduler`）、连续位姿记忆（`omni-worldkv`）与跨阶段连接控制面（`omni-stage-connector`）**。所有对 `vllm.entrypoints.*` 的调用收敛在适配层（跟进上游 [`#52131`](https://github.com/vllm-project/vllm/pull/52131) 与 [`#47454`](https://github.com/vllm-project/vllm/pull/47454) / [`#65546`](https://github.com/vllm-project/vllm/pull/65546) 的 `EndpointPlugin` 演化）。

**上游最新默认化变化（2026-12-15）**　上游已合入 **[`#72769`](https://github.com/vllm-project/vllm/pull/72769)**，将 `vllm serve` 的默认 `VLLM_USE_RUST_FRONTEND` 切换为 `auto`（追踪见 [`#68784`](https://github.com/vllm-project/vllm/issues/68784)）。按 [`#72401`](https://github.com/vllm-project/vllm/pull/72401) 的 `frontend_selection.py` 规则，检测到 `general_plugins` 或 `endpoint_plugins` 时 `auto` 会回退 Python 前端。Omni 升级上游版本时必须把该判定纳入回归门禁，防止静默切进尚不支持 Omni 路由的上游前端。

<a id="fig-14"></a>

**图 35　上游 `auto` 默认化与单端口扩展回退策略**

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

| 上游对接点 | 对应 PR / 组件（已核实） | vLLM-Omni 协同策略（对应图 19 → 图 20） |
|---|---|---|
| 默认前端选择 | [`#72400`](https://github.com/vllm-project/vllm/pull/72400)（`--dry-run`）、[`#72401`](https://github.com/vllm-project/vllm/pull/72401)（`auto`）、[`#72769`](https://github.com/vllm-project/vllm/pull/72769)（默认 `auto`） | 补齐 `vllm serve`、`vllm serve --omni`、`vllm-omni serve` 三入口回归，验证启动期单行决策日志与 fail-closed |
| 单端口路由扩展 | [`#43774`](https://github.com/vllm-project/vllm/pull/43774)（`Server::router_extension`）、[`#74422`](https://github.com/vllm-project/vllm/pull/74422)（`run_with_frontend_extension`）、[`#74449`](https://github.com/vllm-project/vllm/issues/74449)（RFC） | 作为轨道 A 唯一前端装配形态，将 `omni-api-routes` / `omni-orchestrator` / `omni-coordinator` 编译进单二进制 `vllm-omni-rs`，替代独立代理 `omni-gateway` |
| 多模态与实时入口 | [`#73214`](https://github.com/vllm-project/vllm/pull/73214)（`MultimodalProcessorProvider`）、[`#53452`](https://github.com/vllm-project/vllm/issues/53452)（`/v1/realtime` WS + `#53454`）、[`#69115`](https://github.com/vllm-project/vllm/issues/69115)（STT） | 复用上游 WebSocket actor、流式输入与多模态处理器扩展点，叠加 Omni 音频/视频协议与 `omni-media-pipeline` |
| 共享内存与主机缓存 | [`vllm-shm-object-storage`](https://github.com/vllm-project/vllm/tree/main/rust/src/shm-object-storage)、[`vllm-mm-cache`](https://github.com/vllm-project/vllm/tree/main/rust/src/mm-cache)、[`#68400`](https://github.com/vllm-project/vllm/pull/68400)/[`#72064`](https://github.com/vllm-project/vllm/pull/72064)/[`#73430`](https://github.com/vllm-project/vllm/pull/73430) | 直接复用单写多读环形 SHM 与 HMAC 句柄，扩展跨两跳零拷贝透传与大载荷溢出；避开 `#68400` 固定大槽高回退，吸收 `#72064` 并发拷贝与 `#73430` 按需溢出 |
| 后端 AR 调度与 KV 内核 | [`#66862`](https://github.com/vllm-project/vllm/pull/66862)（`rust_core` AR Scheduler）、[`#72875`](https://github.com/vllm-project/vllm/issues/72875)/[`#72882`](https://github.com/vllm-project/vllm/pull/72882)（`vllm-kv-cache`）、[`#44981`](https://github.com/vllm-project/vllm/pull/44981)（`setuptools-rust`）、[`#68343`](https://github.com/vllm-project/vllm/issues/68343) | AR 调度与离散前缀缓存去继承化直接复用上游底座（绝不自研分叉）；Omni 新增的 `omni-diffusion-scheduler`、`omni-worldkv` 与 `omni-stage-connector` 严格沿用同一“纯核 + 薄 PyO3 + 零镜像 + 差分 fuzzing + 严格 Schema 门禁”范式，统一驱动底部 `Python Worker & Model Runner` |

上游升级时，按“普通 `vllm serve` → Omni Python 插件回退 → 轨道 B 伴生包（`omni-audio` / AR 适配 / `WorldKV` / Diffusion 调度）→ 轨道 A 单端口二进制 `vllm-omni-rs`”逐层验证。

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
