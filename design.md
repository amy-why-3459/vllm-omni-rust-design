# vLLM-Omni Rust 混合架构重构设计文档

**架构设计稿 · 2026-12-16**　｜　源码基准 `1729151118`　｜　全双工语音 · 实时世界模型 · 离线 Diffusion

模型完成一次推理，用户还要等多久才能听到下一段音频、看到下一组画面？这段等待取决于 CPU 处理、进程间传输和客户端消费速度。本设计沿着请求和结果的实际路径，划分 Python、Rust 和设备运行时的职责。

**总体方案**　Python 保留模型、调度主体、Worker 和业务编排。优先消除重复计算和拷贝，再对收益明确的 CPU 模块引入可选的 `vllm-omni-native` 扩展。网关和协调进程各自根据容量或故障隔离需求决定是否独立部署。

**阅读入口**　[重构动机](#motivation) · [为什么选 Rust](#why-rust) · [两组 CPU 实测](#measurements) · [模块优先级](#decision) · [架构全景](#overall) · [实施与验收](#delivery) · [复核索引](#evidence)

<a id="background"></a>

## 1. 背景、痛点与重构动机

<a id="motivation"></a>

### 1.1 为什么要重构？

当 vLLM-Omni 从一次请求返回一份结果，扩展到多阶段、长连接、可交互的生成任务时，同一份数据可能经历多次转换、跨进程传输和异步消费。过去按请求分配一次的资源，可能变成每个音频块或每组视频帧都要分配一次。用户还会在生成中途打断、转向、断线或取消请求。此时系统既要按时交付下一块，也要知道上一块是否还在使用。

| 场景与代表模型 | 一次请求内反复发生什么 | 设计要解决的问题 | 用户可见的指标 |
|---|---|---|---|
| 全双工语音 · MiniCPM-o 4.5 | 采集、重采样、编排、回传与打断交错进行 | 逐块重建滤波器浪费 CPU，慢连接可能积压旧音频。需要区分模型等待、事件循环排队和写出等待 | 首段音频时间、掉音、打断后残留音频、稳定会话数 |
| 实时世界模型 · LingBot、ABot | 一个会话持续生成多帧视频块，下一块还可能接收新动作 | 像素落到主机后可能再跨两个进程边界。需要定位每次复制、排队和最后一次读取，避免过早覆盖缓冲区 | 首块、稳态块间隔、动作到画面生效时间 |
| 离线 Diffusion · Wan、Flux | 输入解码、设备计算、结果搬运与编码有不同的并行度 | 大结果会增加主机内存峰值。需要把后台重叠工作和真正阻塞完成的工作分开 | 同等质量下的作业完成时间、吞吐、峰值内存 |

三类路径共用的重构点是**把数据的格式、所有权和完成条件写进接口**。例如，视频 Worker 交付一个数组后，Stage 能否直接把句柄转给编排进程，取决于它们能否访问同一共享区、编码器何时读完，以及取消后由谁回收。明确这些条件，才有依据选择复用、借用或复制。只替换某个序列化函数无法回答这些问题。

<a id="fig-1"></a>

**图 1　从用户体验反推第一轮工作**

```mermaid
flowchart TB
    A["用户感受到的延迟或容量限制"] --> B["语音 · 首包慢或掉音"]
    A --> C["世界模型 · 画面或动作滞后"]
    A --> D["离线生成 · 完成慢或内存高"]
    B --> E["测重采样、编排和发送等待"]
    C --> F["测推理、两跳 IPC 和编码重叠"]
    D --> G["测大张量、媒体处理和冷启动"]
    E --> H{"优化 Python 后仍受限？"}
    F --> H
    G --> H
    H -->|是| I["实现最小 Rust 原型并对拍"]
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

**图 2　相同的平均带宽可以对应完全不同的传输节奏**（10 秒示例）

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

Rust 适合这里的两类工作。一类是能把输入输出限定为连续缓冲区和少量元数据的 CPU 热点，另一类是需要独立管理大量连接、租约或后台任务的长驻服务。两者可以共用协议、错误类型和一致性测试，同时保持 Python 模型的迭代方式。

- **进程内计算**　PyO3 适配层一次接收整帧或整批数据，在输入已冻结或独占、计算不需要访问 Python 对象时释放 GIL。这样可以减少逐元素解释器调用，并让其他 Python 线程继续运行。对于已有 NumPy 或设备算子的路径，需把跨语言调用和拷贝成本一起计入。
- **资源生命周期**　Rust 的所有权、借用和 `Drop` 能把映射、文件描述符与本地租约绑定到明确的持有者。正常返回和可展开的错误路径共用释放逻辑。跨进程消费者、GPU 异步操作和异常退出仍需显式 ACK、完成事件、代次与隔离机制。
- **独立服务**　Tokio 可为连接读写、限流、取消和超时提供统一的异步执行方式。Rust 没有托管运行时的追踪式垃圾回收，依然可能遇到分配、锁争用和任务调度抖动。拆进程还会增加传输、部署和排障成本。
- **上游复用**　vLLM 的[实验性 Rust 前端](#upstream-model)已把 HTTP、文本处理和引擎通信分层。Omni 可在稳定边界复用通用能力，把新增工作集中在实时协议、多阶段传输和多模态状态上。

| 方案 | 优先使用的情况 | 需要承担的成本 |
|---|---|---|
| Python、NumPy、PyTorch、现有编解码库 | 去掉重复工作、批量化、共享内存视图、异步等待 | Python 对象遍历与事件循环竞争可能继续存在 |
| Cython 或 C++ 扩展 | 已有 C/C++ 依赖、设备接口、局部数值循环 | 特定构建链、ABI、所有权及多平台测试 |
| 独立服务，例如 Go | 网络与现有服务栈独立部署，核心逻辑很少嵌入 Python | 另一个部署单元，进程内复用和数据传输需另行设计 |
| Rust + PyO3 + Tokio | CPU 热点与服务进程可共用库，或共享内存需要可审计的所有权约束 | 需要 Rust 经验、FFI 安全审查、双实现回归和二进制分发 |

Python 已能借用共享内存和缓冲区。Rust 的增量价值要来自更低的热路径开销、更明确的资源管理，或可独立验证的进程隔离。原生内存、设备异步操作和外部指针仍需要显式检查。

<a id="benefits"></a>

### 1.3 预计收益总览

| 重构方向 | 已有证据 | 预期收益与本轮选择 | 仍需验证 |
|---|---|---|---|
| 音频处理 | 44.1 → 16 kHz，每 20 ms 块从 936.83 μs 降至 NumPy 16.52 μs，Rust 原型为 21.11 μs | 优先复用系数和固定分块计划。暂缓单独迁移重采样内核 | 真实入口命中率、可变块长、首包和进程组核秒 |
| 视频传输 | 13.71 MiB 单跳，动态共享内存 14.24 ms，复用并复制 2.61 ms，复用并借用 1.04 ms | 优先验证普通主机内存复用，明确消费者持有期 | 两跳端到端收益、池水位、慢消费者和取消 |
| 离线 Diffusion | 现有异步输出能把部分主机工作与计算重叠 | 减少同时存活的大缓冲区，降低峰值内存 | 设备空闲和主机等待能否同时减少 |
| 网关与协调进程 | 历史 16 路语音采样中，APIServer 编排占一半样本 | 对容量和故障恢复分别设目标，按需独立部署 | 高并发下的连接容量、掉音、总 CPU 与故障恢复时间 |

**证据口径**　前两行来自[本轮 CPU 微基准](#measurements)，第三行来自源码，第四行沿用历史采样。本文以“计算示例”说明量级，以“待测”标记尚无结果的指标。所有 Omni Rust 组件、开关与协议均为设计提案。现有数据不足以给出整机加速比。

<a id="scale"></a>

### 1.4 代码库体量与热路径分布

在 `vllm-omni@1729151118` 中，按 Git 跟踪的 `vllm_omni/` 下全部 `.py` 文件统计物理行，含空行与注释，不含测试、文档和外部依赖。下表按目录互斥分组。代码量描述维护范围，热路径占比由采样和计时确定。

| 模块目录 | 文件数 | 物理行数 | 对重构范围的影响 |
|---|---:|---:|---|
| `diffusion/models`、`model_executor/models` | 1,476 | 538,562 | 占 58.4%，保留 Python 模型及其设备调用 |
| `entrypoints`、`protocol` | 195 | 61,496 | 按入口区分音视频转换、协议解析与会话管理 |
| `engine` | 82 | 50,329 | 保留编排策略，明确传输和路由接口 |
| `distributed/omni_connectors`、`distributed/omni_coordinator` | 35 | 15,574 | 分开验证载荷传输和控制消息 |
| `core/sched`、`core/prefix_cache`、`host_weight_runtime` | 36 | 16,850 | 仅考虑能稳定复现的独立热点 |
| 其余目录 | 840 | 238,670 | 逐路径核实调用关系 |
| **合计** | **2,664** | **921,481** | 优先缩小跨语言接口，控制双实现维护范围 |

<a id="paths"></a>

### 1.5 全双工基线与三类场景的瓶颈分析

先确认系统允许的并发方式和数据实际走过的进程，再用历史采样与本轮对照判断值得优化的环节。[直接查看本轮实测结果](#measurements)。

<a id="workloads-2"></a>

#### 1.5.1 世界模型可以同时做什么

下表限定于仓库所列部署方案。Stepwise 指一个请求持续产生多个块，Tick 指一次请求推进一个块。一个 rollout 是从开始到结束的一段连续生成。

| 能力 | 当前证据 | 对评估的影响 |
|---|---|---|
| 同时接入多个 WebSocket | [视频处理器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/serving_video_output_stream.py#L171)为每条连接创建状态和队列 | 建立连接不能证明后台已开始生成 |
| 同时保留两份会话状态 | [LingBot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L887) 与 [ABot](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/abot_world/pipeline_abot_world.py#L619) 声明上限为 2，实际还受可用显存限制 | 可以验证状态隔离、内存占用与交替执行 |
| 同一副本执行两个 Paged KV 请求 | [初始化](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L263)限制 `max_num_seqs=1`，[逐步执行](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L763)再次检查 | 单副本 Stepwise 按单路生成验收，后续请求可能排队 |
| 同一请求使用多张卡 | 例如 [Hy-Nomas AR](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/hy_nomas_ar.yaml#L8) 使用两卡序列并行，仍配置一个请求 | 单请求并行度与用户并发数分别报告 |
| 多副本与多种 KV 后端 | [Tick Consumer](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/consumer.py#L112)要求一个副本。[Noisy KV](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/runner.py#L702)有独立批处理分支 | 限制按入口和后端说明，不能推广到所有 Diffusion 模型 |
| 实时视频压测 | [realtime-video CLI](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/cli/benchmark/cli_args.py#L688)要求 `--max-concurrency 1` | 多实例实验需另设流量发生器，并记录每路实际出块时间 |

<a id="fig-3"></a>

**图 3　两个客户端接入同一个 Stepwise 副本时的典型顺序**（假定请求均被接收，未发生取消或抢占）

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

**图 4　ABot 历史记录中的解码器差异**（H200 单卡，BF16，512 × 832，单位 ms，数值越低越快）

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

#### 1.5.3 世界模型的两次进程间传输

下面以 LingBot 的 `/v1/realtime/video`、常规像素输出、独立 Diffusion Stage 子进程和多进程 Worker 为例。内联 Stage、离线调用、直接输出 latent 和特定 NPU 布局需要另画实际路径。

<a id="fig-5"></a>

**图 5　LingBot 单块视频从解码到客户端的路径**（蓝色为设备侧，橙色为需要计时的进程边界）

```mermaid
flowchart TB
    A["Worker · DiT 与 VAE"] --> B["设备侧量化为 uint8"]
    B --> C["D2H 与主机布局整理"]
    C --> D["第一跳 · 数组写入 SHM，传递句柄"]
    D --> E["Stage 读取数组并组织结果"]
    E --> F["第二跳 · Msgpack 编码和 ZMQ 传输"]
    F --> G["API 进程解码、视频编码与封装"]
    G --> H["WebSocket 发送，客户端接收"]
    classDef device fill:#ddecfb,stroke:#3974a3,color:#123b60
    classDef hop fill:#fff0d9,stroke:#bd7825,color:#693e10
    class A,B device
    class D,F hop
```

| 路段 | 当前代码行为 | 应记录的数据 |
|---|---|---|
| 解码与设备搬运 | [像素输出](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2000)调用 [`_uint8_frames`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L348)，设备侧裁剪、量化后执行 `.cpu().numpy()`，某些布局还要交织通道 | VAE、量化、D2H 等待、布局整理耗时，形状、dtype、stride |
| Worker → Stage | 常规像素以 [`payload.video`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/models/lingbot_world/pipeline.py#L2417) 内的数组返回。大数组经 [`_ndarray_to_shm`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L370) 写入 SHM，普通路径在[接收时复制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L103)后释放 | 创建、写入、队列等待、读取、释放分开计时，记录字节和视图借用情况 |
| Stage → 编排进程 | [StageDiffusionProc](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_proc.py#L476) 逐块编码和发送，[StageDiffusionClient](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L223) 接收并解码。数组编码可能调用 [`tobytes()`](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/serialization.py#L109) | 编码、发送等待、接收、解码及实际消息大小，区分内联与子进程部署 |
| 封装与发送 | [流式编码器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L1057)接受 `uint8`。满足连续布局时[直接返回数组](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L660)。[每会话执行器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/serving_video_output_stream.py#L1087)维持编码与关闭顺序 | 编码排队、编码、封装、写 socket 等待、客户端到达间隔及取消耗时 |

**直接影响设计的结论**　对已经到达主机的 NumPy 数组，单独替换 SHM 分配器无法省掉前面的 D2H。若要设备直写池，必须把目标缓冲区提前交给像素输出逻辑，并明确 GPU 完成事件与主机布局。若第二跳占主要时间，优先验证句柄能否沿同机链路继续传递。

<a id="paths-2"></a>

#### 1.5.4 大于 1 MB 的对象到底走哪条路

<a id="fig-6"></a>

**图 6　现有 `diffusion/ipc.py` 的简化分支**（仅展示支持的数组和张量）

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
- **现有异步能力**见[异步输出设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/feature/async_diffusion_output.md)。请求模式可将计算结束与输出就绪分开。已经和下一次计算重叠的工作，不能再次作为可全部节省的时间。
- **另一个共享内存入口**是跨 Stage 的 [SharedMemoryConnector](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/connectors/shm_connector.py#L300)。它有按键获取、文件锁、发送缓冲复用和 FIFO 唤醒。它与 Worker 结果通道的协议不同，分别统计命中次数、系统调用和拷贝，不共用未经验证的固定次数。

<a id="paths-3"></a>

#### 1.5.5 离线 Diffusion 的统计边界

离线图像、完整视频、分阶段 DiT 和 VAE 的传输次数不同。按模型、部署拓扑、输出类型和分辨率组织样本。100–600 MB 可作为压力测试区间，各类样本的占比按实际请求分布设定。

<a id="fig-7"></a>

**图 7　端到端等待时间与后台工作如何重叠**（示意顺序，各段宽度没有时间含义）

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

第一轮分别测冷启动、首个请求、热态生成、结果返回。对大权重记录读取、校验和反序列化，对视频记录 [Base64 参考视频解码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L355) 与[浮点帧平面转换](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/video_api_utils.py#L729)是否实际命中。去噪主体留在现有执行栈。只有分段结果证明调度开销影响业务时，才重新评估其边界。

<a id="paths-4"></a>

#### 1.5.6 全双工语音的历史基线

历史 MiniCPM-o 4.5 实验采用 16 路实时会话、单卡、CUDA MPS、[部署配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml)，已移除历史张量反复拼接及 WebSocket deflate 干扰。原稿标记为 PR #12303 后 `7057360622`，主机标识 `H200-why`，设备字段 `NVIDIA L20X 143,771 MiB`，驱动 570.133.20，vLLM 0.35.0。该提交在本地浅克隆中不可解析，未取得原始 trace。下表保留原始记录供复核，后续报告需补齐完整 SHA、设备标识和采样文件。

| 进程 | CPU 占用 | 60 s RSS 增量 | 20 s 内 GIL 持有 / 等待 |
|---|---:|---:|---:|
| APIServer 与编排 | 42.6% | 20.8 MiB | 4103 / 665 ms |
| Stage 0 · Thinker | 85.5% | 289.7 MiB | 6311 / 887 ms |
| Stage 1 · Talker | 43.7% | 118.1 MiB | 3760 / 2011 ms |
| Stage 2 · Code2Wav 两个副本 | 16.5% / 17.0% | 79.7 / 26.3 MiB | 2533–2751 / 167–185 ms |

<a id="fig-8"></a>

**图 8　16 路语音各进程 CPU 占用**（原稿 `/proc` 采样 62 s，按进程列示）

```mermaid
xychart-beta
    title "CPU 占用 · 历史记录"
    x-axis ["API", "Thinker", "Talker", "Wav 0", "Wav 1"]
    y-axis "百分比" 0 --> 100
    bar [42.6, 85.5, 43.7, 16.5, 17]
```

<a id="fig-9"></a>

**图 9　APIServer 的 304 个采样点**（原稿 `py-spy` 12 s，100 Hz，按该进程样本数计算）

```mermaid
pie showData
    title APIServer 样本分布
    "编排与状态处理" : 152
    "asyncio 事件循环" : 56
    "WebSocket、JSON 与 Base64" : 48
    "输出处理" : 28
    "ZMQ 与序列化" : 20
```

编排占 50.0%，事件循环占 18.4%，网络协议和编解码占 15.8%，输出处理占 9.2%，ZMQ 与序列化占 6.6%。其中 Base64 解码占 30 个样本。把服务拆到独立进程后，需把网关、编排、IPC 线程的 CPU 一起计算。不能把进程间转移的工作记为 CPU 节省。

- Stage 0 的 741 个样本中，设备执行与模型封装 317 个，采样路径 282 个，音频特征提取 102 个，调度器 38 个，IPC 2 个。原稿还列出了音频编码器的子路径，嵌套样本不再累加。该配置未启用[已有增量 Fbank](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py#L346)。
- Stage 1 热点涉及采样与小算子发射。Stage 2 的大量样本处于轮询或等待。等待占比不能直接折算为加速空间。
- 原稿记录 20 s GPU Busy 为 65.90%（CUPTI 时间并集），NVML 均值为 65.23%，`audio_rtf` 为 0.99。GPU 空闲还受实时节拍、阶段依赖和模型行为影响，不能全归因于 GIL。`audio_rtf` 与 `busy_rtf` 分开报告。

**仍待验证**　C32、C64 和每卡 4–8 vCPU 配额是拟测试条件。先检查[阶段并发上限和部署覆盖项](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/deploy/minicpmo_4_5.yaml#L92)，同时报告提交数、接纳数、稳定输出数和排队数。只观察客户端连接数不足以证明引擎负载。

<a id="measurements"></a>

#### 1.5.7 本轮 CPU 实测一 · 高频音频重采样

**问题**　如果 Python 先消除重复构造，再预计算固定分块的滤波计划，Rust 内核还有多少收益？

在 Intel Xeon Platinum 8480C 上固定一个 CPU 核，每个采样率和实现各处理一次 10 秒合成单声道 PCM16。每次共 500 个 20 ms 块，目标采样率 16 kHz。输入使用固定随机种子 42。计时从开始处理第一块到得到最后一块 PCM 字节，包含逐块调用和输出转换，排除输入生成、可复用计划的一次性准备和结果校验。

| 输入 → 16 kHz | A · 现有函数 | B1 · 复用滤波器 | B2 · 预计算 + NumPy | C · 同计划 Rust | C 相对 B2 耗时 |
|---|---:|---:|---:|---:|---:|
| 24 kHz | 257.77 μs | 81.57 μs | 14.66 μs | 15.58 μs | +6.3% |
| 44.1 kHz | 936.83 μs | 85.75 μs | 16.52 μs | 21.11 μs | +27.8% |
| 48 kHz | 236.00 μs | 65.70 μs | 17.08 μs | 22.77 μs | +33.3% |

<a id="fig-28"></a>

**图 10　固定分块下，优化后的 NumPy 与 Rust 内核耗时**（按输入采样率成对排列，单位 μs/块，越低越好）

```mermaid
xychart-beta
    x-axis ["24k NumPy", "24k Rust", "44.1k NumPy", "44.1k Rust", "48k NumPy", "48k Rust"]
    y-axis "μs / 块" 0 --> 25
    bar [14.66, 15.58, 16.52, 21.11, 17.08, 22.77]
```

A 调用现有 `resample_pcm16_mono`。B1 复用重采样器并在每块前重置。B2 预计算输入位置与多相 FIR 权重，用 NumPy 批量求值。C 使用同一份位置和权重，通过 `ctypes` 逐块调用 Rust 标量循环。四者都按独立块结束，每档输出 160,000 个样本。B1 与 A 一致，B2 和 C 对 A 的最大绝对误差均为 1 LSB，超过 1 LSB 的样本均为 0。

**判断**　各档最大的节省都出现在 Python 侧消除重复工作之后。本次 Rust 原型在三档输入下均慢于 B2。实现间仍有向量化、数据布局和 FFI 的差异，结果只适用于这两个具体实现。若真实入口以变长块为主，需计入计划构建和缓存淘汰。连续流语义见[音频管线](#services-1)。

<a id="shm-results"></a>

#### 1.5.8 本轮 CPU 实测二 · 视频数组跨进程传输

**问题**　保持 Python 技术栈，单独改变共享区的生命周期和接收方式，可以省掉多少等待？

一个写进程和一个读进程固定在同一 NUMA 节点的两个物理核，每组顺序传输 24 个 `12 × 480 × 832 × 3` 的 `uint8` 块，每块 14,376,960 字节。每次只允许一块在途。生产者写入前开始计时，到接收进程拿到数组或只读视图为止。这对应[全景图](#overall)中 Worker 到 Stage 的第一跳，使用合成载荷模拟。接收方随后完整读取并校验 CRC32，释放视图并确认后，生产者才允许复用。校验与确认在计时窗外。

| 全部由 Python 实现 | 接收方式 | 平均就绪耗时 | CRC32 通过 |
|---|---|---:|---:|
| 动态分配 | 现有数组辅助函数，每块新建、写入、发句柄、打开、复制和解除命名 | 14.24 ms | 24 / 24 |
| 固定单槽 + 复制 | 双方预先映射，写入后通知，读端复制为私有数组 | 2.61 ms | 24 / 24 |
| 固定单槽 + 借用 | 复用同一映射，读端获取只读视图，消费完才归还 | 1.04 ms | 24 / 24 |

<a id="fig-29"></a>

**图 11　13.71 MiB 视频块的单跳就绪耗时**（单位 ms/块，越低越好，三组均未使用 Rust）

```mermaid
xychart-beta
    x-axis ["动态分配并复制", "单槽复用并复制", "单槽复用并借用"]
    y-axis "ms / 块" 0 --> 16
    bar [14.24, 2.61, 1.04]
```

**判断**　复用同时减少了分配、映射、页初始化和句柄传输等开销。借用把实际读取推迟到消费阶段，并要求槽位一直保留到读完。这里的 1.04 ms 只代表视图可用。两种固定槽方案均排除建池和预映射，使用 Pipe 通知。实验未覆盖设备搬运、ZMQ、第二跳、编码、慢消费者或 GPU 并发，不能把三组差值直接从客户端延迟中扣除。

两项实验均使用 Python 3.12.13、NumPy 2.2.6，原生内核由 `rustc 1.75.0 -O` 编译。每个配置只采集一个窗口，结果用于选择下一步，不估计分布稳定性。[复现命令和探针源码](https://github.com/amy-why-3459/vllm-omni-rust-design/tree/main/benchmarks) · [音频原始数据](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/audio.json) · [共享内存逐块数据](https://github.com/amy-why-3459/vllm-omni-rust-design/blob/main/benchmarks/shm.json)

<a id="principles"></a>

### 1.6 设计原则与非目标

1. **保持入口兼容。** 缺少原生包时可直接运行 Python 路径。按模块协商版本与能力，在新请求或新会话边界选择实现。
2. **先明确语义，再优化开销。** 音频保持分块、舍入和尾部规则，视频保持布局、时序和取消语义，跨进程传输覆盖最后一次读写。
3. **把资源上限纳入设计。** 复用池有字节预算、等待上限和异常隔离机制。网关有每会话队列上限和可观测的背压策略。
4. **控制迁移范围。** 模型、GPU 算子、主调度循环、KV 策略与设备流继续由现有后端管理。首期不扩展 Paged KV 的并发上限，不承诺跨 Worker 恢复模型状态，也不要求部署独立网关。

<a id="decision"></a>

## 2. Rust 重构模块评估矩阵与优先级

<a id="decision-4"></a>

### 2.1 模块优先级与停止条件

优先级表示验证顺序。每项原型都应有可停止的条件，避免一个组件的试验结果自动扩大到整套运行时。

| 优先级 | 模块与范围 | 进入生产实现的条件 | 收益不足时 |
|---|---|---|---|
| P0 | 三场景基线、追踪、构建与回退 | 能按请求和块复原时间线，能在无 Rust 环境启动 | 先补观测和环境记录 |
| P0 | 音频的 Python 复用与分块校验 | 先验证真实块长和缓存开销。暂缓独立 Rust 重采样，整链融合另测 | 保留现有入口与逐流状态 |
| P0 | `omni-shm` 普通共享内存池，先验证 Python 方案 | 首跳分配或拷贝占关键路径，容量与异常回收可控 | 保留动态 SHM 或 Python 复用池 |
| P0 | `omni-wire` 大缓冲区和元数据分离 | 第二跳或跨 Stage 的编码、复制成为瓶颈 | 复用现有协议，局部消除多余转换 |
| P1 | `omni-media` 媒体处理 | 浮点帧、参考视频或编码路径确有 CPU 热点 | 复用设备量化或现有媒体库 |
| P1 | 异步 Diffusion ZMQ、引擎通道 | 压力下出现可归因的事件循环阻塞 | 保留 Python 异步实现 |
| P1 | `omni-coordd` 协调进程 | 启动或故障隔离收益成立，注册与恢复可对拍 | 保留现有进程并加强启动顺序检查 |
| P1 | `omni-sched-kernels` N-gram | 实际使用该功能，冷启动或匹配占比显著 | 保留原有 Numba 或 Python 路径 |
| P2 | `omni-gateway`、`omni-ipc` 和 `omni-protocol` | 高并发或多后端需求已复现，所有权与重连边界清楚 | 维持 Python 服务，复用已验证的扩展 |
| P2 | `omni-prefix-core` 前缀缓存与 WorldKV | 长会话命中检索或搬运瓶颈，回滚轨迹一致 | 保留模型现有状态管理 |
| P2 | `omni-rdma-ctrl` 内存池与握手 | 多机压测确认碎片、锁等待或注册开销 | 先优化数据结构与 SDK 调用 |
| P2 | `omni-weight-store` 权重存储 | 完整校验影响就绪时间且存储仍有带宽余量 | 保留现有发布和校验实现 |

<a id="decision-1"></a>

### 2.2 把算法改进和语言迁移分开

<a id="fig-10"></a>

**图 12　三组对照各回答一个问题**

```mermaid
flowchart TB
    A["A · 当前 Python 默认路径"] -->|优化算法或协议| B["B · 优化后的 Python"]
    B -->|固定算法与语义| C["C · Rust 候选实现"]
    A -.->|A 到 C 为整体方案收益| C
    classDef baseline fill:#e5eef9,stroke:#396b99,color:#163450
    classDef candidate fill:#d8f1ea,stroke:#227969,color:#14392e
    class A,B baseline
    class C candidate
```

- 对耗时，分别报告 `1 − T_B/T_A`、`1 − T_C/T_B` 和 `1 − T_C/T_A`。对吞吐使用 `Q_C/Q_B` 等比值。两个阶段的百分比不能直接相加。
- 固定模型与权重、输入轨迹、输出质量、请求节奏、硬件、线程数、CPU 配额、拓扑、采样窗口和预热条件。每个配置采集一次。窗口内按实际事件算分位数，报告样本数，事件过少时列出原值和最大值，不把短窗口的 P99 当作稳定承诺。
- 无法在 B 和 C 间保持相同语义时，单列为架构实验。例如从单进程切到独立网关，需核算新增进程和 IPC 开销。缺少 B 时只报告整体方案收益。
- 正确性、可恢复性和可运维性也可以独立支持立项。此时记录具体故障、修复机制及故障注入结果，无需假设吞吐提升。

| 实验 | A · 现有路径 | B · 优化后的 Python | C · Rust 候选 | 最终判断依据 |
|---|---|---|---|---|
| 音频重采样 | 逐块构造滤波器 | 同语义缓存系数，另测连续状态 | 同一系数、舍入和分块规则 | 每秒音频核秒、边界误差、首包和掉音 |
| 普通 SHM | 动态创建、写入、读出 | 复用内存段，使用相同借用规则 | 同容量的槽位池与通知机制 | 两跳总耗时、块间隔、峰值常驻内存 |
| CUDA 直写 | 支持该字段的原生传输开关 | 一次注册并复用目标，保持相同设备输出 | Rust 管理租约，设备操作沿用平台接口 | 注册次数、D2H、实际重叠、锁页预算 |
| 序列化 | 现有 Msgpack | 分离元数据与大缓冲区 | 同格式的批量编码与解析 | 每跳字节、拷贝数、编解码 CPU 与兼容性 |
| ZMQ | 当前收发与背压重试 | Python 异步等待、限流与取消 | 同一队列上限的 Rust I/O 线程 | 事件循环延迟、积压、取消响应 |
| 媒体 | 按接口分别记录现有转换 | 内存输入、复用缓冲、设备侧已有转换 | 同像素契约的 SIMD 或并行实现 | 视频质量、编码等待、首块和稳态时间 |

<a id="decision-2"></a>

### 2.3 用关键路径估算收益上限

假设一个块需要 250 ms，待优化部分完全串行，且耗时降为原来的三分之一。若该部分耗时为 `t`，新总耗时为 `250 − t + t/3`。已有重叠时，使用真正阻塞下一步的部分重算。

<a id="fig-11"></a>

**图 13　同样的 IPC 三倍加速，对端到端延迟的影响**（计算示例，横轴为优化前串行 IPC 耗时）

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

这也是决定优先级的依据。即使平均耗时收益有限，若同一环节反复触发可观测的掉帧、超时或内存峰值，仍可按尾延迟或稳定性问题单独评估。

<a id="decision-3"></a>

### 2.4 性能目标与验证口径

下表保留原稿的主要量级作为探索记录。本轮局部实验无法验证这些系统级目标，项目验收以固定测试条件后的对照结果为准。

| 原探索值 | 需要先回答的问题 | 报告口径 |
|---|---|---|
| 大张量吞吐 3–5 倍，P99 降 60%，单块低于 2 ms | 哪一跳、多少字节，是否包含 D2H、排队、接收端构造完整对象？ | 分列主机 IPC、设备到消费者、客户端到达，按大小分桶 |
| 重采样 10–30 倍，帧转换 3–8 倍 | 是否重复设计滤波器？是否真的进入浮点量化分支？ | 每种输入单独比较 B 与 C，附路径命中率 |
| 前端 CPU 降 60%–75%，出站 P99 低于 2 ms | 工作是否转移到新进程？负载和输出音频时长是否相同？ | 全进程核秒/有效音频秒，另列网关入队到写出及客户端指标 |
| 成员感知低于 5 ms，启动低于 10 ms | 是否包含 100 ms 聚合窗口、进程创建和就绪握手？ | 注册到可路由、发布到收包、进程创建到可用分开计时 |
| 权重冷启动降 50% | 完整校验占冷启动多少？文件缓存是否一致？ | 校验阶段、模型就绪总时间和读取带宽 |
| 跨 Worker 恢复成功率 100% | 连接断开时原模型状态和日志是否仍在？ | 按故障类型给出成功数、尝试数、拒绝原因及重复或丢失事件数 |

<a id="architecture"></a>

## 3. 总体目标架构（vLLM 主仓与 vLLM-Omni 的 Python / Rust 边界全景）

<a id="upstream-model"></a>

### 3.1 上游 vLLM 整体架构

以 [vLLM `3c5cdcfee7` 的 Rust Frontend 说明](https://github.com/vllm-project/vllm/blob/3c5cdcfee76bbd4fd26a77fd2b97520ecaa78e38/rust/README.md#L1-L39)为基准。该版本把 Rust 前端标记为实验性，保留 Python 引擎。下图以 Python 负责启动前端子进程的模式为例，省略其他启动模式与非生成类请求。

<a id="fig-30"></a>

**图 14　上游 vLLM 的实验性 Rust 前端与 Python 引擎**（橙色为上游 Rust 组件，蓝色为 Python，虚线为启动关系）

```mermaid
flowchart TB
    L["Python 启动与进程监督"] -.-> R["vllm-cmd / vllm-rs"]
    R -.-> S["vllm-server · HTTP / axum"]
    U["OpenAI 兼容请求"] --> S
    S --> C["vllm-chat · 模板、工具与推理内容解析"]
    C --> T["vllm-text · 分词与增量反分词"]
    T --> F["vllm-llm · Token 接口"]
    F --> Z["vllm-engine-core-client"]
    Z <-->|ZMQ / MessagePack| E["Python EngineCore · 调度与推理"]
    classDef rs fill:#fff0d5,stroke:#b6721e,color:#5a390b
    classDef py fill:#e3efff,stroke:#3977a9,color:#173958
    class R,S,C,T,F,Z rs
    class L,E py
    style U fill:#f3f5f8,stroke:#8293a4,color:#374b5a
```

上游的关键复用点在 HTTP 和引擎协议层。一个 Omni 请求可能跨 Thinker、Talker、音频解码或 Diffusion 多个阶段，还有会话附着、打断、控制事件生效等语义。这些逻辑留在 Omni 编排层。上游接口尚未满足部署要求时，沿用 Python 入口，详见[第 8 章](#upstream)。

<a id="architecture-1"></a>

### 3.2 vLLM-Omni 整体目标架构

建议先以 PyO3 扩展验证独立的 CPU 热点。网络接入、会话路由或协调服务需要单独扩缩容与故障隔离时，再把同一套核心库编入独立进程。两种接入方式共享协议、错误码、黄金样本和可观测字段。

<a id="overall"></a>

<a id="fig-12"></a>

**图 15　vLLM-Omni 目标架构与 Python / Rust 分工**（实线为请求与结果，虚线为控制或进程内调用。蓝色保留 Python，橙色为可选 Rust，绿色沿用设备与媒体库）

```mermaid
flowchart TB
    U["客户端 · 语音 / 实时视频 / 离线生成"]
    U <-->|默认入口| P["Python API · 协议与会话"]
    U <-->|按需接入| G["可选独立网关 · omni-gateway"]
    P <--> O["Python 编排 · 路由 / 打断 / 控制生效"]
    G <--> O
    C["可选协调进程 · omni-coordd"] -.->|注册与健康| O
    O <-->|消息与结果| S["Python Stage · 调度与结果传递"]
    S <-->|命令与数组| W["Python Worker · 模型 / KV / 设备事件"]
    W <--> D["设备运行时 · PyTorch / CUDA / 厂商库"]
    P -.-> A["进程内扩展 · 音频 / 媒体"]
    S -.-> T["进程内扩展 · wire / SHM"]
    W -.-> H["进程内扩展 · SHM / 批量算法"]
    classDef py fill:#e3efff,stroke:#3977a9,color:#173958
    classDef rs fill:#fff0d5,stroke:#b6721e,color:#5a390b
    classDef hw fill:#d8f3e7,stroke:#238467,color:#123e30
    class P,O,S,W py
    class G,C,A,T,H rs
    class D hw
```

**按业务读图**　[全双工语音](#services-3)关注接入到编排之间的会话归属。[实时视频](#paths-1)从 Worker 反向追踪数组如何经 Stage 到达编排进程。[离线生成](#paths-3)重点看设备结果何时就绪以及何时可以释放。图中默认入口和可选网关是按请求选择的两条接入路径。控制消息与媒体载荷分别限流。

图中的进程内扩展由各 Python 进程按需加载 `vllm-omni-native`。它不增加独立请求队列。不同进程即使使用同一份 Rust 库，也需要通过显式协议共享载荷和转移租约。

| 保留位置 | 负责内容 | 边界依据 |
|---|---|---|
| Python 服务与编排 | CLI、配置、标准路由适配、DuplexOrchestrator、模型插件、交互事件生效规则 | 依赖 tokenizer、renderer 和模型特定状态 |
| Python Stage 与模型 | StageEngineCore、AR / Diffusion 调度主体、Worker、PyTorch 模型、流与设备事件 | 依赖上游对象、设备后端和动态图生命周期。两个模型目录共 538,562 行，详见第 1.4 节 |
| 进程内 Rust | 整帧音频、整块数组、批量匹配、线协议、槽位管理等已验证热点 | 可用连续缓冲区表达输入输出，能独立做一致性测试 |
| 可选独立进程 | 实时网络接入与日志、协调器注册和通知 | 可按连接或故障域独立部署，需明确状态归属与退出策略 |
| 原生设备与传输库 | CUDA Graph、Triton、C++ 算子、厂商 RDMA 和硬件编解码器 | 保留成熟实现与平台差异，避免把设备运行时引入通用 CPU 包 |

<a id="architecture-2"></a>

#### 3.2.1 跨语言接口与所有权

<a id="fig-13"></a>

**图 16　跨语言调用按整批进行，所有权覆盖最后一次使用**

```mermaid
sequenceDiagram
    participant P as Python 调用者
    participant B as PyO3 边界
    participant R as Rust 核心
    P->>B: 缓冲区、布局与所有者
    B->>B: 检查类型、范围与权限
    B->>R: 释放 GIL 后处理原生缓冲区
    R-->>B: 结果或结构化错误
    B-->>P: 持有 GIL，返回结果与租约
    P->>B: 最后一个视图释放
    B->>R: 归还或确认
```

跨界前确定输入是否会被其他线程修改。仅持有 Python 对象引用不能防止内容被改写。可变输入必须独占、冻结或复制。释放 GIL 后不访问 Python 对象，不逐字段、逐 token 回调。发生异常时返回有类型的错误，保留原请求 ID。禁止把 CPU 指针接口用于直接读取设备地址。

<a id="architecture-3"></a>

### 3.3 单一 Cargo Workspace 目录规划

按原型需要逐个创建 crate。下列名称是职责划分，首期只需构建所选实验的最小依赖集。

```text
rust/
├── Cargo.toml                       统一依赖、特性与编译配置
├── pyproject.toml                   仅用于独立伴生包
└── crates/
    ├── omni-py/                     PyO3 适配和错误映射
    ├── omni-audio/                  重采样、PCM、G.711，可选 VAD
    ├── omni-media/                  帧格式、量化、内存输入
    ├── omni-wire/                   张量描述符、Msgpack 与版本协商
    ├── omni-shm/                    主机内存池、租约、通知
    ├── omni-ipc/                    引擎控制帧、流控与传输适配
    ├── omni-protocol/               实时音视频和 OpenPI 协议
    ├── omni-sched-kernels/          批量 N-gram 等纯算法
    ├── omni-prefix-core/            前缀与世界模型历史缓存
    ├── omni-rdma-ctrl/              分配、租约和握手
    ├── omni-weight-store/           权重校验与容量记录
    ├── omni-gateway/                可选 Tokio 服务
    └── omni-coordd/                 可选协调服务
```

<a id="modules"></a>

## 4. 核心模块详细设计

<a id="transport"></a>

### 4.1 跨阶段数据传输、共享内存与序列化

<a id="transport-1"></a>

#### 4.1.1 普通主机内存池与消息流

第一版仅处理同一台主机、单写者与单读者之间的大块数值数组。首选用例为 LingBot 的连续 RGB `uint8` 数组。跨机器、跨共享内存命名空间和多读者广播分别保留当前路径。先证明普通共享内存复用和减少接收端拷贝是否值得，再测试设备直写及多生产者队列。

<a id="fig-15"></a>

**图 17　目标内存布局与消息流**（消息传元数据，数组保留在同机共享区）

```mermaid
flowchart TB
    subgraph Arena["同机共享区"]
        H["控制头 · 池代次与队列"]
        S["槽位表 · 权属、偏移与长度"]
        B["数据区 · 对齐的分级缓冲区"]
    end
    W["生产者"] -->|申请写租约| H
    W -->|写入数据| B
    W -->|完成后发布| S
    W -->|发送池、槽号与代次| R["消费者"]
    R -->|校验描述符| S
    R -->|取得只读视图| B
    R -->|最后一次使用后确认| H
    classDef mem fill:#d9f1eb,stroke:#167966,color:#103c35
    class H,S,B mem
```

- **池与标识**　按传输通道初始化 `mmap`。控制头记录魔数、版本、池 ID、启动代次和容量。槽位保存 `slot_id`、递增代次、状态、偏移、长度、生产者与读者身份、心跳及请求标识。按键查找需核对完整键，哈希只用于定位。
- **发布与获取**　生产者独占写入。确认数据与设备操作完成后，用 Release 顺序发布描述符再通知。消费者以 Acquire 顺序读取，核对池代次、槽代次、状态及边界。旧消息、重复确认和迟到通知不得改变新租约。
- **跨进程通知**　Linux 可在本机 UDS 握手时通过 `SCM_RIGHTS` 交换 `eventfd`。就绪队列保存事实，唤醒只提示重新检查。丢失、合并或重复唤醒均需能恢复。其他平台先回退已有实现。
- **只读与可写**　消费者借用只读数组时，由 Python 基对象持有本地租约，派生视图也须保留该所有者。调用方要求可写 Tensor 或下游库不能保证只读时，返回独立副本。跨进程归还需要共享状态或显式确认，单个进程内的 `Arc` 无法代替跨进程协议。

<a id="transport-2"></a>

#### 4.1.2 生命周期覆盖最后一次设备和主机访问

**最关键的安全条件是，槽位重新分配前，旧写者、设备任务和读者都已停止访问该内存。** 超时仅触发调查和隔离。代次可以拒绝过期消息，无法阻止已提交的 DMA 覆盖新内容。

<a id="fig-16"></a>

**图 18　槽位状态机与隔离路径**（Quarantine 表示隔离，Retired 表示退出分配）

```mermaid
stateDiagram-v2
    direction TB
    [*] --> Free
    Free --> Writing: 申请写租约
    Writing --> Ready: 写入和设备事件完成
    Ready --> Reading: 校验后取得读租约
    Reading --> Free: 最后一次使用完成
    Writing --> Quarantine: 超时或设备错误
    Ready --> Quarantine: 取消或交付不明
    Reading --> Quarantine: 读者失联
    Quarantine --> Free: 确认旧访问已终止
    Quarantine --> Retired: 无法证明安全
    Retired --> [*]
```

| 异常 | 必须执行的动作 | 放行条件 |
|---|---|---|
| 写者超时，设备仍可能直写 | 停止发布并隔离，保留源 Tensor、目标映射和设备事件 | 设备完成已确认，写者无法再次访问 |
| 消费者取消、崩溃或长时间持有视图 | 停止新借用，处理已发出的读租约及在途消息 | 确认所有读者和异步编码器都已完成或安全退出 |
| 进程重启、PID 重用或旧确认迟到 | 校验启动代次、槽代次和进程身份，忽略旧确认 | 新旧进程的租约完全区分 |
| 设备清理失败，状态未知 | 将槽位置为 `Retired`，停止继续注册，必要时排空并重建池 | 原进程和设备资源完成安全清理前不复用或取消映射 |
| 队列满，或单块超出最大槽 | 有界等待后按流类型回退、拒绝或取消 | 不覆盖未消费的数据，不在事件循环内无限等待 |

保留现有 [CUDA 不确定清理路径](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/ipc.py#L40) 的保护原则。若需把同一块从 Stage 转交给 API，先完成新读者租约的交接再释放旧租约。第一版未支持该能力时，在边界显式复制并报告这一次成本。

<a id="fig-17"></a>

**图 19　设备直写的时序约束**（后续可选路径）

```mermaid
sequenceDiagram
    participant W as Python Worker
    participant D as 设备复制流
    participant P as 共享内存池
    participant R as 消费者
    W->>P: 申请已注册的写槽
    W->>D: 等待计算完成并提交 D2H
    alt 复制完成
        D-->>W: 完成事件
        W->>P: 发布槽位与代次
        P-->>R: 发送可读描述符
        R-->>P: 读完后归还槽位
    else 超时或设备状态未知
        W->>P: 隔离槽位，保留映射
        Note over D,P: 未确认设备停止访问前禁止复用
    end
```

<a id="transport-3"></a>

#### 4.1.3 容量、锁页与背压

按通道计算 `池容量 = Σ（每级槽位大小 × 数量）+ 元数据与对齐开销`。进程组按物理共享区去重，全局预算还要覆盖跨通道并发、临时回退和隔离槽位。锁页量单独计账，仅对确有设备直写收益的区域注册。

<a id="fig-18"></a>

**图 20　容量对槽位数量的敏感度**（示例为 4 个独立通道，每槽 600 MB，假设整池锁页，未含元数据）

```mermaid
xychart-beta
    title "每通道预留槽位与总内存"
    x-axis ["1 槽", "2 槽", "4 槽", "8 槽"]
    y-axis "十进制 GB" 0 --> 21
    bar [2.4, 4.8, 9.6, 19.2]
```

以 8 槽为例，单个通道需要 4.8 GB，四个通道共 19.2 GB。实际容量依据各类载荷分布和最大同时在途块数确定。不能用离线大视频的最大尺寸为所有实时路径预留空间。

1. 启动时探测 `/dev/shm`、容器内存上限、可锁页额度、设备可注册能力和 NUMA 位置。小块可内联，中块和大块分池，超大块使用原有有界回退路径。
2. 跟踪 `使用中 / 空闲 / 隔离 / 退役` 字节、峰值锁页量、等待时间、回退计数和未归还租约年龄。空闲扩展段只在无引用并成功注销后缩容。
3. 离线任务优先排队，设置等待上限。实时流按现有播放与取消协议处置积压。控制事件、确认消息和解码依赖帧不能静默丢弃。每条会话设字节与事件数配额。

<a id="transport-4"></a>

#### 4.1.4 线协议与跨 Stage 兼容

提议 `omni-wire v2` 将元数据与大块数据分离。先按通道握手协商支持的版本、最大载荷、布局、传输方式和读写权限。双端都能处理时才启用新帧，旧端按原协议通信。协议协商与单个请求的解析错误分开处理。

<a id="fig-19"></a>

**图 21　同一元数据协议的三种载荷承载方式**

```mermaid
flowchart TB
    A["控制帧 · 版本、长度、请求与块标识"] --> B["Msgpack · 类型、形状与范围"]
    B --> C{"双方已协商的承载方式"}
    C -->|小对象| D["内联数据"]
    C -->|同机共享池| E["池 ID、槽号、代次和租约"]
    C -->|跨机或不共享内存| F["分帧字节流或现有 RDMA 传输"]
    D --> G["校验后构造目标对象"]
    E --> G
    F --> G
```

| 字段组 | 拟定规则 |
|---|---|
| 头部 | 魔数 `OMW2`、明确字节序的长度与标志位、元数据长度和载荷计数。先验证长度与上限，再申请内存 |
| Tensor 描述符 | ID、dtype、字节序、shape、offset、byte_len、载荷引用。第一版只允许连续布局，非连续输入先显式整理并记账 |
| 解码 | 检查维数和尺寸乘法溢出、字节数一致性、对齐、范围与权限。保留 bfloat16 位模式、空张量和标量语义 |
| 元数据修补 | [末阶段标量更新](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/async_engine_utils.py#L236)可重编码小头部并复用载荷。若最终 API 要求连续 `bytes`，拼接成本照实记录 |
| OpenPI | [现有解析器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/protocol/numpy_msgpack.py#L128)的载荷 64 MiB、容器预算、重复键及 dtype 校验均需保留。用深嵌套和非法输入测试解析成本与错误码 |

仅在可以安全借用同一片主机缓冲区的具体边界使用“零拷贝”表述。设备搬运、布局整理、跨机传输、编码器内部转换以及需要独立可写存储的步骤均单列。一个裸指针或本地 SHM 句柄不能直接跨主机使用。

<a id="services"></a>

### 4.2 全双工实时网关与音视频管线

<a id="services-1"></a>

#### 4.2.1 音频的分块语义与正确性

[实时 PCM 工具](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/protocol/realtime/audio.py#L41)按调用创建重采样器并结束当前块。[已有流式实现](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L21)可以保留历史样本。其他服务入口也有按流复用的实现，例如 [Realtime Connection](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/realtime/connection.py#L1685)。先确认具体调用方是否每块重建，不能把一条路径推广至所有音频接口。

<a id="fig-20"></a>

**图 22　同一个流的两种分块语义**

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

**滤波器长度与采样率有关。** [当前设计公式](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/utils/audio_resample.py#L49)先用最大公约数约分，再取 `20 × max(up, down) + 1`。下表取目标采样率 16 kHz。相同采样率可以直接返回，异常比例按入口的限制或回退规则处理。

| 输入 | 约分后 up / down | 总抽头数 | 实验要求 |
|---|---:|---:|---|
| 8 kHz | 2 / 1 | 41 | 包含 G.711 解码与单独重采样两个口径 |
| 24 kHz | 2 / 3 | 61 | 检查常见语音分块与尾部 flush |
| 44.1 kHz | 160 / 441 | 8821 | 分开记录首次构造、复用后的卷积成本 |
| 48 kHz | 1 / 3 | 61 | 检查整数降采样路径 |

**已有 CPU 数值对照**　取 1 秒单声道 PCM16，输入 24 kHz，样本为 `round(16384 × sin(2π × 440 × n / 24000))`，分为 50 个 20 ms 块。使用仓库现有 Python 实现，目标 16 kHz，输出均为 16,000 个样本。1 LSB 表示 PCM16 整数的一个量化单位。

| 输出比较 | 最大绝对误差 | 误差超过 1 LSB 的样本数 |
|---|---:|---:|
| 跨块连续处理 vs 整段一次处理 | 0 LSB | 0 |
| 跨块连续处理 vs 每块独立结束 | 2652 LSB | 877 |

这个样本证明了两种边界处理会产生不同输出，不能推断听感或 Rust 性能。兼容模式按旧分块输出验收。连续模式以完整波形为参考，分别核对总长度、相位、尾部、重置和块边界。两条路径各自以最大误差不超过 1 LSB 为候选标准，另加静音、脉冲、随机分块、极值和采样率切换。压缩编码和 VAD 分别按解码质量及事件时序验收。

**下一步集成验证**　缓存只读的多相 FIR 系数，限制缓存条目和总字节。每条流独立保存历史、相位和结束状态。一次调用完成整块 Base64 解码、G.711 查表、PCM 格式转换及必要的重采样。内部接口传递带采样率、声道和 dtype 的二进制 PCM。将 VAD、Fbank、Opus、FLAC、MP3 和变速处理纳入后续独立实验，避免不同改动互相干扰。

<a id="services-2"></a>

#### 4.2.2 视频与多模态输入

| 路径 | 可验证的候选改造 | 正确性与性能检查 |
|---|---|---|
| 已是 `uint8` 的实时视频 | 复用连续数组，减少中间副本，必要时调整编码任务并发 | 帧数、顺序、时间戳、首段可解码、关闭和撤销顺序 |
| 浮点帧离线输出 | 合并裁剪、舍入、量化、RGB 到 gbrp 或 YUV 平面整理，按帧并行 | 范围、舍入、通道顺序、色彩空间、步幅、奇数尺寸与像素误差 |
| 参考视频与图像 | 先验证 Python 内存流输入，后评估 Rust 解封装和 SIMD 解码 | 文件、内存输入结果一致，压缩输入大小和展开后像素数均设上限 |
| 多视角 RGB、LiDAR、OpenPI | 单次解析标记、保留原始数组缓冲区，限制递归与分配 | 视角顺序、时间对齐、数组 shape、非法标记及超限输入 |

单会话的 `ThreadPoolExecutor(max_workers=1)` 维护编码顺序，不能用它推断编码器内部线程数或实际 GIL 占比。迁移前分别记录排队、CPU 编码、封装和网络等待。若更换编码器，固定解码质量与可播放性标准，单独报告有损输出差异。

<a id="services-3"></a>

#### 4.2.3 网关接入、重连与状态归属

设计中的 `omni-gateway` 接收 `/v1/realtime`、`/v1/realtime/video` 和 OpenPI，承担连接、协议校验、媒体编解码和按会话流控。Python 后端保留推理状态、模型记忆、控制生效规则和取消决定。离线调用继续使用进程内库。

<a id="fig-21"></a>

**图 23　建议的语音请求与回放路径**

```mermaid
sequenceDiagram
    participant C as 客户端
    participant G as 实时网关
    participant O as Python 编排
    participant W as 模型 Worker
    C->>G: WebSocket 音频与控制
    G->>O: 二进制 PCM、序号和格式
    O->>W: 提交模型输入
    W-->>O: 音频结果和状态
    O-->>G: PCM、响应代次与事件序号
    G->>G: 一次编码并记入日志
    G-->>C: 发送音频或文本事件
    C->>G: 确认已消费的序号
    G->>G: 按确认水位回收
```

现有[会话注册表](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L283)用全局锁查找和更新状态，按会话的 `outbound_lock` 保持发送顺序，网络发送在全局锁之外执行。要实测锁等待与持有时间。Rust 实现可按会话分片，不能削弱顺序、失效和恢复语义。

- **协议**　同机优先使用 UDS，跨机使用带认证和传输保护的连接。长度前缀控制帧携带版本、请求 ID、会话 ID、响应代次、事件序号、媒体格式和长度。原始 PCM 在内部传递，对外保留已有 JSON、Base64 和二进制协议。
- **流控**　按会话限制排队字节、待发送事件与日志保留量。为停止、错误和确认留出空间，沿用[输出失效语义](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/duplex/delivery.py#L183)。背压期间仍要处理控制事件，重放不得把已取消响应重新发出。
- **归属**　网关存连接代次、令牌摘要、确认水位及可重放事件。后端持有引擎租约、KV、VAE 历史与推理现场。路由表存会话到原后端的映射。日志中的多媒体缓冲区计入内存预算，避免慢连接长期占住生产池。

<a id="fig-22"></a>

**图 24　重连请求的成功边界**

```mermaid
flowchart TB
    A["收到重连与最后确认序号"] --> B{"身份与令牌有效？"}
    B -->|否| X["拒绝且不修改已有会话"]
    B -->|是| C{"原后端状态可用？"}
    C -->|否| Y["返回状态丢失，按协议重新开始"]
    C -->|是| D{"日志覆盖缺失事件？"}
    D -->|否| Z["返回回放缺口，显式重新同步"]
    D -->|是| E["绑定原后端，校验租约代次"]
    E --> F["轮换令牌，按序重放，恢复实时发送"]
    classDef ok fill:#d9f1eb,stroke:#167966,color:#103c35
    classDef err fill:#fbe7e4,stroke:#b96050,color:#642e24
    class F ok
    class X,Y,Z err
```

| 故障或操作 | 首期承诺 | 尚需独立设计的能力 |
|---|---|---|
| 客户端断线，原网关和后端都在 | 令牌有效、日志完整时重连和回放 | 过期或超限后的重新同步 |
| 单网关下有多个后端 Worker | 按会话亲和回到原 Worker | 跨 Worker 推理现场迁移 |
| 同时重连、旧连接迟到关闭 | 用连接代次和引擎租约隔离。激活失败按[现有逻辑](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/duplex/session_attachment.py#L449)回滚 | 多网关之间的一致租约与日志复制 |
| 网关重启或另一网关接管 | 进程内日志丢失时明确返回无法恢复 | 共享日志、持久化和安全的令牌轮换 |
| 原 Worker 退出或世界模型状态丢失 | 终止旧会话并说明原因 | 一致快照、KV 与 VAE 恢复、事件重放和确定性验证 |

音频重连契约先在已有会话协议上验证。世界模型需要为控制事件、视频关键帧和时间线定义单独的恢复点。能找到原 Worker 也不意味着该 Worker 能同时执行多路 rollout。

<a id="services-4"></a>

### 4.3 协调进程与异步引擎路由通道

[Coordinator 启动代码](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/runtime.py#L54)在支持的平台优先选择 `fork`，并明确要求在父进程初始化 CUDA 或长期持有 ZMQ socket 前完成。现有[广播端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_coordinator/omni_coordinator.py#L65)有 100 ms 节流，[成员管理器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/membership_controller.py#L42)还有 500 ms 检查周期。需要分别测量启动、广播和路由生效。

<a id="fig-23"></a>

**图 25　成员变化的可观测时间点**

```mermaid
flowchart LR
    A["注册或状态变化"] --> B["更新成员表"]
    B --> C["等待广播或立即发送"]
    C --> D["前端收到版本化快照"]
    D --> E["路由表生效"]
```

候选 `omni-coordd` 通过独立可执行文件启动，先替换注册与心跳，再评估合并 `OmniMasterServer` 的端口预留、地址分配和启动职责。成员增删等关键变更可立即推送，普通负载更新可合并。保留节流时，将等待窗口纳入端到端预算。心跳超时判定另计，不能用消息传输时间代替故障发现时间。

订阅者启动、重连、检测到版本缺口时拉取完整快照，按启动代次和版本幂等应用。协调进程不可用时区分已有请求和新注册，规定继续服务、停止派发与恢复的条件，避免重复分配端口或将失效副本重新加入。

[Diffusion 发送端](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/diffusion/stage_diffusion_client.py#L380)先非阻塞发送，只在 `zmq.Again` 后进入最长 100 ms 的单次等待，循环可能多次重试。[结果轮询](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/orchestrator.py#L1715)为空时有 1 ms 休眠。先验证 Python 异步等待和有界队列，再决定是否引入独立 I/O 线程、文件描述符唤醒及批量结果路由。所有路径都需传播取消、超时、子进程死亡和关闭事件。

<a id="services-5"></a>

### 4.4 调度热点、前缀缓存、内存池与权重管理

| 模块 | 保留的行为 | 拟验证的改动 |
|---|---|---|
| [N-gram 匹配](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/core/sched/ngram_lookup.py) | 最短、最长匹配、截断、空输入及候选顺序 | 按批借用 `int32` 缓冲区，实现 KMP 匹配。首次调用与稳定运行分开统计 |
| [StagePool 路由](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/engine/stage_pool.py#L589) | 会话绑定、健康检查、请求清理与副本变更 | 缓存活跃计数与可用集合。逐操作分析复杂度，不对所有路由承诺常数时间 |
| [Prefix Cache](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/core/prefix_cache/manager.py) 与 [WorldKV](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/experimental/ar_diffusion/worldkv.py#L571) | Python 保留设备流、事件和模型策略。前缀命中与历史位姿检索分别定义 | 候选共享部分为槽位、引用计数和批量行拷贝。分别验证 COW、FIFO 淘汰、回滚及跨层传输 |
| [RDMA 内存池](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/distributed/omni_connectors/utils/memory_pool.py#L45) | 保留对齐、重叠与重复释放检查、SDK 租约 | 当前释放路径扫描、排序和合并，常规合并涉及相邻块。候选使用按地址和大小排序的双索引，测碎片率、锁等待和总耗时 |
| [Host Weight Runtime](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/host_weight_runtime/filesystem/store.py#L877) | SHA-256 摘要、规范化清单、租约、原子发布和损坏检测 | 按独立分片并行校验，单文件保持原有字节顺序。容量账本可从磁盘重建，记录冷、热缓存和带宽饱和情况 |

RDMA 注册缓存需要包含分配代次与设备身份，同一地址被重新分配时必须失效。内存池改变选块策略后还需评估长期碎片。权重校验不能通过跳过完整性检查换取启动加速。

<a id="release"></a>

## 5. 构建、打包与多平台 CI/CD 落地策略

<a id="release-1"></a>

### 5.1 原生伴生包与主包独立安装

现有[构建配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/pyproject.toml#L1)使用 setuptools，支持 Python 3.11–3.14。[安装脚本](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/setup.py#L43)根据目标设备选择依赖与版本后缀。保留主包构建路径，用独立目录、构建任务和产物目录发布 `vllm-omni-native`，避免改变主包现有的 wheel 数量和文档构建依赖。

<a id="fig-24"></a>

**图 26　构建产物和运行时选择**

```mermaid
flowchart TB
    A["主包 · setuptools"] --> P["现有 Python wheel 与回退实现"]
    B["Rust Workspace"] --> N["maturin · 可选 CPU 扩展"]
    B --> S["可选服务二进制与媒体依赖"]
    P --> X{"版本、平台和功能探测通过？"}
    N --> X
    X -->|通过且允许启用| R["选择已验证的原生模块"]
    X -->|缺失或关闭| F["使用 Python 实现"]
    S --> H["单独验证启动、握手与故障恢复"]
    classDef stable fill:#d9f1eb,stroke:#167966,color:#103c35
    class P,F stable
```

| 制品 | 拟验证平台 | 首期发布条件 |
|---|---|---|
| 纯 Python 主包 | 当前支持的设备、文档环境和 Docker 镜像 | 不安装 Rust 工具链或原生包也能按原路径运行 |
| CPU 扩展 | Linux x86_64、aarch64，评估 `abi3-py311`。macOS arm64 作为开发候选 | 分版本验证安装、导入、缓冲区协议、错误转换与卸载。不兼容的 API 改适配或独立构建 |
| 媒体、VAD 与设备相关能力 | 按实际依赖单独启用 | 审计 FFmpeg、编码器、ONNX Runtime 等依赖的动态链接、可分发条件、许可证、包体积及缺失行为 |
| 网关和协调器 | 目标容器与主机架构 | 验证可执行权限、运行库、路径、信号、升级和退出。实测后再决定随包还是独立镜像分发 |

纯 CPU 包只管理主机缓冲区和协议。CUDA 或其他设备的注册与注销由平台适配层负责。对未验证的设备保留普通主机路径。首期打包原型要实际运行一个缓冲区输入、一个带租约的输出及一次异常释放，不能仅依据导入成功认定 ABI 可用。

<a id="release-2"></a>

### 5.2 开关、协商与安全回滚

拟由 `vllm_omni/_native.py` 提供统一选择逻辑。下表为**建议接口**，现有版本不应直接照此配置。

| 模式 | 启动行为 | 运行中行为 |
|---|---|---|
| `VLLM_OMNI_NATIVE=0` | 使用 Python 兼容路径 | 记录实际后端及关闭原因 |
| `VLLM_OMNI_NATIVE=auto` | 模块在允许列表内且版本、平台、协议匹配时启用 | 未启用原因可见。失败后对新请求停用异常组件 |
| `VLLM_OMNI_NATIVE=1` | 指定模块必须加载成功，适用于严格验证 | 隔离错误并明确报告，防止测试意外跑到回退实现 |
| 模块级开关 | 按 `AUDIO / MEDIA / WIRE / SHM / COORD / GATEWAY / PREFIX_CACHE` 细分 | 总关闭优先，其余按模块和对端已协商能力选择 |

<a id="fig-25"></a>

**图 27　有状态组件的灰度与回滚**

```mermaid
flowchart TB
    A["离线样本与双实现对拍"] --> B["小范围新会话启用"]
    B --> C{"正确性、资源、业务指标通过？"}
    C -->|通过| D["逐步扩大新会话范围"]
    C -->|失败| E["停止向异常后端分配新请求"]
    E --> F["排空旧会话与在途设备操作"]
    F --> G["撤销旧租约并切回兼容协议"]
    G --> H["检查残留资源与用户可见错误"]
```

无状态纯函数仅在未产生可见副作用、重试安全时可回退。发送、提交、回滚、令牌轮换和设备写入出现不确定结果时，先查明提交状态。不要在请求中途切换协议、重发已提交的控制或直接释放共享区。

<a id="delivery"></a>

## 6. 分阶段演进路线图与验收标准

<a id="delivery-1"></a>

### 6.1 四阶段实施计划

**当前进度**　阶段 0 已完成源码核对、固定块音频微基准和普通 SHM 单跳对照。下一步用实际入口记录块长分布与 CPU 占比，用 LingBot 单路追踪确认两跳在客户端等待中的占比，并在取消、读端退出和慢消费者下验证租约回收。Rust 服务拆分和设备直写仍待业务证据支持。

<a id="fig-26"></a>

**图 28　从业务验证到分阶段发布**

```mermaid
flowchart TB
    A["阶段 0 · 基线、追踪与可选包"] --> B["语音 · 缓存与流式语义"]
    A --> C["视频 · 普通 SHM 与两跳传输"]
    A --> D["服务 · 背压和协调器故障复现"]
    B --> E{"有可归因的业务或可靠性收益？"}
    C --> E
    D --> E
    E -->|否| F["记录结果，保留更简单的路径"]
    E -->|是| G["阶段 1 · 仅落地通过验证的模块"]
    G --> H["阶段 2 · 按需验证网关、缓存与多机"]
    H --> I["阶段 3 · 平台验收、灰度与上游对接"]
    classDef decision fill:#fff1d3,stroke:#b78120,color:#583e12
    class E decision
```

| 阶段 | 原稿时间估算 | 建议参与角色 | 主要交付和退出条件 |
|---|---:|---|---|
| 0 · 基线与原型 | 2–3 周 | 性能、音视频、运行时、构建 | 能复原两跳时间线，给出三组对照、音频参考与打包可行性结论。每个候选明确继续或停止 |
| 1 · 独立模块 | 4–6 周 | 数据传输、媒体、运行时 | 仅接入过关的模块。验证内存预算、协议互通、取消、慢消费者与异常退出。协调进程单独决策 |
| 2 · 按需扩展 | 6–8 周 | 服务、调度、模型、分布式 | 根据证据选择网关、Host KV、RDMA。完成对应的重连、长会话和多机试验，不要求全部实施 |
| 3 · 发布与协同 | 3–4 周 | 发布、平台、上游适配 | 验证兼容矩阵、回滚和性能报告，按目标版本复核路由扩展。权重优化按启动数据单独决定 |

原稿按全量串行范围合计 15–21 周。该数字缺少各模块人周、参与人数、设备排期和上游接口依赖，暂不作为交付承诺。阶段 0 结束后，按实际保留的模块登记负责人、可投入人周、依赖关系和最早可验收日期。

<a id="delivery-2"></a>

### 6.2 性能实验与业务指标

| 业务场景 | 首轮配置 | 主要业务指标 | 必须一起报告 |
|---|---|---|---|
| 全双工语音 | MiniCPM-o 4.5，先对齐 C16，再按容量验证 C32/C64 与 CPU 配额 | 首段音频时间、掉音、停顿、帧间隔 P99、稳定输出会话数 | 总核秒/音频秒，队列深度、GIL 等待、GPU Busy、实际接纳率、Fbank 开关 |
| 世界模型 | LingBot Stepwise 单请求，固定分辨率、轨迹、种子、解码器与块数 | 客户端首块、稳态相邻块间隔、动作到首个受影响画面的时间 | 每块帧数、帧率、字节、两个 IPC 边界、VAE 与编码占比、控制生效索引 |
| 多实例实时服务 | 各独立后端保持单路生成，固定后端数与总设备数 | 每实例及合计有效帧率、尾延迟、公平性和中断恢复 | 分开标记“多实例共享前端”和“单实例多请求”，前者不能替代后者 |
| 离线 Diffusion | Wan2.2 完整视频与 Flux2 图像分别测试，指定输出格式及进程拓扑 | 端到端完成时间、单位时间成功请求、峰值内存 | 去噪、VAE、数据传递、CPU 转换、封装、磁盘 I/O 及重叠 |
| 控制面与冷启动 | 副本注册、断开、重连，权重缓存状态与校验级别固定 | 注册到可路由、故障到摘除、启动到模型就绪 | 心跳阈值、广播窗口、进程启动、校验时间、吞吐与文件缓存状态 |

<a id="fig-27"></a>

**图 29　世界模型端到端测量点**（控制事件与下一块可能错位，需要记录真正应用的块号）

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as API 与编排
    participant S as Stage
    participant W as Worker
    C->>A: t0 提交动作，附事件 ID
    A->>S: t1 接纳并转发
    S->>W: t2 在指定块应用动作
    W->>W: t3 推理与像素输出就绪
    W-->>S: t4 第一跳接收完成
    S-->>A: t5 第二跳解码完成
    A->>A: t6 编码或封装完成
    A-->>C: t7 客户端收到对应画面
```

- 让客户端在同一时钟上计算 `t7 − t0`。跨主机用各段本地单调时钟记录时长，未校时不得直接相减。设备计算使用设备事件，避免为每段人为增加全局同步。
- 将首块、稳态、尾部 flush 分开。客户端到达间隔取相邻可播放媒体块，不把控制包、空片段或尾部容器字节当作画面。若无法关联动作与实际画面，标为“未观测”，不得用下一个任意块替代。
- 对每跳分别记录排队、序列化、传输、解码和接收端构造对象的耗时。既报告总工作量，也报告阻塞下一步的关键路径，避免把并行时间重复相加。
- 主机内存报告进程 RSS 和可得的 PSS、唯一共享区容量、峰值锁页量及设备显存。不要直接相加多个进程的 RSS 来估算共享区实际占用。

<a id="delivery-3"></a>

### 6.3 开发与验收检查表

| 检查 | 通过条件 |
|---|---|
| 正确性 | 同语义输出按黄金样本对拍。刻意修正的行为提供单独参考与迁移说明。音频检查长度与误差，视频检查帧顺序、时间戳、像素或质量，缓存检查命中与回滚轨迹 |
| 协议 | 旧客户端与新服务、新客户端与旧服务、Python 与 Rust 相互收发。版本不合时明确回退或拒绝，损坏帧不静默重试 |
| 生命周期 | 随机终止生产者或消费者、设备操作延期、取消、重启和队列满时，无错误复用、重复交付或无限等待。正常排空后租约归零，异常隔离量可解释 |
| 并发 | Rust 核心使用单元测试、loom 和 Miri 覆盖适用的 CPU 并发与内存边界。设备 DMA 和真实多进程仍需集成测试。状态模块另做 24 小时长稳验证 |
| 性能 | 在看到候选结果前固定主指标、最小有意义改善、允许的尾延迟与内存上限。B 到 C 满足该目标，且其他保护指标不越界。单次结果无法判定时明确写“证据不足” |
| 发布 | 主包独立安装、原生严格模式、自动回退、Docker 和文档构建均通过。提供停用开关、排空步骤和故障观测记录 |

<a id="delivery-4"></a>

### 6.4 端到端验收记录模板

此表用于服务级验收，建议先填写 LingBot 单路普通主机 SHM 的两跳结果。若当前路径没有逐块注册，记录“未命中”，另开 CUDA 直写实验。数字留空时用“待测”标明，避免把目标值写成结果。

| 记录项 | A · 默认实现 | B · Python 复用池 | C · Rust 复用池 |
|---|---|---|---|
| 仓库 SHA、依赖、设备、拓扑与配置 | 待记录 | 与 A 对齐 | 与 B 对齐 |
| 输出形状、dtype、字节、轨迹、块数 | 待记录 | 同一输入 | 同一输入 |
| D2H、首跳创建 / 写 / 读 / 回收 | 待测 | 待测 | 待测 |
| 第二跳编码 / 传递 / 解码、媒体封装 | 待测 | 待测 | 待测 |
| 客户端首块、稳态 P50 / P99、动作生效 | 待测 | 待测 | 待测 |
| 进程组核秒、共享区、锁页、GPU 显存峰值 | 待测 | 待测 | 待测 |
| 正确性、故障恢复、回退与日志位置 | 待记录 | 待验证 | 待验证 |
| 结论 | 基准 | 记录 A → B | 记录 B → C 与 A → C，决定保留、暂缓或停止 |

<a id="risks"></a>

## 7. 工程风险与缓解矩阵

| 风险 | 实现约束 | 失败验证 |
|---|---|---|
| FFI 调用过细 | 整帧或整批处理，记录每次调用字节与耗时 | 小块输入、空批、非连续数组，比较边界成本 |
| 共享视图悬垂 | 基对象持有租约，跨进程确认，设备完成后复用 | 切片仍存活、异步编码未结束、消费者失联 |
| Rust panic、原生库异常 | 可捕获错误映射到结构化异常。明确 unwind 与 abort 构建策略，独立服务由监督进程隔离 | 在调用、任务和服务进程三个层次注入故障，检查连接范围和恢复 |
| 双实现漂移 | 共享测试夹具、错误码、版本字段和数值参考 | Python 对 Rust 交叉编码、旧版本回退和灰度切换 |
| 跨进程访问与资源滥用 | 本机校验对端身份和共享区权限，检查长度、配额与代次，认证跨机传输 | 过期句柄、错误会话、超大输入、重复消息与越界描述符 |
| 可观测性丢失 | 沿用 Trace Context，区分语言、模块、入口、传输方式和回退原因 | 复原从客户端输入到最终输出的分段时间线 |

追踪使用 `request_id / session_id / chunk_index / stage_id / replica_id` 关联事件。高基数 ID 只进入受控追踪或日志，不作为 Prometheus 标签。不记录原始音视频、密钥和恢复令牌。分别统计组件与进程组 CPU、在途字节、池水位、尾延迟、拒绝原因和退出状态。

<a id="upstream"></a>

## 8. 与上游 vLLM Rust Frontend 的兼容与架构协同

标准文本、通用 Chat、工具调用、通用指标等能力优先复用上游。Omni 负责全双工语音、实时视频、图像/视频生成、具身输入、多阶段编排及其传输。将对 `vllm.entrypoints.*` 和私有对象的调用收敛到 Python 适配层，避免 Rust 直接绑定频繁变化的私有属性。

<a id="fig-14"></a>

**图 30　上游接口可用性与回退策略**

```mermaid
flowchart LR
    A["服务启动"] --> B{"扩展接口已验证？"}
    B -->|是| C["复用通用路由并挂载 Omni 路由"]
    B -->|否| D["保留现有 Python 服务入口"]
    C --> E["同一组协议与引擎契约测试"]
    D --> E
```

原稿跟踪了 [Rust Frontend 变更 #72401](https://github.com/vllm-project/vllm/pull/72401)、[命令扩展 #74422](https://github.com/vllm-project/vllm/pull/74422) 和 [路由扩展 RFC #74449](https://github.com/vllm-project/vllm/issues/74449)。它们是后续验证入口。对接前按目标版本核实接口、插件分流和启动参数，分别测试 `vllm-omni serve`、`vllm serve --omni` 和同环境普通 `vllm serve`。不将任何待确认的上游计划作为首期依赖。

| 对接边界 | 需要固定的契约 | 验证方式 |
|---|---|---|
| 入口与路由 | 命令行参数、路由优先级、请求校验、错误码 | 对普通文本和 Omni 路由分别回放成功与失败请求，检查未加载 Omni 时的行为 |
| 引擎通信 | 消息版本、请求 ID、取消、流结束和背压 | 启动时核对能力，混合版本环境验证拒绝与回退，检查事件无重放或遗漏 |
| 实时多模态 | 音视频帧序号、会话附着、打断和控制生效 | 用同一条输入轨迹比较 Python 入口与可选网关，逐事件核对状态归属 |

上游升级时，先验证普通 `vllm serve`，再启用 Omni 路由，最后逐模块启用原生扩展。任一能力缺失时，记录不兼容项，在启动或接纳新会话时回到已验证的入口。

<a id="evidence"></a>

## 附录　复核索引与证据限制

源码核对基于 `vllm-omni@1729151118ce95b3afc69bbd3cee8d4f0759d5b9`。以下源码链接固定在该提交，行号对应核对版本。测试链接用于后续复现，列出用例不代表本次执行了整套测试。

| 主题 | 入口与参考 |
|---|---|
| 并发限制、KV 容量和交替会话 | [拒绝多序列配置](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_engine_routing.py#L216) · [两份 KV 容量](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_kv_cache.py#L518) · [历史交替验证](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/recipes/ACVLab/ABot-World.md#L304) · [LingBot 实时路径](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/recipes/Robbyant/LingBot-World-2.0.md#L209) |
| 视频服务与压测 | [实时接口](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/vllm_omni/entrypoints/openai/api_server.py#L2110) · [LingBot 端到端用例](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/e2e/online_serving/test_lingbot_world_v2_stepwise.py) · [压测参数限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/benchmarks/test_realtime_video_serve.py#L250) |
| 大数组与共享区 | [数组往返](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/test_diffusion_ipc.py#L225) · [主机 Tensor 的借用限制](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/test_diffusion_ipc.py#L520) · [跨 Stage 连接器](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/distributed/omni_connectors/test_shm_connector.py) |
| 全双工与重连 | [运行时设计](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/fullduplex.md) · [音频格式与流式测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai_api/test_audio_format.py#L151) · [连接与日志测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/entrypoints/openai/test_duplex_session_attachment.py) |
| 控制面与内存 | [协调器测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/distributed/omni_coordinator/test_omni_coordinator.py) · [会话亲和测试](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/engine/test_stage_pool_session_affinity.py) · [WorldKV 传输](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/tests/diffusion/ar_diffusion/test_worldkv_transfers.py) · [权重运行时](https://github.com/vllm-project/vllm-omni/blob/1729151118ce95b3afc69bbd3cee8d4f0759d5b9/docs/design/feature/host_weight_runtime.md) |

**下一次评审关注三个问题。** 哪个环节确实限制用户体验？优化后的 Python 还剩多少可改善空间？Rust 额外节省的时间、资源或故障成本，能否覆盖长期维护和兼容成本？每项结论都应链接到对应配置、采样记录和可回滚的最小方案。
