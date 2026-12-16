# CPU 微基准 · 2026-12-16

[设计中的实验说明](https://amy-why-3459.github.io/vllm-omni-rust-design/#measurements) · [音频数据](audio.json) · [共享内存数据](shm.json)

两项实验使用合成输入，分别隔离固定长度 PCM16 重采样和一个进程边界的主机数组传输。每个配置顺序处理一次完整输入。数据未经过多轮筛选，也没有 GPU 或在线服务负载。单次结果可能受 CPU 频率、缓存和机器负载影响。

## 环境与复现

- 源码基准为 [vLLM-Omni 1729151118](https://github.com/vllm-project/vllm-omni/commit/1729151118ce95b3afc69bbd3cee8d4f0759d5b9)。
- Linux x86_64，Intel Xeon Platinum 8480C，Python 3.12.13，NumPy 2.2.6，Rust 1.75.0。使用 CPU 32 和 34，同 NUMA 节点的两个物理核。
- 在对应 vLLM-Omni 源码根目录执行，先把 `DESIGN` 设为本设计仓库的绝对路径。按机器的可用 CPU 调整编号。共享内存实验需要可用的 `/dev/shm`。

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PRODUCER_CPU=32 CONSUMER_CPU=34
PROBE="$DESIGN/benchmarks"
OUT="$(mktemp -d)"
rustc -O --crate-type cdylib "$PROBE/resample.rs" -o "$OUT/resample.so"
taskset -c "$PRODUCER_CPU" python -B "$PROBE/audio.py" "$OUT/resample.so" > "$OUT/audio.json"
python -B "$PROBE/shm.py" > "$OUT/shm.json"
printf '%s\n' "$OUT"
```

## 音频

[Python 驱动](audio.py)只加载仓库的重采样实现与实时音频工具。[Rust 探针](resample.rs)为固定大小输入设计，使用 C ABI 和 `ctypes`，调用方提供有效且长度匹配的缓冲区。仅供本地受控实验使用。

每个输入频率各生成一条 10 秒单声道 PCM16 流，按 500 个独立的 20 ms 块处理。所有路径均输出 16 kHz PCM16。表中的耗时由 `elapsed_ns / 500 / 1000` 得到，计入逐块调用和输出字节构造，排除可复用计划的一次性构建、输入生成与误差校验。

| 标记 | 实现 | 核对方式 |
|---|---|---|
| A | 仓库原始逐块重采样入口 | 以此作为独立分块参考 |
| B1 | 复用滤波器，逐块重置状态 | 每档最大绝对误差为 0 |
| B2 | 预计算相位、位置和权重，用 NumPy 批量卷积 | 每档最大绝对误差为 1 LSB |
| C | 复用 B2 的位置和权重，Rust 标量循环 | 每档最大绝对误差为 1 LSB |

B2 与 C 在向量化方式、边界处理和跨语言调用上仍有差异。实际入口可能复用连续流状态，分块长度也可能变化。结果不能直接代表 PyO3、流式重采样或整个全双工服务。

## 共享内存

[跨进程驱动](shm.py)使用 AST 提取指定版本的 `_new_shm_array`、`_array_to_shm` 和 `_array_from_shm`，避免引入完整的设备初始化。只走数值数组的默认复制分支。每组连续传 24 个 13.71 MiB 的合成 RGB 块，逐块改变首字节。使用同机 `perf_counter_ns` 记录从生产者写入前到接收者拿到数组或视图的时间。原始间隔记录在 `ready_ns`，按算术平均换算为 `mean_ms`。

| JSON 标记 | Python 传输路径 |
|---|---|
| A | 逐块创建共享段，经 Pipe 传递句柄，接收端打开、复制和解除命名 |
| B | 预先映射一个槽，写入后经 Pipe 发序号，接收端复制 |
| C | 预先映射一个槽，写入后经 Pipe 发序号，接收端只读借用 |

这里的 A/B/C 只标识三个 Python 配置。每个接收块都在就绪计时结束后读取并验证 CRC32，消费者释放视图并确认后才写下一块。实验排除进程启动、固定槽预分配与映射、校验和 ACK。借用路径将载荷访问留给消费阶段。真实链路的排队、慢消费者、设备搬运、第二跳和编码仍需单独计时。
