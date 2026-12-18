# vLLM-Omni Rust 混合架构重构设计文档

[架构全景](https://amy-why-3459.github.io/vllm-omni-rust-design/#overall) · [完整阅读版](https://amy-why-3459.github.io/vllm-omni-rust-design/) · [Markdown 原文](design.md) · [实测与复现](benchmarks/README.md)

本文采用六章单一信源设计结构，先收口纯 Python / GPU 优化（GPU 侧 `.contiguous()`、跨两跳 SHM 句柄透传、音频流式复用、轻量 `spawn` 协调器、线程池并行 SHA-256），再以物理隔离的双轨 Rust 体系对齐上游 vLLM 主干（含 `#72769` 默认 `auto`、`#74422`/`#74449` 单端口扩展、`vllm-shm-object-storage` 与 `#72875` 内核范式）。Omni 源码核对基于 [vLLM-Omni 1729151118](https://github.com/vllm-project/vllm-omni/commit/1729151118ce95b3afc69bbd3cee8d4f0759d5b9)。

## 阅读入口

- [为什么要重构](https://amy-why-3459.github.io/vllm-omni-rust-design/#motivation) · [为什么选 Rust](https://amy-why-3459.github.io/vllm-omni-rust-design/#why-rust) · [模块优先级](https://amy-why-3459.github.io/vllm-omni-rust-design/#decision)
- [全双工单核摸顶](https://amy-why-3459.github.io/vllm-omni-rust-design/#duplex-saturation) · [音频 PyO3+SIMD 与 GIL](https://amy-why-3459.github.io/vllm-omni-rust-design/#measurements) · [视频真卡两跳](https://amy-why-3459.github.io/vllm-omni-rust-design/#shm-results) · [离线 Diffusion 实测](https://amy-why-3459.github.io/vllm-omni-rust-design/#offline-results) · [实施与验收](https://amy-why-3459.github.io/vllm-omni-rust-design/#delivery)
- 在全景区可切换 Omni 全景、上游 vLLM、跨语言交互、前端架构、后端架构、共享内存、全双工回放、视频两跳回放和全双工路径九个视图。另见 [vLLM-Omni 全双工设计](https://amy-why-3459.github.io/vllm-omni-duplex-design/#overall)。

阅读版包含 16 张图和全部对照表。按 `Ctrl K` 或 `⌘ K` 搜索。单击图表放大，左右方向键切换。点击「Markdown 原文」可下载含 Mermaid 图源的文档。

## 更新与发布

GitHub Pages 从 `main` 分支根目录发布。下载 `index.html` 即可离线阅读。打开外部源码链接需要联网。

编辑 [design.md](design.md) 时保留现有章节和图表锚点，便于旧链接继续访问。全景图在 Markdown 内使用 Mermaid 表达，阅读版采用 [独立 SVG 排版](reader/overall.svg)，架构变化时同步维护。生成器会验证所有 Mermaid 图、图注顺序和站内锚点。

在设计仓库根目录使用 Node.js 22 和 Chromium 构建。已有浏览器时可以通过 `CHROMIUM_PATH` 指定可执行文件。

```bash
npm install --no-save --no-package-lock markdown-it@14.3.0 mermaid@13.0.0 playwright@1.61.1
npx playwright install chromium
node reader/build.cjs
```

检查本地阅读版和下载内容后，连同 `design.md` 和生成的 `index.html` 一起提交。
