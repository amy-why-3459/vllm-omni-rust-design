# vLLM-Omni 的 Python 与 Rust 混合架构设计

[架构全景](https://amy-why-3459.github.io/vllm-omni-rust-design/#overall) · [完整阅读版](https://amy-why-3459.github.io/vllm-omni-rust-design/) · [性能证据](https://amy-why-3459.github.io/vllm-omni-rust-design/#paths) · [迁移决策](https://amy-why-3459.github.io/vllm-omni-rust-design/#decision) · [实施与验收](https://amy-why-3459.github.io/vllm-omni-rust-design/#delivery)

这份设计评审稿讨论全双工语音、实时世界模型和离线 Diffusion 中的 Python 与 Rust 分工。源码核对基于 [vllm-project/vllm-omni 的 1729151118](https://github.com/vllm-project/vllm-omni/commit/1729151118ce95b3afc69bbd3cee8d4f0759d5b9)。历史测量、计算示例和待验证目标已分别标注。

## 阅读与检索

- 通过章节目录或图表索引浏览 27 张图和 26 张表。点击图表可放大，使用左右方向键切换。
- 按 `Ctrl K` 或 `⌘ K` 检索标题、图表和正文。点击「Markdown 原文」可下载含 Mermaid 图源的文档。
- [数据传输](https://amy-why-3459.github.io/vllm-omni-rust-design/#fig-5) · [共享内存](https://amy-why-3459.github.io/vllm-omni-rust-design/#transport) · [实时网关](https://amy-why-3459.github.io/vllm-omni-rust-design/#fig-21) · [发布与回滚](https://amy-why-3459.github.io/vllm-omni-rust-design/#release)
- 相关设计见 [vLLM-Omni 全双工架构全景](https://amy-why-3459.github.io/vllm-omni-duplex-design/#overall)。

## 发布

GitHub Pages 从 `main` 分支的根目录发布。下载 `index.html` 后可离线阅读，图表、样式、搜索逻辑和 Markdown 原文均已嵌入。访问 GitHub 源码链接时需要联网。
