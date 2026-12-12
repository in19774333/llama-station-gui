# llama-station-gui

> 面向 [llama-station](https://github.com/ggml-org/llama.cpp) 的本地大模型桌面图形界面。
> 基于 Rust + `eframe` / `egui` 构建，Windows 原生 GUI，无 Web 前端依赖。

## 项目简介

`llama-station-gui` 是一个本地优先的 LLM 桌面客户端，提供：

- **聊天会话**：多线程会话、流式回复、Markdown 渲染
- **模型管理**：本地模型浏览、下载（Hugging Face / 镜像）、GPU 加速引导
- **GPU 加速指南**：CUDA / 显存适配的架构与任务分解说明
- **系统性能监控**：CPU / 内存 / GPU 占用（Win32 原生 FFI）
- **主题与设置**：浅色 / 深色主题、Token 与安全存储、会话持久化

## 目录结构

```
llama-station-gui/
├── Cargo.toml            # 项目清单与依赖
├── Cargo.lock            # 锁定依赖版本
├── build.rs              # 构建脚本（嵌入 exe 图标资源）
├── src/                  # Rust 源码（约 1.7 万行）
│   ├── main.rs           # 入口
│   ├── app/              # 应用状态与保存
│   ├── state/            # 会话 / 门控状态（含测试）
│   ├── ui/               # egui 界面层（含快照测试）
│   └── *.rs              # 后端、聊天、格式、模型元数据等
├── assets/               # 应用图标（build 内嵌）
├── docs/                 # 架构文档与 Mermaid 图
└── icon_tool/            # 图标生成 / 提取辅助脚本（Python）
```

## 构建

前置要求：Rust 工具链（`cargo`），Windows 10/11。

```bash
cargo build --release
```

产物位于 `target/release/llama-station-gui.exe`。

## 运行配置

- `config.json`：运行配置（**不入库**，可能包含用户隐私 / token）。
- `cuda_download/`：CUDA / llama.cpp 二进制下载缓存（**不入库**）。
- `target/`：构建产物（**不入库**，见 `.gitignore`）。

## 测试

```bash
cargo test
```

## 文档

- `docs/GPU加速架构与任务分解.md` —— CUDA 加速架构与任务分解
- `docs/class-diagram.mermaid` / `docs/sequence-diagram.mermaid` —— 类图与时序图
- `docs/代码质量评审报告.md` —— 代码质量评审报告

## 许可证

> **待定** —— 请在选择开源许可证后补充（如 MIT / Apache-2.0 / GPL-3.0）。
