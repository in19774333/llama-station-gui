# llama.cpp GPU 加速架构设计 + 任务分解

> 文档版本：v1.0　｜　架构师：高见远（Gao）　｜　适用项目：`llama-station-gui`（Rust + eframe/egui 0.28）
> 输入依据：主理人实测的环境诊断事实（见 §0），本文所有结论均基于这些事实，不做未经证实的假设。

---

## 0. 现状基线（Baseline，来自实测）

| 项目 | 实测值 | 对方案的影响 |
|---|---|---|
| GPU | NVIDIA GeForce GTX 1660 Ti **6GB**，算力 **7.5（Turing / sm_75）** | 老架构，是版本选型的**决定性约束**（见 §1.2） |
| 驱动 | WDDM **610.60**，UMD **CUDA 13.3** | 很新，向后兼容旧版 toolkit 编译的程序；但**不代表能用 CUDA 13 编译的二进制** |
| 当前显存占用 | ~2068MiB / 6144MiB（剩余约 4GB） | 4B-Q8_0 全量卸载不可行，需降级策略 |
| CUDA Toolkit | **未安装**（无 nvcc，无 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA`） | 路线B 需补装；路线A/C 不需要 |
| 编译工具链 | CMake 4.5.0 ✅、VS2022 ✅（但 `cl.exe` 不在 PATH，需 vcvars64 初始化） | 路线B 可行但需初始化 MSVC 环境 |
| llama.cpp 项目 | `D:\llama.cpp-master`，官方 **v1.1.0-dev** | 当前 `GGML_CUDA=OFF` / `GGML_VULKAN=OFF` |
| build/bin 后端 DLL | 只有 `ggml-cpu.dll`/`ggml-base.dll`/`ggml.dll`/`llama.dll` | **无任何 CUDA/Vulkan 后端 → 这就是 -ngl 不生效的根因** |
| 真实模型 | `Qwen3.5-4B-Q8_0.gguf`（~4.2GB）、`Qwen3.5-0.8B-Q4_0.gguf`（~537MB） | 0.8B 可全卸载；4B 需部分卸载或换量化 |
| GUI 现状 | 已交付 exe，四页 UI，`config.json` 中 `n_gpu_layers=-1` | GUI 只走 llama-server 的 HTTP API，替换二进制对 GUI 基本透明 |

**根因一句话**：`n_gpu_layers` 参数已经正确传到命令行（后端 `backend.rs::start()` 里有 `-ngl`），但当前 `llama-server.exe` 是用 `GGML_CUDA=OFF` 编译的，进程里根本没有 `ggml-cuda.dll`，参数无人消费 → GPU 不参与推理。**解决问题的本质是「换一个带 CUDA 后端的可执行文件 + 配套运行时 DLL」，GUI 侧只需做适配与智能化增强。**

---

## 1. 技术路线选型对比（核心决策）

### 1.1 三条候选路线

**路线 A — 官方预编译 CUDA 版二进制（cu12.x）+ 配套 runtime DLL**
下载 GitHub Releases 的 `llama-*-bin-win-cuda-cu12.x-x64.zip`，解包得到含 `ggml-cuda.dll` 的 `llama-server.exe`；再从 NVIDIA 官方 redistributable / CUDA Toolkit 12.x 取 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 放到同目录。改 `config.json` 的 `server_exe` 指向新 exe。**无需编译、无需装完整 Toolkit**。

**路线 B — 本地重新编译**
安装 CUDA Toolkit **12.x**（**禁止 13.x**，理由见 §1.2），用 VS2022 x64 Native Tools Command Prompt（或先执行 `vcvars64.bat`）初始化环境，`cmake -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=75 .. && cmake --build . --config Release`，沿用本地 `build/bin` 路径。

**路线 C — Vulkan 后端**
下载官方预编译 Vulkan 版（`*-bin-win-vulkan-x64.zip`），或 `cmake -DGGML_VULKAN=ON`。驱动自带 Vulkan ICD，不依赖 CUDA Toolkit。

### 1.2 关键约束：Turing sm_75 与 CUDA 版本（必须先看这条）

- 驱动 UMD 是 **CUDA 13.3**，看似很新；但 **UMD 只是运行时兼容层**——只要驱动够新，就能运行用更旧 toolkit 编译、且包含本卡架构 cubin 的程序。
- **卡是 Turing sm_75**。NVIDIA 自 **CUDA 13.x 起把最低受支持架构提升到 Ampere（sm_80），已弃用 Turing（sm_75）**。因此：
  - ❌ **绝不能**下载 cu13.x 预编译包，也**绝不能**安装 CUDA 13.x Toolkit 来编译——编出来的二进制不含 sm_75 kernel，无法在本卡运行。
  - ✅ 必须锁定 **CUDA 12.x**（推荐 cu12.4 / cu12.6 系列，这是 llama.cpp 官方 CI 长期采用、且对 sm_75 友好的版本）。
- 预编译包的 `ggml-cuda.dll` **是否真的含 sm_75 cubin** 必须在 T1 实测确认（用 0.8B 模型跑一次，看显存是否上升、日志是否出现 CUDA 后端），不能只看文件名。
- runtime DLL 版本必须与编译时的 CUDA 次版本匹配（cu12.4 → `cudart64_12.dll` 等 12.x 系列），混用会报「找不到入口点 / 无法加载 DLL」。

### 1.3 权衡表

| 维度 | 路线 A（预编译 CUDA cu12.x） | 路线 B（本地编译 CUDA 12.x） | 路线 C（Vulkan） |
|---|---|---|---|
| **安装成本** | 低：下载 1 zip + 3 个 DLL，10 分钟级，无需编译 | 高：下载 CUDA Toolkit ~2-3GB + 编译 10~30 分钟 | 最低：下载 1 zip，驱动已带 Vulkan 运行时 |
| **显卡利用率** | 高：CUDA 是 N 卡最成熟后端，cuBLAS 成熟 | 最高：可用 `-DGGML_CUDA_ARCHITECTURES=75` 只为本卡编译，体积/性能最优 | 中：Turing 可用，但 llama.cpp Vulkan 后端通常略逊于 CUDA |
| **显存适配** | 好；需手动/智能控制 `-ngl`（4B 需部分卸载） | 好；同上 | 好；同样支持部分卸载 |
| **维护难度** | 低-中：升级换包即可，但要重新核对 DLL 版本 | 中-高：每次 llama.cpp 升级都要重编译 | 低 |
| **与现有 GUI 兼容性** | 高：改 `server_exe` 即可，HTTP API（`/props`、`/v1/chat/completions`）兼容，版本差异无碍 | 最高：沿用原 `build/bin` 路径，config 几乎不改 | 高：同 A，改 `server_exe` |
| **失败的坑** | ① 误下 cu13 包→sm_75 不可用；② 包内无 sm_75 cubin；③ runtime DLL 版本不匹配 | ① `cl.exe` 不在 PATH（须 vcvars64）；② CMake 4.5 与老项目 `cmake_minimum_required` 策略冲突（必要时加 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`）；③ 误装 CUDA 13 Toolkit | ① 与用户「CUDA 版」措辞不符；② 需确认 Vulkan ICD 正常；③ 老卡 Vulkan 性能可能不及预期 |

### 1.4 推荐结论

> **主推路线 A（官方预编译 CUDA cu12.x + runtime DLL），路线 B 作为可靠兜底，路线 C 仅作「不想碰 CUDA 生态」时的备选。**

理由：
1. **最贴合用户意图**：用户明确说「换用 CUDA 版二进制」，路线 A 就是字面意义上的解法，且见效最快（10 分钟级）。
2. **成本最低、风险可控**：无需装 GB 级 Toolkit；现有 VS2022 + CMake 已就位，万一预编译包不兼容 sm_75，可立即切到路线 B 兜底，不至于卡死。
3. **GUI 改动与路线解耦**：三条路线下 GUI 侧改动几乎一样（改 `server_exe` + 增强提示与降级逻辑），因此路线选择不阻塞代码设计，可边验证边开发。
4. **一条铁律贯穿全程**：无论 A 还是 B，**CUDA 版本必须锁 12.x**，因为驱动新 ≠ 卡新，Turing sm_75 是硬约束。

---

## 2. 目标系统架构

### 2.1 调用链路（GUI → ServiceManager → CUDA llama-server → GPU）

```mermaid
flowchart TD
    subgraph GUI["🖥️ llama-station GUI（Rust / eframe-egui）"]
        A["app.rs · 四页 UI<br/>设置 n_ctx / n_gpu_layers / 后端"]
        B["settings.rs · Config<br/>server_exe / backend / vram_reserve_mb"]
        C["backend.rs · ServiceManager<br/>scan / start / stop / status / gpu_info"]
    end
    subgraph SVC["⚙️ 推理服务进程"]
        D["llama-server.exe（CUDA 版, cu12.x）<br/>HTTP: /props · /v1/chat/completions"]
        E["ggml-cuda.dll<br/>CUDA 后端（含 sm_75 cubin）"]
        F["ggml-cpu.dll<br/>CPU 后端（混合卸载的剩余层 / 兜底）"]
    end
    subgraph RT["📚 CUDA 运行时（同目录 DLL）"]
        R1["cudart64_12.dll"]
        R2["cublas64_12.dll / cublasLt64_12.dll"]
    end
    subgraph HW["🎮 硬件"]
        G["GTX 1660 Ti 6GB · sm_75"]
        H["CPU + RAM"]
    end

    A -->|保存| B
    B -->|Config 引用| C
    C -->|"start(): -m / -c / -ngl / --port"| D
    C -.->|"GET /props 探活"| D
    C -.->|"nvidia-smi 查显存"| G
    D -->|"前 N 层卸载"| E
    D -->|"剩余层"| F
    R1 --> E
    R2 --> E
    E -->|CUDA kernel| G
    F --> H
```

### 2.2 `-ngl / n_gpu_layers` 参数如何贯穿全链路

```
config.json(n_gpu_layers=-1)
   └─ Config::load()            [settings.rs]  读取
       └─ StationApp.config / edit_gl           [app.rs]  设置页编辑 + 保存
           └─ ServiceManager::start(&cfg, …)    [backend.rs]
               └─ 命令行 "-ngl", cfg.n_gpu_layers.to_string()
                   └─ llama-server 解析 -ngl
                       └─ ggml-cuda.dll 把前 N 层权重/计算搬到显存（N=-1 表示全部）
```
- 关键点：**参数链路本身是通的**，缺的是「消费参数的后端」。换 CUDA 版二进制后，这条链路立即生效。
- 增强点：在 `ServiceManager::start()` 里加一层**显存守卫**，把用户设定的 `-1` 在 4B 模型场景下**智能改为正数 N**（见 §2.3），避免 OOM 启动失败。

### 2.3 显存不足时的降级策略（VramGuard）

分四级，启动时自动执行（用户可关闭）：

| 级别 | 动作 | 判据 |
|---|---|---|
| **L0 探测** | 启动前读 `nvidia-smi --query-gpu=memory.total,memory.used`，算出可用显存 `free = total - used` | 已有 `gpu_info()`，扩展为结构化返回 |
| **L1 估算** | `need ≈ 模型文件体积 + KV缓存(n_ctx×层数×位宽) + compute buffer(~0.4GB)` | 用 `models_dir` 里的 gguf 文件大小估算 |
| **L2 决策** | 若 `free ≥ need + reserve` → 保持 `-ngl -1`（全卸载）；否则按 `(free - reserve - compute)/单层权重` 估算可卸载层数 → 改为正数 `-ngl N` | `vram_reserve_mb` 默认 512MB（给显示输出/系统留余量） |
| **L3 兜底** | 若连最小层数都放不下 → 拒绝启动并给出建议：换 Q4 量化版（如 4B-Q4_K_M ~2.4GB）/ 关闭占用显存的程序 / 调低 n_ctx / 回退 CPU 版 | 用 `NoticeKind::Warn` 在 UI 提示 |

**针对现有两个模型的具体预期**：
- `Qwen3.5-0.8B-Q4_0.gguf`（537MB）：`free(~4GB) ≫ need` → `-ngl -1` 全卸载，GPU 满载，速度提升明显。✅ 推荐作为验收首选。
- `Qwen3.5-4B-Q8_0.gguf`（4.2GB）：`need(~4.6GB) > free(~3.5GB)` → 自动降级为 `-ngl 20~28` 混合卸载；**若用户坚持全量卸载，需换 Q4 量化版或释放现有 2GB 占用**。

### 2.4 数据结构与接口（类图）

```mermaid
classDiagram
    class BackendKind {
        <<enumeration>>
        CUDA
        Vulkan
        CPU
    }

    class Config {
        +String server_exe
        +String models_dir
        +u16 port
        +i64 n_ctx
        +i32 n_gpu_layers
        +BackendKind backend
        +String cuda_dll_dir
        +u64 vram_reserve_mb
        +bool auto_vram_guard
        +load() Config
        +save() Result~void, String~
    }

    class ModelInfo {
        +String name
        +String path
        +u64 size_mb
    }

    class ServiceStatus {
        +bool online
        +Option~u32~ pid
        +String model
        +i64 ctx
        +i64 slots
        +BackendKind active_backend
        +String error
    }

    class VramInfo {
        +u64 total_mb
        +u64 used_mb
        +u64 free_mb
        +f32 util_pct
    }

    class ServiceManager {
        +Arc~Mutex~Option~Child~~ child
        +new() ServiceManager
        +scan_models(dir) Vec~ModelInfo~
        +start(cfg, model_path) Result~u32, String~
        +stop(port) String
        +props(port) Option~Value~
        +status(port) ServiceStatus
        +vram_info() VramInfo
        +detect_backend(exe_dir) BackendKind
        +effective_gpu_layers(cfg, model_size_mb, vram) i32
    }

    class StationApp {
        -Config config
        -Vec~ModelInfo~ models
        -ServiceStatus status
        -ServiceManager manager
        +save_settings()
        +refresh()
        +poll_worker()
    }

    Config "1" --> "1" BackendKind : backend
    ServiceManager ..> Config : reads
    ServiceManager ..> VramInfo : produces
    ServiceManager ..> ModelInfo : scans
    StationApp "1" --> "1" Config : owns
    StationApp "1" --> "1" ServiceManager : uses
    ServiceStatus ..> BackendKind : reports
```

### 2.5 关键流程时序图（启动 + 降级）

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as app.rs (UI)
    participant C as Config
    participant M as ServiceManager
    participant S as llama-server.exe (CUDA)
    participant G as GPU (nvidia-smi)

    U->>A: 选择模型 + 点击「启动」
    A->>M: start(cfg, model_path)（后台线程）
    M->>G: vram_info() 读显存
    G-->>M: total=6144 / used=2068 / free≈4076
    M->>M: effective_gpu_layers() 估算 need
    alt free 充足（0.8B 模型）
        M->>M: ngl = -1（全卸载）
    else free 不足（4B-Q8_0）
        M->>M: ngl = 24（混合卸载，L2 降级）
    end
    M->>S: spawn: -m … -c n_ctx -ngl <ngl> --host/port
    Note over M,S: current_dir=exe_dir → 自动加载同目录 ggml-cuda.dll + CUDA runtime DLL
    S->>G: 加载 N 层到显存（CUDA kernel）
    loop 最多 40 次 × 1s
        M->>S: GET /props
        S-->>M: 就绪 JSON
    end
    S-->>A: WorkerResult::Started(pid)
    A->>M: status() → active_backend=CUDA
    A-->>U: 显示「CUDA 后端已启用 · GPU 卸载 N 层」
```

---

## 3. 文件 / 组件清单

> 相对路径均以 `llama-station-gui/` 为根；`D:\llama.cpp-master\` 为外部 llama.cpp 项目（只读消费）。

| 文件 | 类型 | 改动内容 |
|---|---|---|
| `src/settings.rs` | 代码·改 | `Config` 新增 `backend` / `cuda_dll_dir` / `vram_reserve_mb` / `auto_vram_guard` 字段；`Default` 给 CUDA 默认值；`load()` 用 `#[serde(default)]` 兼容旧 config.json |
| `src/backend.rs` | 代码·改 | 新增 `BackendKind`、`VramInfo`；`ServiceManager` 加 `vram_info()`、`detect_backend()`、`effective_gpu_layers()`；`start()` 注入 `current_dir`（已有，保留）、应用降级后的 ngl、`ServiceStatus` 增加 `active_backend` |
| `src/app.rs` | 代码·改 | 新增 `edit_backend` 等临时编辑值；`save_settings()` 解析新字段；**替换 3 处「CPU 版不生效」提示文案**（L416/L498/L765）；设置页加后端下拉与显存守卫开关；总览页加「当前后端」徽章与降级提示 |
| `src/chat.rs` | 代码·不变/可选 | HTTP API 不变，原则上零改动；可选增强错误信息（后端未就绪时的友好提示） |
| `src/theme.rs` | 代码·可选 | 如需新增「后端徽章」配色/图标，复用现有 `NoticeKind`、`badge()`，一般不改 |
| `src/main.rs` | 代码·可选 | 启动时做一次 `detect_backend()` 自检，后端缺失时在首屏提示（可选） |
| `config.json` | 配置·改 | 新增字段并保留旧字段；`server_exe` 由主理人在 T1 后指向 CUDA 版 exe；`n_gpu_layers=-1` 保留（由守卫智能降级） |
| `Cargo.toml` | 配置·可选 | 若引入枚举序列化辅助无需新依赖（serde 已具备）；仅版本 bump |
| `D:\llama.cpp-master\build\bin\llama-server.exe` | 二进制·替换 | T1 产出：换为 CUDA 版（cu12.x，含 sm_75） |
| `…\build\bin\ggml-cuda.dll` | 二进制·新增 | CUDA 后端核心（缺它 -ngl 必然无效） |
| `…\build\bin\cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` | 二进制·新增 | CUDA 运行时，必须与 cu12.x 匹配，与 exe 同目录 |
| `docs/启动CUDA版.ps1`（建议新增） | 脚本·新增 | 一键校验 DLL 齐备 + 启动服务 + 打印显存，便于人工验收与回滚 |

---

## 4. 数据结构与接口约定（细化）

### 4.1 Config 字段变更

| 字段 | 现状 | 目标 | 说明 |
|---|---|---|---|
| `server_exe` | String | 保留 | T1 后指向 CUDA 版 exe |
| `models_dir` | String | 保留 | — |
| `port` | u16 | 保留 | — |
| `n_ctx` | i64 | 保留 | 影响 KV cache 显存估算 |
| `n_gpu_layers` | i32 | 保留 | `-1`=全卸载（守卫会按显存智能改写实际命令行值） |
| **`backend`** | 无 | `BackendKind`（CUDA/Vulkan/CPU） | 新增；用于 UI 展示与 CPU 回退判定，默认 `CUDA` |
| **`cuda_dll_dir`** | 无 | String | 新增；CUDA runtime DLL 目录，默认指向 `server_exe` 同目录（通常留空即可） |
| **`vram_reserve_mb`** | 无 | u64 | 新增；显存保护阈值，默认 512 |
| **`auto_vram_guard`** | 无 | bool | 新增；是否启用自动降级，默认 true |

> 兼容性：`serde` 对新增字段加 `#[serde(default)]`，旧 `config.json`（只有 5 个字段）能无损加载。

### 4.2 ServiceManager 命令行构造变化

| 步骤 | 现状 | 目标 |
|---|---|---|
| 1 | `stop(cfg.port)` | 不变 |
| 2 | 校验 exe / model 存在 | 增加：校验 `ggml-cuda.dll` 与 3 个 runtime DLL 存在（backend=CUDA 时），缺失则给出明确错误 |
| 3 | `current_dir(exe_dir)` | **保留**（关键：保证 DLL 搜索路径正确） |
| 4 | 直接用 `cfg.n_gpu_layers` | 改为 `effective_gpu_layers(...)` 的返回值（降级后的值） |
| 5 | 固定参数列表 | 保持 `-m / --host / --port / -c / -ngl / --reasoning off`，`--reasoning off` 对 Qwen3.5 保留 |
| 6 | 等待 `/props` 40s | 不变；超时后在日志里提示「检查 CUDA DLL 是否齐全」 |
| 7 | `status()` 不含后端信息 | `ServiceStatus.active_backend` 填充为探测结果 |

---

## 5. 任务列表（T1..T5，按依赖顺序）

> 说明：受团队任务粒度规范约束，合并为 **5 个任务**；每个任务标注类型【手动】/【代码】/【混合】。T2、T3、T4 的代码**可并行开发**，但其**验收依赖 T1 的环境**。

---

### T1 — 环境准备：落地 CUDA 版二进制与运行时【手动 · P0】
- **依赖**：无
- **产出物**：`D:\llama.cpp-master\build\bin\` 下出现 `llama-server.exe`（CUDA 版）+ `ggml-cuda.dll` + `cudart64_12.dll` + `cublas64_12.dll` + `cublasLt64_12.dll`；`config.json.server_exe` 指向新 exe；`docs/启动CUDA版.ps1`
- **动作**：
  1. 从 GitHub Releases 下载 **`llama-*-bin-win-cuda-cu12.4-x64.zip`（或 cu12.6）**——**严禁 cu13.x**；
  2. 解包覆盖 `build/bin`；
  3. 从 NVIDIA 官方 cu12.x redistributable 取 3 个 runtime DLL 放同目录；
  4. 用 0.8B 模型手动启动一次：**验证 `ggml-cuda.dll` 含 sm_75 且 GPU 生效**（`nvidia-smi` 显存上升、日志出现 CUDA 后端）。若不生效 → 转路线 B：装 CUDA 12.x Toolkit + vcvars64 + `cmake -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=75`。
- **验收标准**：`llama-server.exe -ngl -1 -m Qwen3.5-0.8B-Q4_0.gguf` 启动后 `nvidia-smi` 显存占用明显上升（≥ +500MB），日志出现 `ggml_cuda_init` / CUDA 设备信息。
- **风险**：① 误下 cu13 包 → 无法在 sm_75 运行；② 预编译包不含 sm_75 cubin → 走路线 B；③ DLL 版本不匹配 → 报入口点错误，需换同版本 DLL。

---

### T2 — 配置模型扩展与设置页适配【代码 · P0】
- **依赖**：T1（验收需 CUDA 环境；代码编写可先开工）
- **产出物**：修改 `src/settings.rs`、`src/app.rs`（设置页部分）、`config.json`
- **动作**：`Config` 新增 4 字段 + serde 默认值；`StationApp` 新增 `edit_backend`/`edit_reserve` 等临时值；设置页加「后端类型」下拉、「显存保护阈值」输入、「自动降级」开关；`save_settings()` 解析并校验；旧 config 兼容。
- **验收标准**：`cargo build --release` 通过；旧 5 字段 config.json 能被加载并自动补全新字段；UI 保存后 config.json 正确写入新字段。
- **风险**：serde 默认值遗漏导致旧配置加载失败 → 必须逐字段加 `#[serde(default)]`。

---

### T3 — ServiceManager 后端探测与显存降级【代码 · P0】
- **依赖**：T1、T2
- **产出物**：修改 `src/backend.rs`（核心）、配合 `src/settings.rs`、`src/app.rs`（调用点）
- **动作**：新增 `BackendKind`/`VramInfo`；`vram_info()` 结构化解析 nvidia-smi；`detect_backend()` 检查 exe 同目录 DLL；`effective_gpu_layers()` 实现 §2.3 的 L1/L2 估算；`start()` 在 DLL 缺失时给出明确错误、应用降级 ngl；`ServiceStatus.active_backend` 填充。
- **验收标准**：0.8B 模型时实际命令行 `-ngl -1`；4B-Q8_0 时自动降为正数（如 20~28）且能成功启动不 OOM；缺失 `ggml-cuda.dll` 时返回可读错误而非静默失败。
- **风险**：显存估算公式不准 → 用保守系数 + reserve 512MB；nvidia-smi 路径/权限问题 → 已有 `gpu_info()` 兜底逻辑可复用。

---

### T4 — UI 提示与状态反馈完善【代码 · P1】
- **依赖**：T2、T3
- **产出物**：修改 `src/app.rs`（总览/模型/设置三页）、`src/theme.rs`（可选）、`src/chat.rs`（可选）
- **动作**：
  - 替换 3 处过时文案：L416「当前为纯 CPU 编译版…」、L498「当前为 CPU 编译版该参数暂不生效」、L765 设置页提示 → 改为「CUDA 后端已启用 / 未检测到 CUDA 后端」的动态提示；
  - 总览页硬件卡片增加「后端：CUDA / 卸载层数 / 显存余量」；
  - 降级发生时用 `NoticeKind::Warn` 告知用户「4B 模型已自动降为混合卸载 N 层」。
- **验收标准**：CUDA 环境下 UI 不再显示「CPU 版不生效」误导文案；后端状态与实际一致；降级有可见反馈。
- **风险**：文案散落多处易漏改 → 已定位 3 处，逐项核对。

---

### T5 — 集成联调与验收【混合 · P0】
- **依赖**：T3、T4
- **产出物**：重新编译的 `llama-station.exe`、最终 `config.json`、`docs/启动CUDA版.ps1`、验收记录
- **动作**：`cargo build --release`；用 0.8B 跑通对话并确认 GPU 利用率；用 4B-Q8_0 验证降级；检查 `/props` 与停止流程；准备 CPU 版回滚方案（保留旧 exe 备份）。
- **验收标准**：① GUI 启动服务后对话正常；② `nvidia-smi` 显示 GPU 利用率 >0；③ 日志确认 CUDA 后端；④ 4B 不 OOM；⑤ 回滚方案可用。
- **风险**：GUI 与新版 llama-server HTTP API 细微差异 → 版本尽量接近 v1.1.0；若 API 不兼容则调 `chat.rs`/`backend.rs` 的字段解析。

### 5.6 任务依赖图

```mermaid
graph LR
    T1["T1 环境准备（手动）<br/>CUDA二进制+DLL"] --> T2["T2 配置扩展（代码）"]
    T1 --> T3["T3 后端探测+降级（代码）"]
    T2 --> T4["T4 UI 提示完善（代码）"]
    T3 --> T5["T5 集成联调验收"]
    T4 --> T5
```

---

## 6. 依赖包 / 工具清单

| 类别 | 名称 | 版本/形式 | 用途 | 获取地址形式 |
|---|---|---|---|---|
| 预编译包 | llama.cpp CUDA Windows x64 | **`cu12.4` 或 `cu12.6`**（禁 cu13） | 含 `ggml-cuda.dll` 的 server | GitHub：`ggml-org/llama.cpp` Releases → `llama-*-bin-win-cuda-cu12.x-x64.zip` |
| CUDA 运行时 | `cudart64_12.dll` | 12.x | CUDA Runtime | NVIDIA CUDA 12.x redistributable / Toolkit `bin` 目录 |
| CUDA 运行时 | `cublas64_12.dll` | 12.x | BLAS 计算 | 同上 |
| CUDA 运行时 | `cublasLt64_12.dll` | 12.x | 轻量 BLAS | 同上 |
| 工具链（仅路线B） | CUDA Toolkit | **12.x**（禁 13.x） | 本地编译 | `developer.nvidia.com/cuda-12-x-downloads` |
| 工具链（仅路线B） | VS2022 x64 Native Tools | 已装 | 提供 `cl.exe` | 开始菜单 / `vcvars64.bat` |
| 已有工具 | CMake | 4.5.0 ✅ | 编译配置（路线B） | 已装 |
| 备选包 | llama.cpp Vulkan Windows x64 | `*-bin-win-vulkan-x64.zip` | 路线C 备选 | 同 Releases |
| Rust 依赖 | eframe/egui/rfd/ureq/serde/serde_json | 见 Cargo.toml | GUI（已具备，无需新增） | crates.io |

> **DLL 版本铁律**：`cudart64_12.dll` 等必须与预编译包的 cu12.x 次版本一致；把 DLL 与 `llama-server.exe` 放同一目录（GUI 的 `current_dir(exe_dir)` 保证搜索路径）。

---

## 7. 共享知识 / 约定（Cross-cutting）

1. **CUDA 版本铁律**：全程锁 **CUDA 12.x**，禁止 13.x；驱动 610.60/UMD 13.3 只负责向后兼容，不改变「卡是 sm_75」这一事实。
2. **HTTP API 契约不变**：GUI 依赖 `/props`（探活/状态）与 `/v1/chat/completions`（对话）；换二进制只要这两个端点兼容即可，字段解析保持宽松（`unwrap_or`）。
3. **参数命名一致**：`config.json` 用 `n_gpu_layers`，命令行用 `-ngl`，UI 显示「GPU 卸载层数」，三者语义统一为「卸载到 GPU 的层数」，`-1`=全部。
4. **路径解析**：`config.json` 位于 exe 同目录（`Config::config_path()`）；CUDA runtime DLL 与 `llama-server.exe` 同目录；`ServiceManager::start()` 的 `current_dir(exe_dir)` 不得删除。
5. **CPU 回退逻辑**：`backend=CPU` 或 DLL 缺失时，保留原 CPU 版 exe 作为回滚；`effective_gpu_layers()` 在 CPU 后端下返回 0 并提示用户。
6. **显存守卫默认开启**：`auto_vram_guard=true`、`vram_reserve_mb=512`；降级只改「实际命令行 ngl」，不改写用户保存的 `config.json`（用户意图保留）。
7. **旧配置兼容**：所有新增 Config 字段必须 `#[serde(default)]`，保证旧 5 字段 config.json 无损升级。
8. **日志排错入口**：启动失败先看 exe 同目录 `server.log`；CUDA 相关失败优先怀疑「DLL 缺失/版本不符/sm_75 cubin 缺失」。

---

## 8. 待明确事项（需向用户确认）

| # | 问题 | 影响 | 建议默认 |
|---|---|---|---|
| Q1 | 是否接受下载 **CUDA 12.x 预编译包 + 3 个 runtime DLL**（约 200MB 级），走路线 A？还是坚持本地编译（路线 B，需下载 ~2-3GB Toolkit）？ | 决定 T1 走 A 还是 B | 默认路线 A；失败再转 B |
| Q2 | 是否允许安装 CUDA Toolkit 12.x（仅路线 B / 或为获取 runtime DLL）？ | 决定是否具备本地编译与 DLL 来源能力 | 若能直接从 NVIDIA 取 redistributable DLL，可不安完整 Toolkit |
| Q3 | `Qwen3.5-4B-Q8_0`（4.2GB）是否需要**全量卸载**？6GB 卡全量不现实——是接受 **CPU/GPU 混合卸载**（推荐 -ngl 20~28），还是换 **Q4 量化版**（~2.4GB）？ | 决定显存守卫策略与是否需要用户换模型 | 默认混合卸载；建议另备 Q4 模型 |
| Q4 | 当前占用的 ~2068MiB 显存来自什么程序（浏览器/其他）？能否在推理前释放？ | 影响 0.8B 全卸载与 4B 降级层数 | 建议推理前关闭占用程序 |
| Q5 | 对「Vulkan 版」（路线 C）的接受度？用户措辞明确要 CUDA，是否完全排除？ | 决定备选方案是否保留 | 默认排除，仅作兜底备选 |
| Q6 | 是否希望 GUI 增加「一键下载/切换 CUDA 版」的引导按钮，还是仅由用户手动替换 exe + 改配置？ | 影响 T2/T4 的 UI 工作量 | 默认仅做提示与状态展示，下载仍手动 |

---

## 附录：Mermaid 源文件

本文档内嵌的「类图」与「时序图」同时单独保存为：
- `docs/class-diagram.mermaid`
- `docs/sequence-diagram.mermaid`

---

# §9 修订：小白引导模式（v1.1）

> **修订前提**（来自 team-lead 最新指示，取代/覆盖本文件以下结论）：
> - 用户是**「小白」、第一次打开软件**，不得要求其手动下载/解压/改 config.json → **原 §1.4 的「路线 A 需用户手动落地」不再成立**，改为**软件内置引导**。
> - **原 §5 的 T1「用户手动环境准备」取消**，整组任务重排（见 §9.4）。
> - **4B-Q8_0 策略已定：自动混合卸载**（保留原 §2.3 显存降级逻辑，T3 不变，无需再问用户）。
> - 未决事项 Q2/Q4/Q5/Q6 由架构师定默认建议（见 §9.7），不再逐条询问。

---

## 9.1 引导形态取舍（核心决策：甲 全自动 vs 乙 半自动）

| 维度 | 形态甲【全自动】 | 形态乙【半自动引导】（推荐） |
|---|---|---|
| **交互** | 软件内下载 zip → 解压 → 替换 exe → 改 config → 重启，小白点 1 下 | 软件检测 → 显示 5 步卡片 →「打开下载页」→「我已下载，自动扫描」→「解压并应用」→「重启服务」，小白照提示点 4 下 |
| **网络可靠性** | ❌ **GitHub 直连在中国大陆极不稳定/常被墙**，全自动下载失败率高；失败对小白难以理解 | ✅ 下载交给用户浏览器（可自用代理/迅雷/镜像），成功率显著更高 |
| **实现成本** | 高：需新增 Rust `zip` crate + 大文件下载（进度/断点/校验）+ 5 类失败翻译 | **低：零新增 crate**——开浏览器=`explorer.exe <url>`（系统），解压=`powershell Expand-Archive`（系统） |
| **可维护性** | 中-低：硬编码 release URL、跟踪命名、易过期 | 高：只需校验文件 + 应用路径，逻辑短、易改 |
| **失败处理** | 需处理 网络中断/解压失败/版本不符/DLL缺失/无sm_75，每类面向小白翻译 | 只需处理 找不到文件/DLL缺失/版本不符，可引导重试 |
| **对小白友好度** | 操作最省心，但**下载失败时最无助** | 操作仍简单（照提示点），**失败可解释、可重试** |
| **结论** | 体验好但**可靠性被网络拖垮**，且易引入难缠 bug | **推荐**：更符合「小白 + 中国大陆网络」现实 |

**推荐结论：形态乙（半自动引导）为主，并加「智能扫描下载目录」增强**——下载由用户浏览器完成，软件负责自动扫描 `Downloads` 找到 zip、自动解压、自动校验、自动替换与重启。这保留了全自动的大部分省心（用户无需碰路径/改配置），又避开了软件内直连 GitHub 的高失败风险。

> 若未来网络条件允许（如提供国内镜像/代理下载源），可再升级为形态甲，但当前**不推荐**。

---

## 9.2 小白完整操作路径（第一次打开软件 → 显卡参与推理）

| 步 | 用户看到什么 | 用户点什么 | 软件自动做什么 |
|---|---|---|---|
| ① | 打开 `llama-station.exe`，落在「总览」页；硬件卡片显示「GTX 1660 Ti · 显存 ~2068/6144MiB」，下方提示「⚠ 当前为 CPU 编译版，显卡未参与推理」+ 按钮「▶ GPU 加速引导」 | — | 启动时 `detect_backend()` 检测到 CPU 版，状态=缺CUDA（红） |
| ② | 点「GPU 加速引导」→ 进入引导卡片（总览页入口 / 设置页完整向导） | 点「▶ GPU 加速引导」 | 展开 5 步引导，显示第 1 步「检测到 CPU 版，需要 CUDA 版组件」 |
| ③ | 第 2 步卡片：「① 打开下载页」 | 点「① 打开下载页」 | `explorer.exe` 打开 llama.cpp GitHub Releases（cu12.x 资产页）；用户浏览器下载 `llama-*-bin-win-cuda-cu12.4-x64.zip`（约 150-250MB，zip 自带 runtime DLL） |
| ④ | 第 3 步卡片：「② 我已下载，让软件找一下」 | 点「② 我已下载，让软件找一下」 | 自动扫描 `%USERPROFILE%\Downloads` 等目录，命中 `llama-*-win-cuda-*.zip` → 显示「找到：xxx.zip（大小）」；未命中则引导用户用文件选择器指路径 |
| ⑤ | 第 4 步卡片：「③ 解压并应用」+ 校验结果预览（4 个 DLL 是否齐） | 点「③ 解压并应用」 | 备份旧 exe → `powershell Expand-Archive` 解压 → 校验 `ggml-cuda.dll` + `cudart64_12/cublas64_12/cublasLt64_12` → 自动改 `config.json`（`server_exe`→CUDA 版、`backend=CUDA`、保留 `n_gpu_layers=-1`） |
| ⑥ | 第 5 步卡片：「④ 重启服务」+「✅ 组件已就绪」 | 点「④ 重启服务」 | 重启 `llama-server` → `/props` 探活 → 总览卡片变「✅ CUDA 后端已启用 · GPU 卸载 N 层」（绿） |
| ⑦ | 完成 | — | 模型页启动 `Qwen3.5-0.8B-Q4_0`（-ngl -1 全卸载）或 `Qwen3.5-4B-Q8_0`（自动混合卸载 -ngl 20~28）；`nvidia-smi` 显存上升、日志现 CUDA 后端，显卡参与推理 ✅ |

---

## 9.3 GUI「GPU 加速引导」组件 / 界面结构与状态机

**放置位置**（不新增独立页面，避免导航复杂度）：
- **入口 + 状态徽章**：总览页硬件卡片（原 §2 L416 提示位置）——按钮「▶ GPU 加速引导」+ 徽章（缺CUDA=红 / 就绪=黄 / 已生效=绿）。
- **完整 5 步向导**：设置页新增「GPU 加速引导」卡片（复用 `t::card_frame` + `t::notice` + `t::primary_button/ghost_button` 现有组件），步骤序号 + 说明 + 动作按钮 + 状态文本 + 日志摘要。

**状态机**（`gpu_guide.rs` 中 `GuideState` 枚举，驱动 UI 与动作可用性）：

```mermaid
stateDiagram-v2
    [*] --> Unchecked: 启动
    Unchecked --> Detecting: 进入引导
    Detecting --> MissingCuda: 检测到 CPU 版/缺 ggml-cuda.dll
    Detecting --> Ready: 已检测到 CUDA 版组件
    MissingCuda --> Ready: 用户下载完成+软件校验通过
    Ready --> Applying: 点「解压并应用」
    Applying --> Applied: 校验+DLL 就绪+config 已更新
    Applied --> Active: 点「重启服务」+/props 探活通过
    Active --> [*]: 引导完成
    MissingCuda --> Error: 校验失败
    Ready --> Error: 解压/校验失败
    Error --> Ready: 用户重试
```

**控件清单**：
- 步骤标签 + 图标（①~④）
- 动作按钮：`打开下载页` / `我已下载，让软件找一下` / `解压并应用` / `重启服务`（按状态机可用/置灰）
- 状态文本：检测结果、找到的 zip 路径、4 个 DLL 校验清单（✓/✗）、显存余量
- 错误区：`NoticeKind::Warn/Error`，含可重试按钮
- 日志摘要：复用 `ServiceManager::log_tail()` 尾部

---

## 9.4 修订版任务列表 T1..T5（取代原 §5）

> 全部为【代码 / 内置引导】，不再有「用户手动环境准备」。每个任务标注**执行者**（软件自动 / 用户点按钮 / 用户照引导操作）。T2/T3/T4 代码可并行开发。

| ID | 任务名 | 类型/执行者 | 依赖 | 产出物 | 验收标准 | 主要风险 |
|---|---|---|---|---|---|---|
| **T1** | 引导状态机与检测/校验模块 | 代码 · 软件自动检测校验，用户点击触发 | 无 | `src/gpu_guide.rs`（新增：`GuideState`+`detect_backend`+`verify_cuda_bundle`+`scan_downloads`+`open_release_page`+`extract_zip`）；`src/backend.rs`（`BackendKind`/`VramInfo` 基础）；`src/settings.rs`（Config 新字段 serde default） | 能区分 CPU/CUDA/Vulkan；能校验 4 个 DLL 存在与版本；能扫描 `Downloads` 定位 zip；旧 config 无损加载 | 文件名匹配规则过严/过松 → 用宽松 glob；校验 DLL 版本需读文件版本信息，读取失败不阻塞 |
| **T2** | Config 扩展 + 引导 UI（总览入口 + 设置页向导） | 代码 · 软件渲染，用户点按钮 | T1 | `src/settings.rs`；`src/app.rs`（总览硬件卡入口 + 设置页 5 步向导 + 状态机渲染 + **替换 3 处「CPU 版不生效」文案**）；`src/theme.rs`（可选徽章配色） | UI 呈现 5 步向导；状态徽章随检测结果变化；缺 CUDA 显示红色引导、就绪黄色、生效绿色；旧 config 兼容 | 文案散落易漏改（已定位 L416/L498/L765）；向导在窄窗口不溢出 → 复用现有 `card_frame` 自适应布局 |
| **T3** | ServiceManager 显存降级 + 命令行应用 | 代码 · 软件自动 | T1、T2 | `src/backend.rs`（`vram_info`/`effective_gpu_layers`/`detect_backend`）；`src/app.rs`；`src/settings.rs` | 0.8B→实际 `-ngl -1`；4B-Q8_0→自动降为 20~28 混合卸载且不 OOM；DLL 缺失返回可读错误；`current_dir(exe_dir)` 保留 | 显存估算不准 → 保守系数 + reserve 512MB；nvidia-smi 不可用 → 复用 `gpu_info()` 兜底 |
| **T4** | 「应用 / 重启」动作闭环 | 代码 · 软件自动应用，用户点「解压并应用」「重启服务」 | T2、T3 | `src/app.rs`（应用/重启按钮逻辑）；`src/backend.rs`（`apply_cuda_bundle`：备份旧 exe→`Expand-Archive`→改 `server_exe`→存 config）；`src/chat.rs`（可选错误增强） | 应用后 `config.json`：`backend=CUDA`、`server_exe`=CUDA 版；重启后 `/props` 通、总览显「已启用」；CPU 旧 exe 有备份（`llama-server.exe.cpu.bak`）可回滚 | `Expand-Archive` 失败（zip 损坏）→ 捕获并引导重下；服务起不来 → 自动回退 CPU 版 + 显示日志 |
| **T5** | 全链路引导联调验收 | 代码 · 用户照引导操作 + 软件自动，验收主理人/测试 | T4 | `src/main.rs`（可选启动自检）；`Cargo.toml`（版本 bump，**无新依赖**）；`config.json`；`docs/启动CUDA版.ps1`（可选） | 首开→引导→下载→扫描→应用→重启→GPU 生效全流程跑通；0.8B/4B 对话正常；无 CUDA 环境有友好提示 | GUI 与新版 server HTTP API 细微差异 → 字段解析宽松；验证需真机（主理人执行） |

**修订后依赖图**：

```mermaid
graph LR
    T1["T1 状态机+检测校验"] --> T2["T2 Config+引导UI"]
    T1 --> T3["T3 显存降级+命令行"]
    T2 --> T4["T4 应用/重启闭环"]
    T3 --> T4
    T4 --> T5["T5 全链路验收"]
```

---

## 9.5 依赖变化

- **形态乙：零新增 Rust crate**。`Cargo.toml` 不变（仍用 eframe/egui/rfd/ureq/serde/serde_json）。
  - 打开下载页：`std::process::Command::new("explorer.exe").arg(url)`（或 `cmd /C start url`），系统默认浏览器。
  - 解压：`powershell -Command "Expand-Archive -Force -Path <zip> -DestinationPath <dir>"`，Windows 内置。
  - 网络：由用户浏览器承担，软件不做大文件下载。
- 若未来升级形态甲（全自动），才需新增：`zip = "x"`（解压）+ 大文件下载（复用 `ureq` 或改 `reqwest`+`tokio`）+ 进度条 UI，成本显著。

---

## 9.6 修订后仍存的风险与规避

| # | 风险 | 规避 |
|---|---|---|
| R1 | 用户浏览器下载 GitHub 仍可能被墙/慢 | 引导页给出**精确资产链接 + 建议（代理/迅雷/镜像）**；软件不强制直连 |
| R2 | 用户误下 cu13 包（无 sm_75） | 校验阶段检测资产命名/说明，提示「必须 cu12.x」并给对应链接 |
| R3 | 预编译 zip 缺 CUDA runtime DLL | 校验 4 文件；若缺，引导提示用 NVIDIA CUDA 12.x 运行时 redistributable 补充（软件不自动下载，避免大文件） |
| R4 | 解压失败（zip 损坏） | `Expand-Archive` 错误捕获 → 提示重新下载 |
| R5 | 4B 模型 OOM | T3 显存守卫自动混合卸载（已定，无需用户操作） |
| R6 | 应用后服务起不来 | 保留旧 exe 备份，自动回退 CPU 版 + 展示 `server.log` |
| R7 | 小白误操作/反复重试 | 每步都有明确状态与下一步引导；错误信息用「怎么办」式文案而非技术术语 |

---

## 9.7 未决事项默认建议（定稿，不再逐条询问用户）

| 原 Q | 决策/默认建议 |
|---|---|
| Q1 | **已定**：路线 A（预编译 cu12.x），采用**形态乙半自动引导**。 |
| Q3 | **已定**：4B-Q8_0 自动**混合卸载**（`-ngl` 20~28），无需用户选择。 |
| Q2（是否装 CUDA Toolkit） | **默认不安**。runtime DLL 优先取预编译 zip 自带；若缺，引导提示用 NVIDIA CUDA 12.x 运行时 redistributable 补充，不装完整 Toolkit。 |
| Q4（2068MiB 显存占用） | **默认建议**：推理前关闭浏览器等占用程序；软件在引导完成后显示显存余量并提示可释放来源。 |
| Q5（Vulkan） | **默认排除**，仅作兜底备选（用户明确要 CUDA）。 |
| Q6（是否做一键下载） | **默认 = 形态乙半自动**（含扫描+应用自动）；不做软件内全自动下载按钮，保留「打开下载页」。 |

---

# §10 全自动下载（形态甲）增量设计

> **增量前提**：形态乙（§9）已实现并测试通过。用户新增需求：「软件自动完成整个操作」——软件内一键下载（含进度）→ 自动解压 → 自动校验 → 自动替换 `server_exe` → 自动改 config → 自动重启，用户只点一次「一键启用 GPU 加速」。本增量在 §9 基础上**扩展**，不覆盖 §9；形态乙的 5 步手动向导**保留**为自动失败后的降级路径。文档版本：v1.2.0。

---

## 10.1 关键事实修正（重要：覆盖 §9.2 的一个假设）

**§9.2 第③步假设「zip 自带 runtime DLL」与实际 llama.cpp Release 资产布局不符**（经查证，2026-12）：

| 资产 | 命名模板 | 内容 |
|---|---|---|
| 主程序 zip | `llama-<tag>-bin-win-cuda-<ver>-x64.zip` | `llama-server.exe`、`llama-cli.exe`、`ggml-cuda.dll`、`ggml-cpu.dll` 等 |
| 运行时 zip | `cudart-llama-bin-win-cuda-<ver>-x64.zip` | `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`（**独立压缩包**） |

- **主 zip 不保证含 CUDA 运行时 DLL**；运行时 DLL 通常以**独立配套 zip** 发布。
- 因此全自动需支持**双资产下载**：先下主 zip（~150-250MB），解压后若缺运行时 DLL，再下 runtime zip（~几十 MB）补齐。
- `<ver>` 命名因发布时期而异：早期为 `cu12.4`，近期为 `12.4`。设计用「命名变体列表」覆盖两种。
- 该事实也解释了 §9.2 为何选形态乙（用户浏览器可自行处理双包下载），但形态甲必须由软件处理。

---

## 10.2 下载源（镜像）设计

**内置镜像前缀列表**（`DOWNLOAD_MIRRORS`，空串 = 官方直连）：

```rust
/// 镜像前缀列表。空串 = GitHub 官方直连（中国大陆不稳定，优先走镜像）。
/// 每个前缀直接拼在完整 github.com URL 前面（ghproxy 风格）。
pub const DOWNLOAD_MIRRORS: [&str; 5] = [
    "",                          // 官方 GitHub（直连）
    "https://ghfast.top/",       // ghfast（国内常用，支持断点）
    "https://gh-proxy.com/",     // gh-proxy
    "https://ghproxy.net/",      // ghproxy.net（支持断点续传）
    "https://ghproxy.com/",      // ghproxy（老牌）
];
```

**URL 构造**（`build_candidate_urls`）：
```
官方路径 = https://github.com/ggml-org/llama.cpp/releases/download/<tag>/<asset>
完整 URL = <mirror_prefix> + 官方路径     // 空前缀即官方直连
```

**资产命名**（`CUDA_VER_VARIANTS` 覆盖时期差异）：

```rust
pub const CUDA_VER_VARIANTS: [&str; 2] = ["cu12.4", "12.4"];
pub const PROGRAM_ZIP_FMT: &str = "llama-{tag}-bin-win-cuda-{ver}-x64.zip";
pub const RUNTIME_ZIP_FMT: &str = "cudart-llama-bin-win-cuda-{ver}-x64.zip";
```

**候选 URL 排序**：按「镜像优先级 × 命名变体」生成，优先尝试主流镜像与常用命名。

```rust
pub struct CandidateUrl {
    pub url: String,          // 完整可下载 URL
    pub mirror_label: String, // "官方 GitHub" / "ghfast" / "gh-proxy" / …
    pub kind: AssetKind,      // Program / Runtime
}
pub enum AssetKind { Program, Runtime }
```

---

## 10.3 下载 API 签名

```rust
/// 下载阶段（后台线程写，UI 每帧轮询读，不经过 mpsc，避免刷屏）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DownloadStage {
    #[default] Resolving, // 构造候选 URL / 检查磁盘
    ProgramZip,           // 下载主 zip
    RuntimeZip,           // 下载运行时 zip（按需）
    Extracting,           // 解压
    Verifying,            // 校验 4 DLL + 防 cu13
    Applying,             // 备份/替换/改 config
    Restarting,           // 重启服务
    Done,
}

/// 下载进度快照（Arc<Mutex<..>> 共享）。
#[derive(Clone, Debug, Default)]
pub struct DownloadProgress {
    pub stage: DownloadStage,
    pub mirror_label: String,     // 当前镜像名
    pub url: String,              // 当前尝试 URL
    pub file_label: String,       // "主程序包" / "运行时包"
    pub done_bytes: u64,
    pub total_bytes: u64,         // 0 = 未知（无 Content-Length）
    pub speed_bps: f64,
    pub attempt: usize,           // 已尝试镜像数
    pub total_attempts: usize,    // 总候选数（镜像×变体）
    pub last_error: Option<String>, // 最近一次失败（切源时展示）
}

/// 下载结果。
pub struct DownloadOutcome {
    pub program_zip: PathBuf,
    pub runtime_zip: Option<PathBuf>, // 主 zip 已含运行时 DLL 时为 None
    pub mirror_label: String,
}

/// 核心：多镜像自动切换下载 CUDA 组件包（后台线程调用）。
/// 下载→解压→校验全部完成返回 Ok；全部镜像失败/取消/磁盘不足返回可读 Err。
pub fn download_cuda_bundle(
    cfg: &Config,
    tag: &str,
    progress: Arc<Mutex<DownloadProgress>>,
    cancel: Arc<AtomicBool>,
) -> Result<DownloadOutcome, String>;
```

**底层单文件流式下载**（零新增 crate，用现有 `ureq 2.12` + std）：

```rust
/// 流式下载单个文件，带进度 + 停滞看门狗 + 取消。
/// ⚠️ ureq 2.x 的 .timeout() 是「整体请求截止时间」而非「每次读超时」，
/// 因此阻塞读必须放子线程，主循环用 recv_timeout(STALL_TIMEOUT) 检测停滞。
fn download_file(
    url: &str, dest: &Path,
    prog: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<u64, String>;
```

**超时常量**：

```rust
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);   // TCP 连接超时
pub const OVERALL_TIMEOUT: Duration = Duration::from_secs(1800); // 单文件总时长上限（30min）
pub const STALL_TIMEOUT: Duration = Duration::from_secs(60);     // 60s 无字节 → 切镜像
```

**失败切换逻辑**（`download_cuda_bundle` 主循环）：

```
for cand in candidates:                        // 镜像 × 命名变体
    更新 progress.mirror_label / url / attempt
    match download_file(cand.url, dest):
        Ok(bytes) if validate_zip(dest, cand) -> 成功，记录镜像，break
        Err(e) -> progress.last_error = translate(e); 删除 .part; 继续下一候选
全部失败 -> Err(aggregate_error(last_errors))   // 含「打开下载页」手动兜底指引
```

- **主 zip 成功后**：解压找 server → 若缺运行时 DLL → 继续从候选列表下 runtime zip（优先复用当前成功镜像，失败再切）。
- **每文件下载前**：`disk_free_mb(目标盘) ≥ 600MB + 500MB 余量`，不足立即 Err（提前拦截，R11）。

---

## 10.4 与现有代码差异点

| 文件 | 改动 |
|---|---|
| `src/gpu_guide.rs` | 新增常量（`DOWNLOAD_MIRRORS`/`CUDA_VER_VARIANTS`/`PROGRAM_ZIP_FMT`/`RUNTIME_ZIP_FMT`/`DEFAULT_RELEASE_TAG`/超时常量）；新增类型（`DownloadStage`/`DownloadProgress`/`DownloadOutcome`/`CandidateUrl`/`AssetKind`）；新增函数（`build_candidate_urls`/`download_cuda_bundle`/`download_file`/`validate_zip`/`translate_ureq_error`/`disk_free_mb`/`effective_mirrors`）；`GuideState` 加 `Downloading`；`scan_downloads`/`open_release_page`/`extract_zip`/`verify_cuda_bundle` **全部保留** |
| `src/backend.rs` | 新增 `apply_cuda_bundle_with_runtime(program_zip, runtime_zip: Option<&str>, cfg)` + `copy_runtime_dlls()`（server 目录缺运行时 DLL 时从 runtime zip 拷贝补齐）；现有 `apply_cuda_bundle` 保留 |
| `src/app.rs` | `StationApp` 加 `dl_progress: Arc<Mutex<DownloadProgress>>`、`dl_cancel: Arc<AtomicBool>`；`WorkerResult` 加 `AutoEnabled(Result<String,String>)`；`ui_guide` 改造（MissingCuda 时主按钮「▶ 一键启用 GPU 加速」+ 下载中进度面板 + 可折叠「手动下载模式（备用）」保留 5 步向导）；`poll_worker` 处理 `AutoEnabled`；新增 `do_auto_enable()` |
| `src/settings.rs` | `Config` 加 `download_mirrors: Vec<String>`（`#[serde(default)]`，空=内置）。**UI 不暴露**，仅高级用户/维护者编辑 config.json 覆盖 |
| `src/main.rs` | 启动自检打印镜像源数量（可选）；`Cargo.toml` 版本 bump → 1.2.0，**无新依赖** |

**状态机扩展**（在 §9.3 基础上）：

```mermaid
stateDiagram-v2
    [*] --> Unchecked: 启动
    Unchecked --> MissingCuda: 检测到 CPU 版
    MissingCuda --> Downloading: 点「一键启用」
    Downloading --> Applying: 下载+解压+校验通过
    Downloading --> Error: 全部镜像失败/取消/磁盘不足
    Applying --> Applied: 备份+替换+改 config 完成
    Applied --> Active: 自动重启 + /props 探活通过
    Applied --> Error: 重启失败（自动回退 CPU 版）
    Error --> MissingCuda: 用户重试
    Error --> Ready: 用户改走手动模式并找到 zip
```

---

## 10.5 一键启用流程时序（下载 → 重启）

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as app.rs (UI)
    participant G as gpu_guide.rs
    participant B as backend.rs
    participant P as DownloadProgress(Arc)
    participant S as llama-server.exe

    U->>A: 点「▶ 一键启用 GPU 加速」
    A->>A: guide_state=Downloading；spawn 后台线程
    A->>G: download_cuda_bundle(cfg, tag, P, cancel)
    loop 每个候选 URL（镜像×命名变体）
        G->>P: 写 mirror_label/url/attempt/阶段
        G->>G: download_file(流式 + 停滞看门狗)
        alt 成功且 validate_zip 通过
            G->>P: 阶段=Extracting
            G->>G: extract_zip(主 zip)
            G->>B: apply_cuda_bundle_with_runtime(主, 运行, cfg)
            Note over B: 备份旧exe→解压→补齐运行时DLL→校验4 DLL→改config
        else 失败
            G->>P: last_error=翻译(网络失败/超时/被墙)
            G->>G: 清理 .part，尝试下一镜像
        end
    end
    B->>S: start()（用 CUDA 版重启，/props 探活）
    S-->>B: 就绪
    B-->>A: WorkerResult::AutoEnabled(Ok)
    A->>A: guide_state=Active；总览徽章「已生效」
    A-->>U: ✅ CUDA 后端已启用 · GPU 卸载 N 层
```

---

## 10.6 依赖评估：零新增 crate 是否可行

**结论：零新增 crate 可行。** `Cargo.toml` 不变（仍 eframe/egui/rfd/ureq/serde/serde_json）。

| 需求 | 实现 | 是否新增 |
|---|---|---|
| 大文件下载 + 进度 | 现有 `ureq 2.12`（`into_reader()` 流式 + Content-Length） | 否 |
| 进度条 UI | 现有 egui `ProgressBar` | 否 |
| 解压 | 现有 `powershell Expand-Archive`（§9.5 已有） | 否 |
| zip 完整性快速校验 | 读前 4 字节 == `PK\x03\x04` + 大小下限（std::fs） | 否 |
| 磁盘空间检查 | `powershell Get-PSDrive` 读剩余空间 | 否 |
| 超时 / 停滞看门狗 | `std::time::Instant` + `mpsc::recv_timeout` + `AtomicBool` | 否 |
| 后台线程 + 共享进度 | `Arc<Mutex<…>>` + `std::thread` | 否 |
| 镜像切换 | 纯 `Vec` 遍历 | 否 |

> 唯一可选新增：`zip` crate（进程内解压替代 powershell）或 `sha2`（SHA256 校验）。**两者均为可选优化，非必需**——优先零新增，保持与形态乙一致的解压路径。

---

## 10.7 增量任务列表 T6..T9（在既有 T1..T5 之后）

> 形态乙 T1..T5 已实现；以下为形态甲增量。受团队任务粒度规范约束合并为 **4 个任务**，每个含 ≥3 文件。

| ID | 任务名 | 类型/执行者 | 依赖 | 产出物 | 验收标准 | 主要风险 |
|---|---|---|---|---|---|---|
| **T6** | 全自动下载核心（镜像源 + 流式 + 进度 + 校验 + 失败切换） | 代码 · 软件自动 | T1（gpu_guide 基座）、T2 | `src/gpu_guide.rs`（镜像/变体/URL/下载/校验/翻译/磁盘/超时常量）；`src/settings.rs`（`download_mirrors`）；`src/main.rs`（可选自检）；`Cargo.toml`（bump 1.2.0，无新依赖） | 单测：URL 构造（镜像×变体）、`validate_zip`（PK 魔数/cu13 拒绝/HTML 拒绝）、`effective_mirrors` 合并、磁盘检查；全失败时返回可读聚合错误；`cargo build --release` 通过 | URL 模板易过期 → 常量集中 + 命名变体；validate 规则过严误杀 → 宽松但防 HTML |
| **T7** | 运行时 DLL 兜底 + 应用闭环扩展 | 代码 · 软件自动 | T6 | `src/backend.rs`（`apply_cuda_bundle_with_runtime`/`copy_runtime_dlls`）；`src/gpu_guide.rs`（`RUNTIME_ZIP_FMT`/运行时 zip 解压）；`src/settings.rs` | 主 zip 缺运行时 DLL 时从 runtime zip 补齐并通过 4 DLL 校验；已含时跳过 runtime 下载；cu13 命名被拒；`apply_cuda_bundle` 原行为不变 | runtime zip 命名变体差异 → 复用 variants；DLL 版本不匹配 → 校验 `_12` 命名 |
| **T8** | 「一键启用」UI + 状态机扩展 + 进度面板 | 代码 · 用户点 1 次 | T6、T7 | `src/app.rs`（`do_auto_enable`/`AutoEnabled` 处理/`ui_guide` 改造/进度面板/`dl_progress`/`dl_cancel`）；`src/gpu_guide.rs`（`GuideState::Downloading`+`DownloadProgress/Stage`）；`src/theme.rs`（可选进度条配色） | 点「一键启用」→ 显示镜像 + 阶段 + 进度条 + 字节/百分比 + 速度 + 第 x/N 源 + 取消；成功自动应用 + 重启 → Active；全部镜像失败 → 面向小白错误 + 重试 + 手动兜底入口；按钮下载中禁用 | 进度刷屏/卡顿 → Arc 快照每帧读；取消未生效 → AtomicBool 每块检查；状态机漏处理 → 显式匹配 |
| **T9** | 失败诊断增强 + 真机联调验收 | 混合 · 软件自动 + 用户验收（主理人/测试） | T8 | `src/gpu_guide.rs`（聚合错误文案/stall 细节）；`src/app.rs`（错误区 + 手动兜底入口）；`src/main.rs`（可选自检）；`config.json`；验收记录 | 多镜像全挂 → 清晰文案 + 手动兜底；磁盘不足 → 提前拦截；下载卡死 → 60s 切镜像；zip 损坏 → 重下；真机：首开 → 一键 → GPU 生效全流程；0.8B/4B 对话正常；无 CUDA 环境友好提示 | 真机需大陆网络实测（主理人执行）；GUI 与 server HTTP API 差异 → 宽松解析；进度卡死边界 → 看门狗 |

**增量依赖图**：

```mermaid
graph LR
    T6["T6 全自动下载核心"] --> T7["T7 运行时DLL+应用扩展"]
    T6 --> T8["T8 一键启用UI+状态机"]
    T7 --> T8
    T8 --> T9["T9 诊断增强+联调验收"]
```

---

## 10.8 新增风险 R8..R19 与规避

| # | 风险 | 规避 |
|---|---|---|
| R8 | 多镜像全挂（网络封锁 / 全部节点维护） | 聚合所有失败 → 面向小白文案 + 「打开下载页」手动兜底入口（保留形态乙） |
| R9 | 下载中断（连接重置 / 断网） | 停滞看门狗 60s + 清理 `.part` + 自动切换下一镜像 + 可重试 |
| R10 | zip 损坏（不完整 / 镜像返回错误内容） | 下载后校验 `PK\x03\x04` + 大小下限 + 解压失败捕获 → 删 `.part` 重下 |
| R11 | 磁盘空间不足 | 每文件下载前 `disk_free_mb ≥ 600MB + 500MB 余量`，不足即提示清理 |
| R12 | 超时（连接慢 / 被墙） | CONNECT_TIMEOUT 20s + OVERALL_TIMEOUT 30min + 停滞看门狗 60s |
| R13 | 镜像场景误用 cu13 | URL 命名不含 `cu13` + `REQUIRED_DLLS` 锁 `_12` 命名 + 解压后 4 DLL 校验 |
| R14 | 进度卡死 | 看门狗自动切源；UI 显示「正在尝试第 x/N 个源」；取消按钮 |
| R15 | 镜像返回 403/HTML 而非文件 | 校验 Content-Type 非 HTML + 文件头非 `PK` + 大小下限 |
| R16 | 覆盖 / 误删 CPU 版 | 保留 `.cpu.bak`（已有）+ 应用后启动失败自动回退（已有 O2/R6） |
| R17 | 主 zip 缺运行时 DLL 且 runtime 下载失败 | 明确提示「运行时包下载失败」，引导用 NVIDIA CUDA 12.x redistributable 手动补齐 |
| R18 | 解压路径含中文 / 空格 | Expand-Archive 用 `-LiteralPath` + 单引号转义（已有 §9.5） |
| R19 | 重复点击 / 取消冲突 | Downloading/Applying 期间按钮禁用 + cancel AtomicBool |

---

## 10.9 待确认（默认建议）

| # | 问题 | 建议默认 |
|---|---|---|
| Q1 | 是否向用户暴露「镜像源配置」？ | **不暴露**，内置固定列表自动切换；config.json 预留 `download_mirrors` 供高级用户覆盖 |
| Q2 | pin 哪个 release tag？ | `DEFAULT_RELEASE_TAG`（如 `b4660`）集中常量；T6 时主理人从 GitHub 确认一个真实 tag 与资产名 |
| Q3 | 资产命名 `cu12.4` vs `12.4`？ | 用 `CUDA_VER_VARIANTS` 双变体覆盖；真机验证后按需裁剪 |
| Q4 | 是否需要断点续传（HTTP Range）？ | **否**（镜像支持不一，保持简单），失败重下；未来可增强 |
| Q5 | 是否需要 SHA256 校验？ | **可选**；默认不做（维护者 pin 时写入常量），避免过期维护负担 |
| Q6 | 下载 / 解压临时目录放哪？ | `<exe_dir>\cuda_download\`（staging），成功后清理；可留空默认 |

---

# §11 系统性能监控与 GPU 显示修复（v1.2.1 增量）

> **增量前提**：形态乙（§9）与形态甲（§10，一键启用 GPU 加速）均已实现并测试通过。用户新增两个诉求：
> ① 软件内新增**系统性能监控**（CPU 使用率 / 内存使用率 / GPU 使用率，检测并显示）；
> ② 修复**总览页 GPU 显示不正确**（用户已成功启用显卡加速，但软件内显示不对）。
>
> 本增量**不改动** §9/§10 的 GPU 引导与下载逻辑，只**追加**性能监控模块并**修复**总览硬件卡展示。文档版本：v1.2.1。

---

## 11.1 根因确认（采信主理人诊断，已对照源码核实）

| # | 根因 | 源码位置 | 问题表现 | 修复 |
|---|---|---|---|---|
| **根因1（核心 Bug）** | `self.gpu` 只在**首次为空时**读一次 nvidia-smi，之后**永不刷新** | `src/app.rs` L543-544：`if self.gpu.is_empty() { self.gpu = ServiceManager::gpu_info(); }` | 用户在 GPU 加速前打开软件记录旧值；启动模型后显存/利用率变了，页面仍显示启动时旧值 | **删除「只在为空时读一次」**，改为随 `SysPerf` 采样**周期性刷新**（接入 2s 刷新循环） |
| **根因2（语义错位）** | `pct` 用的是 `utilization.gpu`（GPU 利用率），却标注为「显存占用 X%」、进度条也用它的值 | `src/app.rs` L550-553 | 「显存占用 X%」实际显示的是 GPU 利用率数字，语义颠倒 | 分离两指标：**显存占用% = `used/total`**，**GPU 利用率% = `utilization.gpu`**，各自独立显示 |
| **根因3（缺指标）** | 硬件卡只显示「显存占用 X%」+ 进度条，无 GPU 利用率独立数字、无 CPU/内存使用率 | `src/app.rs` L555-575 | 用户无法看到 CPU/内存/GPU 利用率 | 新增 `SysPerf` 模型，硬件卡重构为「系统性能监控」面板（CPU% / 内存% / GPU 利用率% / 显存占用% 四项独立） |

**修复一句话**：把总览「硬件状态」卡片重构为**系统性能监控**面板，四项指标各自独立、语义正确；删除「只读一次」逻辑，改为**每 2s 自动采样**（与现有 `request_repaint_after(3s)` 循环对齐，推荐频率 2s 见 §11.7）。

---

## 11.2 系统性能数据模型（SysPerf）

**放置：新增独立模块 `src/sysperf.rs`**（避免 backend.rs 继续膨胀；backend.rs 只做 GPU 查询复用）。数据模型与采样器：

```rust
// ================== src/sysperf.rs（新增） ==================

/// 单次系统性能快照（所有百分比均为 0~100，非 0~1）。
/// `ok` = 本帧 CPU/内存采样成功（GPU 缺失不置 false，仅 gpu_name="无显卡"）。
#[derive(Clone, Debug, Default)]
pub struct SysPerf {
    pub cpu_pct: f32,            // CPU 使用率（差值法，0~100）
    pub mem_total_mb: u64,       // 物理内存总量（MB）
    pub mem_used_mb: u64,        // 物理内存已用（MB）= total - avail
    pub mem_pct: f32,            // 内存使用率（used/total，0~100）
    pub gpu_util_pct: f32,       // GPU 利用率（utilization.gpu，0~100）
    pub gpu_mem_used_mb: u64,    // 显存已用（MB）
    pub gpu_mem_total_mb: u64,   // 显存总量（MB）
    pub gpu_mem_pct: f32,        // 显存占用率（used/total，0~100）
    pub gpu_name: String,        // "NVIDIA GeForce GTX 1660 Ti" / "无显卡"
    pub ok: bool,                // CPU/内存采样是否成功
}

/// 历史点（迷你折线用，只存必要字段，控制内存）。
#[derive(Clone, Copy, Debug)]
pub struct PerfPoint {
    pub cpu_pct: f32,
    pub mem_pct: f32,
    pub gpu_util_pct: f32,
}

/// 采样间隔与历史容量常量。
pub const SAMPLE_INTERVAL_MS: u64 = 2000; // 推荐 2s（主理人推荐）
pub const GPU_SAMPLE_EVERY_N: u32 = 2;    // GPU（nvidia-smi）每 N 次采样采一次（2s×2=4s），避免频繁起子进程
pub const HISTORY_CAP: usize = 60;        // 最近 60 点迷你折线（约 2 分钟）

/// CPU 差值法采样器（保存上次 idle/total，必须跨帧缓存，不能一次取绝对值）。
pub struct SysPerfSampler {
    last_idle: u64,        // 上次 idle FILETIME（100ns 单位）
    last_total: u64,       // 上次 kernel+user（100ns 单位）
    initialized: bool,     // 首次采样后置 true；首次 cpu_pct 返回 0.0
    gpu_tick: u32,         // 计数器：每 GPU_SAMPLE_EVERY_N 次才采一次 nvidia-smi
    gpu_cached: SysPerfGpu, // 最近一次 GPU 采样缓存（隔次复用）
    history: std::collections::VecDeque<PerfPoint>,
}

/// GPU 子采样（仅 GPU 相关字段，避免整结构缓存）。
#[derive(Clone, Debug, Default)]
struct SysPerfGpu {
    util_pct: f32,
    mem_used_mb: u64,
    mem_total_mb: u64,
    name: String,
}

impl SysPerfSampler {
    pub fn new() -> Self;
    /// 全量采样（UI 线程调用；CPU/内存 <1ms，GPU 隔次 ~10-50ms）。
    /// 返回本帧快照；内部自动更新 history（推入 PerfPoint，超容量弹出）。
    pub fn sample(&mut self) -> SysPerf;
    /// 快速采样（仅 CPU/内存，GPU 用缓存值）——当采样间隔内不需要刷新 GPU 时用。
    pub fn sample_cpu_mem(&mut self) -> SysPerf;
    /// 历史点只读访问（供 sparkline 绘制）。
    pub fn history(&self) -> &std::collections::VecDeque<PerfPoint>;
}
```

**字段语义铁律**（直接修复根因2）：
- `gpu_mem_pct`（显存占用%）= `gpu_mem_used_mb / gpu_mem_total_mb × 100` ← **必须用 used/total**，与根因1一致。
- `gpu_util_pct`（GPU 利用率%）= `utilization.gpu` ← **独立数字**，不再复用为显存占用。
- `mem_pct`（内存占用%）= `(mem_total_mb - mem_used_mb)/mem_total_mb × 100`（即 used/total）。

---

## 11.3 Windows API / 命令选型（关键决策：零新增 crate 还是新增）

### 11.3.1 结论：**推荐新增 1 个 crate（`windows-sys`），主方案**；零依赖（`wmic`/`typeperf`）仅作备选。

| 维度 | 主方案：Windows API（`windows-sys`） | 备选：`std::process Command`（零依赖） |
|---|---|---|
| **CPU 采样** | `GetSystemTimes()`（kernel32）→ FILETIME 差值法：`cpu% = (Δbusy/Δtotal)×100`，权威 | `wmic cpu get loadpercentage`（瞬时值，需解析；**wmic 已弃用**，部分系统被禁）；`typeperf "\Processor(_Total)\% Processor Time"`（**持续采样命令**，需后台常驻，本地化输出解析脆弱） |
| **内存采样** | `GlobalMemoryStatusEx()` → `MEMORYSTATUSEX`（`ullTotalPhys`/`ullAvailPhys`，`dwMemoryLoad`），最稳 | `powershell Get-CimInstance Win32_OperatingSystem`（~几百 ms~几秒，慢）；`wmic OS get FreePhysicalMemory,TotalVisibleMemorySize` |
| **速度** | **<1ms**（无子进程开销）→ 可放心放 UI 线程 | 每次起子进程 **30ms~数秒**，typeperf 需常驻 |
| **本地化** | 无（纯数字/结构体） | typeperf 输出中文「处理器时间」等，解析脆弱 |
| **可靠性** | 高（微软官方 API，系统级权威值） | 中-低（依赖 wmic/typeperf 可用性与本地化） |
| **编译依赖** | **+1 crate**：`windows-sys`（见 11.3.2） | 0 新增 |
| **结论** | **推荐** | 仅当团队坚持零依赖且接受慢/脆弱时 |

> **权衡说明**：`windows-sys` 只加**编译期**依赖（raw FFI 声明，无运行时注入、无 DLL 安装），二进制体积影响可忽略（`strip=true` 已启用）；换来的是**CPU 差值法权威采样 + 内存权威值 + <1ms 速度**，是「性能监控」功能的正确地基。零依赖备选的 `wmic` 已进入弃用通道，`typeperf` 需要常驻子进程且中文输出解析易碎——**不推荐作为主方案**。

### 11.3.2 `windows-sys` 依赖声明（Cargo.toml）

```toml
[dependencies]
# 系统性能监控（§11）：GetSystemTimes / GlobalMemoryStatusEx 均为 Win32 原始 FFI。
# FILETIME 在 Win32::Foundation；函数与 MEMORYSTATUSEX 在 Win32::System::SystemInformation。
windows-sys = { version = "0.52", features = ["Win32_Foundation", "Win32_System_SystemInformation"] }
```

> **版本说明**：0.52 与现有依赖（eframe 0.28 / edition 2021）协调且文档/教程最成熟；若 Cargo 解析冲突，可放宽到 `0.59`~`0.61`（feature 名不变）。**工程师 T10 需 `cargo build` 验证 feature 名与 `FILETIME`/`MEMORYSTATUSEX` 模块路径**（`windows_sys::Win32::Foundation::FILETIME`、`windows_sys::Win32::System::SystemInformation::{GetSystemTimes, GlobalMemoryStatusEx, MEMORYSTATUSEX}`）。

### 11.3.3 采样实现要点

**CPU（差值法，根因：不能一次取绝对值）**：
```rust
// GetSystemTimes 返回 3 个 FILETIME（100ns 单位）；kernel 已含 idle。
// total = kernel + user；busy = total - idle；cpu% = (Δbusy/Δtotal)×100。
// 首次采样（initialized=false）→ 只存基准，cpu_pct=0.0；此后每帧用差值。
unsafe {
    let (mut idle, mut kernel, mut user) = (FILETIME::default(), FILETIME::default(), FILETIME::default());
    if GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0 {
        let idle_ns = ((idle.dwHighDateTime as u64) << 32) | idle.dwLowDateTime as u64;
        let kernel_ns = ((kernel.dwHighDateTime as u64) << 32) | kernel.dwLowDateTime as u64;
        let user_ns  = ((user.dwHighDateTime as u64)  << 32) | user.dwLowDateTime as u64;
        let total = kernel_ns + user_ns;
        if self.initialized {
            let dt = total.saturating_sub(self.last_total);
            let db = dt.saturating_sub(idle_ns.saturating_sub(self.last_idle));
            self.cpu_pct = if dt > 0 { (db as f32 / dt as f32) * 100.0 } else { 0.0 };
        }
        self.last_idle = idle_ns; self.last_total = total; self.initialized = true;
    }
}
// ⚠️ cpu_pct 需 clamp 0..=100，防 Δidle>Δt（计时器精度/中断）导致负值。
```

**内存**：
```rust
// GlobalMemoryStatusEx：dwLength 必须置 sizeof；used = total - avail；pct = used/total×100。
// （dwMemoryLoad 也直接给 0~100，可作交叉校验；展示统一用 used/total 保持语义一致。）
unsafe {
    let mut m: MEMORYSTATUSEX = std::mem::zeroed();
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if GlobalMemoryStatusEx(&mut m) != 0 {
        self.mem_total_mb = m.ullTotalPhys / (1024*1024);
        self.mem_used_mb  = (m.ullTotalPhys - m.ullAvailPhys) / (1024*1024);
        // pct = used/total
    }
}
```

**GPU（复用现有 nvidia-smi，补 `gpu_util_pct`/`gpu_name`）**：
- 扩展 `backend.rs::VramInfo` 增加 `gpu_util_pct: f32` 与 `gpu_name: String`（`#[derive(Default)]` 已具备；现有测试用字面量构造需补 `..Default::default()`）。
- `vram_info()` 查询改为 `--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits`，**一次调用**同时拿到名称/显存/利用率（当前已查询 `memory.*,utilization.gpu`，仅需在 query 最前面加 `name` 并把 `utilization.gpu` 解析进新字段）。
- SysPerf 的 GPU 字段由 `vram_info()` 结果派生；`nvidia-smi` 不可用/无 N 卡 → `gpu_name="无显卡"`、`gpu_*_pct=0`、`ok` 仍为 true（不报错，见 R20）。

---

## 11.4 数据流接入（app.rs 与刷新循环）

### 11.4.1 StationApp 字段变更

```rust
// ---- 系统性能监控（§11）----
sys_perf: SysPerf,                       // 最近一次快照（UI 直接读，无需锁）
sys_sampler: SysPerfSampler,             // CPU 差值缓存 + 历史 + GPU 隔次采样器
perf_first_frame: bool,                  // 首帧标记（首帧 cpu_pct=0 的提示规避）
```

> **无需锁/线程**：采样在 UI 线程（`<1ms` CPU/内存 + 隔次 ~50ms nvidia-smi），2s 一次，占用极小；历史点用 `VecDeque` 直接在采样器内维护。避免引入后台线程与 `Arc<Mutex>`，降低复杂度（主理人「采集 <50ms 可放 UI 线程」的授权成立）。

### 11.4.2 刷新循环接入

现有 `update()` 末尾：`ctx.request_repaint_after(Duration::from_secs(3))`（app.rs L437）。改为：

```rust
// 性能采样：每帧更新时先采样（内部按 SAMPLE_INTERVAL_MS 节流 CPU/内存，GPU 隔次）。
self.sys_perf = self.sys_sampler.sample();
self.perf_first_frame = false;
// ...
// 刷新循环：统一 2s（性能采样推荐值，主理人推荐）；服务状态 /props 轻量，2s 可接受。
ctx.request_repaint_after(std::time::Duration::from_millis(sysperf::SAMPLE_INTERVAL_MS));
```

- **采样节流**：`sample()` 用 `std::time::Instant` 判断距上次是否 ≥ `SAMPLE_INTERVAL_MS`；不足则只返回上次缓存（不重采）。`GPU_SAMPLE_EVERY_N=2` → GPU 每 4s 采一次 nvidia-smi，其余帧复用缓存。
- **服务状态刷新**：`refresh()`（/props）仍保留，频率随主循环变为 2s（`/props` 轻量，无感知）。`refresh()` 中 `update_backend()` 现有 `vram_info()` 调用**保留**（显存守卫用），SysPerf 的 GPU 采样与之独立，二者可共存（同一条 nvidia-smi，无冲突）。

### 11.4.3 硬件卡重构（根因2/3 修复）

`ui_dashboard()` 中 L543-575 的「硬件状态」卡片**整体重构**为「系统性能监控」面板：

```
┌ 系统性能监控（自动刷新 · 2s）──────────────────────┐
│ ● NVIDIA GeForce GTX 1660 Ti          GPU 利用率  23% │
│ ┌ CPU ────────────┐ ┌ 内存 ─────────────┐           │
│ │  32%   ▇▇▇▇░░░ │ │  41%  ▇▇▇▇▇▇░░░   │           │
│ │  迷你折线(60点) │ │  迷你折线(60点)     │           │
│ └────────────────┘ └────────────────────┘           │
│ ┌ GPU 利用率 ─────┐ ┌ 显存占用 ──────────┐           │
│ │  23%  ▇▇▇░░░░  │ │  38%  2312/6144MB  │           │
│ └────────────────┘ └────────────────────┘           │
│ （nvidia-smi 不可用时 GPU 行显示「无显卡」而非报错）       │
└──────────────────────────────────────────────────────┘
```

- **四项指标独立**：CPU 使用率%、内存使用率%（含 `used/total` 数字）、GPU 利用率%、显存占用%（含 `used/total` 数字 + 进度条）。
- **进度条归属**：仅**显存占用%**用进度条（根因1）；GPU 利用率用独立数字 + 迷你折线。
- **GPU 名称**保留于卡片头；「自动刷新 · 2s」提示；服务在线/离线徽章逻辑不受影响。
- **迷你折线（sparkline）**：优先用 `PerfPoint` 历史绘制简单折线（`egui::Painter` 画 polyline，60 点）；若 T12 评估成本高，可**先降级为当前值 + 单条进度条**（见 §11.7 待确认 Q1）。零新增绘图依赖（egui 自带 painter）。

---

## 11.5 增量任务列表（T10..T13，在既有 T1..T9 之后）

> 受团队任务粒度规范约束合并为 **4 个任务**，每个含 ≥3 相关文件；严格区分**「修复显示 Bug」**（T12 核心）与**「新增性能监控」**（T10/T11/T12）。

| ID | 任务名 | 类型/执行者 | 依赖 | 产出物 | 验收标准 | 主要风险 |
|---|---|---|---|---|---|---|
| **T10** | 系统性能采样核心（SysPerf 模型 + windows-sys + GPU 复用） | 代码 · 软件自动 | T1（基座）、T3（backend） | `src/sysperf.rs`（新增：`SysPerf`/`PerfPoint`/`SysPerfSampler`/常量）；`src/backend.rs`（`VramInfo` 加 `gpu_util_pct`/`gpu_name`，`vram_info()` query 加 `name`；既有测试补 `..Default::default()`）；`Cargo.toml`（+`windows-sys`，见 11.3.2） | `cargo build --release` 通过；单测：CPU 首次采样=0、差值 clamp 0~100；内存 total≥used、pct=used/total；GPU 无 N 卡 → `gpu_name="无显卡"` 且 `ok=true`；`VramInfo` 解析 `name`/`utilization.gpu` 正确 | `windows-sys` feature/路径写错 → T10 编译期验证；`FILETIME` 需 `Win32_Foundation`；差值 Δidle>Δt → clamp |
| **T11** | 数据流接入（StationApp 字段 + 2s 刷新 + 首帧处理） | 代码 · 软件自动 | T10 | `src/app.rs`（`StationApp` 加 `sys_perf`/`sys_sampler`/`perf_first_frame`；`new()` 初始化；`update()` 采样 + 改 `request_repaint_after(2s)`）；`src/sysperf.rs`（`Instant` 节流、`history` 推点）；`src/settings.rs`（可选：`sysperf_refresh_ms: u64`，`#[serde(default)]`=2000） | UI 启动后 2s 内首帧 CPU 显示 0%（不闪红/不报错）；连续运行 CPU/内存值合理（0~100）；2s 自动刷新；切后台再回前台不 panic | 首帧 cpu=0 展示「采样中…」；`Instant` 节流需处理跨帧；服务状态与性能刷新频率冲突 → 统一 2s |
| **T12** | UI 系统性能监控面板 + GPU 显示修复 | 代码 · 软件自动 | T11 | `src/app.rs`（删除 L543-544「只读一次」；重构 L555-575 硬件卡为「系统性能监控」面板：四项独立 + 迷你折线 + GPU 名称 + 自动刷新提示）；`src/theme.rs`（可选：sparkline 配色/`perf_card` 辅助）；`src/sysperf.rs`（格式化辅助：`fmt_mb`、历史点转 polyline 坐标） | 显存占用% = `used/total`（与进度条一致）；GPU 利用率% = `utilization.gpu`（独立数字，不再混用）；CPU/内存/GPU 四项各自显示；无 N 卡 GPU 行「无显卡」不报错；启用加速后显存数字随推理实时变化（修复根因1） | 布局窄窗口溢出 → 复用 `card_frame` 自适应；进度条颜色阈值（>80% 红）保留；sparkline 无历史时显示「采样中…」 |
| **T13** | 集成联调验收 | 混合 · 软件自动 + 用户验收（主理人/测试） | T12 | `src/main.rs`（可选启动自检打印采样器初始化）；`docs`（本 §11 回填实测）；`config.json`（可选 `sysperf_refresh_ms`）；验收记录 | 真机：启用加速后总览 GPU 利用率 >0、显存占用随推理上升、CPU/内存显示合理；无 N 卡（或停用 nvidia-smi）时 GPU 行「无显卡」；对话/模型/设置页不受影响；2s 刷新流畅无卡顿 | 真机需主理人执行；`nvidia-smi` 路径/权限 → 复用现有兜底；UI 帧率受 sparkline 绘制影响 → 60 点 polyline 极轻 |

**增量依赖图**：

```mermaid
graph LR
    T10["T10 采样核心<br/>sysperf+windows-sys"] --> T11["T11 数据流接入<br/>字段+2s刷新"]
    T11 --> T12["T12 监控面板+显示修复<br/>四项独立指标"]
    T12 --> T13["T13 集成联调验收"]
```

---

## 11.6 新增风险 R20..R26 与规避

| # | 风险 | 规避 |
|---|---|---|
| R20 | **nvidia-smi 不可用（无 N 卡 / 驱动缺失）** | GPU 采样失败 → `gpu_name="无显卡"`、`gpu_*_pct=0`、`ok` 保持 true（CPU/内存正常）；UI 显示「无显卡」而非报错（主理人明确要求） |
| R21 | **GetSystemTimes 首次采样为 0** | `initialized=false` 首次只存基准、`cpu_pct=0.0`；UI 首帧显示「采样中…」而非 0%（规避误判） |
| R22 | **typeperf 中文/本地化输出解析** | 主方案走 `windows-sys`（无本地化）；若走备选，仅 `wmic` 数字字段（loadpercentage 是纯数字），typeperf 不采用 |
| R23 | **性能采集影响 UI 帧率** | CPU/内存 <1ms；GPU nvidia-smi 隔次（`GPU_SAMPLE_EVERY_N=2`→4s 一次）且仅 ~50ms；采样放 UI 线程 + `Instant` 节流；sparkline 60 点 polyline 极轻 |
| R24 | **CPU/内存数值越界（负/超100）** | `cpu_pct`/`mem_pct`/`gpu_mem_pct`/`gpu_util_pct` 全部 `clamp(0.0, 100.0)`；`Δidle>Δt` 时 `saturating_sub` 防负 |
| R25 | **显存 used/total 混用复发** | `gpu_mem_pct = used/total`（字段语义铁律 §11.2）；`gpu_util_pct` 独立；代码注释与单测双向锁定 |
| R26 | **性能监控与显存守卫重复调 nvidia-smi** | SysPerf 的 GPU 采样与 `update_backend()` 的 `vram_info()` 独立共存（同一命令无冲突）；如需进一步优化可让 `vram_info()` 返回含 `gpu_util` 的扩展结构供两处共用 |

---

## 11.7 待确认（默认建议）

| # | 问题 | 建议默认 |
|---|---|---|
| Q1 | 是否要 CPU/内存/GPU **历史曲线**（最近 60 点 sparkline）还是**仅当前值**？ | **先做当前值 + 简单历史迷你折线（60 点）**；若 T12 评估绘制成本高，降级为「当前值 + 单条进度条」（保留 `PerfPoint` 历史结构，后续可加） |
| Q2 | **刷新频率**？ | **2s**（`SAMPLE_INTERVAL_MS=2000`），主理人推荐；GPU 隔次 4s |
| Q3 | 是否向用户暴露刷新间隔配置？ | **默认不暴露**；`config.json` 预留 `sysperf_refresh_ms`（`#[serde(default)]`=2000）供高级用户覆盖 |
| Q4 | 采样放 UI 线程还是后台线程？ | **UI 线程**（`<1ms` CPU/内存 + 隔次 ~50ms GPU，2s 周期占用极小）；若未来发现卡顿再迁后台线程 |
| Q5 | 是否把 GPU 指标并入 `VramInfo`（供显存守卫共用）？ | **是**（`VramInfo` 加 `gpu_util_pct`/`gpu_name`，一次 nvidia-smi 拿全）；`effective_gpu_layers` 签名不变（只读 `total/used/free`） |

---

## 11.8 实测记录（T13 回填 · 工程师 Kou）

> 以下为 T10..T13 实现后的构建/测试/自检实测结果（工程师本地，2026-12），供主理人与测试核验。

### 11.8.1 `windows-sys` 0.52 feature 实测修正（重要，覆盖 §11.3.2 一处假设）

架构文档 §11.3.2 假设 `GetSystemTimes` 位于 `Win32::System::SystemInformation`，**实测（windows-sys 0.52.0 源码）不成立**：

| 符号 | 实际模块路径 | 所需 feature |
|---|---|---|
| `FILETIME` / `BOOL` | `windows_sys::Win32::Foundation` | `Win32_Foundation` |
| `GetSystemTimes` | `windows_sys::Win32::System::Threading` | **`Win32_System_Threading`**（§11.3.2 误记为 SystemInformation） |
| `GlobalMemoryStatusEx` / `MEMORYSTATUSEX` | `windows_sys::Win32::System::SystemInformation` | `Win32_System_SystemInformation` |

因此 `Cargo.toml` 实际声明为三个 feature：`Win32_Foundation`、`Win32_System_SystemInformation`、**`Win32_System_Threading`**（比文档多一个）。已在代码注释与本文档同步说明。

### 11.8.2 构建 / 测试 / 自检实测

| 项 | 结果 |
|---|---|
| `cargo build --release` | ✅ 成功，**零代码警告**（`windows-sys 0.52.0` 编译正常，strip 生效） |
| `cargo test` | ✅ **39/39 通过**（既有 26 项无回归 + 新增 13 项：sysperf 采样/差值/显存语义/polyline/fmt_mb/refresh clamp + backend vram 解析 + settings sysperf_refresh 默认） |
| 启动自检（`llama-station.exe` stderr） | ✅ `后端检测：CUDA 版`、`一键启用：默认 tag=b12977，内置镜像源 5 个`、`性能采样初始化：刷新间隔 2000ms，采样ok=true，cpu=0% 内存=49%（15.7 GB / 31.9 GB）gpu=NVIDIA GeForce GTX 1660 Ti 显存占用=35%` |

> 首帧 CPU=0% 是差值法基准（R21，预期）；内存/GPU 首帧即真实值（`sample_now()` 绕过节流）。

### 11.8.2b F1 修复（配置死字段 → 单一来源）

QA 发现的观察项 F1：`config.sysperf_refresh_ms` 已定义/序列化/打印但未被采样逻辑消费（节流硬编码 2000）。已做**根因修复**：

- `SysPerfSampler::new(refresh_ms)` 接收配置值，`sample()` 节流用 `self.refresh_ms`（替换硬编码常量）；
- 常量改名 `SAMPLE_INTERVAL_MS` → `DEFAULT_REFRESH_MS`（仅默认回退），入参 `clamp(250..60000)` 防忙循环/永不刷新；
- `app.rs`：`StationApp::new()` 传 `cfg.sysperf_refresh_ms`；`update()` 的 `request_repaint_after` 与「自动刷新 · N s」提示均读 `self.sys_sampler.refresh_ms()`（单一来源，无硬编码 2s 漂移）；
- `main.rs` 自检同样用配置值；
- 新增单测 `sampler_new_clamps_refresh_ms`（<250→250、>60000→60000、正常保留、默认回退=2000）。

> 验证：`cargo build --release` 零代码警告；`cargo test` **39/39 通过**；`sysperf_refresh_ms=2000` 时自检打印「刷新间隔 2000ms」确认已消费。

### 11.8.3 风险规避情况（R20..R26）

| 风险 | 状态 | 说明 |
|---|---|---|
| R20 | ✅ 已规避 | GPU 采样失败/无 N 卡 → `gpu_name="无显卡"`、GPU 指标 0、`ok` 保持 true；UI 显示「无显卡」不报错 |
| R21 | ✅ 已规避 | 首次差值只存基准返回 0；UI 未采样时显示「采样中…」（`initialized()` 驱动） |
| R22 | ✅ 已规避 | 主方案走 `windows-sys`（无本地化输出），未用 typeperf/wmic |
| R23 | ✅ 已规避 | CPU/内存 <1ms；GPU 隔次（`GPU_SAMPLE_EVERY_N=2`，含首帧立即查询）；采样在 UI 线程 + `Instant` 节流 |
| R24 | ✅ 已规避 | 全部百分比 `clamp(0,100)`；`Δidle>Δt` 用 `saturating_sub`；单测锁定 |
| R25 | ✅ 已规避 | `gpu_mem_pct = used/total`（显存占用），`gpu_util_pct = utilization.gpu`（GPU 利用率），**独立不复用**；单测 `gpu_mem_pct_is_used_over_total_not_util` + `parse_vram_info_extracts_name_and_util` 双向锁定 |
| R26 | ✅ 已规避 | SysPerf GPU 采样与 `update_backend()` 的 `vram_info()` 独立共存（同一 nvidia-smi 命令，无冲突）；`effective_gpu_layers` 签名不变 |

### 11.8.4 结论

「显存占用与 GPU 利用率**已独立**，且通过 `SysPerf` 每 2s 刷新（GPU 隔次 4s 复用缓存）**随推理实时刷新**」——修复根因1（只读一次）/根因2（语义错位）/根因3（缺指标），且与既有 T1..T9 功能（GPU 引导 / 一键启用 / 显存守卫）无冲突。

---

# §12 对外 API 服务（供其他 AI 智能体接入，v1.3.0 增量）

> **增量前提**：§9 形态乙 / §10 形态甲 / §11 系统性能监控均已实现并测试通过。用户新增诉求：让**其他 AI 智能体（CodeBuddy / Cline / Cursor / Continue 等）接入本机跑着的 llama-server 模型**，走 OpenAI 兼容协议。
>
> 本增量**不做独立反向代理进程、零新增 crate**（仅 `windows-sys` 加 1 个 feature），完全复用 llama-server 原生能力。文档版本：v1.3.0。

---

## 12.1 设计总纲（主理人已定死，勿偏离）

**一句话**：llama-server 原生 OpenAI 兼容（`/v1/chat/completions`）+ 原生 `--api-key` / `LLAMA_API_KEY` 鉴权。软件负责：**管理 token、启动时注入鉴权、展示 base_url + token + 配置指引**。

**为什么不用反向代理**：llama-server 已内置 `/v1` OpenAI 兼容端点与鉴权；再套一层代理只会增加端口/进程/内存/维护成本，且 token 管理、路由转发、鉴权转发都要自己写。复用原生能力 = 更少代码 + 更可靠。

**鉴权注入方式**：`LLAMA_API_KEY` 环境变量优于命令行 `--api-key`——token 不会出现在进程命令行（`tasklist` / `wmic` / 任务管理器看不到），降低泄露面。仅当 `api_enabled && !api_token.is_empty()` 时注入；否则完全保持既有行为（无鉴权，服务可自由访问，但默认仅绑定回环）。

**监听地址**：`--host` 默认 `localhost`（实测 `--help` 输出「localhost by default」），本软件沿用 `127.0.0.1` 为默认（仅本机可访问）；用户可开启「允许局域网访问」切到 `0.0.0.0`（需防火墙放行端口，风险见 R29）。

---

## 12.2 关键实测（本机已验证）

```text
# llama-server.exe --help（相关片段）
--host HOST        IP addresses to listen on, comma-separated, or UNIX socket paths
                   (env: LLAMA_ARG_HOST)
                   localhost by default
--api-key KEY      API key to use for authentication, multiple keys can be provided as a
                   (env: LLAMA_API_KEY)   ← env 注入路径确认存在
--api-key-file FNAME  path to file containing API keys, one per line
```

结论：`--host` 默认 localhost；`LLAMA_API_KEY` 环境变量被识别。**env 注入路径成立**。

---

## 12.3 任务分解（T14..T17）

### T14 数据模型（src/settings.rs）

`Config` 新增 3 字段，全部 `#[serde(default)]` 兼容旧 config（旧 config.json 无这些字段时自动补默认，不报错）：

```rust
/// 对外 API 服务：是否启用鉴权（默认 false = 不注入，保持既有行为）。
#[serde(default = "default_api_enabled")]
pub api_enabled: bool,
/// 对外 API 服务：鉴权 token（OpenAI 兼容 /v1/chat/completions 的 apiKey）。
#[serde(default)]
pub api_token: String,
/// 对外 API 服务：监听地址（默认 "127.0.0.1"；"0.0.0.0" = 允许局域网）。
#[serde(default = "default_api_bind_host")]
pub api_bind_host: String,
```

- 默认函数：`default_api_enabled() -> false`、`default_api_bind_host() -> "127.0.0.1"`。
- `impl Default for Config` 补齐这 3 字段。
- 单测：`qa_config_api_defaults_on_old`（旧 config 加载自动补默认）、`qa_config_api_custom_roundtrip`（自定义值无损往返）。

### T15 token 生成（src/token.rs，新增）

`main.rs` 加 `mod token;`：

```rust
pub fn hex_encode(bytes: &[u8]) -> String          // 每字节 2 个小写 hex，纯函数可单测
pub fn generate_token() -> String                   // BCryptGenRandom 16 字节 → hex_encode → 32 字符
```

- 首选：`windows-sys::Win32::Security::Cryptography::BCryptGenRandom`（Cargo.toml `windows-sys` features 追加 `Win32_Security_Cryptography`），`hAlgorithm = null_mut()`、`dwFlags = BCRYPT_USE_SYSTEM_PREFERRED_RNG`（0x2）。
- 回退（记录降级原因）：`SystemTime::now()` 纳秒异或进程/栈地址随机化种子 + xorshift 生成 16 字节。非密码学安全，仅兜底保证 UI 流程不中断。
- 单测：`hex_encode` 已知输入输出（`[0xAB,0x01]→"ab01"`）、`generate_token` 长度 32 且全 `[0-9a-f]`、两次调用大概率不同。

### T16 后端注入（src/backend.rs start()）

- `"--host", "127.0.0.1"` → `"--host", cfg.api_bind_host.as_str()`（不改变 `effective_gpu_layers` / `resolve_ngl` 签名与 T1..T9 行为）。
- `Command` 链改为可变量：`let mut cmd = Command::new(&cfg.server_exe); cmd.current_dir(exe_dir).args([...]); if cfg.api_enabled && !cfg.api_token.is_empty() { cmd.env("LLAMA_API_KEY", &cfg.api_token); }` 再 `.stdout(...).stderr(...).spawn()`。
- 说明：env 注入优于命令行 `--api-key`（token 不暴露在进程命令行，`tasklist` 不可见）。

### T17 UI（src/app.rs ui_settings）

在「GPU 加速引导」区块之后新增「对外 API 服务」区块（`ui_api_section` 方法）：

- `section_title "对外 API 服务"` + 副标题「给其他 AI 智能体接入本机模型（OpenAI 兼容）」。
- 开关「启用 API 鉴权」↔ `cfg.api_enabled`（立即保存）。
- token 行：掩码 `********` / 明文切换按钮；「生成新 token」→ `token::generate_token()` 写入 cfg + 保存 + 提示；「复制」→ `ui.ctx().copy_text(s)`（egui 0.28 实测可用）。
- base_url 行：显示 `http://{api_bind_host}:{port}/v1` + 「复制」。
- 开关「允许局域网访问」↔ `api_bind_host = "0.0.0.0"/"127.0.0.1"`（保存生效）。
- 配置指引：CodeBuddy / Cline / Cursor / Continue 等选「OpenAI-compatible」，填 base_url + apiKey = 上面的 token。
- 提示：「重启服务后生效」「token 仅保存于本机 config.json，请勿泄露」。

---

## 12.4 风险与规避（R27..R30）

| 风险 | 状态 | 说明 |
|---|---|---|
| R27 | ✅ 已规避 | token 泄露：仅存本机 config.json（非进程命令行，env 注入）；UI 掩码显示；提示「请勿泄露」 |
| R28 | ✅ 已规避 | 旧 config 兼容：3 字段全 `#[serde(default)]`，旧 config.json 加载自动补默认，无损 |
| R29 | ✅ 已规避 | `--host 0.0.0.0` 暴露面：默认仍 `127.0.0.1` 仅本机；「允许局域网访问」需显式开启 + 提示防火墙放行；未启用鉴权时不开启局域网 |
| R30 | ✅ 已规避 | `LLAMA_API_KEY` env 是否被接受：实测 `--help` 显示 `(env: LLAMA_API_KEY)`；若某版本忽略 env 仍有 `--api-key` 命令行兜底（未启用，因 token 暴露面大，仅注释记录） |

> **说明**：R30 的 env 注入若在特定 llama.cpp 版本不被接受，则服务无鉴权。当前实测版本（`llama-server --help` 明确列出 `(env: LLAMA_API_KEY)`）确认支持；且默认 `api_enabled=false`，不会静默改变既有行为。

---

## 12.5 结论

「对外 API 服务」已实现：软件管理 token（BCryptGenRandom 生成）、启动时经 `LLAMA_API_KEY` env 注入鉴权、UI 展示 base_url + token + 接入指引；默认关闭、默认绑定回环，不破坏 T1..T11 既有行为。验证：`cargo build --release` 零代码警告；`cargo test` 既有 39 项无回归 + 新增单测全部通过。

> **v1.3.1 增量（对外服务独立菜单 + 按钮不截断修复）**
>
> 用户反馈：设置页「对外 API 服务」区块右侧「显示 / 生成新 token / 复制」按钮被截断超出可视区。根因是 token/base_url 行值区用 `available_width() - 236/100px` 预留按钮宽度，而按钮实际宽度（`ghost_button` 最小 106px × 3 ≈ 320px）超过预留值，导致按钮被挤出容器右缘。v1.3.1 将对外 API 服务从设置页迁出为**独立菜单「对外服务」（`Tab::ApiService`）**，并把 token / base_url 行改为**两行式**：
>
> - 第一行：标签 + 值区（弹性，`ui.available_width()` 动态计算、下限降到 `.max(80.0)`，长值用 `egui::ScrollArea::horizontal` 包裹可横向滚动，不挤爆布局）；
> - 第二行：按钮组右对齐（`egui::Layout::right_to_left`），「显示/隐藏、生成新 token、复制」与「复制」在任何窗口宽度下都完整可见、不再截断。
>
> 改动范围：`src/app.rs`（`Tab` 枚举加 `ApiService`、侧边栏菜单 `;4`→`;5`、dispatch 加分支、`ui_api_section`→`ui_api_service` 独立页、设置页移除旧区块）、`Cargo.toml`（1.3.0→1.3.1）。未改动 backend.rs / token.rs / settings.rs 逻辑与测试。验证：`cargo build --release` 零代码警告；`cargo test` 既有 44 项全部通过、无回归。

> **v1.3.2 增量（状态误判离线根治 + 对外服务/UI 修复）**
>
> 实测依据：`/health` **不校验 token**（无 key 也 200，模型加载中 503）；`/props` 与 `/v1/*` **需要 token**（无 key → 401）；`/`（网页 UI）不校验 token；`/v1/models` 的 model id 为完整路径（如 `D:/llama.cpp-master/models/Qwen3.5-0.8B-Q4_0.gguf`），`/props.model_path` 同值。
>
> - **P1（根治状态误判离线）**：根因是旧 `status()` 用 `/props` 判活，启用鉴权后 401 被当成「未连接」。现改为：新增 `ServiceManager::health(port)`（GET `/health`，免 token，503→false）；`props(port, api_key)` 在 `api_key=Some` 时带 `Authorization: Bearer <token>`；`status(port, api_key)` **先 `/health` 判在线**，在线后再用 `/props` 补 model/ctx/slots，**props 失败（None）仍 online=true**（details 用 0/空，error 仅提示「/props 不可读」）。`start()` 就绪等待由 `props().is_some()` 改为 `health(port)`。`app.rs` 新增 `api_token_opt()`（仅 `api_enabled && token 非空` 时返回）并作为 `status()` 第二参数传入。
> - **P2（model 提示）**：对外服务页新增「当前模型」行，显示 `status.model` 完整路径（为空显示「（先启动模型后再看）」），并说明「多数客户端 model 填此完整 id；若客户端只接受短名，可填文件名（如 `Qwen3.5-0.8B-Q4_0.gguf`）；某些客户端 model 可任意填」。
> - **P3（网页免 token 说明）**：对外服务页补一行「浏览器打开 `http://{api_bind_host}:{port}` 即可用网页对话，无需 token；token 仅用于 API/agent 对接」。
> - **P4（KPI 四卡不对齐）**：`theme::kpi_card` 改为固定几何 —— 卡片 124px、内容区 `set_min_height(92)`；大数值区用 `allocate_ui_with_layout(Vec2::new(inner, 40.0), left_to_right(Align::Center))` 垂直居中（「未运行 / — / 0」基线一致）；说明行固定 20px 单行 + `Label::truncate()`，四卡标题/数值/说明三行严格对齐且高度统一。
> - **P5（侧栏底部卡片被裁切）**：不再用 `available_height() - 108` 估算预留，改为 `ui.with_layout(Layout::bottom_up(Align::Min), ...)` 把「服务在线/离线」卡片钉在侧栏底部（高度由内容真实决定），卡片内 `set_min_width(available_width())` 撑满，刷新按钮 `min_size` 收窄到 136 以适配 176px 内容宽。
> - **P6（对外服务按钮松散）**：Token / Base URL / 当前模型三行均改为**单行紧凑**：左固定宽 96px 标签 + `right_to_left` 布局（按钮组先占位、剩余宽度给横向 `ScrollArea` 值区），值与按钮永不越界。
>
> 改动范围：`src/backend.rs`（health/props/status/start）、`src/app.rs`（api_token_opt、status 调用点、ui_api_service、侧栏底部卡片）、`src/theme.rs`（kpi_card）、`Cargo.toml`（1.3.1→1.3.2）。验证：`cargo build --release` 零代码警告；`cargo test` 既有 44 项全部通过、无回归。

---

# §13 上下文可行性计算 + agent 接入自检与错误翻译（v1.4.0 增量 / T18–T21）

> **增量前提**：§9 形态乙 / §10 形态甲 / §11 性能监控 / §12 对外 API 均已完成并测试通过。
> 用户新增故障：把本机 llama-server 当 OpenAI 端点接给 AI agent，agent 首轮请求 53498 tokens，
> 服务端返回 `400 request (53498 tokens) exceeds the available context size (8192 tokens), try increasing it`。
> 用户**完全不知道该把上下文调多大、调了显存够不够**。本增量解决这两件事：**算得出来** + **看得懂报错**。
> 零新增 crate（仅用既有 serde / serde_json / ureq / windows-sys）。文档版本：v1.4.0。

---

## 13.1 真机实测铁的事实（GTX 1660 Ti 6GB，作为实现依据，勿推翻）

### 13.1.1 `--context-shift` 对「超长提示」无效

```text
-c 4096 --context-shift + 4812 token 请求 → 仍 400
body: {"error":{"type":"exceed_context_size_error","n_prompt_tokens":4812,"n_ctx":4096,...}}
```

结论：context-shift 只对「生成过程中的滑动窗口」有意义，**提示本身超过 n_ctx 时服务端直接拒绝**，
不会自动截断。→ **唯一出路是调大 n_ctx**，软件的职责是告诉用户「调到多少」。

### 13.1.2 KV 缓存实测（F16，每 token）

| 模型 | block_count | head_count_kv | k_len / v_len | 每 token KB | 8K | 32K | 64K | 96K | 128K |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B-Q4_0 | 24 | 2 | 256 / 256 | **48 KB** | 384 MB | 1.5 GB | 3.0 GB | 4.5 GB | 6.0 GB |
| Qwen3.5-4B-...-Q8_0 | 32 | 4 | 256 / 256 | **128 KB** | 1.0 GB | 4.0 GB | 8.0 GB | 12.0 GB | — |
| Qwen4-35B-A3B-Uncensored-AD-IQ3_S | 41 | 2 | 256 / 256 | **82 KB** | 656 MB | 2.6 GB | 5.1 GB | 7.7 GB | — |

三个模型 `context_length` 元数据分别为 262144 / 262144 / 1048576。

**档位候选集合（v1.4.0 规格补充）**：`4096 / 8192 / 16384 / 32768 / 49152 / 65536 / 98304 / 131072 / 262144`
—— **不止 2 的幂**。原因：0.8B 在 6GB 卡上 64K=3.0 GB、96K=4.5 GB、128K=6.0 GB，
**96K（98304）常是「既放得下又留余量」的最优档**：agent 的 5.3 万 token 首轮请求用它才有后续
多轮对话余量，而 128K 往往刚好爆显存。UI 档位表同步展示 8K/16K/32K/48K/64K/96K/128K。

### 13.1.3 各档可行性实测

- **0.8B + `-c 65536` + F16 KV：可用。** 启动正常，总显存 2463 MB；发 41612 token 请求 → **HTTP 200**，
  prompt eval 597 tok/s（约 70s 出首字），生成 **95.5 tok/s**。→ 这是「agent 可用」的基准配置。
- **0.8B 更优档 = 96K（98304）：** 64K 虽能跑，但 agent 首轮 5.3 万 tokens 后几乎无多轮余量；
  96K 的 KV 仅 4.5 GB，在 6GB 卡上「放得下且有对话余量」，故软件推荐档位包含 96K（见 13.1.2 档位说明）。
- **0.8B + `-c 131072` + `-ctk q8_0 -ctv q8_0 -fa on`：不要默认开。** 显存只需 3225 MB 也能跑，
  但生成速度从 95.5 tok/s **暴跌到 1.6 tok/s（慢 60 倍）**。→ **KV 量化严禁默认开启**（R35）。
- **4B + `-c 32768 -ngl 999`：显存超配。** 服务能起（5900 MB），但日志出现
  `common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 999, abort`
  —— 说明显存已超配，实际推理易 OOM / 极慢。4B 在 6GB 上现实上限约 16K（且已无余量）。
- **`/props` 返回**：`model_path`（完整路径）、`default_generation_settings.n_ctx`、`total_slots`、`build_info`；
  `/health` 免 token，`/props` 与 `/v1/*` 需 token（§12 已落地）。

---

## 13.2 KV 缓存公式（唯一定义，勿再引入系数）

```text
每 token KV 字节数 = block_count × head_count_kv × (key_length + value_length) × 2
```

末尾 `× 2` 是 **F16 元素字节数**；K/V 两份已由 `key_length + value_length` 表达，
**不可再额外乘 2**（早期讨论稿里出现过 `2 ×` 前置系数，会让结果翻倍，与实测 48/128/82 KB 不符，已废弃）。

量纲自检：0.8B → 24×2×512×2 = 49152 B = 48 KB ✓；4B → 32×4×512×2 = 131072 B = 128 KB ✓；
35B → 41×2×512×2 = 83968 B = 82 KB ✓。

`head_dim` 兜底顺序（应对 GGUF 变体，见 R31）：
`attention.key_length` → `rope.dimension_count` → `embedding_length / attention.head_count` → 256（保守高估）。

---

## 13.3 任务分解（T18–T21）

### T18 `src/model_meta.rs`（新增，零依赖 GGUF 头解析）

只读 GGUF **头部**（`File::read_exact` + `seek` 跳过 tensor 数据与不关注的 KV），不加载权重：

- magic `GGUF`（4B）、version u32（**仅支持 v2/v3**；v1 的计数/长度是 u32，与 v2/v3 的 u64 布局不兼容，
  v1.4.1 起明确拒绝并提示「GGUF v1 太旧，请用 v2/v3」，见 §13.4.1）、tensor_count u64、kv_count u64；
- 逐条 KV：`u64 len` + UTF-8 key、type u32、value 按 type 0..12 解析（uint8/int8/uint16/int16/
  uint32/int32/float32/bool/string/array/uint64/int64/float64；array 逐元素或整段跳过）；
- **只对白名单 key 解析值**（`general.architecture`、`*.block_count`、`*.attention.head_count_kv`、
  `*.attention.head_count`、`*.attention.key_length`、`*.attention.value_length`、`*.context_length`、
  `*.embedding_length`、`*.rope.dimension_count`），其余（含几万条的 `tokenizer.ggml.tokens`）
  **完整跳过且不分配内存** → 30 GB 模型也是毫秒级；
- 结构体与 API：

```rust
pub struct ModelMeta { pub arch: String, pub n_layer: u32, pub n_head_kv: u32,
                       pub k_len: u32, pub v_len: u32, pub n_ctx_train: u32, pub size_bytes: u64 }
pub fn read_gguf_meta(path: &Path) -> Result<ModelMeta, String>;
pub fn kv_bytes_per_token(m: &ModelMeta) -> u64;   // 13.2 公式
pub fn kv_mb(m: &ModelMeta, n_ctx: u32) -> u64;     // 向上取整 MB
pub fn model_mb(m: &ModelMeta) -> u64;
pub fn max_feasible_ctx(m: &ModelMeta, avail_vram_mb: u64, reserve_mb: u64) -> u32;
// 辅助：CTX_TIERS[4096/8192/16384/32768/49152/65536/98304/131072/262144]
//      CTX_DISPLAY_TIERS[8K/16K/32K/48K/64K/96K/128K] / fmt_kv_per_token / fmt_mb_gb
```

`max_feasible_ctx` 从 `CTX_TIERS` **升序遍历**、取最后一个「KV ≤ 预算」的档位，
因此 96K / 48K 这类非 2 的幂档会被自然选中（0.8B + 6GB 卡 → 96K；预算更紧 → 48K / 32K）。

健壮性：文件不存在 / magic 错 / 版本不支持 / 字段缺失 / 截断 / 畸形计数 → 一律 `Err`，**绝不 panic**。

### T19「模型与服务」页 · 上下文可行性面板

- 顶部一行：`模型 537 MB · 架构 qwen35 · KV 每 token 48 KB · 训练上下文 262144 · 可用显存 X（已预留 512 MB）`；
- 档位表（**8K/16K/32K/48K/64K/96K/128K**，`egui::Grid`）：`档位 | 需 KV 显存 | 合计（模型+KV） | 状态`；
  状态绿色徽章「可用」/ 红色「超出显存」，判定统一走 `backend::vram_fit_check`；
- 「应用推荐（98304）」按钮 → `max_feasible_ctx` 取最大可行档位写入 `cfg.n_ctx` + `save()` +
  提示「已把上下文设为 N，重启服务后生效」；
- 当前 `cfg.n_ctx` 已超限时红色提示「当前上下文 N + 模型超出显存……可能 OOM 或极慢」；
- 结论小字：`agent 接入建议 ≥ 65536`（`cfg.n_ctx < 32768` 时用警示色）。

**性能约束**：面板每帧绘制，可用显存取 `self.sys_perf`（2s 采样快照，`total - used`），
**绝不**在绘制路径调 `nvidia-smi`（子进程 50~100ms 会卡 UI）。

### T20「对外服务」页 · 连接自检 + 错误翻译

- 「⚡ 测试连接」→ 后台线程 POST `http://{host}:{port}/v1/chat/completions`，
  body `{"model":"x","messages":[{"role":"user","content":"ping"}],"max_tokens":1,"stream":false}`，
  `api_enabled && token 非空` 时加 `Authorization: Bearer`，超时 20s（提示词预填可能数十秒），
  host 为 `0.0.0.0` 时请求走 `127.0.0.1`；
- 结果翻译（`StationApp::classify_conn_error`）：

| 情形 | 展示 |
|---|---|
| 2xx | ✓ 连接正常，服务已响应（附 HTTP 码 + body 摘要） |
| 401 / 403 | ✗ token 不匹配：请确认 agent 里填的 apiKey 与上方 token 一致 |
| 400 且含 `exceed_context_size_error` / `exceeds the available context size` | ✗ 上下文不足：请求 N tokens > 当前 n_ctx M。请把上下文调到 ≥ 2N（当前模型每 token KV 需 xx KB，2N tokens 合计需 X.X GB）。n_ctx 是硬上限，服务端不会自动截断 + 「一键调到推荐值（N）」 |
| 连接失败 / 超时 | ✗ 服务未启动或无响应：请先启动模型 |
| 其他 | ✗ 连接异常：HTTP 码 + body 前 200 字符 |

- 数字来源优先级：JSON `error.n_prompt_tokens` / `error.n_ctx` → 文本兜底
  `num_after(body, "request (")` / `num_after(body, "available context size (")`；
- 文案补充：`Agent 客户端（CodeBuddy / Cline / Cursor 等）首轮请求通常 3–6 万 tokens；当前 n_ctx = M，不够时服务端会直接 400`。

**ureq 版本注意**：`err.into_response()` 是 ureq **3.x** API；本项目为 ureq **2.12**，
必须 `match` `ureq::Error::Status(code, resp)` 后 `resp.into_string()` 取 body，
`ureq::Error::Transport(_)` 视为「服务未启动/无响应」。

### T21 启动预算纳入 KV（轻量，不破坏既有）

- **不改** `effective_gpu_layers` / `resolve_ngl` 的签名与逻辑（避免回归）；
- 新增 `backend::vram_fit_check(model_mb, kv_mb, avail_mb, reserve_mb) -> bool`
  （`model_mb + kv_mb <= avail - reserve`，全 `saturating_*`，下溢饱和）；
- `start()` 在 spawn 前若可读到元数据且估算超限，`eprintln!` 打印一条 **warn 日志，不阻断启动**。

---

## 13.4 风险与规避（R31–R35）

| 风险 | 状态 | 说明与规避 |
|---|---|---|
| R31 | ✅ 已规避 | **GGUF 变体解析健壮性**：不同版本/量化/架构的 KV 布局差异（v1 的 u32 计数、逐层 `head_count_kv` 数组、缺 `key_length`）。对策：v1.4.1 起**只接受 v2/v3**（v1 布局不兼容，明确 `Err` 而非解析错位）；数组取最大元素；`head_dim` 四级兜底；白名单外 KV 一律 `seek_relative` 跳过不分配；畸形计数/长度上限（key ≤ 64 KB、KV ≤ 1e6、数组 ≤ 1e6）→ `Err`。**未知字段绝不导致错位**（截断/空文件/坏 magic/坏版本均有单测） |
| R32 | ✅ 已规避 | **大档位显存抖动**：128K 等大档 `kv_mb` 计算基于快照，实际启动时系统/浏览器可能占走显存。对策：判定统一预留 `cfg.vram_reserve_mb`（默认 512 MB）；面板逐档显示「合计 vs 可用」；推荐值取「最大可行档」而非训练上限；启动前 warn 提示 |
| R33 | ✅ 已规避 | **自检请求耗时**：提示词预填在长上下文档位下可能数十秒（实测 41K tokens 约 70s）。对策：请求放后台线程 + UI `spinner` + 「提示词预填可能耗时数十秒」文案；超时 20s 即返回可读错误；结果经 `WorkerResult::ConnTested` 回传，不阻塞渲染 |
| R34 | ✅ 已规避 | **4B 用户期望落差**：用户以为「4B 小模型 + 64K 没问题」，实测 6GB 上 32K 已触发 `common_fit_params` 失败。对策：面板对 4B 直接显示「超出显存」并给出可承载档位；`agent 接入建议 ≥ 65536` 用警示色而非硬性承诺；不修改 `resolve_ngl` 既有降级逻辑（只加体检） |
| R35 | ✅ 已规避 | **KV 量化禁用决策**：`-ctk q8_0 -ctv q8_0 -fa on` 实测让生成速度从 95.5 → 1.6 tok/s（慢 60 倍）。对策：**不提供自动开启**，不加任何 `-ctk/-ctv` 参数；面板只展示 F16 数值，宁可提示「换小模型」也不偷偷量化 |

---

### 13.4.1 v1.4.1 修复记录（QA 独立验收后回填 · P2-1 / P3-1 / P3-2 / P3-3）

QA 验收结论：功能全过，但 3 项必修 + 1 行文案。以下为逐项修复与实测。

#### P2-1（必修）GGUF 解析 1.1~1.9s 且在 UI 绘制路径 → 切模型卡一帧

**根因**（与文件大小无关，只与词表元素数正相关）：字符串数组 70 万+ 条，旧实现每条
`read_u64` 都 `vec![0u8; 8]` **堆分配**，`skip()` 又用裸 `File::seek` → **每条一次系统调用**；
`ensure_meta()` 在 `ui_ctx_feasibility` / `ui_conn_check` 开头被调，处于 `update()` 绘制路径。

**修复（零新 crate）**：
1. `File` → `BufReader<File>`（`BUF_CAPACITY = 64 KB`）；所有定长读改**栈上数组**
   `let mut b = [0u8; 8]; read_exact(&mut b)`，热路径零分配；
2. `skip()` 改 `BufReader::seek_relative(n)`（缓冲内命中即只移游标、零 syscall、不丢缓冲）；
3. 无需引入后台线程（实测远低于 100ms 目标）。

**实测耗时（`cargo test --release`，同一 bench：`LLAMA_STATION_BENCH_GGUF` 逐文件计时）**：

| 文件 | 修前 | 修后 | 提速 |
|---|---|---|---|
| Qwen3.5-0.8B-Q4_0.gguf | 1163.6 ms | **6.2 ms** | ~188× |
| Qwen3.5-4B-...-Q8_0.gguf | 1184.2 ms | **8.3 ms** | ~143× |
| Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf | 1174.2 ms | **7.3 ms** | ~161× |
| ggml-vocab-llama-bpe.gguf（7.5 MB 词表） | 955.6 ms | **5.0 ms** | ~191× |
| ggml-vocab-gemma-4.gguf（15 MB 词表，压力项） | 1917.2 ms | **8.9 ms** | ~215× |

（QA 用 `rustc -O` bench 测得 1337~1476 ms；本表为同机 `cargo test --release` 量级可比。
修后为单次冷解析，含 open/metadata；已远优于 python 160ms 与 100ms 目标。）

#### P3-1（必修）一键推荐会给会 OOM 的值

旧 `recommend_ctx`：`max_feasible_ctx` 返回 0 后仍走 `2×need` 档位查找，`find` 只校验
`<= n_ctx_train` **不校验显存** —— 35B(29 GB)+6GB 卡 + pt=53498 → `need=106996` → 返回 **131072**，
与同一面板刚标红的「128K 超出显存」自相矛盾，点下去必 OOM。

**修复**：逻辑抽成纯函数 `recommend_ctx_pure(meta, avail_mb, reserve_mb, need_tokens)`，
**有显存信息时直接返回 `max_feasible_ctx`**（其 0 值原样上抛），仅「无显存信息」才退化为
`≥2N` 启发式；调用方走既有「无法给出安全推荐值…请手动调大」分支。
单测锁死：`recommend_ctx_returns_zero_when_no_tier_fits`（35B + avail=5000 + reserve=512 + pt=53498 ⇒ **0**）、
`recommend_ctx_uses_max_feasible_when_fits`（0.8B + 6000 ⇒ 98304；3400 ⇒ 49152；2600 ⇒ 32768）、
`recommend_ctx_falls_back_only_without_vram_info`。

#### P3-2（必修）声称支持 GGUF v1 但 v1 必失败

v1 的计数/字符串/数组长度字段是 **u32**，本模块统一按 u64 解析 → v1 文件必然 `Err`。
**修复**：版本下限改 `2..=3`，文案「不支持的 GGUF 版本：N（GGUF v1 太旧，请用 v2/v3）」；
单测 `read_gguf_meta_rejects_gguf_v1`（构造真实 v1 头部，断言 Err 且文案含 v1/v2）。

#### P3-3（必修）文案「最小档位（4K）」与表格不符

`CTX_DISPLAY_TIERS` 首个是 8192，表里没有 4K 行 → 文案改「最小档位（**8K**）」，不加 4K 展示档
（避免表格变长）。

#### 附带
`backend.rs` 被压在同一行的两句（`unwrap_or_else(...)` 与 `File::create`）已分行（rustfmt 风格）。

#### 本轮不做
P3-4：`effective_gpu_layers` 仍用旧经验式 KV 估算（与精确值差约 40%）—— 按既定约束不改
`resolve_ngl`/`effective_gpu_layers`，列为后续项，见 §13.6。

#### v1.4.2（QA 复验后·一行条件）
**推荐值小于本次请求 tokens 时不提供「一键调到推荐值」按钮**。原条件仅 `rec > 0`，
在「显存只够小档位」时会渲染按钮，用户点了重启后**必然再撞同一个 400**，且与同卡片
「请把上下文调到 ≥ 2N」自相矛盾（QA 实跑：`0.8B + avail=1400 + reserve=512 + pt=53498` → rec=4096；
`4B-Q8 + avail=6000` → rec<pt）。现抽成纯函数
`ctx_fix_button_visible(rec, prompt_tokens)`：仅当 `rec > 0 && rec >= prompt_tokens` 才渲染；
否则渲染「显存最多只支持 {rec} 档，承载不了本次 {pt} tokens 请求：请换更小量化的模型，或减少请求上下文」。
`prompt_tokens == 0`（服务端未给出 token 数）保持旧行为（渲染），不误伤。
单测 `ctx_fix_button_visibility_rules` 覆盖 6 种输入（含 rec≥pt 合格项与 35B 的 rec=0）。

---

## 13.5 验证与实测回填

```text
cargo build --release   → Finished（0 代码警告）
cargo test              → 76 passed / 0 failed（v1.4.0 的 44 既有 + 32 新增，含 v1.4.1 的 5 项 + v1.4.2 的 1 项锁死用例）
```

真实模型解析（`LLAMA_STATION_MODELS_DIR` 环境变量开启的可选 smoke 测试）：

```text
Qwen3.5-0.8B-Q4_0.gguf             架构=qwen35  层数=24 KV头=2 训练上下文=262144 体积=537 MB
  每 token KV=48 KB · 8K=384 MB · 64K=3.0 GB · 96K=4.5 GB · 6GB卡(5000可用)最大可行档位=65536
Qwen3.5-4B-...-Q8_0.gguf           架构=qwen35  层数=32 KV头=4 训练上下文=262144 体积=4.2 GB
  每 token KV=128 KB · 8K=1.0 GB · 64K=8.0 GB · 96K=12.0 GB · 6GB卡最大可行档位=0（权重已超预算）
Qwen4-35B-A3B-Uncensored-AD-IQ3_S  架构=qwen4exp 层数=41 KV头=2 训练上下文=1048576 体积=29.0 GB
  每 token KV=82 KB · 8K=656 MB · 64K=5.1 GB · 96K=7.7 GB · 6GB卡最大可行档位=0
```

（同一份实现按 6000 MB 可用算，0.8B 的最大可行档位 = **98304**；按真机 free 5000 算 = 65536。
差异来自「可用显存取实时快照」，逻辑一致。）

→ 与 §13.1.2 真机实测（48 / 128 / 82 KB）**逐项吻合**，公式与解析实现均被真机数据验证。

> **结论**：v1.4.0 让用户在「模型与服务」页直接看到「每个档位要多少显存、能不能用」，
> 一键把 n_ctx 调到显存能承载的最大档；在「对外服务」页用一次真实请求把
> `exceed_context_size_error` 翻译成「调到 ≥ 2N」并给一键按钮。
> **KV 量化保持关闭**（慢 60 倍），**不改**既有显存降级逻辑，其余 §1–§12 行为零回归。

---

## 13.6 后续项 / 已知局限（v1.4.1 状态）

1. **`effective_gpu_layers` 的 KV 估算仍是旧经验式**（0.02~0.07 MB/token；0.8B+64K 约估 1.3 GB，
   真实 3.0 GB）→ 侧栏「GPU 卸载 N 层」可能偏乐观。按既定约束**不动** `resolve_ngl`（避免回归），
   精确值只在「上下文可行性」面板给出。若要根治需把 KV 估算接入 `model_meta`（会动既有降级逻辑）。
2. **面板按「模型全量卸载 + F16 KV」估算**：4B 这类权重超预算的模型实际混合卸载，KV 也只有部分
   在显存；面板已改为提示「从 8K/16K 实测 + 上大上下文请换 Q4」，并注明前提。
3. **可用显存取自 2s 性能快照**（`sys_perf.gpu_mem_total - used`）：大档位启动瞬间若被系统/浏览器
   抢占，实际可能比估算紧 —— 靠 `vram_reserve_mb`（默认 512）兜底 + `start()` 启动前 warn。
4. **GUI 渲染未做自动化验证**（无 GUI 测试夹具）：面板与自检区块只做编译期 + 纯函数级验证，
   widget 用法与既有页面一致，需人工点检「模型与服务」「对外服务」两页。
5. **分片模型**：副分片（如 `...-00002-of-00002.gguf`）可能因缺 `general.architecture` 或不完整
   写入而解析失败 → 仅降级为「无法读取模型元数据」，不 panic，不影响主分片。

---

# §14 UI 重设计（v1.5.0，设计系统 v2「Console」）

> 用户诉求原话：**「重新设计UI，现在的页面杂乱无章，歪七扭八。是重新设计，不是修改。」**
> 因此本节不是「调整参数」，而是从零建立一套设计系统与组件库，用它重写全部 5 个页面。

## 14.1 旧版四个病灶（重设计要消灭的东西）

| 病灶 | 具体表现 | 根因 |
|---|---|---|
| 无栅格 | 有的块占满宽、有的占一半，右侧留大片空白；KPI 卡宽窄不一 | 每个区块各自算宽度，没有统一的容器约束 |
| 卡中卡 | 卡片里再套卡片（性能指标 2×2、对外服务嵌套面板），出现双重边框与视觉重影 | 用 `Frame` 嵌套表达层次 |
| 控件高度不一 | 输入框 28/30/36、按钮 30/36/38 混用，同一行参差 | 没有控件高度 token，随手写死数字 |
| 文字粘连 | 标签与数值贴在一起（`服务地址http://...`），列不对齐 | 标签列宽靠「内容自然宽度」推进，不是定宽 |

## 14.2 设计 token（`src/theme.rs` 顶部，唯一真源）

```rust
// 间距：只允许 4 的倍数，禁止随手写 7.0 / 13.0
S1=4  S2=8  S3=12  S4=16  S5=20  S6=24  S7=32  S8=40

// 尺寸
H_CTRL=36（输入框/普通按钮）  H_BTN_LG=38（主按钮）
R_CARD=12（卡片圆角）          R_CTRL=8（控件圆角）
CONTENT_MAX=1200（内容最大宽度，超宽屏居中）  NAV_W=208（侧栏）
LABEL_W=132（设置行标签列）    KV_LABEL_W=96（键值行标签列）
```

色板（暗色、低对比描边，结构靠「留白 + 底色差」而非亮边框）：
`bg #0A0D12 / sidebar #0E1118 / surface #141922 / surface_hi #1B2129 /
surface_sunken #0C1016 / border #222A35 / text #E8ECF3 / text_dim #9DA7B7 /
text_mute #6C7788 / accent #8B7DF6 / accent_btn #6254E0`

## 14.3 组件库（`theme.rs`，页面只准用这些）

| 组件 | 作用 | 硬性约束 |
|---|---|---|
| `content(ui, f)` | 页面容器：约束宽度 ≤1200 并居中 | 必须预留 14px 给滚动条，否则右边缘被遮挡 |
| `card(ui,f)` / `card_pad(ui,pad,f)` | 标准卡片 | 卡内**禁止**再套 `card` |
| `card_titled(title, subtitle, right, body)` | 统一卡片头（标题 + 副标题 + 右槽 + 分隔线 + 正文） | 右槽高度固定 `H_CTRL`，宽度取剩余 |
| `kpi_row(ui, &[Kpi])` | KPI 带 | 按可用宽自动定列数（4/2/1）；余量按 1px 均摊，**整行右边缘必须等于下方卡片右边缘** |
| `setting_row(label, hint, f)` | 表单行：定宽标签 + 弹性控件 | 标签列 `set_min_width(LABEL_W)` |
| `field_row(label, value, mono, muted, right)` | 只读行：标签 + 定宽值框 + 右侧按钮组 | 按钮组**先贴右排**，值框再占剩余；右侧按钮右边缘 = 内容右边缘 |
| `toggle_row` / `table_head` / `table_row` / `cell` / `kv_row` / `chip` / `badge` | 开关、表格、键值、徽章 | 所有固定宽度都必须 `set_min_width` 才能真正生效 |
| `tool_button` / `primary_button` / `ghost_button` | 按钮三档 | 一律 `add_sized` 精确定宽，不用 `min_size` |
| `notice(ui, text, kind)` / `log_view` / `stat_bar` / `divider` | 提示条、日志、细进度条、分隔线 | — |

**层次表达规则**：卡片内部只用三种手段表达层次 —— ①凹陷底色 `sunken()` ②1px 分隔线 `divider()` ③小标题 `h_section()`。不再嵌套卡片。

## 14.4 五个页面的结构（重写后）

- **总览**：`page_header` → KPI 带（4 卡）→ 两栏（左「服务详情」`kv_row`×5 + 分隔线 + 状态提示；右「系统性能」GPU 名 + `perf_row`×4）→ 后端横幅 → 「快速入口」3 卡
- **模型与服务**：两栏（左「模型库」滚动列表 + 右「运行控制」表单 + 全宽启动/停止）→ 「上下文可行性」（概览凹陷块 → `table_head`/`table_row` 表格 → 超限提示 → 一键按钮）→ 「服务日志」`log_view`
- **对话**：工具条（温度滑杆 + 清空 + 消息数）→ 消息区 → 输入区（输入框 + 发送）
- **对外服务**：「接入配置」（开关 + 分隔线 + 3 组 `field_row` + 开关）→「客户端配置指引」（圆圈序号 1–4 + 提示）
- **设置**：「基础配置」（`setting_row`×5 + 分隔线 + 保存）→「GPU 加速」引导 → 折叠「当前生效配置」→「使用提示」

性能指标从「2×2 卡中卡」改为**行式** `perf_row`：标签 88 定宽 + 右对齐数值 + 6px 细进度条 + 说明行，五行齐平。

## 14.5 本次踩到的 egui 坑（后续改动务必遵守）

1. **`allocate_ui_with_layout(size, ...)` 不强制宽度**：它只按**内容实际占用**推进游标（`final_child_rect = child.min_rect()`）。
   → 固定列宽必须在闭包里 `ui.set_min_width(w)`，否则「主程序」（3 字）与「模型目录」（4 字）的右侧控件会差一个字宽。
   → 这是「表单左右漂移」和「表头与数据列错位」的真正原因。
2. **`Button::min_size` 在窄槽位会被压掉**：右对齐槽里按钮会被压到文字宽（64 → 37）。
   → 按钮一律 `ui.add_sized([w, h], Button…)`，`w` 由 `text_w()` 量文本再取 `max(下限, 文本 + 内边距)`。
3. **`Frame` 自动尺寸在右对齐布局里会被压扁**：徽章（圆点 + 文本）曾变成 43×43 的正方形，文字溢出圆边。
   → 徽章/胶囊改为「用 `layout_no_wrap` 量文本 → `allocate_exact_size` → painter 直接画」，尺寸完全确定。
4. **字体缺字形（显示为方框）**：`msyh.ttc` 实测**不含** `◫ ▤ ◍ ⇄ ⚙ ✓ ✗ ⇒ ▶ ◀ ✅ ↻ ⚡ ⚠ 📦`。
   egui 自带 emoji 兜底并不可靠（实测 `◫▤◍⇄⚙` 仍出方框）。
   → 导航改**纯文字**；标签页图标全部移除；对勾 `✓→√`、叉 `✗→×`、`✅→√`；`▶ ↻ ⚡ ⚠ 📦` 直接删。
   字符可用性用 `fontTools` 查 cmap 验证，不靠猜。
5. **`ui.horizontal` 内 `with_layout(right_to_left)` 的多个控件顺序**：先加的在最右，注意按钮视觉顺序。

## 14.6 验证方式（无 GUI 测试夹具下的替代手段）

1. `cargo build --release`：**0 warning / 0 error**
2. `cargo test`：**76 passed / 0 failed**（与重设计前一致，证明无逻辑回归）
3. 程序内置 `--page <dash|models|chat|api|settings>` 启动参数，配合 Win32 截图脚本（按 PID 找窗口 + `SetWindowPos` 置顶 + `GetDIBits`）逐页出图
4. **像素级测量**代替肉眼：按卡片底色 `#141922` 扫描行程（run）得到每张卡的精确左右边界；
   要求「KPI 行右边缘 == 两栏右边缘」「各输入框左边缘相同」「按钮右边缘 == 分隔线右边缘」。
   实测结果：KPI 行与两栏右边缘同为 x=1655；设置页 5 个输入框左边缘同为 x=505；
   浏览按钮右边缘与分隔线右边缘同为 x=1631；表格 4 列的表头与数据列 x 完全一致。

## 14.7 已知局限

1. **并排卡片高度不强求相等**：egui 无 flexbox stretch，两张卡各自按内容高度收缩（顶部已对齐）。
   若要等高需引入两遍测量，成本高于收益。
2. **`--page` 只在启动时生效**，切页仍需鼠标点击；截图脚本因此每页起一个进程。
3. **无 GUI 自动化测试**：布局正确性靠像素测量 + 人工点检，未纳入 CI。

---

# §15 上下文滑轨 + 显存守卫放宽（v1.5.0 收尾 / 用户反馈）

## 15.1 背景：两个用户反馈

1. **「这个样式可以换成 8K-1M 的横条滑轨，拖拽选择，现在太占地方了」**
   ——「上下文可行性」原为 7 行档位表（每行 档位/需KV显存/合计/状态 四列），占位大。
2. **「没有这个以前，显卡溢出，但是可以启动，现在不能启动了」**
   ——显存守卫加入后，`start()` 的 L3 兜底在「连 1 层都放不下」时**拒绝启动**，
   与守卫加入前「溢出但能启动」的行为矛盾。

## 15.2 改动一：档位表 → 8K–1M 对数滑轨（`app.rs::ui_ctx_feasibility`）

- **控件**：`egui::Slider`，范围 `8192..=1048576`（8K–1M），`logarithmic(true)` 对数刻度
  （每翻一倍等距），`trailing_fill(true)` 手柄以左填充，`show_value(false)` 关闭内置值框。
- **刻度**：10 档 `[8K,16K,32K,48K,64K,96K,128K,256K,512K,1M]`，按对数轴真实位置用
  `painter` 绘制刻度线；**标签只标 2 的幂**（8K/16K/32K/64K/128K/256K/512K/1M），
  48K/96K 仅保留刻度线——对数轴 8K→1M 跨度 128 倍，中段档位间距仅 ~51px，全标会重叠
  （实测 32K/48K/64K/96K/128K 挤成一团）。当前档位刻度/标签高亮为 accent 色。
- **释放吸附**：`drag_stopped()` 时吸附到**最近档位**并应用（写配置+落盘+提示重启生效），
  避免出现 47321 这类不整的 n_ctx；拖拽过程只做实时预览（读出随值即时更新）。
- **实时读出**（取代原表格）：`选中 X K · 需 KV Y · 合计 Z · 状态chip`，状态chip 取值
  `显存未知/可用/超出显存`；超限时额外红色 `notice`（`模型+KV > 可用−预留`）。
- **保留**：四段概览指标、`应用推荐(rec)` 按钮（`max_feasible_ctx`）、`weights_over_budget`
  混合卸载建议、agent 接入建议（随滑轨选中值 `<65536` 高亮为 warn）。
- 原 `table_head/table_row/cell` 组件保留（`#[allow(dead_code)]`，供后续表格复用）；
  `mm::CTX_DISPLAY_TIERS` 保留（测试与文档登记用）。

## 15.3 改动二：显存守卫 L3 放宽（`backend.rs`）

- **原逻辑**：`effective_gpu_layers` 返回 0（连 1 层都放不下）→ `resolve_ngl` 返回
  `(0, hint, true)` → `start()` 命中 `if downgraded && ngl == 0 { return Err(..) }` **拒绝启动**。
- **新逻辑**：`resolve_ngl` 在 `layers == 0` 时**不再返回 0（CPU 强退）**，而是回退到
  用户配置的 `n_gpu_layers` 并仅附 warn 提示（`downgraded=true` 仅用于日志）；`start()`
  删除 L3 拒绝分支（绑定改 `_downgraded`）。恢复「溢出但能启动」的旧行为——
  llama.cpp 在 `-ngl` 目标超显存时仍能部分卸载/借内存启动，只是可能变慢/有风险。
- **与 v1.4.0/T21 一致**：启动前「模型+KV」预算体检仍**仅告警、绝不阻断**（`eprintln`）。
- 新增回归测试 `resolve_ngl_zero_layers_falls_back_to_config_and_warns`：CUDA+守卫开启+
  有显存信息+装不下任何层时，应返回用户配置值（-1）而非 0，且 `downgraded=true`、`hint=Some`。

## 15.4 验证

- `cargo build --release`：**0 warning / 0 error**
- `cargo test`：**77 passed / 0 failed**（新增 1 条 L3 回归）
- 截图（`--page models` + 滚动到「上下文可行性」卡片）：滑轨手柄、对数刻度、2 的幂标签、
  实时读出、超限红色提示、混合卸载建议、agent 建议全部正确；标签无重叠（48K/96K 仅刻度线）。
- 已知局限：对数轴下 48K/96K 无文字标签（仅刻度线 + 可拖拽选中 + `应用推荐` 可给出确切值）；
  刻度标签间距在 32K–128K 区间较近但不重叠。

---

# §16 子进程控制台闪烁根治（v1.5.0 / 「黑框一闪一闪」）

## 16.1 现象与根因

用户反馈「总是有个黑框一闪一闪」。本程序是 GUI 应用（release 下 `windows_subsystem="windows"`，
自身无控制台），但派生的子进程默认会**各自弹出一个控制台窗口再立即消失**：

- `nvidia-smi`：显存采样每 2s 一次（`vram_info` / `gpu_info`）→ **每 2s 闪一次**，最典型；
- `netstat`（`find_pid_on_port`）、`taskkill`（`stop`）；
- `powershell`（`extract_zip` / `disk_free_mb`）；
- `llama-server`（`start`，日志已重定向到 server.log）。

## 16.2 修复（全局统一）

新增 `backend::hide_console(&mut Command)`：Windows 下设置 `CREATE_NO_WINDOW`（`0x08000000`），
非 Windows 平台 no-op。对**全部 8 处**子进程调用统一生效（5 处 backend + 3 处 gpu_guide），
彻底消除控制台闪烁，且不影响子进程 stdout/stderr 捕获（`output()` / `spawn()` 语义不变）。

## 16.3 验证

- `cargo build --release`：0 warning / 0 error；`cargo test`：**77 passed / 0 failed**。
- 运行时冒烟：启动 `--page models` 运行 6s（约 3 个采样周期），进程存活、窗口正常、
  `CREATE_NO_WINDOW` 未破坏采样/启动路径。
- 说明：`explorer.exe`（打开下载页）为 GUI 子系统进程，标志对其为 no-op，行为不变。

## 17. KPI 卡片对齐根治（总览页四卡阶梯错位）

### 17.1 现象与根因

总览页 KPI 带（服务状态 / 当前模型 / 上下文长度 / 并发槽位）呈**阶梯状错位**：
像素扫描得四卡顶边 y 分别为 115 / 141.5 / 154.8 / 161.4（逐卡下移），卡片高度 149
（远超设计 96）。

三层叠加根因：

1. **内容决定高度，且被全局 `item_spacing.y=S3=12` 撑大**：
   `theme::Style` 设置 `item_spacing = (S2, S3) = (8, 12)`，导致 `top_down` 布局中每两个
   控件间额外插入 12px，内容实际高 96（标题 15 + 12 + 8 + 数值 33 + 12 + 2 + 提示 14），
   超过 `allocate_ui_with_layout(Vec2(width, 96))` 的分配高度。
2. **`allocate_ui_with_layout` 不裁剪**：子 Ui 的 `min_rect` 随内容增长，响应 rect 随之
   长高（96 → 149），卡片实际尺寸由内容决定。
3. **`ui.horizontal` 默认垂直居中**：同排卡片高度相同但各自位置不同时，`horizontal`
   用 `Align::Center` 把每张卡在行内垂直居中，顶边错位形成阶梯。

### 17.2 修复（`theme.rs::kpi_row` / `kpi_card_sized`）

重写为**固定尺寸 + 裁剪**方案：

- `const KPI_H: f32 = 108.0`：卡片高度恒定（内容 72 + 内边距 32 + 4 余量）。
- `kpi_card_sized` 改用 `ui.allocate_exact_size(Vec2(width, KPI_H), Sense::hover())`，
  背景 + 描边手工绘制（`rect_filled` / `rect_stroke`），内容放入
  `child_ui_with_id_source(inner, top_down(Min), (label, width), None)` 并
  `set_clip_rect(inner)` —— 内容再多也只占固定高度，绝不撑高、绝不越界。
- 子 Ui 内 `item_spacing.y = 0.0`，垂直节奏完全由显式 `add_space` 控制（消除全局 12px 干扰）。
- 标题行改用 `horizontal_top`（顶对齐），避免 `Align::Center` 在可用高度较大时下推内容。
- `kpi_row` 每行改用 `ui.horizontal_top`，保证同排所有卡片顶边严格对齐。

### 17.3 验证

- `cargo build --release`：0 warning / 0 error；`cargo test`：**77 passed / 0 failed**。
- 运行时 rect 断言：四卡全部 `top=115, height=108, bottom=223`（顶边 / 底边完全一致），
  内容 `used=72 ≤ inner=76`，`clipped=false`（提示行完整显示，无裁切）。
- 截图复核：可见三卡（服务状态 / 当前模型 / 上下文长度）同高、顶边齐平、底边齐平，
  标题 / 数值 / 提示全部完整。
- 旧版修复（§15 滑轨、§16 黑框）回归全部通过。
