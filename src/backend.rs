use crate::gpu_guide::{self, BackendKind};
use crate::settings::Config;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};

/// R2-P1-03：子进程 Mutex 中毒时统一从 `PoisonError` 恢复内部值。
///
/// 原 `if let Ok(guard) = child.lock()` 在锁中毒时不执行块体：在 `start()` 中
/// 这意味着刚 `spawn()` 出的 `Child` 被直接 `drop`（detach 而非 kill），变成
/// 占端口/显存的失控孤儿。进程状态必须像进度锁一样做 poison recovery。
fn lock_child(m: &Mutex<Option<Child>>) -> MutexGuard<'_, Option<Child>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------- 子进程控制台隐藏（v1.5.0：根治「黑框一闪一闪」） ----------

/// 隐藏子进程的控制台窗口（Windows）。
///
/// 背景：本程序是 GUI 应用（release 下 `windows_subsystem="windows"`，自身无控制台），
/// 但派生的子进程（nvidia-smi / netstat / taskkill / powershell / llama-server）默认会
/// **各自弹出一个控制台窗口再立即消失** → 用户看到「黑框一闪一闪」。
/// 统一加 `CREATE_NO_WINDOW` 彻底消除；非 Windows 平台为 no-op。
#[cfg(windows)]
pub fn hide_console(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
}

#[cfg(not(windows))]
pub fn hide_console(_cmd: &mut Command) {}

#[derive(Clone)]
pub struct ServiceManager {
    pub child: Arc<Mutex<Option<Child>>>,
}

/// 等就绪判定的四种结局（S5-5 从 `start` 的 40 秒轮询里抽出，纯函数可测）。
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Readiness {
    /// `/health` 不通：继续等。
    NotServing,
    /// 监听端口的 PID 就是本次 spawn 的 PID：真正就绪。
    Ready,
    /// 端口被**别的**进程占着：立刻报错（不要白等 40 秒）。
    ForeignOwner,
    /// netstat 不可用（拿到空列表）：退回 `/props.model_path` 比对。
    NeedPropsFallback,
}

/// 依据「健康检查结果 + 端口占用 PID 列表 + 本次 PID」判定下一步（纯函数）。
///
/// 判定顺序就是拆分前 `if` 链的顺序，逐条对应：
/// 1. `/health` 不通 → 继续等（**先判**，避免 netstat 空列表被误判成 fallback）；
/// 2. 占用列表含本次 PID → 就绪；
/// 3. 占用列表非空但不含本次 PID → 端口被别的进程占着，立刻报错；
/// 4. 占用列表为空（netstat 不可用）→ 退回 `/props` 比对。
///
/// 之所以值得单独抽出来：这是 v1.7.2 修「启动成功但显示旧模型」的核心判定，
/// 而它此前埋在 166 行的 `start` 里，一条测试都没有——只能靠人工验。
pub(crate) fn readiness_verdict<F>(health_ok: bool, owners: F, pid: u32) -> Readiness
where
    F: FnOnce() -> Vec<u32>,
{
    if !health_ok {
        return Readiness::NotServing;
    }
    // 只有确认「端口有人在应答」才去查占用 PID——`find_pids_on_port` 会起 netstat
    // 子进程（实测 50~100ms），启动初期 `health` 会连续失败，绝不能每秒白跑一次。
    // 这也是把 owners 做成闭包而不是 `&[u32]` 的原因：签名本身保证了惰性。
    let owners = owners();
    if owners.contains(&pid) {
        return Readiness::Ready;
    }
    if owners.is_empty() {
        return Readiness::NeedPropsFallback;
    }
    Readiness::ForeignOwner
}

impl ServiceManager {
    /// 模型扫描最小体积（v1.7.0：100MB → 8MB，让 0.5B/测试用小 GGUF 可见；
    /// 8MB 仍可过滤绝大多数 vocab 分片与占位文件）。
    const MIN_MODEL_BYTES: u64 = 8 * 1024 * 1024;
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub name: String,
    pub path: String,
    pub size_mb: u64,
}

/// 判断是否为不能作为主模型的辅助 GGUF。
///
/// `ggml-vocab-*` 是独立词表；`mmproj*` 是视觉投影器（GGUF 内
/// `general.architecture = clip`、`general.type = mmproj`）；`mtp-*.gguf` 是
/// MTP（多令牌预测/投机解码）**草稿**模型。三者都不能传给 `llama-server -m`：
/// 词表与 mmproj 以前已过滤（否则 mmproj 会被列在主模型下拉框里，选中后上下文
/// 估算报 `缺少有效的 clip.block_count`）；MTP 草稿模型若被当作主模型加载，
/// llama-server 会因无法作为独立模型初始化而崩溃（Windows 0xc0000005 / 访问违例）。
/// MTP 草稿模型只能通过 `--spec-draft-model` 配合主模型做投机解码。
pub(crate) fn is_auxiliary_gguf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("ggml-vocab-") || lower.contains("mmproj") || is_mtp_draft_name(&lower)
}

/// MTP 草稿模型文件名判定（ggml-org 约定 `mtp-*.gguf`，兼容变体命名）。
///
/// 注意：**不能按架构过滤**——Qwen4-35B-A3B 家族的主模型与草稿模型共享
/// `qwen4exp` 架构（如 `Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` 也是
/// `qwen4exp`），按架构区分会误伤合法主模型，故必须依赖文件名约定。
fn is_mtp_draft_name(lower_name: &str) -> bool {
    lower_name.starts_with("mtp-") || lower_name.ends_with("-mtp") || lower_name.contains("-mtp-")
}

/// 比较两个模型路径是否指向同一文件（忽略斜杠方向与大小写）。
///
/// 用于启动就绪兜底校验：`/props` 返回的 `model_path` 可能来自另一个进程，
/// 必须确认它确实是本次请求启动的模型，不能只看 `/health` 是否 200。
pub(crate) fn model_path_matches(actual: &str, expected: &str) -> bool {
    fn normalize(p: &str) -> String {
        p.trim().replace('\\', "/").to_ascii_lowercase()
    }
    normalize(actual) == normalize(expected)
}

/// 显存信息（从 nvidia-smi 结构化解析）。
///
/// 架构文档 §11.3.3：一次 nvidia-smi 同时拿到名称/显存/利用率（供显存守卫与性能监控共用）。
#[derive(Clone, Debug, Default)]
pub struct VramInfo {
    pub total_mb: u64,
    pub used_mb: u64,
    pub free_mb: u64,
    /// GPU 利用率（utilization.gpu，0~100）。独立于显存占用（R25）。
    pub gpu_util_pct: f32,
    /// GPU 名称（如 "NVIDIA GeForce GTX 1660 Ti"）。nvidia-smi 不可用时为空（由调用方置「无显卡」）。
    pub gpu_name: String,
}

#[derive(Clone, Debug, Default)]
pub struct ServiceStatus {
    pub online: bool,
    pub pid: Option<u32>,
    pub model: String,
    pub ctx: i64,
    pub slots: i64,
    /// 运行中的实际后端（由调用方在刷新时按 detect_backend 填充）。
    pub active_backend: BackendKind,
    pub error: String,
}

// ---------- 显存降级核心 ----------

/// 估算「可卸载到 GPU 的层数」。
///
/// 四级降级（架构文档 §2.3）：
/// - L0 探测：由调用方传入 `vram`（nvidia-smi）；无显存信息时无法信任 GPU，回退 0（CPU）。
/// - L1 估算：`need ≈ 模型体积 + KV 缓存(n_ctx×位宽) + compute buffer(~400MB)`。
/// - L2 决策：`free >= need + reserve` -> `-1`（全卸载）；否则按 `(free-reserve-compute-kv)/单层权重` 取整。
/// - L3 兜底（v1.5.0 起）：连 1 层都放不下 -> 函数本身仍返回 0，但调用方 `resolve_ngl`
///   会回退到用户配置的 n_gpu_layers 并仅告警（仅告警不阻断）——`start()` 一律放行，
///   提示换 Q4 模型/释放显存。
///
/// 针对两个既有模型（保守估算，reserve=512）：
/// - 0.8B（537MB）：free 充足 -> `-1` 全卸载。
/// - 4B-Q8_0（4.2GB）：自动降为约 20~28 层混合卸载，避免 OOM。
pub fn effective_gpu_layers(
    model_size_mb: u64,
    n_ctx: i64,
    vram: Option<&VramInfo>,
    reserve_mb: u64,
) -> i32 {
    // 无显存信息（nvidia-smi 不可用 / 非 NVIDIA）→ 无法信任 GPU，回退 CPU（0 层）
    let Some(v) = vram else { return 0 };
    let free = v.free_mb;
    let reserve = reserve_mb;
    let compute_mb: u64 = 400; // compute buffer 估算（保守）
    // KV 缓存估算：随上下文与模型体积增长（约 0.02~0.07 MB/ token）
    let kv_mb = ((n_ctx.max(0) as f64) * (0.02 + (model_size_mb as f64 / 4200.0).min(1.0) * 0.05)) as u64;
    // 可用于模型权重的显存预算
    let budget = free
        .saturating_sub(reserve)
        .saturating_sub(compute_mb)
        .saturating_sub(kv_mb);
    // 默认按 ~36 层估算单层权重（接近 Qwen3-4B 实际层数）
    let est_layers: u64 = 36;
    let per_layer_mb = (model_size_mb as f64 / est_layers as f64).max(12.0);
    let max_layers = (budget as f64 / per_layer_mb).floor() as u64;
    if max_layers >= est_layers {
        -1 // 全部卸载
    } else {
        max_layers as i32
    }
}

/// 「实际应卸载多少层」的唯一入口（S2-5）。
///
/// 此前该决策有两份实现：UI 侧 `update_backend` 内联一段、后台线程里 `app::auto_ngl` 一份，
/// 两者都各自判断守卫、各自取显存快照。这里把**决策**收敛成一个纯函数：
/// 调用方只负责准备 `vram` 快照（UI 线程可复用已采样的 `sys_perf` 省一次 `nvidia-smi`，
/// 后台线程直接调 `ServiceManager::vram_info()`），估算公式仍完全由
/// `effective_gpu_layers` 决定，一行未改。
///
/// 语义（与收敛前的两份实现逐条等价）：
/// - 后端非 CUDA 或守卫关闭 -> 用户配置值 `n_gpu_layers`；
/// - 守卫开启但取不到显存信息 -> 同样回退用户配置值（尊重用户显式选择）；
/// - 守卫开启且有显存 -> `effective_gpu_layers` 的估算结果。
pub fn effective_ngl(
    cfg: &Config,
    model_size_mb: u64,
    backend: BackendKind,
    vram: Option<&VramInfo>,
) -> i32 {
    if backend != BackendKind::Cuda || !cfg.auto_vram_guard {
        return cfg.n_gpu_layers;
    }
    match vram {
        Some(v) => effective_gpu_layers(
            model_size_mb,
            cfg.n_ctx,
            Some(v),
            cfg.vram_reserve_mb.max(0) as u64,
        ),
        None => cfg.n_gpu_layers,
    }
}

/// 显存可行性判定（v1.4.0 / T21）：模型 + KV 缓存合计是否落在可用显存预算内。
///
/// 纯函数，供「上下文可行性」面板与 `start()` 的启动前告警共用。
/// 预算 = 可用显存 - 预留（`reserve_mb`，给显示输出/系统留余量）。
///
/// 注意（v1.4.0 设计约束）：本函数**不替代** `effective_gpu_layers` / `resolve_ngl`，
/// 后者是「卸载多少层」的决策，前者只是「这套参数是不是注定放不下」的体检，
/// 因此不改任何既有签名与逻辑（避免回归，见 §13 R34）。
pub fn vram_fit_check(model_mb: u64, kv_mb: u64, avail_mb: u64, reserve_mb: u64) -> bool {
    let need = model_mb.saturating_add(kv_mb);
    let budget = avail_mb.saturating_sub(reserve_mb);
    need <= budget
}

impl ServiceManager {
    pub fn new() -> Self {
        Self {
            child: Arc::new(Mutex::new(None)),
        }
    }

    /// 扫描模型目录中的真实 GGUF 模型。
    ///
    /// 覆盖「根目录 + 一级子目录」：HF 下载的模型落在 `models_dir/<repo>/xxx.gguf`，
    /// 仅扫根目录无法识别，故递归一层（嵌套不超过 1 级，避免深层/符号链接误扫）。
    pub fn scan_models(dir: &str) -> Vec<ModelInfo> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let path = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                if is_dir {
                    // 一级子目录：递归收集 .gguf（HF 下载目标结构）。
                    if let Ok(sub) = std::fs::read_dir(&path) {
                        for se in sub.flatten() {
                            let sub_path = se.path();
                            let sub_name = se.file_name().to_string_lossy().to_string();
                            if sub_name.to_lowercase().ends_with(".gguf")
                                && !is_auxiliary_gguf(&sub_name)
                            {
                                if let Ok(md) = se.metadata() {
                                    let size = md.len();
                                    if size >= Self::MIN_MODEL_BYTES {
                                        out.push(ModelInfo {
                                            name: sub_name,
                                            path: sub_path.to_string_lossy().to_string(),
                                            size_mb: (size as f64 / 1048576.0).round() as u64,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if !name.to_lowercase().ends_with(".gguf") || is_auxiliary_gguf(&name) {
                    continue;
                }
                if let Ok(md) = e.metadata() {
                    let size = md.len();
                    if size < Self::MIN_MODEL_BYTES {
                        continue;
                    }
                    out.push(ModelInfo {
                        name,
                        path: path.to_string_lossy().to_string(),
                        size_mb: (size as f64 / 1048576.0).round() as u64,
                    });
                }
            }
        }
        out.sort_by_key(|b| std::cmp::Reverse(b.size_mb));
        out
    }

    /// 查询 PID 对应的映像名（如 `llama-server.exe`），用于终止前校验，防止误杀。
    /// 非 Windows 或查询失败返回 None（调用方据此拒绝终止）。
    fn pid_image_name(pid: u32) -> Option<String> {
        #[cfg(windows)]
        {
            let mut cmd = Command::new("tasklist");
            cmd.args(["/FI", &format!("PID eq {}", pid), "/FO", "CSV", "/NH"]);
            hide_console(&mut cmd);
            let out = cmd.output().ok()?;
            let s = String::from_utf8_lossy(&out.stdout);
            // CSV 形态：`"llama-server.exe","1234",Console,1,20,000 K`
            let first = s.lines().next()?;
            let name = first.split(',').next()?.trim().trim_matches('"');
            if name.is_empty() || name == "N/A" {
                None
            } else {
                Some(name.to_lowercase())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = pid;
            None
        }
    }

    /// 映像名是否确为 llama-server（纯函数，便于单测终止决策）。
    /// 接受 Option<&str>：None（查询失败/未知）一律返回 false —— 宁可放过，不可误杀。
    pub fn image_name_is_llama_server(name: Option<&str>) -> bool {
        match name {
            Some(n) => {
                let n = n.to_lowercase();
                // 必须是 llama-server* 且以 .exe 结尾（排除 `*.bak` / wrapper 等非映像名）。
                n.starts_with("llama-server") && n.ends_with(".exe")
            }
            None => false,
        }
    }

    /// PID 是否确为 llama-server（含 CPU/CUDA/Vulkan 各版本的可执行文件名）。
    fn is_llama_server_pid(pid: u32) -> bool {
        Self::image_name_is_llama_server(Self::pid_image_name(pid).as_deref())
    }

    /// 从 `netstat -ano` 输出中提取指定端口的所有 LISTENING PID（去重）。
    ///
    /// 纯函数，便于单测「同一端口多个残留进程」场景。旧实现只取第一条并直接返回，
    /// 导致 `stop()` 只杀掉一个旧 llama-server，另一个继续占用端口并响应 /health，
    /// 于是新启动的模型显示成旧模型、状态也一直「在线」。
    pub(crate) fn parse_netstat_listeners(output: &str, port: u16) -> Vec<u32> {
        let needle = format!(":{}", port);
        let mut pids = Vec::new();
        for line in output.lines() {
            let mut parts = line.split_whitespace();
            let _proto = parts.next();
            let Some(local) = parts.next() else { continue };
            let _remote = parts.next();
            let Some(state) = parts.next() else { continue };
            let Some(pid) = parts.next() else { continue };
            if !local.ends_with(&needle) || !state.eq_ignore_ascii_case("LISTENING") {
                continue;
            }
            if let Ok(pid) = pid.parse::<u32>() {
                if !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
        }
        pids
    }

    fn find_pids_on_port(port: u16) -> Vec<u32> {
        let mut cmd = Command::new("netstat");
        cmd.args(["-ano"]);
        hide_console(&mut cmd);
        let Ok(out) = cmd.output() else { return Vec::new() };
        Self::parse_netstat_listeners(&String::from_utf8_lossy(&out.stdout), port)
    }

    /// 强制终止指定 PID（`/F`，但**不加 `/T`**——不杀进程树，避免误杀无关子进程）。
    ///
    /// v1.7.7 修复：v1.7.0 的 P0 安全约束把 `/T /F` 全去掉改成「温和终止」，但
    /// `llama-server.exe` 是无窗口消息循环的控制台进程，`taskkill /PID`（不带 `/F`）
    /// 对它返回「只能强制终止这个进程(带 /F 选项)」并失败（实测退出码 1），导致
    /// 「停止模型」杀不掉后台进程。改为 `taskkill /PID <pid> /F`：只强杀目标进程，
    /// 仍不 `-T` 杀树，兼顾「能终止」与「不误杀树」。
    fn terminate_pid(pid: u32) -> bool {
        #[cfg(windows)]
        {
            let mut cmd = Command::new("taskkill");
            cmd.args(["/PID", &pid.to_string(), "/F"]);
            hide_console(&mut cmd);
            cmd.output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        }
        #[cfg(not(windows))]
        {
            let _ = pid;
            false
        }
    }

    /// 停止当前管理的子进程 + 端口上所有 llama-server 残留进程。
    ///
    /// 返回已终止的 PID 列表；遇到非 llama-server 占用端口时返回 Err（绝不代杀）。
    fn stop_internal(&self, port: u16) -> Result<Vec<u32>, String> {
        let mut stopped: Vec<u32> = Vec::new();
        let mut errors: Vec<String> = Vec::new();

        {
            let mut guard = lock_child(&self.child);
            if let Some(mut child) = guard.take() {
                let pid = child.id();
                let _ = child.kill();
                let _ = child.wait();
                stopped.push(pid);
            }
        }

        for pid in Self::find_pids_on_port(port) {
            if stopped.contains(&pid) {
                continue;
            }
            if !Self::is_llama_server_pid(pid) {
                let name = Self::pid_image_name(pid).unwrap_or_else(|| "未知程序".into());
                errors.push(format!(
                    "端口 {} 被其他程序占用（PID {}：{}），未终止",
                    port, pid, name
                ));
                continue;
            }
            // R2-P2-10：PID 校验与 taskkill 之间存在 TOCTOU 窗口（PID 可能被复用）。
            // 终止不可逆，故在 terminate 前再校验一次映像名，不符则记错并跳过。
            if !Self::is_llama_server_pid(pid) {
                let name = Self::pid_image_name(pid).unwrap_or_else(|| "未知程序".into());
                errors.push(format!(
                    "端口 {} 上的 PID {}（{}）已不是 llama-server，跳过终止以防误杀",
                    port, pid, name
                ));
                continue;
            }
            if Self::terminate_pid(pid) {
                stopped.push(pid);
            } else {
                errors.push(format!("端口 {} 上的 llama-server（PID {}）终止失败", port, pid));
            }
        }

        if errors.is_empty() {
            Ok(stopped)
        } else {
            Err(errors.join("；"))
        }
    }

    /// 停止服务。安全约束（v1.7.0 P0）：
    /// 1. 优先 kill 自己 spawn 的 child（已知归属，直接终止）。
    /// 2. 端口上的**所有**残留进程都必须先校验映像名确为 llama-server 才终止，只加
    ///    `/F`（v1.7.7 修复：不加 `/F` 杀不掉无窗口消息循环的控制台进程）、不加 `/T`
    ///    （不强杀进程树）——避免误杀占用该端口的无关程序及其子进程。
    /// 3. 若端口被非 llama-server 占用，返回明确错误提示，绝不代用户强杀。
    pub fn stop(&self, port: u16) -> String {
        match self.stop_internal(port) {
            Ok(stopped) if stopped.is_empty() => "服务本来就没在运行".into(),
            Ok(stopped) => format!(
                "已停止服务（PID {}）",
                stopped
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join("、")
            ),
            Err(e) => e,
        }
    }

    /// 计算实际应传入命令行的 `-ngl` 值，并给出是否发生降级/回退的说明。
    ///
    /// 返回值：`(ngl, 提示, 是否发生了降级)`。
    ///
    /// 逻辑（设计 §7.5）：
    /// - 后端非 CUDA 或自动守卫关闭 -> 使用用户配置的 `n_gpu_layers`；
    /// - 后端 CUDA 且守卫开启但 `nvidia-smi` 不可用（`vram_info()=None`）-> **不降级**，
    ///   直接用用户配置的 `n_gpu_layers`（尊重用户 `-1` 全卸载选择），并附 warn 提示，**不拒绝启动**；
    /// - 后端 CUDA 且守卫开启且有显存信息 -> 调用 `effective_gpu_layers` 做显存降级；
    /// - **v1.5.0（用户反馈）**：降级结果若为 0（连 1 层都放不下），**不再返回 0（CPU 强退）**，
    ///   而是回退到用户配置的 `n_gpu_layers` 并仅告警（`downgraded=true`）——恢复「溢出但能启动」的
    ///   旧行为；`start()` 不再据此拒绝启动。
    fn resolve_ngl(
        cfg: &Config,
        model_path: &str,
        backend: BackendKind,
        vram: Option<&VramInfo>,
    ) -> (i32, Option<String>, bool) {
        if backend != BackendKind::Cuda || !cfg.auto_vram_guard {
            return (cfg.n_gpu_layers, None, false);
        }
        let size_mb = std::fs::metadata(model_path)
            .map(|m| m.len() / 1048576)
            .unwrap_or(0);
        // O1：无显存信息 -> 不降级，按用户配置运行（-1 全卸载是用户明确选择，应尊重）
        let Some(v) = vram else {
            let warn = Some(
                "未检测到 nvidia-smi，无法读取显存：已按配置的 GPU 层数运行（未做显存降级）。"
                    .to_string(),
            );
            return (cfg.n_gpu_layers, warn, false);
        };
        let layers = effective_gpu_layers(size_mb, cfg.n_ctx, Some(v), cfg.vram_reserve_mb.max(0) as u64);
        let vram_desc = format!("总 {} MB / 已用 {} MB / 可用 {} MB", v.total_mb, v.used_mb, v.free_mb);
        // v1.5.0（用户反馈「显卡溢出但以前能启动」）：连 1 层都放不下时**不再返回 0（CPU 强退）**，
        // 而是回退到用户配置的 n_gpu_layers 并仅告警——恢复显存守卫加入前的「溢出但能启动」行为。
        // 理由：llama.cpp 在 -ngl 目标超显存时仍能部分卸载/借内存启动（只是可能变慢/有风险），
        // 旧版直接按用户 -ngl 启动即如此；L3 的「拒绝启动」与此矛盾，故移除（见 docs §15）。
        if layers == 0 {
            let warn = Some(format!(
                "模型约 {} MB，超出显存预算（{}，已预留 {} MB）：无法卸载任何层到 GPU。已按配置 -ngl {} 启动（可能溢出或变慢）。建议：换 Q4 量化版 / 关闭占用显存的程序 / 调低 n_ctx。",
                size_mb, vram_desc, cfg.vram_reserve_mb, cfg.n_gpu_layers
            ));
            return (cfg.n_gpu_layers, warn, true);
        }
        let downgraded = layers != cfg.n_gpu_layers;
        let hint = if layers == -1 {
            Some(format!("模型约 {} MB，显存充足（{}），已全量卸载（-ngl -1）。", size_mb, vram_desc))
        } else {
            Some(format!(
                "模型约 {} MB，显存有限（{}），已自动降级为混合卸载（-ngl {} 层）。",
                size_mb, vram_desc, layers
            ))
        };
        (layers, hint, downgraded)
    }

    /// 终止并清理本实例持有的子进程（不触碰端口上的其他进程）。
    fn kill_managed_child(&self) {
        {
            let mut guard = lock_child(&self.child);
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    /// v1.7.7：app 退出（关闭窗口）时的兜底清理——尽力而为，不 panic、不阻塞 UI。
    ///
    /// 背景：GUI 进程退出时若「停止服务」未被点击，llama-server.exe 会变成**孤儿进程**
    /// 继续占着端口与显存。此处做两件事（与 `stop_internal` 的差异见下）：
    /// 1. `try_lock` 终止本实例 spawn 的 child——不阻塞：若某工作线程正持锁（如 start 的
    ///    40s 就绪轮询），直接跳过，进程即将退出，不做无谓等待。
    /// 2. 扫描端口上所有 llama-server 残留并以 `/F` 终止——沿用 `stop_internal` 的安全
    ///    校验：映像名必须确为 llama-server 才终止，**非 llama-server 一律不动，绝不误杀**。
    ///
    /// 与 `stop_internal` 的区别：全程 `try_lock` + 静默，任何失败都不返回错误（退出路径上
    /// 已无 UI 可提示），非 llama-server 占用端口时也静默跳过。
    pub fn cleanup_on_exit(&self, port: u16) {
        // R2-P1-03：try_lock 保持非阻塞语义，但 poison 时也要 recovery，
        // 否则锁中毒会让退出清理永远跳过、子进程变孤儿。
        // WouldBlock 仍按原语义跳过本次子清理（退出路径不等待持锁线程），继续端口扫描。
        {
            let child_guard = match self.child.try_lock() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            };
            if let Some(mut guard) = child_guard {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        } // 显式提前释放锁：下面的端口扫描会起 tasklist/taskkill 子进程，不可持锁等待。
        for pid in Self::find_pids_on_port(port) {
            if Self::is_llama_server_pid(pid) {
                let _ = Self::terminate_pid(pid);
            }
        }
    }

    /// 启动 llama-server（S5-5：拆成 5 段，`start` 只做编排）。
    ///
    /// 拆分**零行为变化**：语句顺序、每条错误文案、每个副作用的时机都与拆分前
    /// 逐条对应。拆分的意义是把「预检 / 依赖校验 / 预算告警 / 起进程 / 等就绪」
    /// 各自独立出来，其中「等就绪」的判定被压成一个纯函数，从而第一次有了覆盖
    /// （见 `readiness_verdict`）。
    pub fn start(&self, cfg: &Config, model_path: &str) -> Result<u32, String> {
        let (exe_dir, backend) = self.preflight(cfg, model_path)?;
        Self::ensure_cuda_runtime(&exe_dir, backend)?;

        // 显存降级：计算实际 -ngl（可能携带 warn/降级提示）。
        // v1.7.17（P1-02）：nvidia-smi 只探测一次，resolve_ngl 与下方预算体检复用同一份
        // 结果（原实现两次 vram_info() 各起一次 nvidia-smi 子进程，50~100ms ×2）。
        let vram = Self::vram_info();
        let (ngl, hint, _downgraded) =
            Self::resolve_ngl(cfg, model_path, backend, vram.as_ref());
        Self::warn_if_ctx_over_budget(cfg, model_path, vram.as_ref());

        let pid = self.spawn_server(cfg, model_path, &exe_dir, ngl)?;
        let api_key = if cfg.api_enabled && !cfg.api_token.is_empty() {
            Some(cfg.api_token.as_str())
        } else {
            None
        };
        self.wait_until_ready(cfg, model_path, pid, api_key)?;

        if let Some(h) = hint {
            // 记录降级/回退提示（供 UI 通过 log_tail 或日志呈现）
            eprintln!("{}", h);
        }
        Ok(pid)
    }

    /// 启动前检查：清理端口旧进程 → 校验 exe/模型存在 → 判定后端类型。
    ///
    /// 顺序与原 `start` 前 15 行完全一致（清理必须在 exists 检查**之前**：
    /// 旧版残留进程会继续响应 `/health`）。
    fn preflight(
        &self,
        cfg: &Config,
        model_path: &str,
    ) -> Result<(PathBuf, BackendKind), String> {
        // v1.7.2：启动前必须清理端口上**全部**旧 llama-server。旧版只取 netstat 第一条，
        // 残留进程会继续响应 /health，导致「启动成功但显示旧模型 / 状态一直在线」。
        if let Err(e) = self.stop_internal(cfg.port) {
            return Err(format!("启动前清理端口 {} 失败：{}；请先手动关闭后再启动", cfg.port, e));
        }
        if !Path::new(&cfg.server_exe).exists() {
            return Err(format!("找不到主程序：{}", cfg.server_exe));
        }
        if !Path::new(model_path).exists() {
            return Err(format!("找不到模型：{}", model_path));
        }
        let exe_dir = Path::new(&cfg.server_exe)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        // 后端探测：按同目录 DLL 判断 CPU / CUDA / Vulkan
        let backend = Self::detect_backend(&cfg.server_exe);
        Ok((exe_dir, backend))
    }

    /// CUDA 后端时校验运行时 DLL 是否齐全（缺则给出可读错误）。
    fn ensure_cuda_runtime(exe_dir: &Path, backend: BackendKind) -> Result<(), String> {
        if backend != BackendKind::Cuda {
            return Ok(());
        }
        let exe_dir_str = exe_dir.to_string_lossy().to_string();
        let missing = gpu_guide::verify_cuda_bundle(&exe_dir_str)?;
        if missing.is_empty() {
            return Ok(());
        }
        Err(format!(
            "CUDA 运行时 DLL 不齐全（{}）。请先完成「GPU 加速引导」或手动补齐后再启动。",
            missing.join("、")
        ))
    }

    /// ---- v1.4.0 / T21：启动前「模型 + KV」预算体检（仅告警，绝不阻断启动）----
    ///
    /// 背景：`--context-shift` 对超长提示无效（实测），n_ctx 是硬上限；若模型+KV 已
    /// 超出可用显存，服务可能仍能启动，但推理会极慢或 OOM（实测 4B + -c 32768 在
    /// 6GB 卡上触发 `common_fit_params: failed to fit params`）。
    /// 复用上面已探测的 vram（P1-02），不再重复启动 nvidia-smi。
    fn warn_if_ctx_over_budget(cfg: &Config, model_path: &str, vram: Option<&VramInfo>) {
        let Some(vram) = vram else { return };
        let Ok(meta) = crate::model_meta::read_gguf_meta(Path::new(model_path)) else {
            return;
        };
        let mm_mb = crate::model_meta::model_mb(&meta);
        let kv_mb = crate::model_meta::kv_mb(&meta, cfg.n_ctx.max(0).min(u32::MAX as i64) as u32);
        let reserve = cfg.vram_reserve_mb.max(0) as u64;
        if vram_fit_check(mm_mb, kv_mb, vram.free_mb, reserve) {
            return;
        }
        eprintln!(
            "[warn] 上下文预算可能超限：模型 {} MB + KV {} MB（n_ctx={}，每 token {}）> 可用 {} MB - 预留 {} MB。服务仍会尝试启动，但可能 OOM 或极慢：建议调低上下文或换更小的量化模型（详见「模型与服务 · 上下文可行性」）。",
            mm_mb,
            kv_mb,
            cfg.n_ctx,
            crate::model_meta::fmt_kv_per_token(&meta),
            vram.free_mb,
            reserve
        );
    }

    /// 起子进程（日志重定向 + 参数组装 + 鉴权注入），并把 child 收进 `self.child`。
    ///
    /// 收进 `self.child` 的时机与拆分前**逐字一致**：spawn 成功后立刻上锁写入，
    /// 之后 `wait_until_ready` 才能通过 `try_wait` 发现「启动后提前退出」。
    fn spawn_server(
        &self,
        cfg: &Config,
        model_path: &str,
        exe_dir: &Path,
        ngl: i32,
    ) -> Result<u32, String> {
        let log_path = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("server.log")))
            .unwrap_or_else(|| PathBuf::from("server.log"));
        let out = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        // 对外 API 服务（§12 / T16）：--host 用配置的监听地址（默认回环，保持既有行为）。
        // 高级运行参数（§13 / strata 对齐）由纯函数组装，便于单测。
        let args = Self::build_server_args(model_path, cfg, ngl);
        let mut cmd = Command::new(&cfg.server_exe);
        cmd.current_dir(exe_dir);
        cmd.args(&args);
        // 鉴权注入：env 优于命令行 --api-key —— token 不暴露在进程命令行（tasklist 不可见）。
        // 仅在 api_enabled 且 token 非空时注入；否则保持现状（无鉴权，OpenAI 兼容服务可自由访问）。
        if cfg.api_enabled && !cfg.api_token.is_empty() {
            cmd.env("LLAMA_API_KEY", &cfg.api_token);
        }
        // 隐藏服务器自身控制台（日志已重定向到 server.log，无需弹窗）。
        hide_console(&mut cmd);
        let child = cmd
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn()
            .map_err(|e| format!("启动失败：{}（若为 CUDA 版，请检查 DLL 是否齐全、版本是否匹配）", e))?;
        let pid = child.id();
        {
            let mut guard = lock_child(&self.child);
            *guard = Some(child);
        }
        Ok(pid)
    }

    /// 等待就绪（最多 40 秒）。
    ///
    /// v1.7.2：`/health` 200 **还不够** —— 必须确认监听端口的 PID 就是本次 spawn 的 PID，
    /// 否则残留的旧 llama-server 会让 UI 误报「启动成功 + 服务在线 + 旧模型」。
    /// netstat 不可用时退回 `/props.model_path` 比对（仍比只看 /health 严格）。
    ///
    /// 判定逻辑已抽成纯函数 [`readiness_verdict`]，本函数只负责副作用（sleep /
    /// kill / props 请求）与 `ready` 的收尾，保证拆分前后**调用次数与顺序不变**。
    fn wait_until_ready(
        &self,
        cfg: &Config,
        model_path: &str,
        pid: u32,
        api_key: Option<&str>,
    ) -> Result<(), String> {
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_secs(1));
            // 子进程存活检查：try_wait 返回 Some 说明进程已退出。
            {
                let mut guard = lock_child(&self.child);
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        let _ = guard.take();
                        return Err(format!(
                            "llama-server 启动后提前退出（{}），请查看服务日志：常见原因为模型损坏、CUDA DLL 不匹配或端口被占用",
                            status
                        ));
                    }
                }
            }
            let health_ok = Self::health(cfg.port);
            // 注意：`owners` 必须惰性求值——`health` 不通时原本就不会跑 netstat。
            let verdict = readiness_verdict(health_ok, || Self::find_pids_on_port(cfg.port), pid);
            match verdict {
                Readiness::NotServing => continue,
                Readiness::Ready => return Ok(()),
                Readiness::ForeignOwner => {
                    // 明确发现别的进程在应答：立刻停止本次进程并报错，不等待 40 秒。
                    self.kill_managed_child();
                    // 只在这个真冲突分支里再取一次占用列表用于报错文案（此时 path 已确定）。
                    let owners = Self::find_pids_on_port(cfg.port);
                    return Err(format!(
                        "端口 {} 已被其他进程占用（PID {}），与本次启动的 PID {} 不符；已停止本次进程。请点击“停止服务”清理后重试",
                        cfg.port,
                        owners.iter().map(u32::to_string).collect::<Vec<_>>().join("、"),
                        pid
                    ));
                }
                Readiness::NeedPropsFallback => {
                    // netstat 不可用时的兜底：确认 /props 返回的确实是本次要启动的模型。
                    let props_model = Self::props(cfg.port, api_key)
                        .and_then(|v| v.get("model_path").and_then(|s| s.as_str()).map(str::to_string));
                    if props_model
                        .map(|p| model_path_matches(&p, model_path))
                        .unwrap_or(false)
                    {
                        return Ok(());
                    }
                }
            }
        }
        // 40 秒内始终未就绪：清理仍在运行的子进程（避免僵尸），返回明确错误。
        self.kill_managed_child();
        Err(format!(
            "服务启动超时：40 秒内端口 {} 未就绪，请查看服务日志排查",
            cfg.port
        ))
    }

    /// 组装 llama-server 命令行参数（纯函数，便于单测，不依赖真实进程）。
    ///
    /// 返回**不含** `llama-server.exe` 自身的完整参数列表。
    ///
    /// 约定（settings.rs / 高级参数 §13）：数值 0 = 不设置；字符串空 = 不设置；
    /// `spec_type` 为 "none" 时不传 `--spec-type`（服务器默认即 none）。
    /// 仅当配置为非默认值时追加对应参数，避免向服务器传入空值/无效值。
    pub fn build_server_args(model_path: &str, cfg: &Config, ngl: i32) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "-m".to_string(),
            model_path.to_string(),
            "--host".to_string(),
            cfg.api_bind_host.clone(),
            "--port".to_string(),
            cfg.port.to_string(),
            "-c".to_string(),
            cfg.n_ctx.to_string(),
            "-ngl".to_string(),
            ngl.to_string(),
            "--reasoning".to_string(),
            cfg.reasoning.clone(),
        ];
        if cfg.parallel_slots > 0 {
            a.push("-np".to_string());
            a.push(cfg.parallel_slots.to_string());
        }
        if cfg.threads > 0 {
            a.push("-t".to_string());
            a.push(cfg.threads.to_string());
        }
        if cfg.batch_size > 0 {
            a.push("-b".to_string());
            a.push(cfg.batch_size.to_string());
        }
        if cfg.ubatch_size > 0 {
            a.push("-ub".to_string());
            a.push(cfg.ubatch_size.to_string());
        }
        if !cfg.flash_attn.is_empty() {
            a.push("--flash-attn".to_string());
            a.push(cfg.flash_attn.clone());
        }
        if !cfg.cache_type_k.is_empty() {
            a.push("-ctk".to_string());
            a.push(cfg.cache_type_k.clone());
        }
        if !cfg.cache_type_v.is_empty() {
            a.push("-ctv".to_string());
            a.push(cfg.cache_type_v.clone());
        }
        if cfg.cpu_moe {
            a.push("-cmoe".to_string());
        }
        if cfg.n_cpu_moe > 0 {
            a.push("-ncmoe".to_string());
            a.push(cfg.n_cpu_moe.to_string());
        }
        if !cfg.spec_type.is_empty() && cfg.spec_type != "none" {
            a.push("--spec-type".to_string());
            a.push(cfg.spec_type.clone());
        }
        if !cfg.spec_draft_model.is_empty() {
            a.push("--spec-draft-model".to_string());
            a.push(cfg.spec_draft_model.clone());
        }
        if cfg.spec_draft_n_max > 0 {
            a.push("--spec-draft-n-max".to_string());
            a.push(cfg.spec_draft_n_max.to_string());
        }
        // v1.7.11：多模态视觉投影器。仅配置非空时追加，保证纯文本模型命令行不变。
        // v1.7.14：mmproj 是「按模型」配套的——仅当主模型与 mmproj 配套时才追加 --mmproj，
        //          否则按纯文本启动（避免切换到不配套模型时 n_embd mismatch 导致启动失败）。
        // v1.7.15：显式「默认不使用视觉投影器」= 强制纯文本（任何模型都不加 --mmproj）；
        //          取消勾选才走 v1.7.14 的按模型配套判定。
        let use_mmproj = !cfg.mmproj.is_empty()
            && cfg.use_mmproj
            && mmproj_matches_model(&cfg.mmproj, model_path);
        if use_mmproj {
            a.push("--mmproj".to_string());
            a.push(cfg.mmproj.clone());
        }
        a
    }

    /// 存活探测（v1.3.2 / P1）：GET `/health`，**不校验 token**（实测无 key 亦 200）。
    /// 模型加载中返回 503 -> false（可接受：仍视为「未就绪」）。
    ///
    /// 这是判断「服务是否在线」的唯一依据；`/props` 仅用于补充读取模型信息。
    pub fn health(port: u16) -> bool {
        let url = format!("http://127.0.0.1:{}/health", port);
        ureq::get(&url)
            .timeout(std::time::Duration::from_secs(3))
            .call()
            .is_ok()
    }

    /// 读取服务属性（模型路径 / 上下文 / 槽位）。
    ///
    /// v1.3.2（P1）：`/props` **需要 token**（实测无 key → 401）。启用鉴权时须带
    /// `Authorization: Bearer <token>`；未启用（api_key=None）时保持原请求。
    pub fn props(port: u16, api_key: Option<&str>) -> Option<Value> {
        let url = format!("http://127.0.0.1:{}/props", port);
        let mut req = ureq::get(&url).timeout(std::time::Duration::from_secs(3));
        if let Some(k) = api_key {
            req = req.set("Authorization", &format!("Bearer {}", k));
        }
        let resp = req.call().ok()?;
        resp.into_json().ok()
    }

    /// 服务状态（v1.3.2 / P1 根治版）。
    ///
    /// 判定顺序：**先 `/health`（免 token）判在线**，在线后再用 `/props` 补充详情。
    /// 关键：`/props` 失败（如 401 / 版本无该端点）时仍 `online = true`，
    /// 仅 details 用 0 / 空兜底 —— 绝不因 props 拿不到就误判「已离线」。
    pub fn status(port: u16, api_key: Option<&str>) -> ServiceStatus {
        if !Self::health(port) {
            return ServiceStatus {
                online: false,
                pid: None,
                model: String::new(),
                ctx: 0,
                slots: 0,
                active_backend: BackendKind::Cpu,
                error: "无法连接服务（/health 无响应，服务可能未启动）".to_string(),
            };
        }
        let pids = Self::find_pids_on_port(port);
        let pid = pids.first().copied();
        // 同端口多个 llama-server 是「显示旧模型」的典型现场：/health 与 /props 可能
        // 来自残留进程。这里保留 online=true（端口确实有服务），但必须给出可见警告。
        let multi_warn = if pids.len() > 1 {
            format!(
                "检测到端口 {} 上有 {} 个服务进程（PID {}），显示信息可能来自旧进程；请点击“停止服务”后重新启动",
                port,
                pids.len(),
                pids.iter().map(u32::to_string).collect::<Vec<_>>().join("、")
            )
        } else {
            String::new()
        };
        match Self::props(port, api_key) {
            Some(p) => {
                let model = p.get("model_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let ctx = p
                    .get("default_generation_settings")
                    .and_then(|g| g.get("n_ctx"))
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let slots = p.get("total_slots").and_then(|v| v.as_i64()).unwrap_or(0);
                ServiceStatus {
                    online: true,
                    pid,
                    model,
                    ctx,
                    slots,
                    active_backend: BackendKind::Cpu,
                    error: multi_warn,
                }
            }
            // 在线但详情不可读（/props 需鉴权且 token 未传/不匹配，或该版本无此端点）。
            None => ServiceStatus {
                online: true,
                pid,
                model: String::new(),
                ctx: 0,
                slots: 0,
                active_backend: BackendKind::Cpu,
                error: if multi_warn.is_empty() {
                    "/props 不可读（需鉴权或暂不可用），模型详情暂缺".to_string()
                } else {
                    multi_warn
                },
            },
        }
    }

    /// 读取 GPU 概要信息（逗号分隔文本，供排错/调试）。
    ///
    /// 架构文档 §11.1 修复根因1 后，UI 改用 `SysPerf`（周期性刷新）展示 GPU；
    /// 本函数**保留**（§11.5 T10：「gpu_info() 保留」）作调试/回退用途，故 `allow(dead_code)`。
    #[allow(dead_code)]
    pub fn gpu_info() -> String {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ]);
        hide_console(&mut cmd);
        let out = cmd.output();
        match out {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
            _ => "未检测到 NVIDIA GPU".into(),
        }
    }

    /// 结构化读取显存信息（nvidia-smi）。解析失败或无 GPU 时返回 None。
    ///
    /// 查询一次同时拿到：`name,memory.total,memory.used,memory.free,utilization.gpu`（§11.3.3）。
    /// - 第 0 列 = GPU 名称；
    /// - 第 1~3 列 = 显存 total / used / free（MB）；
    /// - 第 4 列 = utilization.gpu（GPU 利用率，0~100），**独立**于显存占用（R25）。
    pub fn vram_info() -> Option<VramInfo> {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]);
        hide_console(&mut cmd);
        let out = cmd.output().ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let line = s.lines().next()?.trim();
        Self::parse_vram_info(line)
    }

    /// 纯函数：解析 nvidia-smi 单行 CSV（`name,total,used,free,util`），供 `vram_info()` 与单测共用。
    fn parse_vram_info(line: &str) -> Option<VramInfo> {
        let parts: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
        if parts.len() < 4 {
            return None;
        }
        let gpu_name = parts[0].trim().to_string();
        let total_mb = parts[1].parse::<u64>().ok()?;
        let used_mb = parts[2].parse::<u64>().ok()?;
        let free_mb = parts[3]
            .parse::<u64>()
            .ok()
            .unwrap_or_else(|| total_mb.saturating_sub(used_mb));
        // 第 4 列 utilization.gpu；缺失/解析失败时容错为 0（R25：不混用显存占用）。
        let gpu_util_pct = parts
            .get(4)
            .and_then(|x| x.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 100.0);
        Some(VramInfo {
            total_mb,
            used_mb,
            free_mb,
            gpu_util_pct,
            gpu_name,
        })
    }

    /// 按 llama-server.exe 同目录 DLL 判定后端（转发 gpu_guide）。
    pub fn detect_backend(exe: &str) -> BackendKind {
        gpu_guide::detect_backend(exe)
    }

    /// 读取日志尾部（v1.7.0：seek 尾部固定字节，避免每帧全量读盘 + 等长 char 数组分配）。
    /// 用 4 倍冗余字节窗口覆盖 UTF-8 多字节字符，再按字符边界与行首对齐。
    pub fn log_tail() -> String {
        use std::io::{Read, Seek, SeekFrom};
        const CAP_CHARS: usize = 20_000;
        const TAIL_BYTES: u64 = (CAP_CHARS * 4) as u64;
        let path = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("server.log")))
            .unwrap_or_else(|| PathBuf::from("server.log"));
        let mut file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(_) => return "（暂无日志）".into(),
        };
        let len = match file.metadata() {
            Ok(m) => m.len(),
            Err(_) => return "（暂无日志）".into(),
        };
        let skip = len.saturating_sub(TAIL_BYTES);
        if file.seek(SeekFrom::Start(skip)).is_err() {
            return "（暂无日志）".into();
        }
        let cap = (len - skip) as usize;
        let mut buf = vec![0u8; cap];
        let n = file.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        let text = String::from_utf8_lossy(&buf);
        let chars: Vec<char> = text.chars().collect();
        let total = chars.len();
        if total <= CAP_CHARS {
            return text.into_owned();
        }
        // 从尾部窗口起点前进到最近的行首，避免首行残缺。
        let mut start = total - CAP_CHARS;
        while start < total && chars[start] != '\n' {
            start += 1;
        }
        if start >= total {
            chars[total - CAP_CHARS..].iter().collect()
        } else {
            chars[start + 1..].iter().collect()
        }
    }
}

// ---------- 应用 / 重启闭环（T4） ----------

/// 应用 CUDA 组件包：备份旧 exe -> 解压 -> 校验 4 DLL -> 改 config -> 存盘。
///
/// 返回更新后的 `Config`（调用方据此刷新 UI）；失败时返回可读错误。
/// 备份文件 `llama-server.exe.cpu.bak` 保留，供服务起不来时回退 CPU 版。
///
/// 兼容入口：等同 `apply_cuda_bundle_with_runtime(zip_path, None, cfg)`（形态乙手动路径）。
pub fn apply_cuda_bundle(zip_path: &str, cfg: &Config) -> Result<Config, String> {
    apply_cuda_bundle_with_runtime(zip_path, None, cfg)
}

/// 应用 CUDA 组件包（形态甲全自动，T7 扩展）：解压主 zip -> 若缺运行时 DLL 且提供 runtime zip
/// -> 解压运行时 zip 并 `copy_runtime_dlls()` 补齐 -> 再校验 -> 备份旧 exe -> 替换 server_exe ->
/// `backend="cuda"` -> 存盘。
///
/// - `program_zip`：主程序 zip（含 `llama-server.exe` + `ggml-cuda.dll`）。
/// - `runtime_zip`：可选运行时 zip（`cudart-llama-*.zip`），主 zip 已含全部 4 DLL 时会被跳过。
///
/// 返回更新后的 `Config`；失败返回可读错误。备份 `llama-server.exe.cpu.bak` 保留供回退。
pub fn apply_cuda_bundle_with_runtime(
    program_zip: &str,
    runtime_zip: Option<&str>,
    cfg: &Config,
) -> Result<Config, String> {
    let zip = Path::new(program_zip);
    if !zip.exists() {
        return Err(format!("找不到主程序 zip 文件：{}", program_zip));
    }
    let exe = Path::new(&cfg.server_exe);
    let exe_dir = exe
        .parent()
        .ok_or_else(|| "无法确定主程序目录".to_string())?
        .to_path_buf();

    // 目标目录：cuda_dir 已配置则用之，否则与 exe 同目录
    let target = if !cfg.cuda_dir.trim().is_empty() {
        PathBuf::from(cfg.cuda_dir.trim())
    } else {
        exe_dir.clone()
    };
    std::fs::create_dir_all(&target).map_err(|e| format!("创建 CUDA 组件目录失败：{}", e))?;

    // 备份旧 exe（仅首次；已存在则不覆盖）
    let bak = exe_dir.join("llama-server.exe.cpu.bak");
    if exe.exists() && !bak.exists() {
        std::fs::copy(exe, &bak).map_err(|e| format!("备份旧主程序失败：{}", e))?;
    }

    // 解压主 zip
    gpu_guide::extract_zip(program_zip, &target.to_string_lossy())?;

    // 定位 CUDA 版 llama-server.exe（其父目录应含 ggml-cuda.dll）
    let server = gpu_guide::find_cuda_server(&target)
        .ok_or_else(|| "解压后未找到带 ggml-cuda.dll 的 llama-server.exe，请确认下载的是 CUDA 版资产".to_string())?;
    let server_dir = server
        .parent()
        .ok_or_else(|| "无法确定 CUDA 版主程序目录".to_string())?
        .to_path_buf();
    let server_dir_str = server_dir.to_string_lossy().to_string();

    // 首次校验 4 个必需 DLL
    let mut missing = gpu_guide::verify_cuda_bundle(&server_dir_str)?;
    if !missing.is_empty() {
        // 主 zip 缺运行时 DLL -> 尝试用运行时 zip 补齐（T7）
        if let Some(rt) = runtime_zip {
            let rt_path = Path::new(rt);
            if rt_path.exists() {
                // 解压运行时 zip 到临时子目录，找到含 cudart64_12.dll 的目录后复制补进 server 目录
                let tmp = target.join("_runtime_tmp");
                let _ = std::fs::remove_dir_all(&tmp);
                gpu_guide::extract_zip(rt, &tmp.to_string_lossy())?;
                if let Some(rt_dir) = find_runtime_dir(&tmp) {
                    let _ = copy_runtime_dlls(&rt_dir.to_string_lossy(), &server_dir_str)?;
                }
                let _ = std::fs::remove_dir_all(&tmp);
            }
        }
        // 重新校验
        missing = gpu_guide::verify_cuda_bundle(&server_dir_str)?;
        if !missing.is_empty() {
            return Err(format!(
                "解压后仍缺少 CUDA 运行时 DLL：{}。请确认下载的是完整 CUDA 版（cu12.x）资产，或从 NVIDIA CUDA 12.x 运行时 redistributable 手动补齐（见架构文档）。",
                missing.join("、")
            ));
        }
    }

    // 更新 config 并存盘
    let mut new_cfg = cfg.clone();
    new_cfg.server_exe = server.to_string_lossy().to_string();
    new_cfg.backend = "cuda".to_string();
    new_cfg.save().map_err(|e| format!("保存配置失败：{}", e))?;

    Ok(new_cfg)
}

/// 复制 CUDA 运行时 DLL（cudart64_12 / cublas64_12 / cublasLt64_12）从 `src_dir` 到 `dest_dir`。
///
/// 只复制存在的 DLL（容错），返回已复制的 DLL 清单；`dest_dir` 不存在时自动创建。
pub fn copy_runtime_dlls(src_dir: &str, dest_dir: &str) -> Result<Vec<String>, String> {
    let src = Path::new(src_dir);
    let dest = Path::new(dest_dir);
    std::fs::create_dir_all(dest).map_err(|e| format!("创建 CUDA 组件目录失败：{}", e))?;
    let runtime = ["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"];
    let mut copied: Vec<String> = Vec::new();
    for dll in runtime {
        let s = src.join(dll);
        if s.exists() {
            let d = dest.join(dll);
            std::fs::copy(&s, &d).map_err(|e| format!("复制运行时 DLL {} 失败：{}", dll, e))?;
            copied.push(dll.to_string());
        }
    }
    Ok(copied)
}

/// 在解压后的运行时 zip 目录中递归定位含 `cudart64_12.dll` 的目录。
fn find_runtime_dir(dir: &Path) -> Option<PathBuf> {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if d.join("cudart64_12.dll").exists() {
            return Some(d);
        }
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            }
        }
    }
    None
}

/// 定位 CPU 版备份对应的 `llama-server.exe`（供自动回退，设计 R6）。
///
/// 备份在应用时生成于 `llama-server.exe.cpu.bak`（与原 CPU exe 同目录）。
/// CUDA 版 exe 可能位于 zip 子目录，因此从当前 server_exe 的父目录向上搜索
/// 最多 3 层，找到同时存在 `.cpu.bak` 与 `llama-server.exe` 的目录即返回。
pub fn find_cpu_backup(server_exe: &str) -> Option<PathBuf> {
    let mut dir = Path::new(server_exe).parent()?.to_path_buf();
    for _ in 0..3 {
        let bak = dir.join("llama-server.exe.cpu.bak");
        if bak.exists() {
            let cpu_exe = dir.join("llama-server.exe");
            if cpu_exe.exists() {
                return Some(cpu_exe);
            }
        }
        dir = dir.parent()?.to_path_buf();
    }
    None
}

/// v1.7.14：判断主模型与 mmproj（视觉投影器）是否配套。
///
/// llama.cpp 要求 mmproj 与主模型的 n_embd 严格匹配（如
/// `Qwen3VL-4B-Instruct-Q4_K_M.gguf` ↔ `mmproj-Qwen3VL-4B-Instruct-F16.gguf`）。
/// 若把全局配置的 mmproj 无条件附加到**任何**模型上，切换到不配套的模型（如纯文本
/// `Spark-X2.6-4B`）会出现 `mismatch between text model and mmproj` 启动失败。
/// 本函数用两条启发式判定配套：
///   1. 同一父目录（Hugging Face 标准布局：主模型与 mmproj 同仓库）；
///   2. 文件名系列匹配（mmproj 去 `mmproj-` 前缀与量化/精度后缀后的系列串，出现在主模型文件名中）。
pub fn mmproj_matches_model(mmproj: &str, model: &str) -> bool {
    let mp = Path::new(mmproj);
    let m = Path::new(model);
    if mp.parent().is_some() && mp.parent() == m.parent() {
        return true;
    }
    let m_name = m
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let series = strip_mmproj_series(mp.file_name().and_then(|s| s.to_str()).unwrap_or(""));
    !series.is_empty() && m_name.contains(&series)
}

/// 提取 mmproj 文件名中的模型系列串（小写）。
///
/// `mmproj-Qwen3VL-4B-Instruct-F16.gguf` → `qwen3vl-4b-instruct`。
/// 依次去掉 `mmproj-` 前缀、`.gguf` 后缀、以及尾部精度/量化后缀（`-F16`/`-f16`/`-bf16` 等）。
fn strip_mmproj_series(file_name: &str) -> String {
    let base = file_name
        .strip_prefix("mmproj-")
        .or_else(|| file_name.strip_prefix("MMPROJ-"))
        .unwrap_or(file_name);
    let base = base.strip_suffix(".gguf").unwrap_or(base);
    let mut series = base.to_lowercase();
    const PRECISION_SUFFIXES: &[&str] = &[
        "-f16", "-bf16", "-fp16", "-q8_0", "-q6_k", "-q5_k_m", "-q5_k_s", "-q4_k_m", "-q4_k_s",
        "-q4_0", "-q4_1", "-q3_k_m", "-iq4_xs", "-iq3_xxs", "-iq2_xxs",
    ];
    for s in PRECISION_SUFFIXES {
        if series.ends_with(s) {
            series.truncate(series.len() - s.len());
            break;
        }
    }
    series.trim_end_matches('-').to_string()
}

// ---------- 单元测试（回归守卫：显存降级核心） ----------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- S2-5：`effective_ngl` 单一入口的行为等价性（原先 UI 内联一份 + auto_ngl 一份） ----

    #[test]
    fn s2_effective_ngl_guard_off_returns_user_value() {
        // 守卫关闭 / 后端非 CUDA -> 一律用户配置值，即便显存很紧也不降级。
        let cfg = Config {
            n_gpu_layers: 33,
            auto_vram_guard: false,
            ..Config::default()
        };
        let vram = VramInfo {
            total_mb: 6144,
            used_mb: 6000,
            free_mb: 144,
            ..Default::default()
        };
        for backend in [BackendKind::Cuda, BackendKind::Cpu] {
            assert_eq!(
                effective_ngl(&cfg, 4200, backend, Some(&vram)),
                33,
                "守卫关闭必须回退用户值（backend={backend:?}）"
            );
        }
        // 后端非 CUDA 时即使守卫开启也不降级（与 update_backend 旧内联逻辑一致）。
        let guard_on = Config {
            n_gpu_layers: 33,
            auto_vram_guard: true,
            ..Config::default()
        };
        assert_eq!(effective_ngl(&guard_on, 4200, BackendKind::Cpu, Some(&vram)), 33);
    }

    #[test]
    fn s2_effective_ngl_without_vram_returns_user_value() {
        // 守卫开启但取不到显存（nvidia-smi 不可用）-> 不降级，尊重用户 -1 全卸载。
        let cfg = Config {
            n_gpu_layers: -1,
            auto_vram_guard: true,
            ..Config::default()
        };
        assert_eq!(effective_ngl(&cfg, 4200, BackendKind::Cuda, None), -1);
    }

    #[test]
    fn s2_effective_ngl_matches_effective_gpu_layers() {
        // 守卫开启且有显存 -> 结果必须与直接调用 effective_gpu_layers 完全一致
        // （估算公式一行未改，只去掉重复实现）。
        let cfg = Config {
            n_gpu_layers: 33,
            auto_vram_guard: true,
            n_ctx: 8192,
            vram_reserve_mb: 512,
            ..Config::default()
        };
        let vram = VramInfo {
            total_mb: 6144,
            used_mb: 2068,
            free_mb: 4076,
            ..Default::default()
        };
        for size_mb in [537u64, 4200] {
            let want = effective_gpu_layers(
                size_mb,
                cfg.n_ctx,
                Some(&vram),
                cfg.vram_reserve_mb.max(0) as u64,
            );
            assert_eq!(
                effective_ngl(&cfg, size_mb, BackendKind::Cuda, Some(&vram)),
                want,
                "size_mb={size_mb} 与 effective_gpu_layers 不一致"
            );
        }
    }

    // R2-P1-03：锁中毒时必须恢复内部值，不能像 `if let Ok` 那样静默跳过。
    #[test]
    fn lock_child_recovers_from_poison() {
        let m: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let m2 = Arc::clone(&m);
        // 子线程持锁时 panic，制造真实的 poison 状态。
        let joined = std::thread::spawn(move || {
            let _guard = m2.lock().unwrap();
            panic!("模拟持锁线程 panic");
        })
        .join();
        assert!(joined.is_err(), "前置条件：子线程应 panic");
        assert!(m.is_poisoned(), "前置条件：锁应处于中毒状态");
        assert!(m.lock().is_err(), "原生 lock() 在中毒后应返回 PoisonError");
        // recovery：必须能取回 guard 与内部值（对应 start() 保存新 child 的路径）。
        let guard = lock_child(&m);
        assert!(guard.is_none(), "recovery 后内部值应完整保留");
        drop(guard);
        let mut guard = lock_child(&m);
        *guard = None;
    }

    #[test]
    fn auxiliary_gguf_files_are_excluded() {
        assert!(is_auxiliary_gguf("mmproj-F32.gguf"));
        assert!(is_auxiliary_gguf("Qwen-VL-MMProj-Q8_0.gguf"));
        assert!(is_auxiliary_gguf("GGML-VOCAB-qwen35.gguf"));
        assert!(!is_auxiliary_gguf("Qwen3.5-4B-Q8_0.gguf"));
    }

    // v1.7.4：MTP（多令牌预测/投机解码）草稿模型不能作为主模型（llama-server 以
    // 0xc0000005 崩溃）。ggml-org 约定命名为 `mtp-*.gguf`；**不得误伤合法主模型**
    // （Qwen4-35B-A3B 主模型与草稿模型共享 `qwen4exp` 架构，只能按文件名区分）。
    #[test]
    fn auxiliary_gguf_mtp_draft_files_are_excluded() {
        // MTP 草稿模型：命中文件名约定 -> auxiliary（扫描/主模型下拉框剔除）。
        assert!(is_auxiliary_gguf("mtp-Qwen4-35B-A3B-BF16.gguf"));
        assert!(is_auxiliary_gguf("MTP-Qwen4-35B-A3B-BF16.gguf"), "大小写不敏感");
        assert!(is_auxiliary_gguf("Qwen4-35B-A3B-mtp-draft.gguf"), "含 -mtp- 变体");
        // 合法主模型：即使共享 qwen4exp 架构也绝不能误伤。
        assert!(!is_auxiliary_gguf("Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"));
        assert!(!is_auxiliary_gguf("Qwen3.5-0.8B-Q4_0.gguf"));
    }

    #[test]
    fn ngl_full_offload_for_small_model() {
        // 0.8B（537MB），空闲约 4GB -> 应全量卸载（-1）
        let vram = VramInfo { total_mb: 6144, used_mb: 2068, free_mb: 4076, ..Default::default() };
        let ngl = effective_gpu_layers(537, 8192, Some(&vram), 512);
        assert_eq!(ngl, -1, "0.8B 应全量卸载，实际 {}", ngl);
    }

    #[test]
    fn ngl_mixed_offload_for_4b_q8() {
        // 4B-Q8_0（4.2GB），空闲约 4GB -> 自动混合卸载 20~28 层
        let vram = VramInfo { total_mb: 6144, used_mb: 2068, free_mb: 4076, ..Default::default() };
        let ngl = effective_gpu_layers(4200, 8192, Some(&vram), 512);
        assert!((20..=28).contains(&ngl), "4B-Q8_0 应降为 20~28 层，实际 {}", ngl);
    }

    #[test]
    fn ngl_fallback_cpu_when_no_vram() {
        // 无显存信息（nvidia-smi 不可用）-> 回退 CPU（0 层）
        let ngl = effective_gpu_layers(4200, 8192, None, 512);
        assert_eq!(ngl, 0, "无显存信息应回退 CPU");
    }

    // ---------- build_server_args：高级参数命令行组装（§13 / strata 对齐） ----------

    fn base_cfg() -> Config {
        Config {
            server_exe: "llama-server.exe".into(),
            models_dir: ".".into(),
            port: 8080,
            n_ctx: 65536,
            n_gpu_layers: -1,
            api_bind_host: "127.0.0.1".into(),
            ..Default::default()
        }
    }

    #[test]
    fn args_default_only_core_plus_reasoning_off() {
        // 全默认配置：只应出现核心参数 + --reasoning off，绝不追加高级参数。
        let cfg = base_cfg();
        let a = ServiceManager::build_server_args("m.gguf", &cfg, -1);
        assert_eq!(a[0], "-m");
        assert_eq!(a[1], "m.gguf");
        assert_eq!(a[3], "127.0.0.1");
        assert_eq!(a[5], "8080");
        assert_eq!(a[7], "65536");
        assert_eq!(a[9], "-1");
        // 核心 10 项 + --reasoning 2 项 = 12
        assert_eq!(a.len(), 12, "默认配置仅 12 项，实际 {:?}", a);
        assert_eq!(a[10], "--reasoning");
        assert_eq!(a[11], "off");
        // 高级参数一律不出现在默认参数里
        for banned in ["-np", "-t", "-b", "-ub", "--flash-attn", "-ctk", "-ctv", "-cmoe", "-ncmoe", "--spec-type", "--spec-draft-model", "--spec-draft-n-max"] {
            assert!(!a.iter().any(|x| x == banned), "默认配置不应含 {}，实际 {:?}", banned, a);
        }
    }

    #[test]
    fn args_include_all_advanced_when_set() {
        let cfg = Config {
            parallel_slots: 4,
            threads: 12,
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: "on".into(),
            cache_type_k: "q8_0".into(),
            cache_type_v: "q4_0".into(),
            cpu_moe: true,
            n_cpu_moe: 8,
            spec_type: "draft-mtp".into(),
            spec_draft_model: "draft.gguf".into(),
            spec_draft_n_max: 4,
            reasoning: "on".into(),
            ..base_cfg()
        };
        let a = ServiceManager::build_server_args("m.gguf", &cfg, 24);
        let has = |k: &str, v: &str| a.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has("-np", "4"), "{:?}", a);
        assert!(has("-t", "12"), "{:?}", a);
        assert!(has("-b", "2048"), "{:?}", a);
        assert!(has("-ub", "512"), "{:?}", a);
        assert!(has("--flash-attn", "on"), "{:?}", a);
        assert!(has("-ctk", "q8_0"), "{:?}", a);
        assert!(has("-ctv", "q4_0"), "{:?}", a);
        assert!(has("-ncmoe", "8"), "{:?}", a);
        assert!(has("--spec-type", "draft-mtp"), "{:?}", a);
        assert!(has("--spec-draft-model", "draft.gguf"), "{:?}", a);
        assert!(has("--spec-draft-n-max", "4"), "{:?}", a);
        assert!(has("--reasoning", "on"), "{:?}", a);
        assert!(a.contains(&"-cmoe".to_string()), "cpu_moe 应输出裸开关 -cmoe，{:?}", a);
    }

    #[test]
    fn args_spec_type_none_suppressed() {
        // spec_type == "none"（或空）不追加 --spec-type，其余高级参数照常。
        let cfg = Config { spec_type: "none".into(), spec_draft_model: "d.gguf".into(), ..base_cfg() };
        let a = ServiceManager::build_server_args("m.gguf", &cfg, -1);
        assert!(!a.iter().any(|x| x == "--spec-type"), "spec_type=none 不应含 --spec-type，{:?}", a);
        assert!(a.windows(2).any(|w| w[0] == "--spec-draft-model" && w[1] == "d.gguf"), "{:?}", a);
    }

    // ---------- v1.7.11：多模态视觉投影器（--mmproj） ----------

    /// 配置 mmproj 且主模型与 mmproj 配套（同仓库目录）时追加 `--mmproj <path>`。
    #[test]
    fn args_mmproj_appended_when_set() {
        let cfg = Config {
            mmproj: r"D:\x\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf".into(),
            ..base_cfg()
        };
        // 主模型与 mmproj 同目录（HF 标准布局）→ 配套。
        let a = ServiceManager::build_server_args(
            r"D:\x\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            &cfg,
            -1,
        );
        assert!(
            a.windows(2).any(|w| w[0] == "--mmproj" && w[1] == r"D:\x\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"),
            "应含 --mmproj <path>，实际 {:?}",
            a
        );
    }

    /// v1.7.14：配置了 mmproj，但主模型与 mmproj 不配套（如纯文本模型）→ 不追加 --mmproj，
    /// 按纯文本启动，避免 n_embd mismatch 启动失败。
    #[test]
    fn args_mmproj_skipped_when_model_not_matching() {
        let cfg = Config {
            mmproj: r"D:\x\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf".into(),
            ..base_cfg()
        };
        // 不同目录 + 文件名系列不含 mmproj 系列 → 不配套。
        let a = ServiceManager::build_server_args(
            r"D:\other\Spark-X2.6-4B-Q4_K_M.gguf",
            &cfg,
            -1,
        );
        assert!(
            !a.iter().any(|x| x == "--mmproj"),
            "不配套模型不应含 --mmproj，{:?}",
            a
        );
    }

    /// 未配置 mmproj（默认空）时命令行绝不含 --mmproj（保持既有行为）。
    #[test]
    fn args_mmproj_absent_when_empty() {
        let cfg = base_cfg();
        assert_eq!(cfg.mmproj, "", "默认应空");
        let a = ServiceManager::build_server_args("m.gguf", &cfg, -1);
        assert!(!a.iter().any(|x| x == "--mmproj"), "空 mmproj 不应含 --mmproj，{:?}", a);
    }

    /// v1.7.16：取消「使用视觉投影器」= 强制纯文本——即使模型与 mmproj 配套
    /// 也不追加 --mmproj。
    #[test]
    fn args_mmproj_skipped_when_use_mmproj_off() {
        let cfg = Config {
            mmproj: r"D:\x\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf".into(),
            use_mmproj: false,
            ..base_cfg()
        };
        // 模型与 mmproj 同目录（配套），但开关关闭 → 仍强制纯文本。
        let a = ServiceManager::build_server_args(
            r"D:\x\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            &cfg,
            -1,
        );
        assert!(
            !a.iter().any(|x| x == "--mmproj"),
            "use_mmproj=false 时不应含 --mmproj（强制纯文本），{:?}",
            a
        );
    }

    // ---------- v1.7.14：mmproj 配套判定 ----------

    #[test]
    fn mmproj_matches_same_dir_true() {
        assert!(mmproj_matches_model(
            r"D:\models\Qwen_Qwen3-VL-4B-Instruct-GGUF\mmproj-Qwen3VL-4B-Instruct-F16.gguf",
            r"D:\models\Qwen_Qwen3-VL-4B-Instruct-GGUF\Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        ));
    }

    #[test]
    fn mmproj_matches_series_fallback_true() {
        // 不同目录，但文件名系列匹配（mmproj 系列出现在主模型名中）。
        assert!(mmproj_matches_model(
            r"D:\mm\mmproj-Qwen3VL-4B-Instruct-F16.gguf",
            r"D:\models\Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        ));
    }

    #[test]
    fn mmproj_not_match_unrelated_model() {
        // 不同目录 + 系列不匹配（纯文本模型）→ 不配套。
        assert!(!mmproj_matches_model(
            r"D:\mm\mmproj-Qwen3VL-4B-Instruct-F16.gguf",
            r"D:\models\Spark-X2.6-4B-Q4_K_M.gguf",
        ));
    }

    #[test]
    fn mmproj_matches_empty_model_false() {
        // 空主模型路径 / 空 mmproj → 不配套（安全兜底，不追加）。
        assert!(!mmproj_matches_model("", ""));
        assert!(!mmproj_matches_model(r"D:\mm\mmproj-Qwen3VL-4B-Instruct-F16.gguf", ""));
    }

    // ---------- 以下为 QA 独立验证补充的边界用例（不修改既有测试） ----------

    /// L3 兜底：free 极小（300MB < reserve 512MB）-> 预算为 0 -> 本函数返回 0
    /// （v1.5.0 起 L3 仅告警不阻断：resolve_ngl 会回退用户配置 + 告警，start() 一律放行），
    /// 重点：**绝不为负、绝不超界**。
    #[test]
    fn qa_ngl_l3_fallback_tiny_free_never_negative() {
        let vram = VramInfo { total_mb: 6144, used_mb: 5844, free_mb: 300, ..Default::default() };
        let ngl = effective_gpu_layers(4200, 8192, Some(&vram), 512);
        assert!(ngl >= 0, "free<reserve 时不得为负，实际 {}", ngl);
        assert!(ngl <= 35, "不得返回超过 36 层的正数，实际 {}", ngl);
        assert_eq!(ngl, 0, "free(300) 远小于 reserve(512) 应回退 0 层");
    }

    /// free = 0（显存耗尽）-> 0 层，不得为负。
    #[test]
    fn qa_ngl_zero_free_returns_zero() {
        let vram = VramInfo { total_mb: 6144, used_mb: 6144, free_mb: 0, ..Default::default() };
        let ngl = effective_gpu_layers(4200, 8192, Some(&vram), 512);
        assert_eq!(ngl, 0, "free=0 应回退 0 层");
    }

    /// reserve 超过 free（保护阈值过大）-> 预算饱和为 0，不得为负 / 不 panic。
    #[test]
    fn qa_ngl_reserve_exceeds_free_saturates() {
        let vram = VramInfo { total_mb: 6144, used_mb: 2000, free_mb: 4144, ..Default::default() };
        let ngl = effective_gpu_layers(4200, 8192, Some(&vram), 8192);
        assert!(ngl >= 0, "reserve>free 不得为负，实际 {}", ngl);
        assert!(ngl <= 35, "不得超界，实际 {}", ngl);
    }

    /// 上界：超大显存 + 小模型 -> -1（全卸载），不得返回 >36 的正数。
    #[test]
    fn qa_ngl_upper_bound_full_offload() {
        let vram = VramInfo { total_mb: 49152, used_mb: 0, free_mb: 49152, ..Default::default() };
        let ngl = effective_gpu_layers(537, 8192, Some(&vram), 512);
        assert_eq!(ngl, -1, "超大显存小模型应全量卸载 -1，实际 {}", ngl);
    }

    /// 中间值：free 恰好满足全量 -> -1；比全量略少 -> 正数（混合），保证单调、无突变。
    #[test]
    fn qa_ngl_monotonic_boundary() {
        // 4B 模型，n_ctx=8192：kv=573, compute=400
        // 全量需要 ≈ 36*116.67+573+400+512 ≈ 5686MB
        let enough = VramInfo { total_mb: 8192, used_mb: 0, free_mb: 6000, ..Default::default() };
        assert_eq!(effective_gpu_layers(4200, 8192, Some(&enough), 512), -1);
        let short = VramInfo { total_mb: 8192, used_mb: 3000, free_mb: 5192, ..Default::default() };
        let ngl = effective_gpu_layers(4200, 8192, Some(&short), 512);
        assert!(ngl > 0 && ngl < 36, "略不足时应为 1~35 的正数混合卸载，实际 {}", ngl);
    }

    /// O1：CUDA + 守卫开启 + nvidia-smi 不可用 -> 不降级、尊重用户配置、附 warn、不拒绝。
    #[test]
    fn resolve_ngl_no_vram_uses_config_and_warns() {
        let cfg = Config {
            server_exe: r"D:\llama.cpp-master\build\bin\llama-server.exe".into(),
            models_dir: r"D:\llama.cpp-master\models".into(),
            port: 8080,
            n_ctx: 8192,
            n_gpu_layers: -1,
            backend: "auto".into(),
            api_token_enc: None,
            cuda_dir: String::new(),
            vram_reserve_mb: 512,
            auto_vram_guard: true,
            download_mirrors: Vec::new(),
            default_release_tag: crate::gpu_guide::DEFAULT_RELEASE_TAG.to_string(),
            sysperf_refresh_ms: 2000,
            api_enabled: false,
            api_token: String::new(),
            api_bind_host: "127.0.0.1".into(),
            parallel_slots: 0,
            threads: 0,
            batch_size: 0,
            ubatch_size: 0,
            flash_attn: String::new(),
            cache_type_k: String::new(),
            cache_type_v: String::new(),
            cpu_moe: false,
            n_cpu_moe: 0,
            spec_type: String::new(),
            spec_draft_model: String::new(),
            spec_draft_n_max: 0,
            reasoning: "off".into(),
            mmproj: String::new(),
            use_mmproj: true,
        };
        let (ngl, hint, downgraded) =
            ServiceManager::resolve_ngl(&cfg, r"D:\models\m.gguf", BackendKind::Cuda, None);
        assert_eq!(ngl, -1, "无显存信息应尊重用户配置（-1 全卸载）");
        assert!(hint.is_some(), "应附带 warn 提示");
        assert!(!downgraded, "不应标记为降级（从而 start() 不会拒绝启动）");
    }

    /// v1.5.0（用户反馈「显卡溢出但以前能启动」）：CUDA + 守卫开启 + 有显存信息，
    /// 但模型装不下任何层（effective_gpu_layers 返回 0）时，**不再返回 0（CPU 强退）**，
    /// 而应回退到用户配置的 n_gpu_layers（-1）并仅告警（downgraded=true）——start() 据此放行。
    #[test]
    fn resolve_ngl_zero_layers_falls_back_to_config_and_warns() {
        let cfg = Config {
            server_exe: r"D:\llama.cpp-master\build\bin\llama-server.exe".into(),
            models_dir: r"D:\llama.cpp-master\models".into(),
            port: 8080,
            n_ctx: 8192,
            n_gpu_layers: -1,
            backend: "auto".into(),
            api_token_enc: None,
            cuda_dir: String::new(),
            vram_reserve_mb: 512,
            auto_vram_guard: true,
            download_mirrors: Vec::new(),
            default_release_tag: crate::gpu_guide::DEFAULT_RELEASE_TAG.to_string(),
            sysperf_refresh_ms: 2000,
            api_enabled: false,
            api_token: String::new(),
            api_bind_host: "127.0.0.1".into(),
            parallel_slots: 0,
            threads: 0,
            batch_size: 0,
            ubatch_size: 0,
            flash_attn: String::new(),
            cache_type_k: String::new(),
            cache_type_v: String::new(),
            cpu_moe: false,
            n_cpu_moe: 0,
            spec_type: String::new(),
            spec_draft_model: String::new(),
            spec_draft_n_max: 0,
            reasoning: "off".into(),
            mmproj: String::new(),
            use_mmproj: true,
        };
        // free 极小 → effective_gpu_layers 必为 0（连 1 层都放不下）。
        let vram = VramInfo { total_mb: 6144, used_mb: 5600, free_mb: 544, ..Default::default() };
        let (ngl, hint, downgraded) =
            ServiceManager::resolve_ngl(&cfg, r"D:\models\m.gguf", BackendKind::Cuda, Some(&vram));
        assert_eq!(ngl, -1, "装不下任何层时应回退到用户配置（-1），而非 0（CPU 强退）");
        assert!(hint.is_some(), "应附带 warn 提示（不阻断启动）");
        assert!(downgraded, "应标记为降级（供日志/提示区分，但不拒绝启动）");
    }

    // ---------- 形态甲（T7）：运行时 DLL 兜底 ----------

    /// copy_runtime_dlls：只复制存在的 3 个运行时 DLL，目标目录不存在时自动创建。
    #[test]
    fn copy_runtime_dlls_copies_existing_only() {
        let tmp = std::env::temp_dir().join("llama_backend_qa_rt");
        let _ = std::fs::create_dir_all(&tmp);
        let src = tmp.join("src");
        let dest = tmp.join("dest");
        let _ = std::fs::create_dir_all(&src);
        // 只放 2 个 DLL（缺 cublasLt64_12）
        let _ = std::fs::write(src.join("cudart64_12.dll"), b"x");
        let _ = std::fs::write(src.join("cublas64_12.dll"), b"x");
        let copied = copy_runtime_dlls(&src.to_string_lossy(), &dest.to_string_lossy()).unwrap();
        assert_eq!(copied.len(), 2, "应只复制存在的 2 个 DLL，实际 {:?}", copied);
        assert!(dest.join("cudart64_12.dll").exists());
        assert!(dest.join("cublas64_12.dll").exists());
        assert!(!dest.join("cublasLt64_12.dll").exists(), "缺失的 DLL 不应被复制");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ---------- 形态甲（§11.3.3）：vram_info 解析 name/utilization.gpu（R25） ----------

    /// 解析 nvidia-smi 单行：名称/显存/利用率，五列一次拿全（R25：util 与显存占用独立）。
    #[test]
    fn parse_vram_info_extracts_name_and_util() {
        let line = "NVIDIA GeForce GTX 1660 Ti, 6144, 2068, 4076, 23";
        let v = ServiceManager::parse_vram_info(line).expect("应解析成功");
        assert_eq!(v.gpu_name, "NVIDIA GeForce GTX 1660 Ti");
        assert_eq!(v.total_mb, 6144);
        assert_eq!(v.used_mb, 2068);
        assert_eq!(v.free_mb, 4076);
        assert!((v.gpu_util_pct - 23.0).abs() < 0.01, "利用率应为 23，实际 {}", v.gpu_util_pct);
        // R25：显存占用% 必须 = used/total（≈33.7%），绝不复用 utilization.gpu。
        let mem_pct = (v.used_mb as f32 / v.total_mb as f32) * 100.0;
        assert!((mem_pct - 33.66).abs() < 0.1, "显存占用应≈33.7%，实际 {}", mem_pct);
        assert!(mem_pct != v.gpu_util_pct, "显存占用与 GPU 利用率不可混用（R25）");
    }

    /// 解析失败/列不足 -> None（容错）；util 缺失 -> 0 而非 panic。
    #[test]
    fn parse_vram_info_tolerates_malformed() {
        assert!(ServiceManager::parse_vram_info("").is_none());
        assert!(ServiceManager::parse_vram_info("a,b").is_none(), "列不足应返回 None");
        // 缺 utilization.gpu 列 -> 容错为 0，不 panic。
        let v = ServiceManager::parse_vram_info("GTX 1660 Ti, 6144, 2068, 4076").expect("应能解析四列");
        assert_eq!(v.gpu_util_pct, 0.0);
        assert_eq!(v.gpu_name, "GTX 1660 Ti");
    }

    // ---------- v1.4.0（T21）：显存可行性判定 vram_fit_check ----------

    /// 0.8B + 64K（实测可用）：模型 537 + KV 3072 = 3609 <= 6000 - 512 = 5488 -> 通过。
    #[test]
    fn vram_fit_check_08b_64k_passes() {
        assert!(vram_fit_check(537, 3072, 6000, 512));
    }

    /// 0.8B + 128K：537 + 6144 = 6681 > 5488 -> 不通过（实测该档需 KV 量化才勉强，会慢 60 倍）。
    #[test]
    fn vram_fit_check_08b_128k_fails() {
        assert!(!vram_fit_check(537, 6144, 6000, 512));
    }

    /// 4B + 32K 在 6GB 上：4588 + 4096 = 8684 > 5488 -> 不通过（实测触发 fit params 失败）。
    #[test]
    fn vram_fit_check_4b_32k_fails_on_6gb() {
        assert!(!vram_fit_check(4588, 4096, 6000, 512));
    }

    /// 预算饱和：预留 >= 可用时不 panic、不下溢，且必然不通过。
    #[test]
    fn vram_fit_check_reserve_saturates() {
        assert!(!vram_fit_check(100, 100, 200, 500));
        assert!(!vram_fit_check(u64::MAX, u64::MAX, 0, 0));
    }

    // ---------- v1.7.0（P0）：终止决策安全校验 ----------

    /// 仅 llama-server 映像可被终止；未知/其他程序一律拒绝（防误杀）。
    #[test]
    fn terminate_decision_only_llama_server() {
        assert!(ServiceManager::image_name_is_llama_server(Some("llama-server.exe")));
        assert!(ServiceManager::image_name_is_llama_server(Some("LLAMA-SERVER.EXE")));
        assert!(ServiceManager::image_name_is_llama_server(Some("llama-server-cuda.exe")));
        // 其他程序 / 未知 / 查询失败：一律 false（不终止）。
        assert!(!ServiceManager::image_name_is_llama_server(Some("notepad.exe")));
        assert!(!ServiceManager::image_name_is_llama_server(Some("python.exe")));
        assert!(!ServiceManager::image_name_is_llama_server(Some("llama-server-wrapper.exe.bak")));
        assert!(!ServiceManager::image_name_is_llama_server(None));
        assert!(!ServiceManager::image_name_is_llama_server(Some("")));
        assert!(!ServiceManager::image_name_is_llama_server(Some("N/A")));
    }

    /// 模型扫描门槛已降至 8MB（0.5B 小模型可见）。
    #[test]
    fn model_scan_min_bytes_is_8mb() {
        assert_eq!(ServiceManager::MIN_MODEL_BYTES, 8 * 1024 * 1024);
    }

    /// 同一端口多个 LISTENING（IPv4/IPv6 或残留进程）必须全部返回，不能只取第一条。
    #[test]
    fn netstat_parser_returns_all_unique_listeners_on_port() {
        let netstat = "\
  TCP    127.0.0.1:8080         0.0.0.0:0              LISTENING       38368\n\
  TCP    127.0.0.1:8080         0.0.0.0:0              LISTENING       39212\n\
  TCP    127.0.0.1:8080         0.0.0.0:0              LISTENING       39212\n\
  TCP    127.0.0.1:18080        0.0.0.0:0              LISTENING       11111\n\
  TCP    127.0.0.1:9090         127.0.0.1:8080         ESTABLISHED     22222\n";
        assert_eq!(
            ServiceManager::parse_netstat_listeners(netstat, 8080),
            vec![38368, 39212]
        );
        assert!(ServiceManager::parse_netstat_listeners(netstat, 7070).is_empty());
    }

    #[test]
    fn model_path_match_ignores_slash_and_case() {
        assert!(model_path_matches(
            r"D:\Models\Qwen4-35B\model.gguf",
            "d:/models/qwen4-35b/model.gguf"
        ));
        assert!(!model_path_matches(
            r"D:\Models\Qwen4-35B\model.gguf",
            r"D:\Models\Qwen3.5-0.8B-Q4_0.gguf"
        ));
    }

    // ---------- S5-5：start 拆分后的等就绪判定（原埋在 166 行里，零覆盖） ----------

    /// health 不通 → 继续等（最常见的前几秒）。
    #[test]
    fn s5_readiness_not_serving_while_health_fails() {
        assert_eq!(readiness_verdict(false, Vec::new, 100), Readiness::NotServing);
        // 即便端口上真有别的进程，health 不通也先按「继续等」处理。
        assert_eq!(readiness_verdict(false, || vec![999], 100), Readiness::NotServing);
    }

    /// **惰性哨兵**：health 不通时不得去查端口占用（那会每秒起一次 netstat 子进程）。
    ///
    /// 这条是给「重构时手滑把 find_pids_on_port 提到 health 判断之前」准备的——
    /// 我在 S5-5 第一版就犯过这个错，用真实环境根本看不出来（只是启动慢一点）。
    #[test]
    fn s5_readiness_never_probes_ports_when_health_fails() {
        let called = std::cell::Cell::new(false);
        let v = readiness_verdict(false, || {
            called.set(true);
            vec![1, 2, 3]
        }, 100);
        assert_eq!(v, Readiness::NotServing);
        assert!(!called.get(), "health 不通时绝不能去查端口占用（会起 netstat 子进程）");
    }

    /// 占用列表含本次 PID → 真正就绪（v1.7.2 的核心判据）。
    #[test]
    fn s5_readiness_ready_only_when_pid_matches() {
        assert_eq!(readiness_verdict(true, || vec![100], 100), Readiness::Ready);
        assert_eq!(
            readiness_verdict(true, || vec![7, 100, 9], 100),
            Readiness::Ready,
            "列表里混有别的 PID 也不影响，只要含本次 PID"
        );
    }

    /// 占用列表非空但不含本次 PID → 立刻报「端口被别的进程占着」，不白等 40 秒。
    #[test]
    fn s5_readiness_foreign_owner_when_pid_absent() {
        assert_eq!(
            readiness_verdict(true, || vec![999], 100),
            Readiness::ForeignOwner
        );
        assert_eq!(
            readiness_verdict(true, || vec![1, 2], 100),
            Readiness::ForeignOwner
        );
    }

    /// 占用列表为空（netstat 不可用）→ 退回 /props 比对。
    #[test]
    fn s5_readiness_falls_back_to_props_when_no_owners() {
        assert_eq!(
            readiness_verdict(true, Vec::new, 100),
            Readiness::NeedPropsFallback
        );
    }
}
