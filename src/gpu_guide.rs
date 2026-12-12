//! GPU 加速「小白引导」核心模块。
//!
//! 职责：
//! - 定义后端类型 `BackendKind` 与引导状态机 `GuideState`；
//! - 检测 llama-server 当前是 CPU / CUDA / Vulkan 版（按同目录 DLL 判断）；
//! - 校验 CUDA 运行时 4 件套是否齐全（并拒绝 cu13.x，见架构文档 §1.2）；
//! - 扫描用户下载目录定位 CUDA 版 zip；
//! - 打开官方 Releases 下载页（`explorer.exe`）；
//! - 用 Windows 内置 `powershell Expand-Archive` 解压（零新增 crate）；
//! - **形态甲（T6）**：全自动下载——多镜像自动切换 + 流式进度 + 停滞看门狗 + 磁盘检查。
//!
//! 全部系统调用仅限 `explorer.exe` 与 `powershell`；网络下载用现有 `ureq 2.x`（零新增 crate）。
//! URL / 文件名模式集中为常量便于维护。

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::settings::Config;

// ---------- 集中常量（便于后续维护，不散落硬编码） ----------

/// llama.cpp 官方 GitHub Releases 页（用户在此下载 cu12.x 资产）。
pub const RELEASE_PAGE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases";

/// CUDA 版 zip 的匹配特征（文件名小写后判断）。
/// 官方资产形如 `llama-<tag>-bin-win-cuda-<ver>-x64.zip`，因此只需命中 `llama`+`win-cuda`+`.zip`。
pub const ZIP_HINT_LLAMA: &str = "llama";
pub const ZIP_HINT_CUDA: &str = "win-cuda";
pub const ZIP_HINT_EXT: &str = ".zip";
/// 严禁 cu13（Turing sm_75 不支持 CUDA 13.x 编译产物，见架构文档 §1.2）。
pub const ZIP_BAD_CU13: &str = "cu13";

// ---------- 全自动下载（形态甲 · T6）常量 ----------

/// 默认 release tag。
///
/// 主理人实测确认：`b12977`（nightly；正式版资产里没有 CUDA 包，CUDA 资产只在 nightly release）。
/// 集中定义，便于后续升级改版本；主包命名模板含 tag，运行时包模板不含 tag。
pub const DEFAULT_RELEASE_TAG: &str = "b12977";

/// CUDA 版本（资产名**不带** `cu` 前缀；llama.cpp 目前唯一发布的 12.x 就是 12.4）。
pub const CUDA_VER: &str = "12.4";

/// 主程序 zip 命名模板（**含 tag**）：`llama-<tag>-bin-win-cuda-<ver>-x64.zip`。
pub const PROGRAM_ZIP_FMT: &str = "llama-{tag}-bin-win-cuda-{ver}-x64.zip";

/// 运行时 zip 命名模板（**不含 tag**）：`cudart-llama-bin-win-cuda-<ver>-x64.zip`。
pub const RUNTIME_ZIP_FMT: &str = "cudart-llama-bin-win-cuda-{ver}-x64.zip";

/// 镜像前缀列表。空串 = GitHub 官方直连（中国大陆不稳定，优先走镜像）。
/// 每个前缀直接拼在完整 github.com URL 前面（ghproxy 风格）。
pub const DOWNLOAD_MIRRORS: [&str; 5] = [
    "",                      // 官方 GitHub（直连）
    "https://ghfast.top/",   // ghfast（国内常用，支持断点）
    "https://gh-proxy.com/", // gh-proxy
    "https://ghproxy.net/",  // ghproxy.net（支持断点续传）
    "https://ghproxy.com/",  // ghproxy（老牌）
];

/// TCP 连接超时（20s）。
pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);
/// 单文件总时长上限（30 分钟）。
pub const OVERALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1800);
/// 60s 无字节进展 -> 视为停滞，删除 .part 并切换下一镜像。
pub const STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// S5-2（QA P4）：把 mpsc 的两种「没拿到数据」翻成用户文案。
///
/// 原先两者共用一个 `Err(_)` 分支，读线程 panic 后 tx 断开会被报成
/// 「下载停滞超过 60 秒」，把用户引去查网络——而实际是线程死了。
/// 断连 = 写端已消失（panic 或提前 return），与「连接卡住不动」是两回事。
fn recv_error_text(
    e: &std::sync::mpsc::RecvTimeoutError,
    stall: std::time::Duration,
) -> String {
    match e {
        std::sync::mpsc::RecvTimeoutError::Disconnected => {
            "下载线程意外终止（未收到正常结束信号），请重试；如反复失败请查看日志。"
                .to_string()
        }
        std::sync::mpsc::RecvTimeoutError::Timeout => format!(
            "下载停滞超过 {} 秒（网络连接中断或被拦截），已切换镜像源。",
            stall.as_secs()
        ),
    }
}

/// 下载前目标盘需满足的最小剩余空间（MB）。
/// 主 zip 150-250MB + 运行时 zip（几十 MB）+ 解压后体积 + 500MB 余量。
pub const MIN_DISK_FREE_MB: u64 = 1100;

/// 有效 zip 的最小体积下限（1MB），用于拦截「镜像返回 HTML / 空文件」等误下。
pub const MIN_ZIP_SIZE: u64 = 1024 * 1024;

/// CUDA 后端必需的核心 DLL。
pub const DLL_CUDA_BACKEND: &str = "ggml-cuda.dll";
/// CUDA 运行时 DLL 清单（与 cu12.x 匹配）。
pub const REQUIRED_DLLS: [&str; 4] = [
    "ggml-cuda.dll",
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
];

// ---------- 后端类型 ----------

/// llama-server 后端类型（按同目录 DLL 判断）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendKind {
    #[default]
    Cpu,
    Cuda,
    Vulkan,
}

impl BackendKind {
    /// 中文标签，用于 UI 展示。
    pub fn label(&self) -> &'static str {
        match self {
            BackendKind::Cpu => "CPU",
            BackendKind::Cuda => "CUDA",
            BackendKind::Vulkan => "Vulkan",
        }
    }
}

// ---------- 引导状态机 ----------

/// GPU 加速引导状态机（驱动设置页 5 步向导与动作可用性）。
///
/// 状态流转（与架构文档 §9.3 / §10.4 对应）：
/// - 启动 -> Unchecked；
/// - 进入引导 -> Detecting；
/// - 检测到 CPU/缺 DLL -> MissingCuda；检测到 CUDA 组件 -> Ready；
/// - 点「一键启用」-> Downloading（下载/解压/校验/应用/重启全自动）-> Active；
/// - 点「解压并应用」-> Applying -> Applied（校验通过+config 已更新）；
/// - 点「重启服务」+ /props 探活通过 -> Active；
/// - 任何一步失败 -> Error（可重试回到 Ready / MissingCuda）。
#[derive(Clone, Debug, PartialEq)]
pub enum GuideState {
    Unchecked,
    Detecting,
    MissingCuda,
    /// 一键启用进行中（下载/解压/校验/应用/重启）。进度由 `StationApp.dl_progress` 提供。
    Downloading,
    Ready,
    Applying,
    Applied,
    Active,
    Error(String),
}

impl GuideState {
    /// 状态中文标签。
    pub fn label(&self) -> String {
        match self {
            GuideState::Unchecked => "未检测".to_string(),
            GuideState::Detecting => "检测中".to_string(),
            GuideState::MissingCuda => "缺 CUDA 组件".to_string(),
            GuideState::Downloading => "一键启用中".to_string(),
            GuideState::Ready => "组件就绪".to_string(),
            GuideState::Applying => "应用/重启中".to_string(),
            GuideState::Applied => "已应用".to_string(),
            GuideState::Active => "已生效".to_string(),
            GuideState::Error(_) => "出错了".to_string(),
        }
    }
}

// ---------- 全自动下载（形态甲 · T6）类型 ----------

/// 下载阶段（后台线程写，UI 每帧轮询读，不经过 mpsc，避免刷屏）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DownloadStage {
    #[default]
    /// 构造候选 URL / 检查磁盘。
    Resolving,
    /// 下载主 zip。
    ProgramZip,
    /// 下载运行时 zip（按需）。
    RuntimeZip,
    /// 解压。
    Extracting,
    /// 校验 4 DLL + 防 cu13。
    Verifying,
    /// 备份/替换/改 config。
    Applying,
    /// 重启服务。
    Restarting,
    /// 完成。
    Done,
}

/// 下载进度快照（`Arc<Mutex<..>>` 共享，UI 每帧读）。
#[derive(Clone, Debug, Default)]
pub struct DownloadProgress {
    pub stage: DownloadStage,
    /// 当前镜像名。
    pub mirror_label: String,
    /// 当前尝试 URL。
    pub url: String,
    /// 文件标签：「主程序包」/「运行时包」。
    pub file_label: String,
    pub done_bytes: u64,
    /// 0 = 未知（无 Content-Length）。
    pub total_bytes: u64,
    pub speed_bps: f64,
    /// 已尝试镜像数。
    pub attempt: usize,
    /// 总候选数（镜像×包类型）。
    pub total_attempts: usize,
    /// 最近一次失败（切源时展示）。
    pub last_error: Option<String>,
}

/// 下载结果（主包 + 可选运行时包 + 成功镜像）。
#[derive(Clone, Debug)]
pub struct DownloadOutcome {
    pub program_zip: PathBuf,
    /// 主 zip 已含运行时 DLL 时为 None。
    pub runtime_zip: Option<PathBuf>,
    pub mirror_label: String,
}

/// 资产类型（主程序包 / 运行时包）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    Program,
    Runtime,
}

/// 单个候选下载 URL。
#[derive(Clone, Debug)]
pub struct CandidateUrl {
    pub url: String,
    pub mirror_label: String,
    pub kind: AssetKind,
}

// ---------- 检测与校验 ----------

/// 按 llama-server.exe 同目录的 DLL 判断当前后端类型。
pub fn detect_backend(server_exe: &str) -> BackendKind {
    let dir = Path::new(server_exe).parent().unwrap_or_else(|| Path::new("."));
    if dir.join(DLL_CUDA_BACKEND).exists() {
        BackendKind::Cuda
    } else if dir.join("ggml-vulkan.dll").exists() {
        BackendKind::Vulkan
    } else {
        BackendKind::Cpu
    }
}

/// 校验 CUDA 组件目录是否齐全（4 个必需 DLL）。
///
/// 返回 `Ok(缺失清单)`：清单为空表示全部就绪；`Err` 仅表示目录本身不可用
/// **或检测到 cu13.x 组件**（Turing sm_75 不支持 CUDA 13.x 编译产物，见 §1.2）。
pub fn verify_cuda_bundle(dir: &str) -> Result<Vec<String>, String> {
    let d = Path::new(dir);
    if !d.is_dir() {
        return Err(format!("CUDA 组件目录不存在：{}", dir));
    }
    // 拒绝 cu13.x：目录名含 `cu13` 或 `13.5`（llama.cpp 存在 *-cuda-13.5-* 资产，但 sm_75 不可用）。
    // 仅检查目录自身的文件名校，避免对普通路径误判。
    let dir_name = d
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if dir_name.contains(ZIP_BAD_CU13) || dir_name.contains("13.5") {
        return Err(format!(
            "检测到 CUDA 13.x 组件目录（{}）。Turing（sm_75）不支持 CUDA 13.x 编译产物，请改用 CUDA 12.4 版本（资产名不含 cu 前缀）。",
            dir
        ));
    }
    let missing: Vec<String> = REQUIRED_DLLS
        .iter()
        .filter(|f| !d.join(f).exists())
        .map(|s| s.to_string())
        .collect();
    Ok(missing)
}

/// 在目录（含子目录）中递归查找「其父目录含 ggml-cuda.dll」的 llama-server.exe。
///
/// 官方 zip 解压后通常带一层 `llama-*-bin-win-cuda-<ver>-x64/` 子目录，
/// 因此需要递归定位；找不到 CUDA 版时回退到任意 llama-server.exe。
pub fn find_cuda_server(dir: &Path) -> Option<PathBuf> {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    let mut fallback: Option<PathBuf> = None;
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let is_server = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase() == "llama-server.exe")
                .unwrap_or(false);
            if !is_server {
                continue;
            }
            if let Some(parent) = p.parent() {
                if parent.join(DLL_CUDA_BACKEND).exists() {
                    return Some(p);
                }
                if fallback.is_none() {
                    fallback = Some(p);
                }
            }
        }
    }
    fallback
}

// ---------- 扫描下载目录 ----------

/// 扫描常见下载目录，返回命中的 CUDA 版 zip（按修改时间倒序）。
///
/// 命中规则：文件名小写包含 `llama`、`win-cuda`、以 `.zip` 结尾，且不含 `cu13`。
pub fn scan_downloads() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("USERPROFILE") {
        let base = PathBuf::from(&home);
        dirs.push(base.join("Downloads"));
        dirs.push(base.join("Desktop"));
        dirs.push(base.join("下载"));
    }
    let mut hits: Vec<PathBuf> = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if name.contains(ZIP_HINT_LLAMA)
                && name.contains(ZIP_HINT_CUDA)
                && name.ends_with(ZIP_HINT_EXT)
                && !name.contains(ZIP_BAD_CU13)
            {
                hits.push(p);
            }
        }
    }
    // 按修改时间倒序（最近的优先）
    hits.sort_by_key(|p| {
        std::fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0)
    });
    hits.reverse();
    hits
}

// ---------- 打开下载页 ----------

/// 用系统默认浏览器打开 llama.cpp 官方 Releases 下载页（`explorer.exe <url>`）。
pub fn open_release_page() -> Result<(), String> {
    let mut cmd = std::process::Command::new("explorer.exe");
    cmd.arg(RELEASE_PAGE_URL);
    crate::backend::hide_console(&mut cmd);
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("打开浏览器失败：{}", e))
}

// ---------- 解压 ----------

/// S0-3：zip 条目名安全性判定（纯函数，便于离线单测）。
///
/// 拒绝三类会逃出目标目录的条目：
/// 1. 含 `..` 路径段（正斜杠 / 反斜杠都算分隔符）；
/// 2. 以 `/` 或 `\` 开头的绝对路径、UNC 路径（`\\server\share`）；
/// 3. Windows 盘符路径（`C:\...` / `D:/...`）。
///
/// PowerShell 预检脚本使用等价规则（`\` 归一化成 `/` 后检查前缀与 `..` 段，
/// 再单独检查盘符），两处必须同步修改。
#[cfg(test)]
pub(crate) fn is_safe_zip_entry(name: &str) -> bool {
    let normalized = name.replace('\\', "/");
    if normalized.starts_with('/') {
        return false;
    }
    if normalized.split('/').any(|segment| segment == "..") {
        return false;
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return false;
    }
    true
}

/// 用 Windows 内置 `powershell Expand-Archive` 解压 zip 到目标目录。
///
/// 零新增 crate；路径含单引号时按 PowerShell 规则转义（单引号翻倍）。
pub fn extract_zip(zip: &str, dest: &str) -> Result<(), String> {
    let z = Path::new(zip);
    if !z.exists() {
        return Err(format!("找不到 zip 文件：{}", zip));
    }
    std::fs::create_dir_all(dest).map_err(|e| format!("创建解压目录失败：{}", e))?;
    let esc_zip = zip.replace('\'', "''");
    let esc_dest = dest.replace('\'', "''");
    // S0-3：解压前用 .NET 枚举条目做 zip slip 预检；规则与 is_safe_zip_entry 等价。
    // 注意：路径仍沿用 PowerShell 单引号转义（单引号翻倍），不引入双引号层级，
    // 避免 zip 路径中的引号/特殊字符改变脚本语义。
    let ps_cmd = format!(
        r#"$ErrorActionPreference='Stop'
try {{ Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue }} catch {{}}
$a=[System.IO.Compression.ZipFile]::OpenRead('{zip}')
$bad=''
try {{
  foreach($e in $a.Entries) {{
    $n=$e.FullName -replace '\\','/'
    if($n.StartsWith('/') -or $n -match '^[A-Za-z]:' -or (($n -split '/') -contains '..')) {{
      $bad=$e.FullName
      break
    }}
  }}
}} finally {{ $a.Dispose() }}
if($bad -ne '') {{
  [Console]::Error.WriteLine('拒绝解压：zip 含不安全路径条目：' + $bad)
  exit 3
}}
Expand-Archive -Force -LiteralPath '{zip}' -DestinationPath '{dest}'"#,
        zip = esc_zip,
        dest = esc_dest,
    );
    let mut cmd = std::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", &ps_cmd]);
    crate::backend::hide_console(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("调用 PowerShell 失败：{}", e))?;
    if out.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        let clipped: String = err.trim().chars().take(300).collect();
        Err(format!("解压失败（zip 可能已损坏，请重新下载）：{}", clipped))
    }
}

// ---------- 全自动下载（形态甲 · T6）核心 ----------

/// 下载临时目录：`<exe_dir>\cuda_download\`（含 .part 清理）。
pub fn staging_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("cuda_download")))
        .unwrap_or_else(|| PathBuf::from("cuda_download"))
}

/// 主程序 zip 文件名（含 tag）。
fn program_zip_name(tag: &str) -> String {
    PROGRAM_ZIP_FMT.replace("{tag}", tag).replace("{ver}", CUDA_VER)
}

/// 运行时 zip 文件名（不含 tag）。
fn runtime_zip_name() -> String {
    RUNTIME_ZIP_FMT.replace("{ver}", CUDA_VER)
}

/// 从镜像前缀推导展示标签。
fn mirror_label_for(mirror: &str) -> String {
    if mirror.is_empty() {
        "官方 GitHub（直连）".to_string()
    } else {
        mirror.trim_end_matches('/').to_string()
    }
}

/// 合并镜像源：cfg 配置非空则用之（去重），否则用内置 `DOWNLOAD_MIRRORS`。
pub fn effective_mirrors(cfg_mirrors: &[String]) -> Vec<String> {
    if cfg_mirrors.is_empty() {
        DOWNLOAD_MIRRORS.iter().map(|s| s.to_string()).collect()
    } else {
        let mut out: Vec<String> = Vec::new();
        for m in cfg_mirrors {
            let m = m.trim().to_string();
            if !out.contains(&m) {
                out.push(m);
            }
        }
        if out.is_empty() {
            out.push(String::new());
        }
        out
    }
}

/// 构造候选 URL 列表：镜像 × 双资产（主包/运行时包）组合，按「镜像优先 × 包类型」排序。
///
/// 使用内置 `DOWNLOAD_MIRRORS`（cfg 覆盖见 `download_cuda_bundle`）。
/// **显式排除 13.5**：资产名固定 `CUDA_VER`（12.4），绝不会出现 cu13 变体。
pub fn build_candidate_urls(tag: &str) -> Vec<CandidateUrl> {
    let mirrors = effective_mirrors(&[]);
    build_candidates(tag, &mirrors)
}

/// 基于给定镜像列表构造候选（供 cfg 覆盖时复用）。
fn build_candidates(tag: &str, mirrors: &[String]) -> Vec<CandidateUrl> {
    let mut out: Vec<CandidateUrl> = Vec::with_capacity(mirrors.len() * 2);
    for mirror in mirrors {
        let label = mirror_label_for(mirror);
        let base = format!("https://github.com/ggml-org/llama.cpp/releases/download/{}/", tag);
        // 主包（含 tag）
        let prog_url = format!("{}{}{}", mirror, base, program_zip_name(tag));
        out.push(CandidateUrl {
            url: prog_url,
            mirror_label: label.clone(),
            kind: AssetKind::Program,
        });
        // 运行时包（不含 tag）
        let rt_url = format!("{}{}{}", mirror, base, runtime_zip_name());
        out.push(CandidateUrl {
            url: rt_url,
            mirror_label: label,
            kind: AssetKind::Runtime,
        });
    }
    out
}

/// 快速校验下载产物是否为有效 zip：
/// 读前 4 字节 PK 魔数 + 大小下限（>1MB）+ 防 HTML/误下（前 512 字节不含 `<html`/`<!doctype`）。
pub fn validate_zip(dest: &Path) -> bool {
    let Ok(md) = std::fs::metadata(dest) else { return false };
    if md.len() < MIN_ZIP_SIZE {
        return false;
    }
    let Ok(mut f) = std::fs::File::open(dest) else { return false };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    // 非 PK 魔数（zip 头）直接拒
    if magic != [0x50, 0x4B, 0x03, 0x04] {
        return false;
    }
    // 防 HTML：镜像被墙时可能返回一个 HTML 错误页
    let mut head = [0u8; 512];
    let read = f.read(&mut head).unwrap_or(0);
    let head_lower = String::from_utf8_lossy(&head[..read]).to_lowercase();
    if head_lower.contains("<html") || head_lower.contains("<!doctype") {
        return false;
    }
    true
}

/// 查询目标路径所在磁盘的剩余空间（MB），用 `powershell Get-PSDrive`（零新增 crate）。
pub fn disk_free_mb(path: &str) -> Option<u64> {
    let esc = path.replace('\'', "''");
    let ps = format!(
        "$d=(Split-Path '{}' -Qualifier).TrimEnd(':'); \
         $drv=Get-PSDrive -Name $d -ErrorAction SilentlyContinue; \
         if($drv){{[int64]($drv.Free/1MB)}}else{{-1}}",
        esc
    );
    let mut cmd = std::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-Command", &ps]);
    crate::backend::hide_console(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let v: i64 = s.parse().ok()?;
    if v < 0 {
        None
    } else {
        Some(v as u64)
    }
}

/// 把 `ureq::Error` 翻译成面向小白的可读文案。
pub fn translate_ureq_error(e: &ureq::Error) -> String {
    if let ureq::Error::Status(code, _) = e {
        return match *code {
            403 => "HTTP 403（服务器拒绝访问，可能是镜像限流），请尝试其他镜像源。".to_string(),
            404 => "HTTP 404（找不到资产，可能版本号已更新），请打开下载页手动下载或更新软件。".to_string(),
            429 => "HTTP 429（请求过于频繁，被限流），请稍后重试或换镜像源。".to_string(),
            c => format!("HTTP {}（下载失败），请尝试其他镜像源。", c),
        };
    }
    let msg = e.to_string();
    let lower = msg.to_lowercase();
    if lower.contains("timed out") || lower.contains("timeout") {
        "连接或读取超时（网络被拦截或镜像缓慢），请尝试其他镜像源。".to_string()
    } else if lower.contains("connect") {
        "连接失败（网络不可达或镜像不可用），请检查网络或尝试其他镜像源。".to_string()
    } else if lower.contains("reset") || lower.contains("broken pipe") {
        "网络连接中断（连接被重置），请尝试其他镜像源。".to_string()
    } else {
        format!("网络错误：{}（请检查网络连接或尝试其他镜像源）", msg)
    }
}

/// 流式下载单个文件，带进度 + 停滞看门狗 + 取消。
///
/// ⚠️ ureq 2.x 的 `.timeout()` 是「整体请求截止时间」而非「每次读超时」，
/// 因此阻塞读必须放子线程，主循环用 `recv_timeout(STALL_TIMEOUT)` 检测停滞。
/// 返回下载字节数；失败返回可读错误。本函数在读线程 join 成功时会自行删除唯一命名的
/// `.part`（`unique_part()` 避免误伤其他线程），detach 时保留由下次启动统一清理；
/// 调用方只需据此切换下一镜像，无需也不应再删除文件。
fn download_file(
    url: &str,
    dest: &Path,
    prog: &Arc<Mutex<DownloadProgress>>,
    cancel: &Arc<AtomicBool>,
) -> Result<u64, String> {
    // v1.7.17（P1-03）：补齐读/写超时。ureq 2.x 的 `.timeout()` 是整体截止时间，
    // 对「connect 成功但读取挂起」不可靠；用 AgentBuilder 分阶段约束（比照 hf.rs::agent）。
    // 读超时设为 STALL_TIMEOUT：即使看门狗判定停滞并置 stop_reader，阻塞读最多再挂 60s
    // 也会自行返回，使读线程有序退出而非永久泄漏。
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(CONNECT_TIMEOUT)
        .timeout_read(STALL_TIMEOUT)
        .timeout_write(STALL_TIMEOUT)
        .build();
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| translate_ureq_error(&e))?;

    // Content-Type 校验：防镜像返回 HTML 而非文件（R15）
    let ct = resp.content_type().to_lowercase();
    if ct.contains("text/html") || ct.contains("text/plain") && resp.header("Content-Length").is_none() {
        return Err("服务器返回了网页而非文件（可能被镜像拦截），请尝试其他镜像源。".to_string());
    }

    let total: u64 = resp
        .header("Content-Length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    // 写 .part 临时文件（唯一名，避免镜像切换时旧读线程与新写线程竞态），下载成功后改名
    let part = unique_part(dest);
    let mut file = std::fs::File::create(&part)
        .map_err(|e| format!("创建临时文件失败：{}", e))?;
    let mut reader = resp.into_reader();

    // 子线程：阻塞读 + 写盘 + 汇报进度（每块 (n, done)）。
    // 用内部 stop_reader 停止子线程，**不**复用用户 cancel（避免污染「用户取消」语义，
    // 否则会导致下载完主包后运行时包循环误以为已被取消而跳过）。
    let (tx, rx) = std::sync::mpsc::channel::<Result<(usize, u64), String>>();
    let stop_reader = Arc::new(AtomicBool::new(false));
    let stop_c = stop_reader.clone();
    let cancel_c = cancel.clone();
    let handle = std::thread::spawn(move || {
        let mut buf = [0u8; 64 * 1024];
        let mut done: u64 = 0;
        loop {
            if cancel_c.load(Ordering::Relaxed) || stop_c.load(Ordering::Relaxed) {
                let _ = tx.send(Err("已停止下载".to_string()));
                break;
            }
            match reader.read(&mut buf) {
                Ok(0) => {
                    let _ = tx.send(Ok((0, done)));
                    break;
                }
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        let _ = tx.send(Err(format!("写入文件失败：{}", e)));
                        break;
                    }
                    done += n as u64;
                    let _ = tx.send(Ok((n, done)));
                }
                Err(e) => {
                    let _ = tx.send(Err(format!("网络读取失败：{}", e)));
                    break;
                }
            }
        }
    });

    // 主循环：看门狗 + 进度推进。用带值 break 的 `loop` 表达式避免未初始化/未读赋值。
    let start = std::time::Instant::now();
    let mut last_done: u64 = 0;
    let mut last_time = std::time::Instant::now();
    let outcome: Result<u64, String> = 'dl: loop {
        match rx.recv_timeout(STALL_TIMEOUT) {
            Ok(Ok((n, done))) => {
                if n == 0 {
                    // EOF 正常结束
                    break 'dl Ok(done);
                }
                let now = std::time::Instant::now();
                let elapsed = now.duration_since(last_time).as_secs_f64();
                // 每 0.25s 更新一次速度，避免锁抖动与刷屏
                if elapsed >= 0.25 {
                    let speed = (done as f64 - last_done as f64) / elapsed;
                    { let mut p = prog.lock().unwrap_or_else(|e| e.into_inner());
                        p.speed_bps = speed.max(0.0);
                    }
                    last_done = done;
                    last_time = now;
                }
                { let mut p = prog.lock().unwrap_or_else(|e| e.into_inner());
                    p.done_bytes = done;
                    p.total_bytes = total;
                }
            }
            Ok(Err(e)) => break 'dl Err(e),
            // S5-2（QA P4）：`Disconnected` 与 `Timeout` 是两件事，原先混在一个
            // `Err(_)` 里，读线程 panic 后 tx 断开会被报成「下载停滞超过 60 秒」，
            // 让用户去查网络——误导。断连说明写线程已死（panic 或提前 return），
            // 直接报「线程意外终止」并把 0 字节进度留给上层判断重试。
            Err(e) => break 'dl Err(recv_error_text(&e, STALL_TIMEOUT)),
        }
        // 总时长上限
        if start.elapsed() > OVERALL_TIMEOUT {
            break 'dl Err("下载超过总时长上限（30 分钟），已中止。".to_string());
        }
        // 用户取消
        if cancel.load(Ordering::Relaxed) {
            break 'dl Err("用户已取消下载".to_string());
        }
    };

    // 停止子线程。
    // v1.7.17（P1-03）：失败分支先置 stop_reader（原代码其实已置，这里保持），给一个
    // 有上限的短 join 窗口（最多 200ms 轮询 is_finished），让读线程有机会自行退出并释放
    // 句柄；超时仍未退出才 detach——避免无界 join 卡死看门狗/UI。
    // 注意：读线程阻塞在 reader.read()，最快在下一次循环检查 stop_reader 时退出；配合上面
    // 的 timeout_read(STALL_TIMEOUT)，最坏情况 60s 内 read 也会返回并退出，因此即便此处
    // detach 也是**有界泄漏**（线程最终自清），不再是永久悬挂。
    // R2-P2-06：用 `joined` 区分 join 成功 / detach——join 成功意味着子线程已退出、
    // .part 句柄确已释放，失败时可安全删除；仅 detach 时才保留 .part（避免竞态）。
    stop_reader.store(true, Ordering::Relaxed);
    let success = outcome.is_ok();
    let mut joined = false;
    if success {
        let _ = handle.join();
        joined = true;
    } else {
        let join_deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
        while !handle.is_finished() && std::time::Instant::now() < join_deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if handle.is_finished() {
            let _ = handle.join();
            joined = true;
        } else {
            // 仍在执行：detach（已知有界泄漏，留痕）；靠 timeout_read 兜底自清。
            // joined 保持 false：句柄可能仍被持有，此 .part 必须保留。
            drop(handle);
        }
    }

    match outcome {
        Ok(bytes) => {
            // 成功：.part -> 正式名（子线程已结束，文件句柄已释放）
            std::fs::rename(&part, dest).map_err(|e| format!("移动临时文件失败：{}", e))?;
            Ok(bytes)
        }
        Err(e) => {
            // R2-P2-06：join 成功 => 读线程已退出、句柄已释放，安全删除失败残留，
            // 避免多镜像连败堆积数个数百 MB 的 .part；detach 才保留（等下次启动清理）。
            // 注意：unique_part() 每次用唯一名，故删除本轮 .part 不会误伤其他线程。
            if joined {
                let _ = std::fs::remove_file(&part);
            }
            Err(e)
        }
    }
}

/// 在路径后追加扩展名（`foo.zip` + `.part` -> `foo.zip.part`）。
fn append_ext(path: &Path, ext: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(ext);
    PathBuf::from(os)
}

/// 生成唯一的 .part 临时文件名（基于进程 id + 原子计数器）。
/// 唯一名避免镜像切换时旧读线程仍持句柄、新写线程截断同一路径的竞态。
fn unique_part(dest: &Path) -> PathBuf {
    static PART_COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    append_ext(dest, &format!(".{}.{}.part", pid, n))
}

/// 聚合「全部镜像失败」的面向小白错误文案。
fn aggregate_download_error(what: &str, errs: &[String]) -> String {
    let last = errs.last().cloned().unwrap_or_else(|| "未知错误".to_string());
    let mut s = format!(
        "{} 下载失败（已尝试 {} 个镜像源）。最近一次错误：{}\n\n怎么办：\n① 检查网络连接后点击「重试」；\n② 或使用「手动下载模式（备用）」：打开下载页 → 下载 → 我已下载 → 解压并应用。",
        what,
        errs.len(),
        last
    );
    // 磁盘不足/停滞等特殊错误直接前置
    if last.contains("磁盘") || last.contains("空间不足") {
        s = format!(
            "{}。请清理磁盘空间后重试，或使用「手动下载模式（备用）」。",
            last
        );
    } else if last.contains("404") {
        s = format!(
            "{}。资产可能已更新版本，请使用「手动下载模式（备用）」从官方下载页获取最新 CUDA 12.4 资产。",
            last
        );
    }
    s
}

/// 核心：多镜像自动切换下载 CUDA 组件包（后台线程调用）。
///
/// 流程：检查磁盘 -> 构造候选 -> 按序尝试主包（镜像自动切换）-> 成功后再尝试运行时包
/// （**运行时包失败不阻断**——主 zip 可能已含运行时 DLL，见 T7 校验）。
/// 全部失败/取消/磁盘不足返回可读 `Err`。
pub fn download_cuda_bundle(
    cfg: &Config,
    tag: &str,
    progress: Arc<Mutex<DownloadProgress>>,
    cancel: Arc<AtomicBool>,
) -> Result<DownloadOutcome, String> {
    // 阶段：解析 + 磁盘检查
    {
        let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
        *p = DownloadProgress::default();
        p.stage = DownloadStage::Resolving;
    }

    let staging = staging_dir();
    std::fs::create_dir_all(&staging).map_err(|e| format!("创建下载目录失败：{}", e))?;
    // 清理历史残留 .part（上次中断可能遗留）
    if let Ok(rd) = std::fs::read_dir(&staging) {
        for e in rd.flatten() {
            let p = e.path();
            let is_part = p.extension().map(|x| x == "part").unwrap_or(false);
            let is_zip = p.extension().map(|x| x == "zip").unwrap_or(false);
            if is_part || is_zip {
                let _ = std::fs::remove_file(&p);
            }
        }
    }

    // 磁盘空间提前拦截（R11）
    // v1.7.17（P2-06）：区分「查询失败 None（未知）」与「确实 Some(0)（不足）」。
    // 探测失败（powershell 不可用 / 非 NTFS 盘等）不能再当成 0MB 而误报不足、阻断下载；
    // 仅告警放行。只有明确查到剩余空间且低于阈值才阻断。
    match disk_free_mb(&staging.to_string_lossy()) {
        Some(free) if free < MIN_DISK_FREE_MB => {
            return Err(format!(
                "磁盘空间不足：目标盘剩余约 {} MB，需要至少 {} MB（下载主包 + 运行时包 + 解压），请清理后重试。",
                free, MIN_DISK_FREE_MB
            ));
        }
        Some(_) => { /* 空间充足，放行 */ }
        None => {
            // 未知：仅告警放行，不阻断（避免假阴性误伤下载）。
            eprintln!(
                "[warn] 无法探测目标盘剩余空间（磁盘查询失败），跳过空间预检并继续下载。"
            );
        }
    }

    // 候选列表（支持 cfg.download_mirrors 覆盖）
    let candidates = if cfg.download_mirrors.is_empty() {
        build_candidate_urls(tag)
    } else {
        build_candidates(tag, &effective_mirrors(&cfg.download_mirrors))
    };
    let total_attempts = candidates.len();

    // ---- 下载主包（必须成功）----
    let mut prog_zip: Option<PathBuf> = None;
    let mut prog_mirror = String::new();
    let mut prog_errs: Vec<String> = Vec::new();
    for (i, cand) in candidates.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("已取消下载".to_string());
        }
        if cand.kind != AssetKind::Program {
            continue;
        }
        {
            let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
            p.stage = DownloadStage::ProgramZip;
            p.mirror_label = cand.mirror_label.clone();
            p.url = cand.url.clone();
            p.file_label = "主程序包".to_string();
            p.attempt = i + 1;
            p.total_attempts = total_attempts;
            p.done_bytes = 0;
            p.total_bytes = 0;
            p.speed_bps = 0.0;
            p.last_error = None;
        }
        let dest = staging.join(program_zip_name(tag));
        match download_file(&cand.url, &dest, &progress, &cancel) {
            Ok(_) => {
                if validate_zip(&dest) {
                    prog_zip = Some(dest);
                    prog_mirror = cand.mirror_label.clone();
                    break;
                } else {
                    let err = format!("{} 镜像返回的文件校验失败（非有效 zip）", cand.mirror_label);
                    prog_errs.push(err.clone());
                    { let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                        p.last_error = Some(err);
                    }
                    let _ = std::fs::remove_file(&dest);
                }
            }
            Err(e) => {
                prog_errs.push(e.clone());
                { let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                    p.last_error = Some(e);
                }
                let _ = std::fs::remove_file(&dest);
            }
        }
    }
    let prog_zip = prog_zip.ok_or_else(|| aggregate_download_error("主程序包", &prog_errs))?;

    // ---- 下载运行时包（可选，非阻断）----
    // 优先复用主包成功时的镜像，再试其余镜像。
    let mut runtime_zip: Option<PathBuf> = None;
    let mut runtime_errs: Vec<String> = Vec::new();
    let mut runtime_cands: Vec<&CandidateUrl> = candidates
        .iter()
        .filter(|c| c.kind == AssetKind::Runtime)
        .collect();
    // 稳定排序：先主包镜像，再按原镜像顺序。
    runtime_cands.sort_by_key(|c| if c.mirror_label == prog_mirror { 0 } else { 1 });

    for cand in runtime_cands {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        {
            let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
            p.stage = DownloadStage::RuntimeZip;
            p.mirror_label = cand.mirror_label.clone();
            p.url = cand.url.clone();
            p.file_label = "运行时包".to_string();
            p.done_bytes = 0;
            p.total_bytes = 0;
            p.speed_bps = 0.0;
        }
        let dest = staging.join(runtime_zip_name());
        match download_file(&cand.url, &dest, &progress, &cancel) {
            Ok(_) => {
                if validate_zip(&dest) {
                    runtime_zip = Some(dest);
                    break;
                } else {
                    let err = format!("{} 镜像运行时包校验失败", cand.mirror_label);
                    runtime_errs.push(err);
                    let _ = std::fs::remove_file(&dest);
                }
            }
            Err(e) => {
                runtime_errs.push(e.clone());
                { let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
                    p.last_error = Some(e);
                }
                let _ = std::fs::remove_file(&dest);
            }
        }
    }
    // 运行时包失败不阻断（主 zip 可能已含运行时 DLL，见 T7 校验）
    if runtime_zip.is_none() && !runtime_errs.is_empty() {
        { let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
            p.last_error = Some(format!(
                "运行时包下载失败（主 zip 可能已含运行时 DLL，将按需校验）：{}",
                runtime_errs.last().cloned().unwrap_or_default()
            ));
        }
    }

    // 下载完成：进入「校验/解压」阶段（后续 Extracting/Applying/Restarting 由 app.rs 驱动）。
    {
        let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
        p.stage = DownloadStage::Verifying;
    }

    Ok(DownloadOutcome {
        program_zip: prog_zip,
        runtime_zip,
        mirror_label: prog_mirror,
    })
}

// ---------- 单元测试（回归守卫：校验与检测） ----------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_bundle_missing_lists_all() {
        // 空目录 -> 4 个 DLL 全部缺失
        let dir = std::env::temp_dir().join("llama_guide_test_missing");
        let _ = std::fs::create_dir_all(&dir);
        let missing = verify_cuda_bundle(&dir.to_string_lossy()).unwrap();
        assert_eq!(missing.len(), 4, "空目录应缺 4 个 DLL");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_bundle_full_passes() {
        // 补齐 4 个 DLL -> 无缺失
        let dir = std::env::temp_dir().join("llama_guide_test_full");
        let _ = std::fs::create_dir_all(&dir);
        for dll in REQUIRED_DLLS {
            let _ = std::fs::write(dir.join(dll), b"x");
        }
        let missing = verify_cuda_bundle(&dir.to_string_lossy()).unwrap();
        assert!(missing.is_empty(), "齐全目录应无缺失，实际 {:?}", missing);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_backend_cpu_when_no_dll() {
        // 无任何后端 DLL -> CPU
        let dir = std::env::temp_dir().join("llama_guide_test_cpu");
        let _ = std::fs::create_dir_all(&dir);
        let exe = dir.join("llama-server.exe");
        let kind = detect_backend(&exe.to_string_lossy());
        assert_eq!(kind, BackendKind::Cpu);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------- 以下为 QA 独立验证补充的边界用例（不修改既有测试） ----------

    /// 必需 DLL 清单必须恰好是 4 个、且与架构文档 §9.2 一致（cu12.x 运行时）。
    #[test]
    fn qa_required_dlls_exactly_4_correct_names() {
        assert_eq!(REQUIRED_DLLS.len(), 4);
        assert_eq!(
            REQUIRED_DLLS,
            ["ggml-cuda.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]
        );
        // 第 1 个是 CUDA 后端核心；其余 3 个是 CUDA 12.x 运行时（必须锁 cu12.x，见 §1.2）
        assert_eq!(REQUIRED_DLLS[0], "ggml-cuda.dll");
        for d in &REQUIRED_DLLS[1..] {
            assert!(d.ends_with("_12.dll"), "runtime DLL 应锁 cu12.x：{}", d);
        }
    }

    /// Windows 路径分隔符健壮性：正斜杠 `/` 传入同样应能正确解析（Path 归一化）。
    #[test]
    fn qa_verify_bundle_forward_slash_path() {
        let dir = std::env::temp_dir().join("llama_guide_qa_fwd");
        let _ = std::fs::create_dir_all(&dir);
        for dll in REQUIRED_DLLS {
            let _ = std::fs::write(dir.join(dll), b"x");
        }
        let p = dir.to_string_lossy().replace('\\', "/");
        let missing = verify_cuda_bundle(&p).unwrap();
        assert!(missing.is_empty(), "正斜杠路径应校验通过，缺失 {:?}", missing);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 部分缺失：应精确报告缺失的那几个，而不是笼统「全缺」。
    #[test]
    fn qa_verify_bundle_reports_exact_missing() {
        let dir = std::env::temp_dir().join("llama_guide_qa_missing");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join("ggml-cuda.dll"), b"x");
        let _ = std::fs::write(dir.join("cudart64_12.dll"), b"x");
        let missing = verify_cuda_bundle(&dir.to_string_lossy()).unwrap();
        assert_eq!(missing.len(), 2, "应恰好报告 2 个缺失，实际 {:?}", missing);
        assert!(missing.contains(&"cublas64_12.dll".to_string()));
        assert!(missing.contains(&"cublasLt64_12.dll".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 目录不存在：应返回 Err（可读错误），而不是 panic。
    #[test]
    fn qa_verify_bundle_nonexistent_dir_errors() {
        let dir = std::env::temp_dir().join("llama_guide_qa_nonexistent_xyz");
        let _ = std::fs::remove_dir_all(&dir);
        let r = verify_cuda_bundle(&dir.to_string_lossy());
        assert!(r.is_err(), "不存在的目录应返回 Err");
        let e = r.unwrap_err();
        assert!(e.contains("不存在"), "错误信息应可读：{}", e);
    }

    // ---------- 形态甲（T6）新增测试 ----------

    /// URL 构造：镜像 × 双资产，按「镜像优先 × 包类型」；主包含 tag、运行时不含；显式排除 13.5。
    #[test]
    fn build_candidate_urls_mirror_asset_ordering() {
        let urls = build_candidate_urls(DEFAULT_RELEASE_TAG);
        // 每个镜像生成 2 个候选（主包 + 运行时包）
        assert_eq!(urls.len(), DOWNLOAD_MIRRORS.len() * 2);
        // 前两个（第一个镜像 = 官方直连）应依次是 Program / Runtime
        assert_eq!(urls[0].kind, AssetKind::Program);
        assert_eq!(urls[1].kind, AssetKind::Runtime);
        // 主包 URL 含 tag；运行时 URL 不含 tag；两者都含 12.4（无 cu 前缀）
        assert!(
            urls[0].url.contains(DEFAULT_RELEASE_TAG),
            "主包 URL 应含 tag：{}",
            urls[0].url
        );
        assert!(
            urls[0].url.contains("cuda-12.4"),
            "主包 URL 应含 cuda-12.4：{}",
            urls[0].url
        );
        assert!(
            urls[1].url.contains("cudart-llama"),
            "运行时 URL 应含 cudart：{}",
            urls[1].url
        );
        assert!(
            urls[1].url.contains("cuda-12.4"),
            "运行时 URL 应含 cuda-12.4：{}",
            urls[1].url
        );
        // 显式排除 13.5：任何 URL 不得含 cu13 或 13.5
        for u in &urls {
            assert!(!u.url.to_lowercase().contains("cu13"), "不得含 cu13：{}", u.url);
            assert!(!u.url.to_lowercase().contains("13.5"), "不得含 13.5：{}", u.url);
        }
        // 官方直连前缀为空 -> URL 以 https://github.com 开头
        assert!(urls[0].url.starts_with("https://github.com/ggml-org/llama.cpp/releases/download/"));
    }

    /// 镜像合并：空配置用内置；非空去重且保留空串官方直连。
    #[test]
    fn effective_mirrors_merge() {
        // 空 -> 内置 5 个
        assert_eq!(effective_mirrors(&[]).len(), DOWNLOAD_MIRRORS.len());
        // 非空 -> 去重
        let cfg = vec!["https://ghfast.top/".to_string(), "https://ghfast.top/".to_string()];
        let m = effective_mirrors(&cfg);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0], "https://ghfast.top/");
        // 全空字符串 -> 至少保留一个空串（官方直连）
        let empty = effective_mirrors(&["".to_string()]);
        assert_eq!(empty, vec!["".to_string()]);
    }

    /// validate_zip：PK 魔数 + 大小下限 + 防 HTML。
    #[test]
    fn validate_zip_accepts_real_zip_rejects_garbage() {
        let tmp = std::env::temp_dir().join("llama_guide_qa_zip");
        let _ = std::fs::create_dir_all(&tmp);

        // 有效：PK 魔数 + >1MB
        let good = tmp.join("good.zip");
        {
            let mut f = std::fs::File::create(&good).unwrap();
            f.write_all(&[0x50, 0x4B, 0x03, 0x04]).unwrap();
            let pad = vec![0u8; (MIN_ZIP_SIZE + 64) as usize - 4];
            f.write_all(&pad).unwrap();
        }
        assert!(validate_zip(&good), "PK 魔数 + 足够大小应通过");

        // 垃圾：非 PK 魔数
        let bad = tmp.join("bad.zip");
        std::fs::write(&bad, vec![0u8; (MIN_ZIP_SIZE + 64) as usize]).unwrap();
        assert!(!validate_zip(&bad), "非 PK 魔数应拒绝");

        // 太小：<1MB
        let tiny = tmp.join("tiny.zip");
        std::fs::write(&tiny, vec![0x50, 0x4B, 0x03, 0x04, 0, 0]).unwrap();
        assert!(!validate_zip(&tiny), "过小文件应拒绝");

        // HTML 伪装：PK 魔数 + 体积够但内容是 HTML
        let html = tmp.join("html.zip");
        {
            let mut f = std::fs::File::create(&html).unwrap();
            f.write_all(&[0x50, 0x4B, 0x03, 0x04]).unwrap();
            f.write_all(b"<html><body>error</body></html>").unwrap();
            let pad = vec![0u8; (MIN_ZIP_SIZE) as usize];
            f.write_all(&pad).unwrap();
        }
        assert!(!validate_zip(&html), "HTML 伪装应拒绝");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// 文件名模板：主包含 tag、运行时不含；CUDA 版本固定 12.4。
    #[test]
    fn zip_name_templates() {
        let prog = program_zip_name(DEFAULT_RELEASE_TAG);
        let rt = runtime_zip_name();
        assert_eq!(prog, format!("llama-{}-bin-win-cuda-{}-x64.zip", DEFAULT_RELEASE_TAG, CUDA_VER));
        assert_eq!(rt, format!("cudart-llama-bin-win-cuda-{}-x64.zip", CUDA_VER));
        assert!(!rt.contains(DEFAULT_RELEASE_TAG), "运行时包文件名不应含 tag");
        assert!(!prog.contains("cu13") && !prog.contains("13.5"));
    }

    /// 目录名含 cu13 时，verify_cuda_bundle 应拒绝（R13）。
    #[test]
    fn verify_bundle_rejects_cu13_dir_name() {
        let parent = std::env::temp_dir();
        let dir = parent.join("llama-999-bin-win-cuda-13.5-x64");
        let _ = std::fs::create_dir_all(&dir);
        let r = verify_cuda_bundle(&dir.to_string_lossy());
        assert!(r.is_err(), "cu13 目录应被拒绝");
        let e = r.unwrap_err();
        assert!(e.contains("13"), "错误信息应提及版本：{}", e);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------- S0-3 / S0-6：zip slip 条目判定（与 PowerShell 预检规则等价） ----------

    #[test]
    fn s0_zip_slip_rejects_traversal_and_absolute_entries() {
        assert!(!is_safe_zip_entry("../evil"), "上级目录跳转必须拒绝");
        assert!(!is_safe_zip_entry("a/../../evil"));
        assert!(!is_safe_zip_entry("..\\evil"), "反斜杠也要归一化后拒绝");
        assert!(!is_safe_zip_entry("/etc/passwd"), "POSIX 绝对路径必须拒绝");
        assert!(!is_safe_zip_entry("\\\\server\\share\\evil"), "UNC 路径必须拒绝");
    }

    #[test]
    fn s0_zip_slip_rejects_windows_drive_entries() {
        assert!(!is_safe_zip_entry("C:\\evil"), "盘符绝对路径必须拒绝");
        assert!(!is_safe_zip_entry("D:/evil"));
        assert!(!is_safe_zip_entry("x:relative"), "单字母盘符前缀也必须拒绝");
    }

    #[test]
    fn s0_zip_slip_allows_normal_entries() {
        assert!(is_safe_zip_entry("cuda/bin/runtime.dll"));
        assert!(is_safe_zip_entry("model.gguf"));
        assert!(is_safe_zip_entry("a/b/c.txt"));
        assert!(is_safe_zip_entry(""), "空名不越界，交由 Expand-Archive 处理");
    }

    /// QA-S0-3：team-lead 指定的五个反例逐项覆盖，规则与 PowerShell 预检等价。
    #[test]
    fn qa_s0_zip_slip_review_cases_exact() {
        assert!(!is_safe_zip_entry("../evil.txt"), "上级目录跳转必须拒绝");
        assert!(!is_safe_zip_entry("/abs"), "POSIX 绝对路径必须拒绝");
        assert!(!is_safe_zip_entry("C:\\evil"), "Windows 盘符路径必须拒绝");
        assert!(is_safe_zip_entry("sub/ok.gguf"), "正常子目录条目必须放行");
        assert!(!is_safe_zip_entry("a/../b"), "中段 .. 跳转必须拒绝");
    }
    /// S4-6：带 `./` / `a/./b` 的普通相对路径必须放行（不能因过度防御误伤合法条目）。
    #[test]
    fn s4_zip_slip_accepts_normal_relative_entries() {
        assert!(is_safe_zip_entry("llama-server.exe"));
        assert!(is_safe_zip_entry("cuda/bin/cudart64_12.dll"));
        assert!(is_safe_zip_entry("a/./b.txt"), "单点段归一化后仍在根内");
        assert!(is_safe_zip_entry("dir\\file.dll"));
    }

    /// S4-6：多段上跳、盘符 + 上跳、混合分隔符一律拒绝。
    #[test]
    fn s4_zip_slip_rejects_chained_traversal() {
        assert!(!is_safe_zip_entry("a/../../b"), "两段上跳必须拒绝");
        assert!(!is_safe_zip_entry("..\\..\\windows\\system32"), "反斜杠多段上跳必须拒绝");
        assert!(!is_safe_zip_entry("C:..\\evil"), "盘符 + 上跳必须拒绝");
        assert!(!is_safe_zip_entry("dir/../.."), "末尾上跳到根外必须拒绝");
    }

    /// S5-2（QA P4）：断连与超时必须给出**不同**文案，断连不得报成「停滞」。
    #[test]
    fn s5_recv_error_distinguishes_disconnect_from_stall() {
        use std::sync::mpsc::RecvTimeoutError;
        let stall = std::time::Duration::from_secs(60);
        let d = recv_error_text(&RecvTimeoutError::Disconnected, stall);
        let t = recv_error_text(&RecvTimeoutError::Timeout, stall);
        assert!(d.contains("线程意外终止"), "断连必须报线程终止：{}", d);
        assert!(!d.contains("停滞"), "断连不得报成停滞（误导用户查网络）：{}", d);
        assert!(t.contains("停滞超过 60 秒"), "超时必须报停滞：{}", t);
        assert!(!t.contains("线程意外终止"), "超时不得报线程终止：{}", t);
        assert_ne!(d, t, "两种结局必须是不同文案");
    }
}
