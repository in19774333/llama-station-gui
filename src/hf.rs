//! 多源模型搜索与下载。
//!
//! 提供两个**可选源**（均经实测确认）：
//! - **ModelScope 魔搭**（modelscope.cn）：国内官方源，搜索 / 文件列表 / 下载全可用，
//!   下载走 `repo?FilePath=` 302 跳转到签名 CDN（`cdn-lfs-cn-*.modelscope.cn`），支持断点续传。
//! - **hf-mirror.com**：HuggingFace 国内镜像，接口形态与官方一致。
//!
//! > 注：用户曾点名 wisemodel.cn、Gitee AI（ai.gitee.com）、HuggingFace 官方，均无法公开下文件——
//! > wisemodel.cn 全链路需登录（资源列表返回 `code:10009 / user need login`，下载 `/resolve/main/`
//! > 实测返回 SPA 页面 HTML 而非模型文件）；Gitee AI 已转型为**推理 / Token API 平台**（模力方舟
//! > Moark）；HuggingFace 官方（huggingface.co）在大陆网络通常不可达。故均已移除。
//!
//! 关键约束（沿用本工程既有教训）：所有网络调用都必须在**后台线程**执行，
//! 严禁在 UI 线程同步等待（Windows 上 connect 被拒/超时可阻塞 2s+）。

use serde::Deserialize;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const HF_MIRROR_BASE: &str = "https://hf-mirror.com";
pub const MS_BASE: &str = "https://modelscope.cn";

/// 下载源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepoSource {
    /// ModelScope 魔搭（国内官方，全功能）。
    ModelScope,
    /// HuggingFace 国内镜像。
    HfMirror,
}

impl RepoSource {
    pub const ALL: [RepoSource; 2] = [Self::ModelScope, Self::HfMirror];

    /// HF 类源的 base URL（ModelScope 无统一 HF base，返回空）。
    pub fn base(self) -> &'static str {
        match self {
            Self::HfMirror => HF_MIRROR_BASE,
            Self::ModelScope => "",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::ModelScope => "ModelScope 魔搭",
            Self::HfMirror => "hf-mirror.com",
        }
    }
    pub fn short(self) -> &'static str {
        match self {
            Self::ModelScope => "ModelScope",
            Self::HfMirror => "hf-mirror",
        }
    }
    pub fn desc(self) -> &'static str {
        match self {
            Self::ModelScope => "国内官方源，速度快",
            Self::HfMirror => "HF 国内镜像",
        }
    }
    /// 是否国内源（用于自动检测偏好；当前两源均为国内，恒真）。
    pub fn domestic(self) -> bool {
        true
    }
}

/// 探测结果：每个源的可达性 + 被选中的源。
#[derive(Clone, Debug)]
pub struct SourceProbe {
    /// 自动选中的源（可达且最快；都不可达回退 ModelScope）。
    pub chosen: RepoSource,
    /// 各源探测结果（Ok(耗时) = 可达）。
    pub statuses: Vec<(RepoSource, Result<Duration, String>)>,
}

/// 构造带精确超时的 Agent。
///
/// `ureq::get(...).timeout(d)` 对「connect 成功但读取挂起」（如被墙的 huggingface.co）
/// 实测不可靠（可挂 16s+），改用 AgentBuilder 的 `timeout_connect` / `timeout_read`
/// 分别约束连接与读取阶段，避免探测/搜索卡死 UI 后台线程。
fn agent(connect: Duration, read: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(connect)
        .timeout_read(read)
        .build()
}

/// 探测单源连通性（Ok = 可达耗时）。
fn probe(src: RepoSource) -> Result<Duration, String> {
    let t = Instant::now();
    let ag = agent(Duration::from_secs(3), Duration::from_secs(5));
    match src {
        // ModelScope：用一次轻量搜索（返回 200 JSON）探测真实 API 通路。
        RepoSource::ModelScope => {
            let body = r#"{"PageSize":1,"PageNumber":1,"Name":"Qwen","SortBy":"Default"}"#;
            ag.put(&format!("{}/api/v1/dolphin/models", MS_BASE))
                .set("Content-Type", "application/json")
                .set("User-Agent", "Mozilla/5.0")
                .send_string(body)
                .map_err(|e| e.to_string())?;
        }
        // HF 类：`/api/models?limit=1` 返回 200。
        RepoSource::HfMirror => {
            let url = format!("{}/api/models?limit=1", src.base());
            ag.get(&url).call().map_err(|e| e.to_string())?;
        }
    }
    Ok(t.elapsed())
}

/// 自动检测各源可达性，选中「可达且最快」者；都不可达回退 ModelScope（国内默认）。
///
/// 关键：不 `join` 探测线程（被墙端可能挂 10s+，join 会卡死调用方），改用
/// `recv_timeout` 在 ~4s 总时限内收结果；超时未回的按不可达处理，线程后台自清。
pub fn detect_source() -> SourceProbe {
    let (tx, rx) = std::sync::mpsc::channel::<(RepoSource, Result<Duration, String>)>();
    for src in RepoSource::ALL {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send((src, probe(src)));
        });
    }
    drop(tx);

    let mut statuses: Vec<(RepoSource, Result<Duration, String>)> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(4);
    while statuses.len() < RepoSource::ALL.len() && Instant::now() < deadline {
        if let Ok((src, r)) = rx.recv_timeout(Duration::from_millis(250)) { statuses.push((src, r)) }
    }

    // 选可达且最快者；tie 时偏好国内源。
    let chosen = statuses
        .iter()
        .filter_map(|(src, r)| r.as_ref().ok().map(|d| (*src, *d)))
        .min_by(|a, b| {
            a.1.cmp(&b.1).then_with(|| {
                let da = if a.0.domestic() { 0 } else { 1 };
                let db = if b.0.domestic() { 0 } else { 1 };
                da.cmp(&db)
            })
        })
        .map(|(src, _)| src)
        .unwrap_or(RepoSource::ModelScope);

    SourceProbe { chosen, statuses }
}

/// 搜索结果条目（源无关的统一结构）。
#[derive(Clone, Debug)]
pub struct HfModel {
    /// 仓库 id，如 `Qwen/Qwen2.5-0.5B-Instruct-GGUF`。
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    /// 人性化日期（HF 取 ISO 前 10 位；ModelScope 由 unix 秒换算）。
    pub last_modified: String,
    /// 任务 / 流水线标签（如 text-generation、qwen2）。
    pub task: String,
    pub gated: bool,
}

/// 模型文件（含大小）。
#[derive(Clone, Debug)]
pub struct HfFile {
    pub path: String,
    pub size: u64,
}

// ---- HF（官方 / 镜像）响应结构 ----
#[derive(Deserialize)]
struct SearchItem {
    #[serde(rename = "modelId")]
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    last_modified: String,
    #[serde(default)]
    pipeline_tag: String,
    #[serde(default)]
    gated: bool,
}
#[derive(Deserialize)]
struct FileSibling {
    rfilename: String,
    #[serde(default)]
    size: u64,
}
#[derive(Deserialize)]
struct ModelResp {
    #[serde(default)]
    siblings: Vec<FileSibling>,
}

/// 把显式 `null` 反序列化为默认值（ModelScope 对可选数组字段会返回 `null`）。
///
/// v1.7.5 修复：`#[serde(default)]` 只在字段**缺失**时生效，遇到 `"Libraries": null`
/// 仍会报 `invalid type: null, expected a sequence`。该函数让 `null` → `T::default()`
/// （空 Vec），与字段缺失行为一致，避免 ModelScope API 不稳定导致整个搜索失败。
fn deserialize_null_as_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default,
{
    let opt = Option::<T>::deserialize(d)?;
    Ok(opt.unwrap_or_default())
}

// ---- ModelScope 响应结构 ----
#[derive(Deserialize)]
struct MsSearchResp {
    #[serde(rename = "Code")]
    code: i64,
    #[serde(rename = "Message")]
    #[serde(default)]
    message: String,
    #[serde(rename = "Data")]
    #[serde(default)]
    data: MsData,
}
#[derive(Deserialize, Default)]
struct MsData {
    #[serde(rename = "Model")]
    #[serde(default)]
    model: MsModelWrap,
}
#[derive(Deserialize, Default)]
struct MsModelWrap {
    #[serde(rename = "Models", default, deserialize_with = "deserialize_null_as_default")]
    models: Vec<MsModel>,
}
#[derive(Deserialize)]
struct MsModel {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "Downloads", default)]
    downloads: u64,
    #[serde(rename = "Stars", default)]
    stars: u64,
    #[serde(rename = "LastUpdatedTime", default)]
    last_updated: u64,
    #[serde(rename = "ModelType", default, deserialize_with = "deserialize_null_as_default")]
    model_type: Vec<String>,
    #[serde(rename = "IsAccessible", default)]
    is_accessible: i64,
    /// 文件库（如 ["gguf"]、["pytorch"]、["gguf","pytorch"]）。用于搜索时直接
    /// 过滤掉不含 GGUF 的仓库（llama.cpp 只认 GGUF）。ModelScope 对无文件库的
    /// 模型会返回 `null`，须容错。
    #[serde(rename = "Libraries", default, deserialize_with = "deserialize_null_as_default")]
    libraries: Vec<String>,
}
#[derive(Deserialize)]
struct MsFilesResp {
    #[serde(rename = "Code")]
    code: i64,
    #[serde(rename = "Message")]
    #[serde(default)]
    message: String,
    #[serde(rename = "Data")]
    #[serde(default)]
    data: MsFilesData,
}
#[derive(Deserialize, Default)]
struct MsFilesData {
    #[serde(rename = "Files", default, deserialize_with = "deserialize_null_as_default")]
    files: Vec<MsFile>,
}
#[derive(Deserialize)]
struct MsFile {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "Size", default)]
    size: u64,
    #[serde(rename = "Type")]
    #[serde(default)]
    r#type: String,
}

/// 目标模型格式（用户可选过滤）。
/// 目标模型格式。当前 UI 固定 GGUF（用户已移除格式选择），其余变体保留
/// 供 `matches` 完整性与未来扩展（仅 `Gguf` 会被构造）。
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfFormat {
    Gguf,
    Awq,
    Gptq,
    Fp8,
}

/// 辅助 GGUF（视觉投影器 `mmproj*` / 独立词表 `ggml-vocab-*` / MTP 草稿 `mtp-*`），
/// llama.cpp 不能作为主模型 `-m` 加载，下载/预检时一并排除。
fn is_auxiliary_gguf_path(lower_path: &str) -> bool {
    lower_path.contains("mmproj")
        || lower_path.contains("ggml-vocab-")
        // MTP（多令牌预测/投机解码）草稿模型：ggml-org 约定 `mtp-*.gguf`，兼容
        // 变体命名（`-mtp` 结尾 / 含 `-mtp-`）。按路径段判断，避免把 `.../mtp-.../`
        // 目录名或路径中间段误当成整段比较。注意不能按架构过滤——Qwen4-35B-A3B
        // 主模型与草稿模型共享 `qwen4exp` 架构，只能依赖文件名约定。
        || lower_path
            .split(['/', '\\'])
            .any(|seg| seg.starts_with("mtp-") || seg.ends_with("-mtp") || seg.contains("-mtp-"))
}

/// 是否为多模态视觉投影器（mmproj）GGUF（v1.7.12，下载页单独展示 + 一并下载提示）。
///
/// 与 `is_auxiliary_gguf_path` 的 mmproj 判定保持一致：路径（小写）以 `.gguf` 结尾
/// 且含 `mmproj`。典型命名：`mmproj-<model>-f16.gguf`、`<model>.mmproj.gguf`。
/// 与主模型 `matches` 的排除规则互补——mmproj 不进主模型列表，但下载页可单独列出。
pub fn is_mmproj_file(path: &str) -> bool {
    let p = path.to_lowercase();
    p.ends_with(".gguf") && p.contains("mmproj")
}

impl HfFormat {
    /// 文件是否匹配该格式（基于文件名 + repo 名，均小写比较）。
    pub fn matches(self, path: &str, repo: &str) -> bool {
        let p = path.to_lowercase();
        let r = repo.to_lowercase();
        match self {
            Self::Gguf => {
                p.ends_with(".gguf")
                    && !p.contains(".gguf-split")
                    && !is_auxiliary_gguf_path(&p)
            }
            Self::Awq => {
                p.ends_with(".awq")
                    || p.contains("awq")
                    || (r.contains("awq") && (p.ends_with(".safetensors") || p.ends_with(".bin")))
            }
            Self::Gptq => {
                p.ends_with(".gptq")
                    || p.contains("gptq")
                    || (r.contains("gptq") && (p.ends_with(".safetensors") || p.ends_with(".bin")))
            }
            Self::Fp8 => r.contains("fp8") || p.contains("fp8"),
        }
    }
}

/// 百分号编码（UTF-8 字节级，保留 URL 安全字符）。
fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

/// 路径段编码：把 repo id（如 `Qwen/Qwen2.5-0.5B-Instruct-GGUF`）逐段编码，
/// 但保留 `/` 分隔符（ModelScope / HF 路径均要求）。
fn path_enc(repo: &str) -> String {
    repo.split('/')
        .map(urlencode)
        .collect::<Vec<_>>()
        .join("/")
}

/// unix 秒 → `YYYY-MM-DD`（无 chrono 依赖，标准 civil-from-days 算法）。
fn epoch_to_date(secs: u64) -> String {
    let z = (secs / 86400) as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}", y, m, d)
}

// ============================ 按源实现 ============================

/// 构造 ModelScope 搜索请求体（纯函数，便于单测转义正确性）。
/// v1.7.0（P0）：用 serde_json 生成，正确转义反斜杠/引号/控制字符。
fn build_ms_search_body(query: &str, limit: usize) -> String {
    serde_json::json!({
        "PageSize": limit,
        "PageNumber": 1,
        "Name": query,
        "SortBy": "Default",
    })
    .to_string()
}

/// 解析 ModelScope 搜索响应（纯函数，便于单测 API 字段变更/缺字段）。
fn parse_ms_search(body: &str) -> Result<Vec<HfModel>, String> {
    let resp: MsSearchResp =
        serde_json::from_str(body).map_err(|e| format!("解析结果失败：{}", e))?;
    if resp.code != 200 {
        return Err(format!("搜索失败：{}", resp.message));
    }
    Ok(resp
        .data
        .model
        .models
        .into_iter()
        .filter(|m| !m.name.is_empty())
        // llama.cpp 只认 GGUF：Libraries 明确列出且不含 gguf 的仓库（纯 pytorch/
        // transformer 权重）在搜索阶段直接剔除，避免用户下载后无法加载。
        .filter(|m| {
            m.libraries.is_empty()
                || m.libraries.iter().any(|l| l.eq_ignore_ascii_case("gguf"))
        })
        .map(|m| HfModel {
            id: format!("{}/{}", m.path, m.name),
            downloads: m.downloads,
            likes: m.stars,
            last_modified: if m.last_updated > 0 {
                epoch_to_date(m.last_updated)
            } else {
                String::new()
            },
            task: m.model_type.join(", "),
            gated: m.is_accessible == 0,
        })
        .collect())
}

/// ModelScope 搜索：`PUT /api/v1/dolphin/models`（只认 `Name`，`SortBy` oneof 需合法值）。
fn search_modelscope(query: &str, limit: usize) -> Result<Vec<HfModel>, String> {
    let body_json = build_ms_search_body(query, limit);
    let body = agent(Duration::from_secs(3), Duration::from_secs(10))
        .put(&format!("{}/api/v1/dolphin/models", MS_BASE))
        .set("Content-Type", "application/json")
        .set("User-Agent", "Mozilla/5.0")
        .send_string(&body_json)
        .map_err(|e| format!("搜索失败：{}", e))?
        .into_string()
        .map_err(|e| format!("读取响应失败：{}", e))?;
    parse_ms_search(&body)
}

/// 解析 ModelScope 文件列表响应（纯函数，便于单测）。
fn parse_ms_files(body: &str) -> Result<Vec<HfFile>, String> {
    let resp: MsFilesResp =
        serde_json::from_str(body).map_err(|e| format!("解析文件列表失败：{}", e))?;
    if resp.code != 200 {
        return Err(format!("获取文件列表失败：{}", resp.message));
    }
    Ok(resp
        .data
        .files
        .into_iter()
        .filter(|f| f.size > 0 && (f.r#type.is_empty() || f.r#type == "blob"))
        .map(|f| HfFile {
            path: f.path,
            size: f.size,
        })
        .collect())
}

/// ModelScope 文件列表：`GET /api/v1/models/{repo}/repo/files?Revision=master&Root=`.
fn files_modelscope(repo: &str) -> Result<Vec<HfFile>, String> {
    let url = format!(
        "{}/api/v1/models/{}/repo/files?Revision=master&Root=",
        MS_BASE,
        path_enc(repo),
    );
    let body = agent(Duration::from_secs(3), Duration::from_secs(15))
        .get(&url)
        .call()
        .map_err(|e| format!("获取文件列表失败：{}", e))?
        .into_string()
        .map_err(|e| format!("读取响应失败：{}", e))?;
    parse_ms_files(&body)
}

/// HF `pipeline_tag` 是否为本软件可用的文本生成模型。
///
/// llama.cpp 定位是文本生成 / 对话服务；embedding、feature-extraction、视觉、
/// 语音、文生图等任务的仓库即使含 GGUF 也不适用于本软件的「对话 / OpenAI 端点」。
/// 空标签（镜像 API 常缺省）视为未知，保留显示（后续由文件预检兜底）。
fn is_text_generation_pipeline(tag: &str) -> bool {
    let t = tag.trim().to_ascii_lowercase();
    t.is_empty() || t == "text-generation" || t == "conversational"
}

/// 解析 HF 搜索响应（纯函数，便于单测）。
fn parse_hf_search(body: &str) -> Result<Vec<HfModel>, String> {
    let items: Vec<SearchItem> =
        serde_json::from_str(body).map_err(|e| format!("解析结果失败：{}", e))?;
    Ok(items
        .into_iter()
        .filter(|i| is_text_generation_pipeline(&i.pipeline_tag))
        .map(|i| HfModel {
            id: i.id,
            downloads: i.downloads,
            likes: i.likes,
            last_modified: i.last_modified,
            task: i.pipeline_tag,
            gated: i.gated,
        })
        .collect())
}

/// HF 类搜索：`GET /api/models?search=&limit=&sort=downloads&direction=-1`。
fn search_hf(base: &str, query: &str, limit: usize) -> Result<Vec<HfModel>, String> {
    let url = format!(
        "{}/api/models?search={}&limit={}&sort=downloads&direction=-1",
        base,
        urlencode(query),
        limit,
    );
    let body = agent(Duration::from_secs(3), Duration::from_secs(10))
        .get(&url)
        .call()
        .map_err(|e| format!("搜索失败：{}", e))?
        .into_string()
        .map_err(|e| format!("读取响应失败：{}", e))?;
    parse_hf_search(&body)
}

/// 解析 HF 文件列表响应（纯函数，便于单测）。
fn parse_hf_files(body: &str) -> Result<Vec<HfFile>, String> {
    let resp: ModelResp =
        serde_json::from_str(body).map_err(|e| format!("解析文件列表失败：{}", e))?;
    Ok(resp
        .siblings
        .into_iter()
        .filter(|s| s.size > 0)
        .map(|s| HfFile {
            path: s.rfilename,
            size: s.size,
        })
        .collect())
}

/// HF 文件列表 URL（纯函数，便于单测编码正确性）。
///
/// v1.7.6：用 `path_enc`（保留 `/`）而非 `urlencode`（编成 `%2F` → HF 端点 400）。
fn hf_files_url(base: &str, repo: &str) -> String {
    format!("{}/api/models/{}?blobs=true", base, path_enc(repo))
}

/// HF 类文件列表：`GET /api/models/{repo}?blobs=true`。
///
/// v1.7.6：repo 用 `path_enc`（逐段编码、**保留 `/` 分隔符**），与下载路径一致。
/// 旧实现用 `urlencode(repo)` 会把 `/` 编成 `%2F`，HF `/api/models/` 端点对该形态
/// 返回 400（实测：`Qwen%2FQwen3-4B-Instruct-2507` → 400；`Qwen/Qwen3-4B-Instruct-2507`
/// → 200），导致「获取文件列表失败：status code 400」。
fn files_hf(base: &str, repo: &str) -> Result<Vec<HfFile>, String> {
    let url = hf_files_url(base, repo);
    let body = agent(Duration::from_secs(3), Duration::from_secs(15))
        .get(&url)
        .call()
        .map_err(|e| format!("获取文件列表失败：{}", e))?
        .into_string()
        .map_err(|e| format!("读取响应失败：{}", e))?;
    parse_hf_files(&body)
}

// ============================ 对外入口 ============================

/// 按关键词搜索（后台线程调用）。
pub fn search(src: RepoSource, query: &str, limit: usize) -> Result<Vec<HfModel>, String> {
    match src {
        RepoSource::ModelScope => search_modelscope(query, limit),
        RepoSource::HfMirror => search_hf(src.base(), query, limit),
    }
}

/// 列出 repo 的模型文件（含大小）。
pub fn list_files(src: RepoSource, repo: &str) -> Result<Vec<HfFile>, String> {
    match src {
        RepoSource::ModelScope => files_modelscope(repo),
        RepoSource::HfMirror => files_hf(src.base(), repo),
    }
}

/// 流式下载单个文件到 `dest_dir`（后台线程调用）。
///
/// `on_progress(done, total, speed_bps)` 约每 200ms 回调一次；`cancel` 为 true 时
/// 停止并删除未完成文件。返回最终文件路径。
pub fn download(
    src: RepoSource,
    repo: &str,
    file_path: &str,
    dest_dir: &PathBuf,
    mut on_progress: impl FnMut(u64, u64, f64),
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    let url = match src {
        // ModelScope：`repo?Revision=master&FilePath=...`，302 跳转签名 CDN。
        RepoSource::ModelScope => format!(
            "{}/api/v1/models/{}/repo?Revision=master&FilePath={}",
            MS_BASE,
            path_enc(repo),
            urlencode(file_path),
        ),
        // HF 类：`{base}/{repo}/resolve/main/{file}`。
        // v1.7.0：repo 统一用 path_enc（逐段编码保留 `/`），与 files_hf 的 URL 编码一致，
        // 避免含空格/特殊字符的 repo 在下载路径 404（原实现直接拼原始 repo）。
        RepoSource::HfMirror => format!(
            "{}/{}/resolve/main/{}",
            src.base(),
            path_enc(repo),
            urlencode(file_path),
        ),
    };
    stream(url, dest_dir, file_path, &mut on_progress, cancel)
}

/// 把 repo id 转义为本地目录名（v1.7.8 抽出，供下载与「已下载」判断共用）。
///
/// v1.7.0（P1）：用完整 repo 转义作目录名（`orgA/Model` → `orgA_Model`），
/// 避免 orgA/Model 与 orgB/Model 落到同一目录互相覆盖；过滤路径分隔符等非法字符。
pub fn repo_dir_name(repo: &str) -> String {
    // v1.7.17（P2-05 路径穿越修复）：原实现只过滤路径分隔符等非法字符，未过滤 `.` / `..`
    // / 全点名字，导致 `models_dir/..` 之类的 repo id 越界到上级目录。统一映射为 `_`。
    if repo.is_empty() || repo == "." || repo == ".." || repo.chars().all(|c| c == '.') {
        return "_".to_string();
    }
    repo.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            _ => c,
        })
        .collect()
}

/// R2-P2-09：提取安全的 basename（同时按 `/` 与 `\` 分割），拒绝空 / `.` / `..`。
///
/// Windows 下 `\` 同样是路径分隔符；只按 `/` 取 basename 会让 `sub\..\evil.gguf`
/// 之类的输入越过 `dest_dir`。返回 `None` 时调用方应回退到固定安全名。
fn safe_basename(file: &str) -> Option<&str> {
    let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
    if name.is_empty() || name == "." || name == ".." {
        None
    } else {
        Some(name)
    }
}

/// 计算某文件应落盘的本地完整路径（纯函数，与 `download()` 落盘规则一致）。
///
/// 规则：`<models_dir>/<repo_dir_name>/<basename>`；`file` 若含子目录（`sub/xxx.gguf`
/// 或 `sub\xxx.gguf`）仅取 basename（与 `stream()` 的 `dest = dest_dir.join(file_name)` 一致）。
pub fn local_file_path(models_dir: &str, repo: &str, file: &str) -> PathBuf {
    let dir = PathBuf::from(models_dir).join(repo_dir_name(repo));
    let name = safe_basename(file).unwrap_or("download.gguf");
    dir.join(name)
}

/// 判断仓库内某文件是否已完整下载到本地（v1.7.8）。
///
/// 供下载列表 UI 把「下载」按钮换成绿色「已下载」标签。
/// - 目标文件存在且 `len >= size`（`size` 为 0=未知时只看存在）→ 已下载；
/// - 否则（不存在，或仅剩 `.part` 未完成）→ 未下载（UI 仍显示「下载」）。
pub fn is_downloaded(models_dir: &str, repo: &str, file: &str, size: u64) -> bool {
    let dest = local_file_path(models_dir, repo, file);
    std::fs::metadata(&dest)
        .map(|m| if size > 0 { m.len() >= size } else { true })
        .unwrap_or(false)
}

/// 从 GGUF 文件名解析量化格式，返回给用户看的简短说明（v1.7.10）。
///
/// 目的：下载列表里每个文件是同一模型的不同量化，用户很难从 `Q4_0`/`IQ2_XS`
/// 等标记判断该选哪个。这里解析文件名中的量化 token，映射成一句中文定位
/// （比特数 + 精度/大小/适用场景），帮助用户按显存与精度偏好选择。
///
/// 解析规则：取 basename（去 `.gguf`），按 `-` 切段，**从后往前**找第一个
/// 形如 `Q<n>_…` / `IQ<n>_…` / `BF16` / `F16` / `F32` 的 token（量化标记总是
/// 靠文件名末尾；模型名可能含数字如 `Qwen3.8-27B`，但 `27B` 不匹配量化形态）。
/// 识别到且映射表有说明 → `Some(说明)`；否则 `None`（UI 不显示）。
pub fn quant_comment(file_name: &str) -> Option<String> {
    let base = file_name.rsplit('/').next().unwrap_or(file_name);
    let base = base.strip_suffix(".gguf").unwrap_or(base);
    for seg in base.split('-').rev() {
        if !is_quant_token(seg) {
            continue;
        }
        let desc = match seg {
            "Q4_0" => "4-bit 经典量化 · 速度与精度均衡，多数场景推荐",
            "Q4_1" => "4-bit 变体 · 精度略高于 Q4_0，文件稍大",
            "Q5_0" | "Q5_1" => "5-bit 量化 · 精度优先，文件中等",
            "Q8_0" => "8-bit 高精度 · 质量最好，占用最高，需大显存",
            "Q2_K" | "Q3_K_S" | "Q3_K_M" | "Q3_K_L" => {
                "K-quant 低比特 · 文件小，精度损失明显，显存紧张可用"
            }
            "Q4_K_S" | "Q4_K_M" => "K-quant 4-bit · 质量/大小均衡，推荐档",
            "Q5_K_S" | "Q5_K_M" => "K-quant 5-bit · 质量优于 Q4_K，文件略大",
            "Q6_K" => "K-quant 6-bit · 接近原精度，文件较大",
            "BF16" | "F16" => "半精度 · 高质量，文件很大，需大显存",
            "F32" => "F32 原始权重 · 质量最高，文件最大，仅高显存",
            // i-quant：按 bit 数前缀归类，覆盖 XXS/XS/S/M/L 等全部变体，避免穷举遗漏
            //（如用户截图的 IQ2_XXS）。`is_quant_token` 已保证 `IQ<digit>_` 形态。
            _ => match seg.strip_prefix("IQ") {
                Some(rest) => match rest.chars().next().and_then(|c| c.to_digit(10)) {
                    Some(1) => "i-quant 1-bit · 极小文件，精度损失大，显存极紧张",
                    Some(2) => "i-quant 2-bit · 极小文件，精度损失较大",
                    Some(3) => "i-quant 3-bit · 小文件，精度适中",
                    Some(4) => "i-quant 4-bit · 小文件，精度较好",
                    _ => "i-quant · 极小文件，精度损失较大",
                },
                // 识别为量化但无映射（新格式）：给通用提示，避免静默无说明。
                None => return Some(format!("量化格式 {} · 请按显存与精度偏好选择", seg)),
            },
        };
        return Some(desc.to_string());
    }
    None
}

/// 判断某 token 是否为 llama.cpp 量化标记形态（纯函数，供 `quant_comment`）。
///
/// 匹配 `Q<n>_…`（Q4_0/Q8_0/Q3_K_S/Q6_K…）、`IQ<n>_…`（IQ1_M/IQ2_XS…）、
/// `BF16`/`F16`/`F32`。模型名段如 `27B`、`Qwen3.8` 不匹配。
fn is_quant_token(t: &str) -> bool {
    let b = t.as_bytes();
    let len = t.len();
    // F16/F32 仅 3 字符、BF16 4 字符：先判原样，避免下面的长度检查误杀。
    if t == "BF16" || t == "F16" || t == "F32" {
        return true;
    }
    // 其余量化至少 4 字符：Q<n>_… / IQ<n>_…（IQ 分支访问 b[3]，长度必须足够）。
    if len < 4 {
        return false;
    }
    if b[0] == b'I' && b[1] == b'Q' {
        return b[2].is_ascii_digit() && b[3] == b'_';
    }
    if b[0] == b'Q' && b[1].is_ascii_digit() {
        return b[2] == b'_';
    }
    false
}

/// R2-P2-14：判断是否为"206 部分内容却没有 Content-Length"的残缺落盘风险。
///
/// 该组合下无法计算总长度、完整性校验被跳过，继续写盘会静默产生残缺 GGUF。
/// 与 `resume_from` 无关：病态服务端即使没收到 Range 请求（resume_from==0）
/// 也可能返回 206，原守卫的 `resume_from > 0` 条件会漏掉这一边角。
/// 保留 `resume_from` 形参以固化语义并便于参数化单测。
fn needs_resume_abort(status: u16, _resume_from: u64, content_len: u64) -> bool {
    status == 206 && content_len == 0
}

/// 流式拉取并写盘（含进度回调与取消），供各源复用。
fn stream(
    url: String,
    dest_dir: &PathBuf,
    file_path: &str,
    on_progress: &mut impl FnMut(u64, u64, f64),
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dest_dir).map_err(|e| format!("创建目录失败：{}", e))?;
    // R2-P2-09：同时过滤 '/' 与 '\'，并拒绝 "."/".."/空 basename，
    // 防止 Windows 下 `sub\..\evil.gguf` 越界写入。与 local_file_path() 同一规则。
    let file_name = safe_basename(file_path).unwrap_or("download.gguf").to_string();
    let dest = dest_dir.join(&file_name);
    // v1.7.0（P0 修复）：写入 `.part` 临时文件，校验完整后才原子 rename 到目标。
    // 避免 CDN 提前断连时把残缺文件当成成功落盘（原有实现 n==0 即 Ok）。
    // v1.7.0（P1）：`.part` 保留以支持断点续传（中断/取消时不删除）。
    let part = dest_dir.join(format!("{}.part", file_name));
    let resume_from = std::fs::metadata(&part)
        .ok()
        .map(|m| m.len())
        .unwrap_or(0);

    let ag = agent(Duration::from_secs(5), Duration::from_secs(30));
    // 断点续传：有未完成 .part 时带 Range 请求剩余部分。
    let resp = if resume_from > 0 {
        ag.get(&url)
            .set("Range", &format!("bytes={}-", resume_from))
            .call()
            .map_err(|e| format!("请求失败：{}", e))?
    } else {
        ag.get(&url).call().map_err(|e| format!("请求失败：{}", e))?
    };

    // 416 = 服务端不接受该 Range（如 .part 已完整/文件变更）：删掉 .part 从头重下。
    let resp = if resp.status() == 416 && resume_from > 0 {
        let _ = std::fs::remove_file(&part);
        ag.get(&url).call().map_err(|e| format!("请求失败：{}", e))?
    } else {
        resp
    };

    let status = resp.status();
    let content_len = resp
        .header("Content-Length")
        .and_then(|h| h.parse::<u64>().ok())
        .unwrap_or(0);
    // v1.7.17（P1-04 静默数据损坏修复）/ R2-P2-14：206 部分内容响应却拿不到
    // Content-Length（服务端用 chunked 传输）时，若继续按「非 partial → File::create
    // 从头写」，落盘将只有部分数据却报「下载成功」，形成残缺 GGUF 的静默损坏。
    // R2 放宽条件：不再要求 resume_from > 0，覆盖服务端未收到 Range 也返回 206 的边角。
    if needs_resume_abort(status, resume_from, content_len) {
        let _ = std::fs::remove_file(&part);
        return Err("续传响应缺少 Content-Length，已清除断点，请重试".into());
    }
    // 206 且带 Content-Length 时按剩余字节追加；否则从头覆盖。
    let partial = status == 206 && resume_from > 0 && content_len > 0;
    let (total, initial_done) = if partial {
        (resume_from.saturating_add(content_len), resume_from)
    } else {
        (content_len, 0)
    };

    let mut f = if partial {
        // 追加模式：保留已下载字节。
        std::fs::OpenOptions::new()
            .append(true)
            .open(&part)
            .map_err(|e| format!("打开续传文件失败：{}", e))?
    } else {
        std::fs::File::create(&part).map_err(|e| format!("创建文件失败：{}", e))?
    };

    let mut reader = resp.into_reader();
    let mut buf = [0u8; 256 * 1024];
    let mut done = initial_done;
    let mut last_done = done;
    let mut last_report = Instant::now();

    let result = (|| -> Result<(), String> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("已取消".into());
            }
            let n = reader.read(&mut buf).map_err(|e| format!("读取失败：{}", e))?;
            if n == 0 {
                break;
            }
            f.write_all(&buf[..n]).map_err(|e| format!("写入失败：{}", e))?;
            done += n as u64;
            if last_report.elapsed().as_millis() >= 200 {
                let dt = last_report.elapsed().as_secs_f64().max(0.001);
                let speed = (done - last_done) as f64 / dt;
                on_progress(done, total, speed);
                last_report = Instant::now();
                last_done = done;
            }
        }
        // 完整性校验：服务端声明了 Content-Length 时必须收齐，否则判为不完整。
        if total > 0 && done < total {
            return Err(format!(
                "下载不完整：已收 {}/{} 字节（.part 已保留，重试可续传），可能网络中断",
                done, total
            ));
        }
        Ok(())
    })();

    match result {
        Ok(()) => {
            let _ = f.flush();
            drop(f);
            // 原子落盘：校验通过后才把 .part 改名为目标文件。
            if let Err(e) = std::fs::rename(&part, &dest) {
                let _ = std::fs::remove_file(&part);
                return Err(format!("保存文件失败：{}", e));
            }
            on_progress(done, total, 0.0);
            Ok(dest)
        }
        Err(e) => {
            drop(f);
            // v1.7.0：中断/取消/不完整时保留 .part 供下次续传（不删除）。
            Err(e)
        }
    }
}

/// 字节数人性化（GB / MB / KB / B）。
pub fn fmt_size(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const KB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // v1.7.0（P0）：搜索请求体转义正确性（防反斜杠/引号破坏 JSON 或注入）。
    #[test]
    fn ms_search_body_escapes_special_chars() {
        for q in [
            r"D:\models\Qwen",
            r"a\",
            r#"say "hi""#,
            "中文模型\n换行",
            " Collabora\x00",
        ] {
            let body = build_ms_search_body(q, 40);
            let v: serde_json::Value = serde_json::from_str(&body)
                .unwrap_or_else(|e| panic!("请求体应合法 JSON，query={:?}, body={}, err={}", q, body, e));
            assert_eq!(v["Name"].as_str().unwrap(), q, "query 应无损转义往返");
            assert_eq!(v["PageSize"].as_u64().unwrap(), 40);
            assert_eq!(v["SortBy"].as_str().unwrap(), "Default");
        }
    }

    // v1.7.0（P2）：响应解析纯函数单测（无需真网，覆盖 API 字段变更/缺字段）。
    #[test]
    fn parse_ms_search_normal_and_errors() {
        let ok = r#"{"Code":200,"Data":{"Model":{"Models":[
            {"Path":"Qwen","Name":"Q2.5-GGUF","Downloads":100,"Stars":5,"LastUpdatedTime":1700000000,"ModelType":["gguf"],"IsAccessible":1},
            {"Path":"x","Name":"","Downloads":1}
        ]}}}"#;
        let v = parse_ms_search(ok).unwrap();
        assert_eq!(v.len(), 1, "空 name 应被过滤");
        assert_eq!(v[0].id, "Qwen/Q2.5-GGUF");
        assert_eq!(v[0].downloads, 100);
        assert_eq!(v[0].likes, 5);
        assert!(!v[0].last_modified.is_empty(), "时间戳应转为日期");
        assert!(!v[0].gated);
        // code != 200 → Err
        assert!(parse_ms_search(r#"{"Code":500,"Message":"boom"}"#).is_err());
        // 缺 Data → 空列表（serde default），不 panic
        assert!(parse_ms_search(r#"{"Code":200}"#).unwrap().is_empty());
        // 畸形 JSON → Err
        assert!(parse_ms_search("{").is_err());
    }

    #[test]
    fn parse_ms_files_filters_dirs_and_zero_size() {
        let ok = r#"{"Code":200,"Data":{"Files":[
            {"Path":"model.gguf","Size":1000,"Type":"blob"},
            {"Path":"README.md","Size":10,"Type":"blob"},
            {"Path":"subdir/","Size":0,"Type":"tree"},
            {"Path":"zero.gguf","Size":0,"Type":"blob"}
        ]}}"#;
        let v = parse_ms_files(ok).unwrap();
        assert_eq!(v.len(), 2, "仅保留 size>0 的 blob");
        assert_eq!(v[0].path, "model.gguf");
        assert!(parse_ms_files(r#"{"Code":404,"Message":"not found"}"#).is_err());
        assert!(parse_ms_files(r#"{"Code":200}"#).unwrap().is_empty());
    }

    #[test]
    fn parse_hf_search_and_files() {
        let s = r#"[{"modelId":"org/m","downloads":42,"likes":3,"lastModified":"2024-01-01","pipeline_tag":"text-generation","gated":false}]"#;
        let v = parse_hf_search(s).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].id, "org/m");
        assert_eq!(v[0].downloads, 42);
        assert_eq!(v[0].task, "text-generation");
        // HF 搜索畸形 → Err
        assert!(parse_hf_search("not json").is_err());
        let f = r#"{"siblings":[{"rfilename":"a.gguf","size":100},{"rfilename":"b.txt","size":0}]}"#;
        let files = parse_hf_files(f).unwrap();
        assert_eq!(files.len(), 1, "size=0 应被过滤");
        assert_eq!(files[0].path, "a.gguf");
        // 缺 siblings → 空列表，不 panic
        assert!(parse_hf_files("{}").unwrap().is_empty());
    }

    #[test]
    fn fmt_size_bounds() {
        assert_eq!(fmt_size(500), "500 B");
        assert_eq!(fmt_size(2048), "2 KB");
        assert_eq!(fmt_size(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(fmt_size(3 * 1024 * 1024 * 1024), "3.00 GB");
        assert_eq!(fmt_size(0), "0 B");
    }

    #[test]
    fn format_matches_gguf() {
        let f = HfFormat::Gguf;
        assert!(f.matches("model-Q4_K_M.gguf", "repo"));
        assert!(!f.matches("model.gguf-split-a", "repo"));
        assert!(!f.matches("model.safetensors", "repo"));
    }

    // v1.7.3：辅助 GGUF（视觉投影器 / 独立词表）不能作为 llama.cpp 主模型，
    // 在 GGUF 格式匹配阶段即排除，避免搜索结果里混入不可加载文件。
    #[test]
    fn gguf_match_excludes_auxiliary_files() {
        let f = HfFormat::Gguf;
        // 视觉投影器（clip / mmproj）
        assert!(!f.matches("mmproj-model-f16.gguf", "repo"));
        assert!(!f.matches("model.mmproj.gguf", "repo"));
        assert!(!f.matches("ggml-mmproj-qwen2.5-vl.gguf", "repo"));
        // 独立词表
        assert!(!f.matches("ggml-vocab-qwen2.5.gguf", "repo"));
        assert!(!f.matches("ggml-vocab-llama.gguf", "repo"));
        // 大小写不敏感
        assert!(!f.matches("MMPROJ-model.gguf", "repo"));
        // 普通主模型不受影响
        assert!(f.matches("Qwen2.5-7B-Instruct-Q4_K_M.gguf", "repo"));
    }

    // ---------- v1.7.12：mmproj（视觉投影器）单独识别 ----------

    /// `is_mmproj_file` 精确识别视觉投影器，且与主模型 `matches` 互补（不重复）。
    #[test]
    fn mmproj_file_identified_and_excluded_from_main() {
        // 典型投影器命名
        assert!(is_mmproj_file("mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"));
        assert!(is_mmproj_file("Qwen2.5-VL-7B.mmproj.gguf"));
        assert!(is_mmproj_file("ggml-mmproj-qwen2.5-vl.gguf"));
        assert!(is_mmproj_file("org/Model/mmproj-model-f16.gguf"));
        // 大小写不敏感
        assert!(is_mmproj_file("MMPROJ-model.gguf"));
        // 非投影器：主模型 / 词表 / MTP / 非 gguf
        assert!(!is_mmproj_file("Qwen2.5-7B-Instruct-Q4_K_M.gguf"));
        assert!(!is_mmproj_file("ggml-vocab-qwen2.5.gguf"));
        assert!(!is_mmproj_file("mtp-Qwen4-35B-A3B-BF16.gguf"));
        assert!(!is_mmproj_file("mmproj-model.bin"));
        // 互补性：主模型 matches 排除它，但 is_mmproj_file 单独命中
        assert!(!HfFormat::Gguf.matches("mmproj-model-f16.gguf", "repo"));
        assert!(is_mmproj_file("mmproj-model-f16.gguf"));
    }

    // v1.7.4：MTP（多令牌预测/投机解码）草稿模型不能作为 llama.cpp 主模型（选中后
    // llama-server 以 0xc0000005 崩溃）。ggml-org 约定命名为 `mtp-*.gguf`，须在
    // GGUF 格式匹配阶段排除；**不得误伤合法主模型**（Qwen4-35B-A3B 主模型与
    // 草稿模型共享 `qwen4exp` 架构，只能按文件名区分）。
    #[test]
    fn gguf_match_excludes_mtp_draft_files() {
        let f = HfFormat::Gguf;
        // MTP 草稿模型（裸文件名与 HF 路径两种形态）
        assert!(!f.matches("mtp-Qwen4-35B-A3B-BF16.gguf", "repo"));
        assert!(!f.matches("ggml-org_Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-BF16.gguf", "repo"));
        // 变体命名（含 -mtp-）同样排除
        assert!(!f.matches("Qwen4-35B-A3B-mtp-draft.gguf", "repo"));
        // 合法主模型（与草稿模型共享 qwen4exp 架构）不受影响
        assert!(f.matches("Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf", "repo"));
        assert!(f.matches("Qwen3.5-0.8B-Q4_0.gguf", "repo"));
    }

    // v1.7.5：ModelScope 对可选数组字段（Libraries/ModelType）可能返回显式 `null`，
    // 旧实现 `#[serde(default)]` 只在字段缺失时生效，遇到 `null` 会整体解析失败
    // （invalid type: null, expected a sequence）。此测试验证 null 被容错为空数组。
    #[test]
    fn parse_ms_search_tolerates_null_sequence_fields() {
        // Libraries / ModelType 显式为 null；其余模型正常
        let body = r#"{"Code":200,"Data":{"Model":{"Models":[
            {"Path":"a","Name":"M1","Libraries":null,"ModelType":null},
            {"Path":"b","Name":"M2","Libraries":["gguf"],"ModelType":["gguf"]},
            {"Path":"c","Name":"M3","Libraries":null,"ModelType":null,"Downloads":5}
        ]}}}"#;
        let v = parse_ms_search(body).expect("null 序列字段应被容错解析");
        assert_eq!(v.len(), 3, "null 不应导致整个搜索失败，got {}", v.len());
        // M1 的 libraries 为 null -> 视为空 -> 保留（未知，由文件预检兜底）
        assert_eq!(v[0].id, "a/M1");
        // M2 正常保留
        assert_eq!(v[1].id, "b/M2");
        assert_eq!(v[2].downloads, 5, "null 之后的字段应正常解析");
    }

    // v1.7.5：文件列表的 Files 为 null 时也须容错（不 panic、返回空）。
    #[test]
    fn parse_ms_files_tolerates_null_files() {
        let body = r#"{"Code":200,"Data":{"Files":null}}"#;
        let v = parse_ms_files(body).expect("Files:null 应容错为空列表");
        assert!(v.is_empty(), "null 文件列表应视为空，got {}", v.len());
    }

    // v1.7.3：ModelScope 搜索阶段按 Libraries 字段剔除纯 pytorch / transformer
    // 权重仓库（不含 gguf），避免用户下载后无法被 llama.cpp 加载。
    #[test]
    fn parse_ms_search_filters_non_gguf_libraries() {
        let body = r#"{"Code":200,"Data":{"Model":{"Models":[
            {"Path":"a","Name":"M1-GGUF","Downloads":10,"Libraries":["gguf"]},
            {"Path":"b","Name":"M2-pytorch","Downloads":11,"Libraries":["pytorch"]},
            {"Path":"c","Name":"M3-both","Downloads":12,"Libraries":["gguf","pytorch"]},
            {"Path":"d","Name":"M4-unknown","Downloads":13}
        ]}}}"#;
        let v = parse_ms_search(body).unwrap();
        let ids: Vec<&str> = v.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"a/M1-GGUF"), "含 gguf 应保留，got {:?}", ids);
        assert!(
            !ids.contains(&"b/M2-pytorch"),
            "纯 pytorch 应被过滤，got {:?}",
            ids
        );
        assert!(ids.contains(&"c/M3-both"), "多格式含 gguf 应保留");
        assert!(
            ids.contains(&"d/M4-unknown"),
            "Libraries 缺省视为未知，保留（由文件预检兜底）"
        );
    }

    // v1.7.3：HF 搜索阶段按 pipeline_tag 剔除 embedding / 视觉 / 语音等非文本生成任务。
    #[test]
    fn parse_hf_search_filters_non_text_generation() {
        let body = r#"[
            {"modelId":"org/tg","pipeline_tag":"text-generation"},
            {"modelId":"org/conv","pipeline_tag":"conversational"},
            {"modelId":"org/emb","pipeline_tag":"feature-extraction"},
            {"modelId":"org/vlm","pipeline_tag":"image-text-to-text"},
            {"modelId":"org/asr","pipeline_tag":"automatic-speech-recognition"},
            {"modelId":"org/t2i","pipeline_tag":"text-to-image"},
            {"modelId":"org/unknown"}
        ]"#;
        let v = parse_hf_search(body).unwrap();
        let ids: Vec<&str> = v.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"org/tg"));
        assert!(ids.contains(&"org/conv"));
        assert!(ids.contains(&"org/unknown"), "缺省标签保留显示");
        assert!(!ids.contains(&"org/emb"), "embedding 应被过滤，got {:?}", ids);
        assert!(!ids.contains(&"org/vlm"), "视觉任务应被过滤");
        assert!(!ids.contains(&"org/asr"), "语音任务应被过滤");
        assert!(!ids.contains(&"org/t2i"), "文生图应被过滤");
    }

    // v1.7.3：is_text_generation_pipeline 单测（大小写 / 空白容错）。
    #[test]
    fn pipeline_tag_normalization() {
        assert!(is_text_generation_pipeline(""));
        assert!(is_text_generation_pipeline("text-generation"));
        assert!(is_text_generation_pipeline("Text-Generation"));
        assert!(is_text_generation_pipeline("  conversational  "));
        assert!(!is_text_generation_pipeline("embedding"));
        assert!(!is_text_generation_pipeline("feature-extraction"));
        assert!(!is_text_generation_pipeline("image-text-to-text"));
    }

    #[test]
    fn format_matches_awq() {
        let f = HfFormat::Awq;
        assert!(f.matches("model.awq", "repo"));
        assert!(f.matches("model-awq.gguf", "repo")); // 文件名含 awq，宽松匹配
        assert!(f.matches("model.safetensors", "TheBloke/Model-AWQ"));
        assert!(!f.matches("model.safetensors", "Other/Repo"));
    }

    #[test]
    fn format_matches_gptq() {
        let f = HfFormat::Gptq;
        assert!(f.matches("model.safetensors", "TheBloke/Model-GPTQ"));
        assert!(f.matches("model.gptq", "repo"));
        assert!(!f.matches("model.safetensors", "Other/Repo"));
    }

    #[test]
    fn format_matches_fp8() {
        let f = HfFormat::Fp8;
        assert!(f.matches("model-fp8.gguf", "repo"));
        assert!(f.matches("model.safetensors", "Model-FP8"));
        assert!(!f.matches("model.gguf", "Other/Repo"));
    }

    #[test]
    fn urlencode_utf8_and_space() {
        assert_eq!(urlencode("Qwen 2.5"), "Qwen%202.5");
        assert_eq!(urlencode("通"), "%E9%80%9A");
        assert_eq!(urlencode("abc-DEF_123"), "abc-DEF_123");
    }

    // v1.7.6：HF 文件列表 URL 必须保留 `/` 分隔符（path_enc），否则 HF 端点 400。
    #[test]
    fn hf_files_url_preserves_slash_and_encodes_segments() {
        assert_eq!(
            hf_files_url("https://hf-mirror.com", "Qwen/Qwen3-4B-Instruct-2507"),
            "https://hf-mirror.com/api/models/Qwen/Qwen3-4B-Instruct-2507?blobs=true"
        );
        // 含空格/特殊字符的段仍逐段编码，但 `/` 不编成 `%2F`
        let u = hf_files_url("https://hf-mirror.com", "org/my model/Repo");
        assert!(u.contains("/api/models/org/my%20model/Repo?blobs=true"), "实际：{}", u);
        assert!(!u.contains("%2F"), "不得把 / 编码为 %2F，实际：{}", u);
    }

    #[test]
    fn path_enc_keeps_slash() {
        assert_eq!(
            path_enc("Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
        );
        assert_eq!(path_enc("a b/c"), "a%20b/c");
    }

    #[test]
    fn epoch_to_date_known() {
        // 2026-12-09 附近
        assert_eq!(epoch_to_date(1796711275).len(), 10);
        // 2024-01-01 00:00:00 UTC = 1704067200
        assert_eq!(epoch_to_date(1704067200), "2024-01-01");
        // 2026-12-09 00:00:00 UTC = 1796774400
        assert_eq!(epoch_to_date(1796774400), "2026-12-09");
    }

    #[test]
    fn source_labels() {
        assert_eq!(RepoSource::ModelScope.base(), "");
        assert_eq!(RepoSource::HfMirror.base(), "https://hf-mirror.com");
        assert!(RepoSource::ModelScope.domestic());
        assert!(RepoSource::HfMirror.domestic());
        assert_eq!(RepoSource::ALL.len(), 2);
    }

    /// 真网冒烟：验证 ModelScope 搜索 → 文件列表 → 下载 URL 全链路（需网络，默认忽略）。
    #[test]
    #[ignore = "requires network"]
    fn network_modelscope_search_files() {
        let models = search(RepoSource::ModelScope, "Qwen2.5-0.5B-Instruct-GGUF", 5)
            .expect("modelscope search");
        assert!(!models.is_empty(), "搜索应返回结果");
        let first = &models[0];
        assert!(first.id.contains("Qwen"), "repo id 应含 Qwen，got {}", first.id);
        eprintln!("[smoke] 首个结果: {} (↓{} ♥{} 更新 {})", first.id, first.downloads, first.likes, first.last_modified);
        let files = list_files(RepoSource::ModelScope, &first.id).expect("modelscope files");
        assert!(files.iter().any(|f| f.path.ends_with(".gguf")), "应含 GGUF 文件");
        let gguf = files.iter().find(|f| f.path.ends_with(".gguf")).unwrap();
        eprintln!("[smoke] 文件: {} = {}", gguf.path, fmt_size(gguf.size));
    }

    /// 真网冒烟：下载一个极小文件（.gitattributes，1.6KB）验证 302→CDN 流式写盘全链路。
    #[test]
    #[ignore = "requires network"]
    fn network_modelscope_download_small() {
        let dir = std::env::temp_dir().join("hf_smoke_ms");
        let cancel = AtomicBool::new(false);
        let mut last: (u64, u64, f64) = (0, 0, 0.0);
        let path = download(
            RepoSource::ModelScope,
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            ".gitattributes",
            &dir,
            |done, total, speed| last = (done, total, speed),
            &cancel,
        )
        .expect("modelscope download");
        assert!(path.exists(), "文件应已写入: {}", path.display());
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        assert!(size > 0, "文件大小应 > 0，got {}", size);
        eprintln!(
            "[smoke] 下载完成: {} = {} B (进度 done={} total={})",
            path.display(),
            size,
            last.0,
            last.1,
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // v1.7.8：repo 目录名转义（与下载落盘目录一致）。
    #[test]
    fn repo_dir_name_escapes_slashes_and_illegal_chars() {
        assert_eq!(repo_dir_name("Qwen/Qwen3-4B-Instruct-2507"), "Qwen_Qwen3-4B-Instruct-2507");
        assert_eq!(repo_dir_name("orgA/Model"), "orgA_Model");
        assert_eq!(repo_dir_name("a/b:c*d?e\"f<g>h|i"), "a_b_c_d_e_f_g_h_i");
        // 无特殊字符原样保留。
        assert_eq!(repo_dir_name("Spark-X2.6-4B"), "Spark-X2.6-4B");
        // v1.7.17（P2-05）：路径穿越名字必须被中和，不得含 `..`。
        assert!(!repo_dir_name("..").contains(".."));
        assert_eq!(repo_dir_name(".."), "_");
        assert_eq!(repo_dir_name("."), "_");
        // 全点名字同样中和。
        assert_eq!(repo_dir_name("..."), "_");
        // 含合法内容的普通 repo 不受影响（回归保护）。
        assert_eq!(repo_dir_name("Qwen/Qwen3-4B"), "Qwen_Qwen3-4B");
    }

    // v1.7.8：本地落盘路径 = models_dir/repo_dir_name/basename（子目录文件只取 basename）。
    #[test]
    fn local_file_path_joins_repo_dir_and_basename() {
        let p = local_file_path("D:\\models", "Qwen/Qwen3-4B", "sub/dir/xx.gguf");
        let s = p.to_string_lossy().replace('\\', "/");
        assert!(s.ends_with("D:/models/Qwen_Qwen3-4B/xx.gguf"), "got {}", s);
        // 顶层文件（无子目录）同样只取文件名。
        let p2 = local_file_path("D:\\models", "Qwen/Qwen3-4B", "model.gguf");
        let s2 = p2.to_string_lossy().replace('\\', "/");
        assert!(s2.ends_with("D:/models/Qwen_Qwen3-4B/model.gguf"), "got {}", s2);
    }

    // v1.7.8：is_downloaded 判断（存在+大小匹配 / 存在但大小不足 / 不存在 / size 未知）。
    #[test]
    fn is_downloaded_detects_local_completion() {
        let dir = std::env::temp_dir().join(format!("hf_dl_check_{}", std::process::id()));
        let repo = "orgA/Model";
        let sub = dir.join(repo_dir_name(repo));
        std::fs::create_dir_all(&sub).unwrap();
        let f = sub.join("m.gguf");
        std::fs::write(&f, vec![0u8; 100]).unwrap();

        // 大小匹配 → 已下载。
        assert!(is_downloaded(dir.to_str().unwrap(), repo, "m.gguf", 100));
        // 大小不足（未下载完）→ 未下载。
        assert!(!is_downloaded(dir.to_str().unwrap(), repo, "m.gguf", 101));
        // 大小未知（size=0）→ 只要存在即已下载。
        assert!(is_downloaded(dir.to_str().unwrap(), repo, "m.gguf", 0));
        // 文件不存在 → 未下载。
        assert!(!is_downloaded(dir.to_str().unwrap(), repo, "other.gguf", 0));
        // 子目录路径按 basename 匹配（与落盘一致）。
        assert!(is_downloaded(dir.to_str().unwrap(), repo, "sub/m.gguf", 100));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // v1.7.10：量化说明解析（覆盖用户截图 Qwen3.8-27B 系列 + 边界）。
    #[test]
    fn quant_comment_parses_known_quantizations() {
        // 用户截图文件名 → 应识别出对应量化。
        assert_eq!(
            quant_comment("Qwen3.8-27B-Q4_0.gguf").unwrap(),
            "4-bit 经典量化 · 速度与精度均衡，多数场景推荐"
        );
        assert_eq!(
            quant_comment("Qwen3.8-27B-Q4_1.gguf").unwrap(),
            "4-bit 变体 · 精度略高于 Q4_0，文件稍大"
        );
        assert_eq!(
            quant_comment("Qwen3.8-27B-Q8_0.gguf").unwrap(),
            "8-bit 高精度 · 质量最好，占用最高，需大显存"
        );
        assert_eq!(
            quant_comment("Qwen3.8-27B-UD-IQ1_M.gguf").unwrap(),
            "i-quant 1-bit · 极小文件，精度损失大，显存极紧张"
        );
        assert_eq!(
            quant_comment("Qwen3.8-27B-UD-IQ2_S.gguf").unwrap(),
            "i-quant 2-bit · 极小文件，精度损失较大"
        );
        assert_eq!(
            quant_comment("Qwen3.8-27B-UD-IQ2_XXS.gguf").unwrap(),
            "i-quant 2-bit · 极小文件，精度损失较大"
        );
    }

    // v1.7.10：K-quant 与原始精度。
    #[test]
    fn quant_comment_parses_k_and_raw() {
        assert_eq!(
            quant_comment("Llama-3.1-8B-Instruct-Q4_K_M.gguf").unwrap(),
            "K-quant 4-bit · 质量/大小均衡，推荐档"
        );
        assert_eq!(
            quant_comment("Llama-3.1-8B-Instruct-Q6_K.gguf").unwrap(),
            "K-quant 6-bit · 接近原精度，文件较大"
        );
        assert_eq!(
            quant_comment("Model-BF16.gguf").unwrap(),
            "半精度 · 高质量，文件很大，需大显存"
        );
        assert_eq!(
            quant_comment("Model-F32.gguf").unwrap(),
            "F32 原始权重 · 质量最高，文件最大，仅高显存"
        );
    }

    // v1.7.10：无法识别 → None（不显示说明）；子目录路径也能解析。
    #[test]
    fn quant_comment_none_for_unrecognized() {
        assert_eq!(quant_comment("model.gguf"), None);
        assert_eq!(quant_comment("some-random-file.bin"), None);
        assert_eq!(quant_comment("Qwen3.8-27B-UD.gguf"), None); // 无量化标记
        // 子目录路径：取 basename 解析。
        assert!(quant_comment("sub/dir/Qwen3.8-27B-Q4_0.gguf").is_some());
    }

    // v1.7.17（QA 独立回归 P2-05）：路径穿越边界反例。
    // 空串 / "." / ".." / 全点名 / 含分隔符的穿越写法必须被中和为
    // 非空、不含 ".."、不含路径分隔符的安全目录名。
    #[test]
    fn qa_repo_dir_name_traversal_boundary_cases() {
        for evil in ["", ".", "..", "...", "......", "../", "..\\", "a/../.."] {
            let safe = repo_dir_name(evil);
            assert!(!safe.is_empty(), "repo_dir_name({evil:?}) 不得为空");
            // 安全的判据是「不是单独的 . / .. 目录跳转」，而非字面不含两个点：
            // "../" -> ".._" 含 ".." 但已无路径分隔符，落到 models_dir 内部的普通子目录。
            assert!(
                safe != "." && safe != "..",
                "repo_dir_name({evil:?}) = {safe:?} 仍为目录跳转名"
            );
            assert!(
                !safe.contains('/') && !safe.contains('\\'),
                "repo_dir_name({evil:?}) = {safe:?} 仍含路径分隔符"
            );
        }
        // 严格用例：这些输入必须整体映射为 "_"（原样即含 ".."）。
        for evil in ["", ".", "..", "...", "......"] {
            assert!(!repo_dir_name(evil).contains(".."), "repo_dir_name({evil:?}) 仍含 '..'");
        }
        assert_eq!(repo_dir_name(""), "_");
        assert_eq!(repo_dir_name("."), "_");
        assert_eq!(repo_dir_name(".."), "_");
        assert_eq!(repo_dir_name("..."), "_");
    }

    // R2-P2-09：文件名同样要过滤两种分隔符，并拒绝 "."/".."/空 basename。
    #[test]
    fn qa_safe_basename_rejects_both_separators_and_dot_names() {
        assert_eq!(safe_basename("sub/dir/model.gguf"), Some("model.gguf"));
        assert_eq!(safe_basename("sub\\dir\\model.gguf"), Some("model.gguf"));
        // 混合分隔符 + 穿越写法：只取最后一段，绝不保留 ".."。
        assert_eq!(safe_basename("sub\\..\\evil.gguf"), Some("evil.gguf"));
        assert_eq!(safe_basename("sub/../evil.gguf"), Some("evil.gguf"));
        for evil in ["", ".", "..", "a/b/..", "a\\b\\.", "a\\..\\"] {
            assert_eq!(safe_basename(evil), None, "safe_basename({evil:?}) 应拒绝");
        }
        // 回退名必须落在目录内部（纯路径拼接，不实际建文件）。
        let p = local_file_path("C:/models", "org/Model", "sub\\..\\");
        assert_eq!(p.file_name().unwrap_or_default(), "download.gguf");
        assert!(!p.to_string_lossy().contains(".."), "不得含目录跳转：{}", p.display());
        let p2 = local_file_path("C:/models", "org/Model", "sub\\evil.gguf");
        assert_eq!(p2.file_name().unwrap_or_default(), "evil.gguf");
    }

    // R2-P2-14：206 无 Content-Length 一律中止，含 resume_from==0 的病态边角。
    #[test]
    fn needs_resume_abort_parameterized() {
        assert!(needs_resume_abort(206, 0, 0), "206/0/0：未收 Range 却返回 206，必须阻断");
        assert!(needs_resume_abort(206, 4096, 0), "206/>0/0：chunked 续传，必须阻断");
        assert!(!needs_resume_abort(200, 0, 0), "200 全量不应被误伤");
        assert!(!needs_resume_abort(200, 4096, 0), "200 + 有断点也不应被误伤");
        assert!(!needs_resume_abort(206, 4096, 1024), "正常 206 带长度应放行续传");
        assert!(!needs_resume_abort(206, 0, 1024), "206/0/>0 有长度可校验，放行");
        assert!(!needs_resume_abort(416, 4096, 0), "其他状态码不触发该守卫");
    }
}
