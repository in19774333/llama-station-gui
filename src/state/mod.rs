//! `StationApp` 的子状态定义（S2 已完成接入）。
//!
//! 拆分为 6 个子状态（core / edit / chat / hf / guide / net），`StationApp` 只持有
//! `config` + 这 6 个 + `manager`，共 8 个顶层字段。历史沿革：S2-1 先做"影子定义"，
//! S2-2a~S2-2f 逐个迁移到位，S2-3 收口状态机方法，S2-4 补齐离线单测。
//!
//! 依赖方向：`state` 只依赖 service 层（backend / gpu_guide / hf / model_meta / sysperf /
//! chat / settings）与 egui 的 `Context`/`TextureHandle`，**不反向引用 `app.rs`**。

use crate::backend::{ModelInfo, ServiceStatus};
use crate::chat::Message;
use crate::gpu_guide::{BackendKind, DownloadProgress, GuideState};
use crate::hf;
use crate::model_meta::ModelMeta;
use crate::settings::Config;
use crate::sysperf::{SysPerf, SysPerfSampler};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// ---------- 从 app.rs 迁入的共享类型（位置变化，定义不变） ----------

/// 侧栏页面标识。
#[derive(PartialEq, Clone, Copy, Debug)]
pub(crate) enum Tab {
    Dashboard,
    Models,
    HfDownload,
    Chat,
    ApiService,
    Settings,
    ServiceLog,
}

/// 主操作忙碌状态。
#[derive(PartialEq, Clone, Copy, Debug)]
pub(crate) enum Busy {
    None,
    Starting,
    Stopping,
    Chatting,
}

/// HF 下载进度快照（`Arc<Mutex<..>>` 共享：后台线程写、UI 每帧读）。
#[derive(Clone, Debug, Default)]
pub(crate) struct HfDlProgress {
    /// 是否正在下载。
    pub(crate) running: bool,
    /// 目标 repo id。
    pub(crate) repo: String,
    /// 正在下载的文件名。
    pub(crate) file: String,
    /// 已下载字节。
    pub(crate) done: u64,
    /// 总字节（0 = 未知，无 Content-Length）。
    pub(crate) total: u64,
    /// 速度（B/s）。
    pub(crate) speed: f64,
    /// 成功标记（`running=false` 时有效）。
    pub(crate) ok: bool,
    /// 最终消息（成功 / 失败 / 取消）。
    pub(crate) msg: String,
    /// 目标目录（本地保存路径）。
    pub(crate) dest: String,
}

/// 连接自检结果（v1.4.0 / T20）。
///
/// 目标：把 llama-server 的原始报错翻译成「用户下一步该做什么」。
#[derive(Clone, Debug)]
pub(crate) enum ConnOutcome {
    /// 2xx：连接正常（附响应摘要）
    Ok(String),
    /// 401 / 403：token 不匹配
    Auth(String),
    /// 400 + `exceed_context_size_error`：上下文不足（本版本核心场景）
    CtxExceed {
        /// 服务端报告的提示 token 数（0 = 未解析到）
        prompt_tokens: u64,
        /// 服务端报告的当前 n_ctx（0 = 未解析到）
        n_ctx: u64,
        /// 原始响应体（截断后，供排查）
        raw: String,
    },
    /// 连接失败 / 超时：服务未启动或无响应
    NoResponse(String),
    /// 其他状态码：原样展示
    Other(String),
}

/// 后台任务返回结果（13 个业务变体 + S0-2 的 panic 变体）。
pub(crate) enum WorkerResult {
    Started(Result<u32, String>),
    Stopped(String),
    Chat(Result<String, String>),
    /// 应用 CUDA 组件包完成（携带更新后的 Config；Box 缩小 WorkerResult 变体尺寸）。
    Applied(Box<Result<Config, String>>),
    /// 引导内「重启服务」完成
    Restarted(Result<String, String>),
    /// CUDA 版启动失败后，自动回退 CPU 版的重启结果（设计 R6）
    Rollback(Result<String, String>),
    /// 一键启用完成：`Ok((实际GPU层数, 成功镜像))` 或可读错误（T8/T9）
    AutoEnabled(Result<(i32, String), String>),
    /// 连接自检完成（v1.4.0 / T20）
    ConnTested(ConnOutcome),
    /// 服务状态后台拉取完成：`(gen, 状态)`（v1.7.0 加世代号防旧结果覆盖）
    StatusRefreshed(u64, ServiceStatus),
    /// HF 关键词搜索完成：`(gen, 结果)`（v1.7.0 加世代号）
    HfSearched(u64, Result<Vec<hf::HfModel>, String>),
    /// HF repo 文件列表完成：`(gen, repo, 结果)`（v1.7.0 加世代号 + repo 双校验）
    HfFiles(u64, String, Result<Vec<hf::HfFile>, String>),
    /// HF 网络通道检测完成：`(gen, 探测结果)`（v1.7.0 加世代号）
    HfSourceDetected(u64, hf::SourceProbe),
    /// 格式预检单仓库完成：`(gen, repo, 文件列表结果)`
    HfPreChecked(u64, String, Result<Vec<hf::HfFile>, String>),
    /// S0-2：后台任务 panic（由 `catch_unwind` 捕获），携带 panic 文案。
    WorkerPanicked(String),
    /// S4-2：图片已在后台线程读完并解码成缩略 RGBA（UI 线程只做 `load_texture`）。
    ///
    /// `(文件名, Ok((原始字节, 解好的 RGBA 图)) | Err(原因))`：原始字节要留在
    /// `pending_images` 里供发送时编码，RGBA 只是为了省掉 UI 线程的全图解码。
    ImageDecoded(
        String,
        Result<(Vec<u8>, eframe::egui::ColorImage), String>,
    ),
}

/// S6-2：保存结果的写回位置——谁发起的保存，结果就写回谁那条提示。
///
/// 不用字符串路径而用枚举：写回点固定只有 4 处，枚举能让「新增保存点却忘了给
/// 提示」变成编译期错误，而不是用户点了没反应。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveSlot {
    /// 「对外服务」页的提示条。
    GuideApi,
    /// 「GPU 加速引导」页的提示条。
    Guide,
    /// 「设置」页的保存提示。
    EditSave,
    /// 总览 / 模型页的通用操作提示。
    CoreOp,
}

/// S6-2：一次「保存配置」请求（渲染层不再直接落盘）。
///
/// 背景：S3 起 `src/ui/*.rs` 自称「本目录不得有副作用」，但 `persist()`（磁盘写）
/// 一直留在渲染函数里，共 7 处。egui 是立即模式，`ui.add()` 的点击判定就发生在
/// 渲染通道内，于是「点一下 → 当场写盘」把 IO 抖进了绘制帧。
///
/// 现在渲染层只声明意图（本结构），由 `StationApp::tick` 在渲染通道之外落盘一次，
/// 再按 `slot` 回填用户可见的提示。**保存的内容与时机语义不变**：`config` 的改动
/// 仍在点击当帧完成（界面立刻反映），只有磁盘写延迟到下一帧开头。
#[derive(Clone, Debug)]
pub(crate) struct SaveRequest {
    /// 结果写回哪条提示。
    pub(crate) slot: SaveSlot,
    /// 成功文案；`None` 表示成功时保持静默（引导页那两个开关就是这种）。
    pub(crate) ok: Option<String>,
    /// 失败文案前缀（错误原文接在前缀与后缀之间）。
    pub(crate) err_prefix: String,
    /// 失败文案后缀。拆两段而不是 `{}` 模板替换：原文案既有
    /// `…保存失败：{}（重启后将回退）`，也有 `…保存失败：{}`（token 生成那条没有
    /// 回退提示），拼接能逐字还原两种形状，不必假设模板里占位符长什么样。
    pub(crate) err_suffix: String,
}

impl SaveRequest {
    /// 成功静默、失败报「前缀 + 错误 + 后缀」（引导页两个开关的形态）。
    pub(crate) fn quiet(slot: SaveSlot, err_prefix: impl Into<String>) -> Self {
        Self {
            slot,
            ok: None,
            err_prefix: err_prefix.into(),
            err_suffix: "（重启后将回退）".to_string(),
        }
    }
}

// ---------- 6 个子状态（S2-2a~S2-2f 已全部接管，StationApp 顶层字段仅剩 8 个） ----------

/// 核心状态：页面、模型、服务状态、性能采样与通用忙碌标志。
pub(crate) struct CoreState {
    pub(crate) tab: Tab,
    pub(crate) models: Vec<ModelInfo>,
    pub(crate) selected: Option<String>,
    pub(crate) status: ServiceStatus,
    pub(crate) last_refresh: String,
    pub(crate) busy: Busy,
    pub(crate) op_msg: String,
    pub(crate) meta_path: String,
    pub(crate) meta: Option<ModelMeta>,
    pub(crate) meta_err: String,
    pub(crate) sys_perf: SysPerf,
    pub(crate) sys_sampler: SysPerfSampler,
    pub(crate) status_timer: std::time::Instant,
    pub(crate) window_fitted: bool,
    pub(crate) log_follow: bool,
}

impl CoreState {
    /// S2-3：业务型后台任务收尾（Started/Stopped/Chat 的 Ok/Err 共用）。
    pub(crate) fn finish_busy(&mut self) {
        self.busy = Busy::None;
    }

    /// 构造与 `StationApp::new()` 完全一致的初始值（S2-2a 直接搬入）。
    pub(crate) fn new(tab: Tab, sysperf_refresh_ms: u64) -> Self {
        Self {
            tab,
            models: Vec::new(),
            selected: None,
            status: ServiceStatus::default(),
            last_refresh: String::new(),
            busy: Busy::None,
            op_msg: String::new(),
            meta_path: String::new(),
            meta: None,
            meta_err: String::new(),
            sys_perf: SysPerf::default(),
            sys_sampler: SysPerfSampler::new(sysperf_refresh_ms),
            status_timer: std::time::Instant::now(),
            window_fitted: false,
            log_follow: true,
        }
    }
}

/// 设置页临时编辑值。
pub(crate) struct SettingsEdit {
    pub(crate) exe: String,
    pub(crate) models: String,
    pub(crate) port: String,
    pub(crate) ctx: String,
    pub(crate) gl: String,
    pub(crate) mmproj: String,
    pub(crate) save_msg: String,
}

/// 对话页状态。
pub(crate) struct ChatState {
    pub(crate) history: Vec<Message>,
    pub(crate) input: String,
    pub(crate) temperature: f32,
    pub(crate) chat_scroll: bool,
    /// 待发送图片（文件名 + 原始字节 + 缩略图纹理）。
    pub(crate) pending_images: Vec<(String, Vec<u8>, eframe::egui::TextureHandle)>,
    /// S4-2b：仍在后台解码的图片数。
    ///
    /// S4-2 把「读文件 + 解码 + to_rgba8」搬进 worker 后引入了一个退化：用户选完
    /// 一张 4000×3000 的大图立刻点「发送」时，worker 还没回来，`pending_images`
    /// 仍是空的——图片会被**静默丢弃**（文本照常发出）。发送前必须挡住。
    pub(crate) pending_decodes: usize,
}

impl ChatState {
    /// 还有图片在解码时不允许发送，否则那张图会被静默丢掉。
    ///
    /// 做成方法而不是在 UI 里散着写 `> 0`：点击「发送」与 Ctrl+Enter 两条入口
    /// 走的是同一个 `chat_try_send`，判据只在这里定义一次。刻意**不**去禁用按钮——
    /// 禁用态不会告诉用户「为什么」也点不了，而这里能明确提示「请稍候再发送」。
    pub(crate) fn send_blocked_by_decoding(&self) -> bool {
        self.pending_decodes > 0
    }
}

/// HF 搜索 / 文件列表 / 下载状态（20 个 `hf_*` 字段 + 队列 + mmproj 提示）。
pub(crate) struct HfState {
    pub(crate) query: String,
    pub(crate) format: hf::HfFormat,
    pub(crate) source: hf::RepoSource,
    pub(crate) source_checked: bool,
    pub(crate) detecting: bool,
    pub(crate) source_statuses: Vec<(hf::RepoSource, Result<std::time::Duration, String>)>,
    pub(crate) results: Vec<hf::HfModel>,
    pub(crate) searching: bool,
    pub(crate) search_msg: String,
    pub(crate) files: Vec<hf::HfFile>,
    pub(crate) sel_repo: String,
    pub(crate) files_loading: bool,
    pub(crate) files_err: String,
    pub(crate) dl: Arc<Mutex<HfDlProgress>>,
    pub(crate) dl_cancel: Arc<AtomicBool>,
    pub(crate) filter_no_match: bool,
    pub(crate) prechecked: HashMap<String, bool>,
    pub(crate) files_cache: HashMap<String, Vec<hf::HfFile>>,
    pub(crate) precheck_total: usize,
    pub(crate) precheck_done: usize,
    pub(crate) dl_queue: VecDeque<(String, String)>,
    pub(crate) pending_mmproj_prompt: Option<(String, String, String)>,
}

impl HfState {
    /// 初始状态（字段取值与迁移前 `StationApp::new()` 的逐字段字面量完全一致）。
    ///
    /// S2-4：收进构造函数，使 UI 层与状态机单测共享同一份初始值，避免两处漂移。
    pub(crate) fn new() -> Self {
        Self {
            query: String::new(),
            format: hf::HfFormat::Gguf,
            source: hf::RepoSource::ModelScope,
            source_checked: false,
            detecting: false,
            source_statuses: Vec::new(),
            results: Vec::new(),
            searching: false,
            search_msg: String::new(),
            files: Vec::new(),
            sel_repo: String::new(),
            files_loading: false,
            files_err: String::new(),
            dl: Arc::new(Mutex::new(HfDlProgress::default())),
            dl_cancel: Arc::new(AtomicBool::new(false)),
            filter_no_match: true,
            prechecked: HashMap::new(),
            files_cache: HashMap::new(),
            precheck_total: 0,
            precheck_done: 0,
            dl_queue: VecDeque::new(),
            pending_mmproj_prompt: None,
        }
    }

    /// S2-3：丢弃在途/已展示的旧源结果（切源时使用）。
    ///
    /// 世代号自增后，在途的 `HfSearched` / `HfFiles` / `HfPreChecked` 结果都会被
    /// 过期分支直接丢弃，**不会再走到各自分支里的 busy 复位**；因此必须在这里就地
    /// 收尾，否则 UI 会永久停在「搜索中／加载文件」，且 `spawn_*` 的 busy 守卫会
    /// 挡住后续操作（见 R2-P1-02）。
    ///
    /// 注意：**不要**把本方法塞进 `handle_worker_result` 的过期分支——过期恰恰说明
    /// 有更新的一代请求在途，在那里复位会误清新一代的忙碌标志。
    pub(crate) fn discard_stale(&mut self) {
        self.searching = false;
        self.files_loading = false;
        self.files.clear();
        self.files_err.clear();
        self.results.clear();
        self.prechecked.clear();
        self.precheck_total = 0;
        self.precheck_done = 0;
    }
}

/// GPU 引导 / 一键启用 / API 服务 / 连接自检的扩展状态。
pub(crate) struct GuideExtState {
    pub(crate) state: GuideState,
    pub(crate) detected_backend: BackendKind,
    pub(crate) zip: Option<String>,
    pub(crate) msg: String,
    pub(crate) effective_ngl: i32,
    pub(crate) dl_progress: Arc<Mutex<DownloadProgress>>,
    pub(crate) dl_cancel: Arc<AtomicBool>,
    pub(crate) conn: Option<ConnOutcome>,
    pub(crate) conn_busy: bool,
    pub(crate) show_api_token: bool,
    pub(crate) api_msg: String,
}

/// 后台线程通信与请求-回填世代号（S4 将在此加入并发闸门）。
pub(crate) struct NetHub {
    pub(crate) tx: std::sync::mpsc::Sender<WorkerResult>,
    pub(crate) rx: Option<std::sync::mpsc::Receiver<WorkerResult>>,
    pub(crate) ctx: eframe::egui::Context,
    pub(crate) status_gen: u64,
    pub(crate) hf_query_gen: u64,
    pub(crate) hf_files_gen: u64,
    pub(crate) hf_detect_gen: u64,
    /// S2-3：预检世代号统一为 `u64`（与其余 4 个世代号一致），消除跨类型转换。
    pub(crate) hf_precheck_gen: u64,
    pub(crate) precheck_cancel: Arc<AtomicBool>,
    /// S4-1：全局并发闸门——当前在途 worker 数（上限 [`NetHub::MAX_SLOTS`]）。
    slots: Arc<AtomicUsize>,
    /// S4-1：状态刷新在途去重位（同一时刻最多 1 个 status worker）。
    status_inflight: Arc<AtomicBool>,
    /// S5-3：满载时的待办队列——**不阻塞调用线程、也不丢任务**。
    ///
    /// S4-1 的做法是「满 4 个就让调用方（UI 线程）让步等待至多 400ms 再超额放行」，
    /// QA 判「可接受但可优化」：4 个长下载占满槽位后，之后每次点按钮都要卡 400ms。
    /// 现在改成入队 + worker 线程复用：任务一定会被执行，只是晚一点。
    pending: Arc<Mutex<VecDeque<Job>>>,
}

/// S5-3：待办后台任务（已装箱，可跨线程移动）。
///
/// 定义在 `mod.rs` 而非 `gate.rs`：它是 [`NetHub::pending`] 这个字段的类型，
/// 属于「数据定义」；`gate.rs` 通过 `use super::*` 取用。
type Job = Box<dyn FnOnce() -> WorkerResult + Send + 'static>;

/// S2-3：后台请求的世代号种类（与 `WorkerResult` 的过期判定一一对应）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GenKind {
    Status,
    HfQuery,
    HfFiles,
    HfDetect,
    HfPrecheck,
}

impl NetHub {
    /// 新建后台通道 + 世代号初值（与迁移前 `StationApp::new()` 一致）。
    pub(crate) fn new(ctx: eframe::egui::Context) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        Self {
            tx,
            rx: Some(rx),
            ctx,
            status_gen: 0,
            hf_query_gen: 0,
            hf_files_gen: 0,
            hf_detect_gen: 0,
            hf_precheck_gen: 0,
            precheck_cancel: Arc::new(AtomicBool::new(false)),
            slots: Arc::new(AtomicUsize::new(0)),
            status_inflight: Arc::new(AtomicBool::new(false)),
            pending: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// S2-3：`gen` 是否已过期（与当前世代号不一致）。
    pub(crate) fn stale(&self, kind: GenKind, gen: u64) -> bool {
        match kind {
            GenKind::Status => self.status_gen != gen,
            GenKind::HfQuery => self.hf_query_gen != gen,
            GenKind::HfFiles => self.hf_files_gen != gen,
            GenKind::HfDetect => self.hf_detect_gen != gen,
            GenKind::HfPrecheck => self.hf_precheck_gen != gen,
        }
    }
}

// ---------- S6-1：按职责拆成子模块（纯搬迁，零行为变化） ----------
//
// 手法与 S3 拆 `app.rs` 一致：`mod.rs` 只留「数据子结构 + 类型定义」，把
// 「并发闸门」与「线程基建」各自独立成文件。拆的理由不是行数本身，而是这三块
// 的**变更原因完全不同**：改闸门（并发/死锁/丢任务）的人不该被迫在 1400 行里
// 翻找状态字段；加线程兜底的人也不该动「ChatState 有哪些字段」。
mod gate;
mod thread;

pub(crate) use thread::{panic_payload_text, PanicGuard};

#[cfg(test)]
mod tests;
