use crate::backend::{self as bk, ServiceManager};
use crate::chat::Message;
use crate::gpu_guide::{
    self, BackendKind, DownloadProgress, DownloadStage, GuideState,
};
use crate::hf;
use crate::model_meta::{self as mm, recommend_ctx_pure};
use crate::settings::Config;
use eframe::egui;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

// S6-2：保存配置的命令通道（渲染层只登记意图，落盘在这里）单独成文件，
// 与 `app/tests.rs` 同结构——`app.rs` 已逼近 1500 行硬线。
mod save;

// S2-1：共享类型迁入 `state` 模块；`Tab` 仍以 `app::Tab` 路径对外（main.rs 使用）。
pub(crate) use crate::state::Tab;
use crate::state::{
    Busy, ChatState, ConnOutcome, CoreState, GenKind, GuideExtState, HfDlProgress, HfState,
    NetHub, PanicGuard, SaveRequest, SaveSlot, SettingsEdit, WorkerResult,
};

impl Tab {
    /// 解析启动参数 `--page`，便于截图/自动化直达指定页（不传则默认总览，不影响正常启动）。
    pub fn from_arg(s: &str) -> Option<Tab> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dash" | "dashboard" => Some(Tab::Dashboard),
            "models" | "model" => Some(Tab::Models),
            "hf" | "download" | "hf-download" => Some(Tab::HfDownload),
            "chat" => Some(Tab::Chat),
            "api" | "apiservice" | "api-service" => Some(Tab::ApiService),
            "settings" | "setting" => Some(Tab::Settings),
            "log" | "servicelog" | "service-log" => Some(Tab::ServiceLog),
            _ => None,
        }
    }
}

/// S0-2：worker 异常收尾时需要统一复位的忙碌标志集合。
///
/// 用可变引用聚合四个分散字段，使复位逻辑成为可单测的纯函数；
/// `StationApp` 与测试夹具都能复用同一实现，避免"测试测的是另一套代码"。
struct BusyFlags<'a> {
    busy: &'a mut Busy,
    conn_busy: &'a mut bool,
    hf_searching: &'a mut bool,
    hf_files_loading: &'a mut bool,
}

/// S0-2：把全部忙碌标志复位为"空闲"。
///
/// worker panic 后若不复位，UI 会永久停在"启动中/搜索中/加载中"，只能重启应用。
fn settle_busy(flags: &mut BusyFlags<'_>) {
    *flags.busy = Busy::None;
    *flags.conn_busy = false;
    *flags.hf_searching = false;
    *flags.hf_files_loading = false;
}

/// 将刷新间隔（毫秒）格式化为人类可读提示（如 2000 → "2s"、1500 → "1.5s"）。
/// F1：供「自动刷新 · N s」提示使用，避免硬编码 2s 与配置漂移。
pub(crate) fn format_refresh_hint(ms: u64) -> String {
    let secs = ms as f64 / 1000.0;
    if (secs - secs.round()).abs() < 1e-6 {
        format!("{:.0}s", secs)
    } else {
        format!("{:.1}s", secs)
    }
}

/// 按**字符**（非字节）截断，避免把中文/emoji 切成非法 UTF-8。
///
/// S1-2：实现已外迁到 `format::truncate_chars`，这里保留薄封装以维持既有调用点。
fn truncate_text(s: &str, max_chars: usize) -> String {
    crate::format::truncate_chars(s, max_chars)
}

/// R2-P1-01：是否允许把监听地址切到 `0.0.0.0`（局域网可访问）。
///
/// 内置网页**不校验 token**（仅 /v1 API 校验），因此必须在开关处强制要求
/// 已启用鉴权且 token 非空，拒绝"裸奔到局域网"。纯函数便于单测。
pub(crate) fn lan_allowed(api_enabled: bool, token_nonempty: bool) -> bool {
    api_enabled && token_nonempty
}

/// R2-P2-01：按**字符**（非字节）截取 `last_modified` 前缀。
///
/// HF API 返回的日期串可能含多字节 UTF-8；原实现 `&s[..s.len().min(10)]`
/// 会在多字节字符中间切断，egui 绘制时直接 panic。纯函数便于单测。
pub(crate) fn short_modified(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// R2-P2-04：状态刷新触发后应保留的"量化余数"时长。
///
/// 返回 `elapsed.saturating_sub(period)`（即超出周期的部分）。调用方用
/// `Instant::now() - overflow` 重置计时器，等价于让计时器仅前进一个 period，
/// 从而把 2s 心跳带来的余数带入下一周期，避免恒定 6s 的系统性漂移。
/// 纯函数便于单测（无需真实时钟）。
fn refresh_overflow(elapsed: Duration, period: Duration) -> Duration {
    elapsed.saturating_sub(period)
}

/// S0-4：单张图片的大小上限（20 MiB）与尺寸上限（4096×4096）。
///
/// 上限先于整图解码生效：解码 8000×8000 PNG 会瞬间分配数百 MB 并卡住 UI 线程，
/// 因此这里只读文件头尺寸，超限直接拒绝。
const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 4096;

/// S0-4：图片硬限制守卫（纯函数，离线可测）。
///
/// 成功返回 `(原始字节, 尺寸描述)`；任何失败都返回具体原因，供调用方写入 `op_msg`。
/// 尺寸读取走 `ImageReader::into_dimensions()`，只读头部，不解码整张图片。
pub(crate) fn image_guard(path: &Path) -> Result<(Vec<u8>, String), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("无法读取图片文件：{}", e))?;
    if !meta.is_file() {
        return Err("所选路径不是普通图片文件".to_string());
    }
    if meta.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "图片超过 {} MiB 限制（实际 {:.1} MiB）",
            MAX_IMAGE_BYTES / 1024 / 1024,
            meta.len() as f64 / (1024.0 * 1024.0)
        ));
    }
    let (width, height) = image::ImageReader::open(path)
        .map_err(|e| format!("无法打开图片：{}", e))?
        .with_guessed_format()
        .map_err(|e| format!("无法识别图片格式：{}", e))?
        .into_dimensions()
        .map_err(|e| format!("无法读取图片尺寸：{}", e))?;
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(format!(
            "图片尺寸 {}×{} 超过 {}×{} 限制",
            width, height, MAX_IMAGE_DIM, MAX_IMAGE_DIM
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("无法读取图片内容：{}", e))?;
    Ok((bytes, format!("{}×{}", width, height)))
}

/// 在 `s` 中查找 `pat` 之后紧跟的十进制数字（用于无 JSON 结构时兜底解析 n_ctx）。
fn num_after(s: &str, pat: &str) -> Option<u64> {
    let i = s.find(pat)? + pat.len();
    let digits: String = s[i..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().ok()
}

pub struct StationApp {
    pub(crate) config: Config,
    /// S2-2a：页面/模型/服务状态/性能采样/通用 busy 已迁入子状态。
    pub(crate) core: CoreState,
    /// S2-2b：设置页临时编辑值。
    pub(crate) edit: SettingsEdit,
    /// S2-2c：对话历史/输入/温度/图片。
    pub(crate) chat: ChatState,
    /// S2-2d：HF 搜索 / 文件列表 / 下载。
    pub(crate) hf: HfState,
    /// S2-2e：GPU 引导 / 一键启用 / API 服务 / 连接自检。
    pub(crate) guide: GuideExtState,
    /// S2-2e：后台线程通信与请求-回填世代号。
    pub(crate) net: NetHub,
    pub(crate) manager: ServiceManager,
    /// S6-2：渲染层攒下的「保存配置」命令，由 [`StationApp::tick`] 在渲染通道外
    /// 统一落盘。放在顶层而不是塞进某个子状态：它是「UI → 应用」的命令通道，
    /// 不属于任何一个页面的业务数据。
    pub(crate) pending_saves: Vec<SaveRequest>,
    /// v1.7.18：侧边栏品牌 Logo 纹理（羊驼图标，与 exe/窗口图标同源）。
    /// `new_headless`（测试路径）不加载，渲染时回退手绘「L」。
    pub(crate) brand_icon: Option<egui::TextureHandle>,
}

/// 服务状态自动刷新间隔（秒）。与性能采样（sysperf_refresh_ms，通常 2s）解耦：
/// status 每次会起 netstat + /health + /props 子进程/HTTP，不宜过于频繁。
const STATUS_REFRESH_SECS: u64 = 5;

/// S0-5：上下文滑轨刻度从 `model_meta::CTX_TIERS` 派生，删除本地重复硬编码。
///
/// `CTX_TIERS` 第一档是 4K，低于滑轨下限 8K，派生时跳过；其余 10 档一一对应，
/// 因此拖拽吸附与推荐档位不会再各写一份而漂移。
pub(crate) const TICKS: [i64; mm::CTX_TIERS.len() - 1] = {
    let mut ticks = [0_i64; mm::CTX_TIERS.len() - 1];
    let mut i = 0usize;
    let mut n = 0usize;
    while i < mm::CTX_TIERS.len() {
        let tier = mm::CTX_TIERS[i] as i64;
        if tier >= 8192 {
            ticks[n] = tier;
            n += 1;
        }
        i += 1;
    }
    ticks
};

/// R2-P2-15：总览页左右卡片对齐用的固定"外壳高度"（标题 + 徽章 + 分割线）。
///
/// 该值由实际渲染实测得到（129.0 逻辑像素），左右两卡必须共用同一常量，
/// 否则主题字号 / 间距一改就错位。修改主题度量时需重新实测此值。
pub(crate) const DASH_CARD_CHROME_H: f32 = 129.0;

/// v1.7.17（P2-09）：进度 Mutex 锁中毒统一风格——统一从 PoisonError 恢复内部值，
/// 避免某处 `if let Ok` 在锁中毒时静默跳过进度更新。仅用于进度展示相关锁。
pub(crate) fn lock_progress<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// S0-2：worker panic 的用户可见提示（纯函数，便于单测断言非空）。
fn worker_panic_message(msg: &str) -> String {
    format!(
        "× 后台任务异常，已恢复（可重试当前操作）：{}",
        truncate_text(msg, 200)
    )
}

/// v1.7.18：解码内嵌的 256×256 羊驼图标为 egui 纹理（侧边栏品牌 Logo）。
/// 与 exe / 窗口图标同源；解码失败（理论上不可达）返回 None，渲染回退手绘「L」。
fn load_brand_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let bytes = include_bytes!("../assets/app_icon_256.png");
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color_image =
        egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
    Some(ctx.load_texture("brand-icon", color_image, egui::TextureOptions::LINEAR))
}


impl StationApp {

    /// 周期刷新服务状态（每 STATUS_REFRESH_SECS 秒）。
    ///
    /// 修复「启动后状态不自动更新」——模型加载可能超过 start() 的 40s 等待，
    /// 或服务中途退出，旧实现只在手动点「刷新状态」/切页时更新，
    /// 侧栏「在线/离线」与总览徽章因此长期停留在旧值。
    /// 只刷新 status + 后端标签，不重扫模型（避免每 5s 一次 read_dir），
    /// 也不调用 update_backend()（其内部会起 nvidia-smi，交由性能采样负责）。
    /// 后台线程拉取：服务器无响应时 connect 被拒可阻塞 2s+，不可同步阻塞 UI 线程。
    ///
    /// R2-P2-04（P2-11 返工）：V1 的 `Duration` 化只是数学等价变换，实测仍恒定 6s。
    /// 真正原因：下方 2s 心跳把触发点量化到 t=6/12/18…，而触发后 `timer = now()`
    /// 又把 1s 溢出丢掉。此处改用 `now - (elapsed - period)` 保留余数（等价于
    /// 计时器只前进一个 period），2s 心跳下触发点变为 6→10→16→20…（间隔 4/6 交替），
    /// 平均回到 5s，消除系统性漂移。见 `tests::refresh_overflow_*` 单测。
    fn tick_status_refresh(&mut self) {
        let elapsed = self.core.status_timer.elapsed();
        let period = Duration::from_secs(STATUS_REFRESH_SECS);
        if elapsed >= period {
            // 余数最多补偿一个周期：长时间挂起（笔记本睡眠）后 elapsed 可达数千秒，
            // 若全额保留会让计时器落在很久以前，导致后续每帧都触发刷新（补帧风暴）。
            let carry = refresh_overflow(elapsed, period).min(period);
            self.core.status_timer = std::time::Instant::now() - carry;
            self.spawn_status_refresh();
        }
    }

    /// 首帧兜底：若窗口仍超出显示器（小屏 / 高缩放 / 系统定位偏移），
    /// 收缩尺寸并把窗口移回屏幕内，避免底部输入框、右侧按钮不可见。
    fn fit_window_once(&mut self, ctx: &egui::Context) {
        if self.core.window_fitted {
            return;
        }
        self.core.window_fitted = true;
        let vp = ctx.input(|i| i.viewport().clone());
        let Some(mon) = vp.monitor_size else {
            return;
        };
        if let Some(inner) = vp.inner_rect {
            let want = egui::vec2(
                inner.width().min(mon.x * 0.96),
                inner.height().min(mon.y * 0.88),
            );
            if (want.x - inner.width()).abs() > 1.0 || (want.y - inner.height()).abs() > 1.0 {
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(want));
            }
        }
        if let Some(outer) = vp.outer_rect {
            if outer.bottom() > mon.y {
                let y = (mon.y - outer.height() - 4.0).max(0.0);
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(
                    egui::pos2(outer.left(), y),
                ));
            }
        }
    }
    /// 启动期配置加载 + 局域网监听自愈（S5-1 从 `new` 1:1 抽出，逻辑未改）。
    ///
    /// 返回 `(config, 警告文案)`；警告由调用方并入设置页横幅。
    fn load_startup_config() -> (Config, Option<String>) {
        // v1.7.0（P0）：配置损坏时给出可见警告（文件已由 load_with_warning 备份，不静默覆盖）。
        let (mut config, mut config_warning) = Config::load_with_warning();
        // R2-P1-01：启动期自愈——局域网监听（0.0.0.0）必须搭配鉴权，否则强制回落回环地址。
        // 内置网页不校验 token，无鉴权的 0.0.0.0 等于把推理能力暴露给整个网段。
        // 判据与 UI toggle 的 lan_allowed 保持一致：backend 仅在 api_enabled && token 非空
        // 时才注入 LLAMA_API_KEY，故「启用了鉴权但 token 为空」同样属于无鉴权暴露。
        // 仅在内存中回落（下次保存配置时落盘），并把警告并入 config_warning 全页横幅。
        if config.api_bind_host == "0.0.0.0" && !lan_allowed(config.api_enabled, !config.api_token.is_empty()) {
            config.api_bind_host = "127.0.0.1".to_string();
            let warn = "检测到监听 0.0.0.0 但未启用有效 API 鉴权（未开启鉴权或 token 为空；网页端不校验 token），已强制回落至 127.0.0.1；如需局域网访问，请先启用鉴权并生成 token。".to_string();
            eprintln!("[config] {}", warn);
            config_warning = Some(match config_warning {
                Some(prev) => format!("{}；{}", prev, warn),
                None => warn,
            });
        }
        (config, config_warning)
    }

    /// S5-1：**不依赖 `eframe::CreationContext`** 的构造入口。
    ///
    /// 拆出来的动机：原来只有 `new(cc, ..)`，而 `CreationContext` 在单测里造不出来
    /// （要 GPU 后端与视口），于是 7 个页面与 13 个 `apply_*` 完全没有 UI 级覆盖。
    /// 现在 GUI 依赖只剩一个 `egui::Context`，测试可用 `egui::Context::default()`
    /// 直接整帧渲染任意页面。
    ///
    /// `egui_ctx` 与 `start_tab` 刻意做成参数、而不是在内部 `Context::default()`：
    /// `NetHub` 的 repaint 请求必须发到**真实那个** Context，否则 worker 回来后
    /// 界面不会重绘（GUI 里表现为「点了没反应」）。起始页决定侧栏高亮。
    pub(crate) fn new_headless(
        config: Config,
        egui_ctx: eframe::egui::Context,
        start_tab: Tab,
    ) -> Self {
        // 启动即探测后端（3 次 Path::exists()，无阻塞）。
        let detected = gpu_guide::detect_backend(&config.server_exe);
        let guide_state = GuideState::Unchecked;
        let mut app = Self {
            config: config.clone(),
            // F1：以配置的 sysperf_refresh_ms 为唯一运行时来源（常量仅作默认回退）。
            core: CoreState::new(start_tab, config.sysperf_refresh_ms),
            edit: SettingsEdit {
                exe: config.server_exe.clone(),
                models: config.models_dir.clone(),
                port: config.port.to_string(),
                ctx: config.n_ctx.to_string(),
                gl: config.n_gpu_layers.to_string(),
                mmproj: config.mmproj.clone(),
                save_msg: String::new(),
            },
            chat: ChatState {
                history: Vec::new(),
                input: String::new(),
                temperature: 0.7,
                chat_scroll: false,
                pending_images: Vec::new(),
                pending_decodes: 0,
            },
            guide: GuideExtState {
                state: guide_state,
                detected_backend: detected,
                zip: None,
                msg: String::new(),
                effective_ngl: config.n_gpu_layers,
                dl_progress: Arc::new(Mutex::new(DownloadProgress::default())),
                dl_cancel: Arc::new(AtomicBool::new(false)),
                conn: None,
                conn_busy: false,
                show_api_token: false,
                api_msg: String::new(),
            },
            net: NetHub::new(egui_ctx),
            manager: ServiceManager::new(),
            pending_saves: Vec::new(),
            brand_icon: None,
            hf: HfState::new(),
        };
        app.refresh();
        // S4-3：refresh 不再探测后端，启动时显式探测一次（3 次 exists()）。
        app.update_backend();
        app
    }

    pub fn new(cc: &eframe::CreationContext<'_>, start_tab: Tab) -> Self {
        let (config, config_warning) = Self::load_startup_config();
        let mut app = Self::new_headless(config, cc.egui_ctx.clone(), start_tab);
        // v1.7.18：加载品牌 Logo 纹理（羊驼图标），供侧边栏显示。
        app.brand_icon = load_brand_texture(&cc.egui_ctx);
        // 与拆分前等价：`refresh` / `update_backend` 都不写 `edit.save_msg`
        // （全仓仅 `new` 与 `save_settings` 写它），故警告放这里与放前面等价。
        if let Some(w) = config_warning {
            app.edit.save_msg = format!("⚠ {}", w);
        }
        app
    }

    pub(crate) fn now() -> String {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let h = (secs / 3600) % 24;
        let m = (secs / 60) % 60;
        let s = secs % 60;
        format!("{:02}:{:02}:{:02}", h, m, s)
    }

    pub(crate) fn refresh(&mut self) {
        self.core.models = ServiceManager::scan_models(&self.config.models_dir);
        if self.core.selected.is_none() {
            self.core.selected = self.core.models.first().map(|m| m.path.clone());
        }
        // 后台拉取服务状态：服务器无响应时 connect 被拒可阻塞长达 2s+（实测 2039ms），
        // 禁止在 UI 线程同步等待（否则切页/周期刷新卡顿）。结果经 poll_worker 回填。
        self.spawn_status_refresh();
        // S4-3：**不再在每次切页时同步探测后端**。后端只可能在「用户点检测 / 改参数 /
        // 应用组件包 / 保存设置」时变化，这些入口已各自显式调用 `update_backend()`。
        // 展示用的层数由 `update()` 每帧经 `recompute_effective_ngl()` 刷新（纯算术）。
    }

    /// 后台线程拉取服务状态并回填（经 `WorkerResult::StatusRefreshed`）。
    ///
    /// 关键（本次卡顿修复）：`ServiceManager::status()` 内 `health()` 用 `ureq` 带 3s 超时；
    /// 服务器未运行时 connect 被拒实测需 2039ms（OS/防火墙层延迟），若在 UI 线程同步等待，
    /// 切页/周期刷新都会卡顿。移到后台线程后 UI 立即返回，结果下一帧经 poll_worker 回填。
    pub(crate) fn spawn_status_refresh(&mut self) {
        // S4-1：在途去重——同一时刻最多 1 个 status worker。
        // 5s 定时 + 切页 + 手动刷新三源叠加时，原来会并发起多个相同请求，
        // 结果只有最新世代被采纳、其余全被丢弃（纯浪费线程与端口）。
        if !self.net.begin_status() {
            return;
        }
        let port = self.config.port;
        let tok = self.api_token_opt().map(|s| s.to_string());
        self.net.status_gen = self.net.status_gen.wrapping_add(1);
        let gen = self.net.status_gen;
        self.net.spawn(move || {
            let s = ServiceManager::status(port, tok.as_deref());
            WorkerResult::StatusRefreshed(gen, s)
        });
    }

    /// 当前生效的 API token（v1.3.2 / P1）：仅在「启用鉴权且 token 非空」时返回，
    /// 用于 `/props` 探测时携带 `Authorization: Bearer <token>`（在线判定本身用免 token 的 `/health`）。
    pub(crate) fn api_token_opt(&self) -> Option<&str> {
        if self.config.api_enabled && !self.config.api_token.is_empty() {
            Some(&self.config.api_token)
        } else {
            None
        }
    }

    /// 重新探测后端并刷新引导状态与「GPU 卸载层数」展示值。
    ///
    /// S4-3：探测只有 3 次 `Path::exists()`，**真正的重型探测（nvidia-smi）已收敛到
    /// 采样器单一来源**（见 `recompute_effective_ngl`），因此本函数不再有阻塞调用。
    /// 页面切换不再经过本函数（见 `refresh`），只在「用户显式检测 / 参数变更 /
    /// 应用组件包 / 保存设置」等真正可能改变后端的时机调用。
    pub(crate) fn update_backend(&mut self) {
        let detected = ServiceManager::detect_backend(&self.config.server_exe);
        self.guide.detected_backend = detected;
        self.core.status.active_backend = detected;
        // CUDA 就绪时把状态机推进到 Ready（除非正处于应用/重启/出错流程）
        if detected == BackendKind::Cuda {
            if matches!(self.guide.state, GuideState::Unchecked | GuideState::MissingCuda) {
                self.guide.state = GuideState::Ready;
            }
        } else if matches!(self.guide.state, GuideState::Unchecked | GuideState::Ready | GuideState::Active) {
            // 未检测到 CUDA 组件 / 组件被移走 / 回退到 CPU 时回到缺组件
            self.guide.state = GuideState::MissingCuda;
        }
        self.recompute_effective_ngl();
    }

    /// S4-3：重算展示用的「GPU 卸载层数」——**纯算术 + 一次 `metadata()`**，可每帧调用。
    ///
    /// 单一采样源：显存只读 `sys_perf`（采样器每 2s 经 nvidia-smi 采一次）。
    /// 采样器尚未出数据时传 `None`，由 `effective_ngl` 走既有回退（按用户配置值展示），
    /// **不再在这里同步 spawn nvidia-smi**（原先每次切页/刷新都会阻塞 UI ~70ms）。
    fn recompute_effective_ngl(&mut self) {
        let detected = self.guide.detected_backend;
        // O1：无显存信息时不降级，按用户配置值展示。
        let size_mb = self
            .core
            .selected
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len() / 1048576)
            .unwrap_or(0);
        // S2-5：守卫判定与「取显存快照」保持惰性——守卫关闭时完全不看显存。
        let guard_on = detected == BackendKind::Cuda && self.config.auto_vram_guard;
        let vram = if guard_on && self.core.sys_perf.ok && self.core.sys_perf.gpu_mem_total_mb > 0 {
            Some(bk::VramInfo {
                total_mb: self.core.sys_perf.gpu_mem_total_mb,
                used_mb: self.core.sys_perf.gpu_mem_used_mb,
                free_mb: self
                    .core
                    .sys_perf
                    .gpu_mem_total_mb
                    .saturating_sub(self.core.sys_perf.gpu_mem_used_mb),
                gpu_util_pct: self.core.sys_perf.gpu_util_pct,
                gpu_name: self.core.sys_perf.gpu_name.clone(),
            })
        } else {
            None
        };
        // 层数决策统一走 backend::effective_ngl（S2-5 单一入口，公式未改）。
        self.guide.effective_ngl = bk::effective_ngl(&self.config, size_mb, detected, vram.as_ref());
    }

    /// 「GPU 卸载 N 层」的展示文本。
    pub(crate) fn ngl_display(&self) -> String {
        if self.guide.effective_ngl == -1 {
            "全部".to_string()
        } else {
            self.guide.effective_ngl.to_string()
        }
    }

    // ---------- v1.4.0 / T18：上下文可行性 ----------

    /// 确保当前选中模型的 GGUF 元数据已解析（只在模型切换时读盘，避免每帧 IO）。
    pub(crate) fn ensure_meta(&mut self) {
        let sel = self.core.selected.clone().unwrap_or_default();
        if sel == self.core.meta_path {
            return;
        }
        self.core.meta_path = sel.clone();
        if sel.is_empty() {
            self.core.meta = None;
            self.core.meta_err = "未选择模型".to_string();
            return;
        }
        match mm::read_gguf_meta(std::path::Path::new(&sel)) {
            Ok(m) => {
                self.core.meta = Some(m);
                self.core.meta_err.clear();
            }
            Err(e) => {
                self.core.meta = None;
                self.core.meta_err = e;
            }
        }
    }

    /// 当前可用显存（MB）。取自已有的性能快照（每 2s 采样一次），
    /// **不**在绘制路径里调 nvidia-smi（那是 50~100ms 的子进程，会卡 UI）。
    pub(crate) fn avail_vram_mb(&self) -> u64 {
        self.core.sys_perf
            .gpu_mem_total_mb
            .saturating_sub(self.core.sys_perf.gpu_mem_used_mb)
    }

    /// 应用上下文档位：写配置 + 登记落盘 + 刷新展示（重启服务后生效）。
    ///
    /// S6-2：本方法的两个调用点（`ui/ctx.rs` 的滑轨、`ui/api.rs` 的一键修复）
    /// **都在渲染通道里**，所以落盘也一并改成登记意图——否则「UI 层不再直接落盘」
    /// 只是把一个 `persist()` 藏进了一层方法调用而已。
    pub(crate) fn apply_ctx(&mut self, ctx: u32) {
        self.config.n_ctx = ctx as i64;
        self.edit.ctx = self.config.n_ctx.to_string();
        // v1.7.0：保存失败时不显示"√"，给出可操作的错误提示。
        self.request_save(SaveRequest {
            slot: SaveSlot::CoreOp,
            ok: Some(format!("√ 已把上下文设为 {}，重启服务后生效", ctx)),
            err_prefix: format!("× 上下文已临时设为 {}，但配置保存失败：", ctx),
            err_suffix: String::new(),
        });
        self.update_backend();
    }

    /// 推荐上下文：优先「显存能承载的最大档位」，无显存信息时退化为「≥ 2×请求 tokens」。
    ///
    /// **P3-1 归零规则（v1.4.1）**：只要拿到了显存信息，就只信「显存放得下」的结论——
    /// `max_feasible_ctx == 0`（连最小档位都放不下）时**必须返回 0**，让调用方提示
    /// 「无法给出安全推荐值」，绝不能再按 2N 抖出一个会 OOM 的档位
    /// （旧代码在 35B + 6GB 卡上会给 131072，与同一面板的「128K 超出显存」自相矛盾）。
    pub(crate) fn recommend_ctx(&self, need_tokens: u64) -> u32 {
        recommend_ctx_pure(
            self.core.meta.as_ref(),
            self.avail_vram_mb(),
            self.config.vram_reserve_mb.max(0) as u64,
            need_tokens,
        )
    }

    // ---------- v1.4.0 / T20：连接自检 ----------

    /// 后台线程内执行一次真实 `/v1/chat/completions` 请求（20s 超时）。
    ///
    /// 用 ureq 2.x：错误状态走 `Error::Status(code, Response)`（`into_response()` 是
    /// ureq 3.x 的 API，本项目不可用），因此这里直接 match 变体取 body。
    pub(crate) fn conn_test_worker(host: String, port: u16, token: Option<String>) -> ConnOutcome {
        let url = format!("http://{}:{}/v1/chat/completions", host, port);
        let payload = serde_json::json!({
            "model": "x",
            "messages": [{ "role": "user", "content": "ping" }],
            "max_tokens": 1,
            "stream": false
        });
        let mut req = ureq::post(&url).timeout(std::time::Duration::from_secs(20));
        if let Some(t) = token.as_deref() {
            if !t.is_empty() {
                req = req.set("Authorization", &format!("Bearer {}", t));
            }
        }
        match req.send_json(&payload) {
            Ok(resp) => {
                let code = resp.status();
                let body = resp.into_string().unwrap_or_default();
                ConnOutcome::Ok(format!("HTTP {} · {}", code, truncate_text(&body, 120)))
            }
            Err(ureq::Error::Status(code, resp)) => {
                let body = resp.into_string().unwrap_or_default();
                Self::classify_conn_error(code, &body)
            }
            Err(ureq::Error::Transport(t)) => {
                ConnOutcome::NoResponse(truncate_text(&t.to_string(), 160))
            }
        }
    }

    /// 错误翻译：把服务端状态码 + body 变成可执行的结论（T20 核心）。
    pub(crate) fn classify_conn_error(code: u16, body: &str) -> ConnOutcome {
        let lower = body.to_lowercase();
        match code {
            401 | 403 => ConnOutcome::Auth(format!("HTTP {}", code)),
            400 => {
                let is_ctx_exceed = lower.contains("exceed_context_size_error")
                    || lower.contains("exceeds the available context size")
                    || lower.contains("exceed_context_size");
                if !is_ctx_exceed {
                    return ConnOutcome::Other(format!(
                        "HTTP 400：{}",
                        truncate_text(body, 200)
                    ));
                }
                // 优先 JSON 字段（llama-server 稳定给出 n_prompt_tokens / n_ctx），
                // 再退化为文本里的 "request (N tokens) ... size (M tokens)" 兜底。
                let json: Option<serde_json::Value> = serde_json::from_str(body).ok();
                let pick = |key: &str| -> Option<u64> {
                    let v = json.as_ref()?;
                    v.get("error")
                        .and_then(|e| e.get(key))
                        .and_then(|x| x.as_u64())
                        .or_else(|| v.get(key).and_then(|x| x.as_u64()))
                };
                let prompt_tokens = pick("n_prompt_tokens")
                    .or_else(|| num_after(body, "request ("))
                    .unwrap_or(0);
                let n_ctx = pick("n_ctx")
                    .or_else(|| num_after(body, "available context size ("))
                    .unwrap_or(0);
                ConnOutcome::CtxExceed {
                    prompt_tokens,
                    n_ctx,
                    raw: truncate_text(body, 200),
                }
            }
            c => ConnOutcome::Other(format!("HTTP {}：{}", c, truncate_text(body, 200))),
        }
    }

    /// v1.7.0：就地对对话历史上限裁剪（防止长对话内存无界增长）。
    pub(crate) fn trim_history(&mut self) {
        self.chat.history = crate::chat::trim_history(&self.chat.history, crate::chat::MAX_HISTORY_TURNS);
    }

    /// 处理单条 worker 结果（从 poll_worker 抽出，便于 drain 循环调用）。
    ///
    /// S3-9：本函数只做**分发**，每个变体的业务收尾下沉到 `apply_*` 方法。
    /// 拆分前后每个分支的条件、顺序、文案完全一致（纯搬家 + 拆小，零行为变化）。
    fn handle_worker_result(&mut self, got: Option<WorkerResult>) {
        let Some(r) = got else { return; };
        match r {
            // 服务启停（业务型 busy 收尾）
            WorkerResult::Started(Ok(pid)) => self.apply_started_ok(pid),
            WorkerResult::Started(Err(e)) => self.apply_started_err(e),
            WorkerResult::Stopped(msg) => self.apply_stopped(msg),
            // 对话
            WorkerResult::Chat(r) => self.apply_chat_result(r),
            // 带世代号的异步结果（过期判定在各自方法内）
            WorkerResult::StatusRefreshed(gen, s) => self.apply_status_refreshed(gen, s),
            WorkerResult::HfSearched(gen, result) => self.apply_hf_searched(gen, result),
            WorkerResult::HfFiles(gen, repo, result) => self.apply_hf_files(gen, repo, result),
            WorkerResult::HfSourceDetected(gen, probe) => self.apply_hf_detected(gen, probe),
            WorkerResult::HfPreChecked(gen, repo, r) => self.apply_hf_prechecked(gen, repo, r),
            // 引导流程（CUDA 组件 / 重启 / 回退 / 一键启用）
            WorkerResult::Applied(r) => self.apply_guide_applied(*r),
            WorkerResult::Restarted(r) => self.apply_guide_restarted(r),
            WorkerResult::Rollback(r) => self.apply_guide_rollback(r),
            WorkerResult::AutoEnabled(r) => self.apply_guide_auto_enabled(r),
            // S4-2：图片读入 + 解码完成——UI 线程只生成纹理
            WorkerResult::ImageDecoded(name, r) => self.apply_image_decoded(name, r),
            // v1.4.0 / T20：连接自检返回
            WorkerResult::ConnTested(outcome) => {
                self.guide.conn_busy = false;
                self.guide.conn = Some(outcome);
            }
            // S0-2：worker panic 的统一收尾——只复位忙碌标志并提示用户，
            // 不触碰其它 13 个 arm 的业务语义。
            WorkerResult::WorkerPanicked(msg) => {
                // S4-1：panic 也可能发生在 status worker 里，同样要解除在途标记。
                self.net.end_status();
                // S4-2b：worker panic 会吞掉那张图的 `ImageDecoded`，在途计数必须整体
                // 复位——否则「发送」按钮将永久禁用（与 busynote 同一类死锁）。
                self.chat.pending_decodes = 0;
                settle_busy(&mut BusyFlags {
                    busy: &mut self.core.busy,
                    conn_busy: &mut self.guide.conn_busy,
                    hf_searching: &mut self.hf.searching,
                    hf_files_loading: &mut self.hf.files_loading,
                });
                self.core.op_msg = worker_panic_message(&msg);
            }
        }
    }

    /// `ImageDecoded`：后台已读完并解码图片，这里只做 `load_texture`（UI 线程零解码）。
    fn apply_image_decoded(
        &mut self,
        name: String,
        r: Result<(Vec<u8>, egui::ColorImage), String>,
    ) {
        // S4-2b：无论成败都必须先核销在途计数，否则「解码失败」会让发送永久禁用。
        self.chat.pending_decodes = self.chat.pending_decodes.saturating_sub(1);
        match r {
            Ok((bytes, color)) => {
                let tex_name = format!("pending_{}_{}", name, self.chat.pending_images.len());
                let tex = self
                    .net
                    .ctx
                    .load_texture(tex_name, color, egui::TextureOptions::LINEAR);
                self.chat.pending_images.push((name, bytes, tex));
            }
            // 与拆分前文案逐字一致（原在 UI 线程内直接写 op_msg）。
            Err(e) => self.core.op_msg = format!("× 添加图片失败：{}", e),
        }
    }

    /// `Started(Ok)`：服务启动成功，提示 PID 并刷新状态。
    fn apply_started_ok(&mut self, pid: u32) {
        self.core.finish_busy();
        self.core.op_msg = format!("√ 服务已启动（PID {}）", pid);
        self.refresh();
    }

    /// `Started(Err)`：服务启动失败，只提示错误（不刷新）。
    fn apply_started_err(&mut self, e: String) {
        self.core.finish_busy();
        self.core.op_msg = format!("× {}", e);
    }

    /// `Stopped`：服务已停止，提示信息并刷新。
    fn apply_stopped(&mut self, msg: String) {
        self.core.finish_busy();
        self.core.op_msg = msg;
        self.refresh();
    }

    /// `Chat`：对话回复——成功与失败都追加为 assistant 消息、裁剪历史并滚到底。
    fn apply_chat_result(&mut self, r: Result<String, String>) {
        self.core.finish_busy();
        match r {
            Ok(reply) => self.chat.history.push(Message::assistant(reply)),
            Err(e) => self.chat.history.push(Message::assistant(format!("[错误] {}", e))),
        }
        self.trim_history();
        self.chat.chat_scroll = true;
    }

    /// `StatusRefreshed`：v1.7.0：仅接受最新世代的状态，避免旧结果乱序覆盖新结果。
    fn apply_status_refreshed(&mut self, gen: u64, s: bk::ServiceStatus) {
        // S4-1：先解除在途标记（**过期结果也要解除**，否则刷新会永久停摆）。
        self.net.end_status();
        if !self.net.stale(GenKind::Status, gen) {
            self.core.status = s;
            self.core.status.active_backend = self.guide.detected_backend;
            self.core.last_refresh = Self::now();
        }
    }

    /// `HfSearched`：过期搜索结果丢弃，避免覆盖新查询（新一代的在途忙碌标志必须保持置位）。
    fn apply_hf_searched(&mut self, gen: u64, result: Result<Vec<hf::HfModel>, String>) {
        if !self.net.stale(GenKind::HfQuery, gen) {
            self.hf.searching = false;
            match result {
                Ok(mut list) => {
                    self.hf.results = std::mem::take(&mut list);
                    self.hf.search_msg = format!("共 {} 个结果", self.hf.results.len());
                    // 若开启了「仅显示含所选格式文件」，后台预检各仓库文件并过滤。
                    if self.hf.filter_no_match {
                        self.spawn_hf_precheck();
                    }
                }
                Err(e) => {
                    self.hf.search_msg = format!("× {}", e);
                }
            }
        }
    }

    /// `HfFiles`：双重校验（世代 + repo），防止快速展开不同仓库时旧结果覆盖。
    fn apply_hf_files(&mut self, gen: u64, repo: String, result: Result<Vec<hf::HfFile>, String>) {
        if !self.net.stale(GenKind::HfFiles, gen) && repo == self.hf.sel_repo {
            self.hf.files_loading = false;
            match result {
                Ok(files) => {
                    self.hf.files = files;
                    self.hf.files_err.clear();
                }
                Err(e) => {
                    self.hf.files_err = format!("× {}", e);
                }
            }
        }
    }

    /// `HfSourceDetected`：过期探测结果丢弃。
    fn apply_hf_detected(&mut self, gen: u64, probe: hf::SourceProbe) {
        if !self.net.stale(GenKind::HfDetect, gen) {
            self.hf.source = probe.chosen;
            self.hf.source_checked = true;
            self.hf.detecting = false;
            self.hf.source_statuses = probe.statuses;
            if self.hf.search_msg.is_empty() || self.hf.search_msg.starts_with("正在检测") {
                self.hf.search_msg = format!("源：{}（自动检测）", probe.chosen.label());
            }
        }
    }

    /// `HfPreChecked`：过期结果（世代号不匹配）丢弃，避免旧格式的判定污染新列表。
    fn apply_hf_prechecked(
        &mut self,
        gen: u64,
        repo: String,
        r: Result<Vec<hf::HfFile>, String>,
    ) {
        if !self.net.stale(GenKind::HfPrecheck, gen) {
            self.hf.precheck_done += 1;
            match r {
                Ok(files) => {
                    self.hf.files_cache.insert(repo.clone(), files.clone());
                    let has = files.iter().any(|f| self.hf.format.matches(&f.path, &repo));
                    self.hf.prechecked.insert(repo.clone(), has);
                    // 若用户正展开该仓库，用预检结果刷新其文件列表（避免二次拉取）。
                    if self.hf.sel_repo == repo {
                        self.hf.files = files;
                        self.hf.files_loading = false;
                        self.hf.files_err.clear();
                    }
                }
                Err(_) => {
                    // 拉取失败：不隐藏（保留显示，展开可见错误）。
                    self.hf.prechecked.remove(&repo);
                }
            }
        }
    }

    /// `Applied`：CUDA 组件包应用完成。
    fn apply_guide_applied(&mut self, r: Result<Config, String>) {
        match r {
            Ok(cfg) => {
                self.config = cfg;
                self.guide.state = GuideState::Applied;
                self.guide.msg =
                    "√ CUDA 组件已应用，config.json 已更新，请点击「重启服务」使其生效。".into();
                self.edit.exe = self.config.server_exe.clone();
                self.refresh();
                // S4-3：组件包刚落地，后端可能由 CPU 变 CUDA，重新探测一次。
                self.update_backend();
            }
            Err(e) => {
                self.guide.state = GuideState::Error(e.clone());
                self.guide.msg = format!("× 应用失败：{}", e);
            }
        }
    }

    /// `Restarted`：引导内「重启服务」结果；CUDA 版失败时进入自动回退流程。
    fn apply_guide_restarted(&mut self, r: Result<String, String>) {
        match r {
            Ok(msg) => {
                self.guide.state = GuideState::Active;
                self.guide.msg = msg.to_string();
                self.refresh();
            }
            Err(e) => self.apply_cuda_start_failure(e),
        }
    }

    /// O2（设计 R6）：CUDA 版启动失败 -> 自动回退 CPU 版并重启一次。
    fn apply_cuda_start_failure(&mut self, e: String) {
        if let Some(cpu_exe) = bk::find_cpu_backup(&self.config.server_exe) {
            self.config.server_exe = cpu_exe.to_string_lossy().to_string();
            self.config.backend = "cpu".to_string();
            // R2-P2-03：回退配置落盘失败时必须告知，不能只报"已回退"。
            let saved = self.persist();
            self.guide.state = GuideState::Applying;
            self.guide.msg = match saved {
                Ok(()) => "CUDA 版启动失败，已自动回退 CPU 版并重启…".into(),
                Err(e) => {
                    format!("CUDA 版启动失败，已临时回退 CPU 版（配置保存失败：{}）并重启…", e)
                }
            };
            if let Some(model) = self.core.selected.clone() {
                let cfg = self.config.clone();
                let manager = self.manager.clone();
                self.net.spawn(move || {
                    let msg = match manager.start(&cfg, &model) {
                        Ok(pid) => Ok(format!(
                            "√ 已自动回退 CPU 版并重启（PID {}）。CUDA 版启动失败：{}",
                            pid, e
                        )),
                        Err(e2) => {
                            Err(format!("回退 CPU 版也失败：{}（请手动检查 server.log）", e2))
                        }
                    };
                    WorkerResult::Rollback(msg)
                });
            } else {
                self.guide.state = GuideState::MissingCuda;
                self.guide.msg =
                    "CUDA 版启动失败，已回退 CPU 版（未选择模型，请到「模型与服务」重启）".into();
            }
        } else {
            self.guide.state = GuideState::Error(e.clone());
            self.guide.msg = format!(
                "× 服务未能用 CUDA 版启动：{}。未找到 CPU 版备份（llama-server.exe.cpu.bak），请手动检查 server.log。",
                e
            );
        }
    }

    /// `Rollback`：CUDA 回退 CPU 版后的重启结果。
    fn apply_guide_rollback(&mut self, r: Result<String, String>) {
        match r {
            Ok(msg) => {
                self.guide.state = GuideState::MissingCuda;
                self.guide.msg = msg;
                self.refresh();
                // S4-3：回退到 CPU 版后目录里的后端组件已变，重新探测一次。
                self.update_backend();
            }
            Err(msg) => {
                self.guide.state = GuideState::Error(msg.clone());
                self.guide.msg = format!("× {}", msg);
            }
        }
    }

    /// `AutoEnabled`：一键启用 CUDA 后端的收尾。
    fn apply_guide_auto_enabled(&mut self, r: Result<(i32, String), String>) {
        match r {
            Ok((ngl, mirror)) => {
                // 一键启用成功：apply 已把新 server_exe 存盘，从磁盘重载 Config
                self.config = Config::load();
                self.edit.exe = self.config.server_exe.clone();
                self.guide.state = GuideState::Active;
                let ngl_txt = if ngl == -1 { "全部".to_string() } else { ngl.to_string() };
                self.guide.msg = format!(
                    "√ 一键启用完成：CUDA 后端已启用（来源：{}），GPU 卸载 {} 层。",
                    mirror, ngl_txt
                );
                self.refresh();
                // S4-3：一键启用后 server_exe/组件都已换新，重新探测一次。
                self.update_backend();
            }
            Err(e) => {
                self.guide.state = GuideState::Error(e.clone());
                self.guide.msg = format!("× 一键启用失败：{}", e);
            }
        }
    }

    /// v1.7.0（P0）：每帧 drain 全部待处理消息（原来仅 try_recv 一次，
    /// 批量结果如 8 线程预检会排队多帧消化，进度卡顿）；每条单独交给 handler。
    pub(crate) fn poll_worker(&mut self) {
        while let Some(rx) = &self.net.rx {
            match rx.try_recv() {
                Ok(r) => self.handle_worker_result(Some(r)),
                // 队列空或接收端断开：本帧处理完毕。
                Err(_) => break,
            }
        }
    }

    pub(crate) fn save_settings(&mut self) {
        let mut errors = Vec::new();
        if !std::path::Path::new(&self.edit.exe).exists() {
            errors.push("主程序路径不存在");
        }
        if !std::path::Path::new(&self.edit.models).exists() {
            errors.push("模型目录不存在");
        }
        let port = self.edit.port.parse::<u16>().ok();
        let ctx = self.edit.ctx.parse::<i64>().ok();
        let gl = self.edit.gl.parse::<i32>().ok();
        if port.is_none() || ctx.is_none() || gl.is_none() {
            errors.push("端口/上下文/GPU层必须是数字");
        }
        // v1.7.11：多模态投影器非空时必须存在；留空 = 关闭图片识别（纯文本模型）。
        let mmproj = self.edit.mmproj.trim().to_string();
        if !mmproj.is_empty() && !std::path::Path::new(&mmproj).exists() {
            errors.push("视觉投影器文件不存在（留空可关闭图片识别）");
        }
        if !errors.is_empty() {
            self.edit.save_msg = format!("× {}", errors.join("；"));
            return;
        }
        self.config.server_exe = self.edit.exe.clone();
        self.config.models_dir = self.edit.models.clone();
        // S4-5：这里原先用 `unwrap()`——虽然上面的 `errors` 已提前 return 保证非 None，
        // 但一旦将来有人调整校验顺序，就会变成运行期 panic。改用 let-else 显式退让。
        let Some(port) = port else { return };
        let Some(ctx) = ctx else { return };
        let Some(gl) = gl else { return };
        self.config.port = port;
        self.config.n_ctx = ctx;
        self.config.n_gpu_layers = gl;
        self.config.mmproj = mmproj;
        match self.config.save() {
            Ok(_) => {
                self.edit.save_msg = "√ 设置已保存，下次启动服务生效".into();
                self.core.selected = None;
                self.refresh();
                // S4-3：server_exe 可能换了目录（CUDA ↔ CPU），必须重新探测后端。
                self.update_backend();
            }
            Err(e) => self.edit.save_msg = format!("× 保存失败：{}", e),
        }
    }
}

impl eframe::App for StationApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.tick(ctx);
    }
}

impl StationApp {
    /// 一帧的完整推进（S5-1：从 `update` 1:1 抽出，唯一差别是不再持有 `eframe::Frame`）。
    ///
    /// 抽出的动机：`eframe::Frame` 在单测里造不出来，导致「每帧状态机 + 整帧渲染」
    /// 这条最容易退化的路径完全没有覆盖。现在 smoke 测试可以
    /// `ctx.run(input, |ctx| app.tick(ctx))` 走完整一帧——`poll_worker` /
    /// `pump_hf_download` / `tick_status_refresh` / 采样 / 侧栏 / 主面板全在内。
    pub(crate) fn tick(&mut self, ctx: &egui::Context) {
        self.poll_worker();
        // v1.7.12：推进串行下载队列（主模型下载完自动接着下 mmproj）。
        self.pump_hf_download();
        // S5-3：把闸门满载时入队的后台任务派给空闲槽位（非阻塞，满载即返回）。
        // 它是「入队后恰好所有 worker 都退出」这个竞态的兜底：没有它，任务要等到
        // 下一次 spawn 才可能被派发。
        self.net.drain_pending();
        // S6-2：上一帧渲染时登记的保存请求在此落盘（一帧至多写一次，且在渲染之前，
        // 于是本帧就能画出「已保存/保存失败」，观感与原先当场落盘一致）。
        self.drain_saves();

        self.tick_status_refresh();
        self.fit_window_once(ctx);

        // ---- 系统性能采样（§11.4.2）----
        // 每帧先采样；内部按配置 sysperf_refresh_ms 节流 CPU/内存，GPU 隔次（2×间隔）复用缓存。
        self.core.sys_perf = self.core.sys_sampler.sample();
        // S4-3：采样结果变了就同步展示层数（纯算术，不探测、不起子进程）。
        self.recompute_effective_ngl();

        self.ui_nav_sidebar(ctx);
        // ---------- 主区域（CentralPanel 在 ui_main_panel 内部，不要重复包裹）----------
        self.ui_main_panel(ctx);

        // 刷新循环：用实际采样间隔（配置 sysperf_refresh_ms，F1 单一来源），
        // 与服务状态 /props 刷新对齐。原硬编码 3s/2s 改为读取 sampler 实际值。
        ctx.request_repaint_after(std::time::Duration::from_millis(self.core.sys_sampler.refresh_ms()));
    }
}

impl StationApp {
    // ---------- 通用布局组件 ----------

    /// 后台线程：按关键词搜索（结果经 `WorkerResult::HfSearched` 回填）。
    pub(crate) fn spawn_hf_search(&mut self) {
        let q = self.hf.query.trim().to_string();
        if q.is_empty() {
            self.hf.search_msg = "请输入关键词".into();
            return;
        }
        if self.hf.searching {
            return;
        }
        let src = self.hf.source;
        self.hf.searching = true;
        self.hf.search_msg = format!("正在搜索「{}」…", q);
        self.net.hf_query_gen = self.net.hf_query_gen.wrapping_add(1);
        let gen = self.net.hf_query_gen;
        self.net.spawn(move || {
            let r = hf::search(src, &q, 40);
            WorkerResult::HfSearched(gen, r)
        });
    }

    /// 后台线程：拉取 repo 文件列表（结果经 `WorkerResult::HfFiles` 回填）。
    pub(crate) fn spawn_hf_files(&mut self, repo: &str) {
        // 优先复用预检缓存，避免重复拉取。
        if let Some(files) = self.hf.files_cache.get(repo) {
            self.hf.files = files.clone();
            self.hf.files_loading = false;
            self.hf.files_err.clear();
            return;
        }
        let src = self.hf.source;
        let repo = repo.to_string();
        self.hf.files_loading = true;
        self.hf.files_err.clear();
        self.net.hf_files_gen = self.net.hf_files_gen.wrapping_add(1);
        let gen = self.net.hf_files_gen;
        let repo_for_thread = repo.clone();
        self.net.spawn(move || {
            let r = hf::list_files(src, &repo_for_thread);
            WorkerResult::HfFiles(gen, repo_for_thread, r)
        });
    }

    /// 后台预检所有搜索结果的文件列表（有界并发），判定各仓库是否含所选格式匹配文件。
    ///
    /// 结果经 `WorkerResult::HfPreChecked(gen, repo, ..)` 回填；UI 依 `hf_prechecked`
    /// 隐藏无匹配格式的仓库。世代号 `hf_precheck_gen` 用于丢弃过期结果（搜索/换格式后自增）。
    pub(crate) fn spawn_hf_precheck(&mut self) {
        let repos: Vec<String> = self.hf.results.iter().map(|m| m.id.clone()).collect();
        if repos.is_empty() {
            return;
        }
        // v1.7.0：置位上一批的取消标志，让其网络等待中的线程尽早退出，避免线程/连接堆积。
        self.net.precheck_cancel.store(true, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        self.net.precheck_cancel = cancel.clone();
        self.net.hf_precheck_gen = self.net.hf_precheck_gen.wrapping_add(1);
        let gen = self.net.hf_precheck_gen;
        self.hf.prechecked.clear();
        self.hf.files_cache.clear();
        self.hf.precheck_total = repos.len();
        self.hf.precheck_done = 0;

        let src = self.hf.source;
        let tx = self.net.tx.clone();
        let ctx = self.net.ctx.clone();
        let next = Arc::new(AtomicUsize::new(0));
        let n_threads = repos.len().clamp(1, 8);
        for _ in 0..n_threads {
            let repos = repos.clone();
            let next = next.clone();
            let tx = tx.clone();
            let ctx = ctx.clone();
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                // S4-1：预检池不走全局闸门（自带 8 线程上限 + cancel 语义），只补 panic 兜底。
                let _panic_guard = PanicGuard::new(
                    tx.clone(),
                    ctx.clone(),
                    || WorkerResult::WorkerPanicked("预检线程异常终止".to_string()),
                );
                loop {
                    // v1.7.0：新一轮预检/换源后旧 cancel 被置位，旧线程立即退出。
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= repos.len() {
                        break;
                    }
                    let repo = &repos[i];
                    let r = hf::list_files(src, repo);
                    if cancel.load(Ordering::Relaxed) {
                        break; // 结果已作废，不再 send。
                    }
                    let _ = tx.send(WorkerResult::HfPreChecked(gen, repo.clone(), r));
                    ctx.request_repaint();
                }
            });
        }
    }

    /// 后台线程：流式下载到 `models_dir/<repo 短名>/`，进度经 `Arc<Mutex>` 回传。
    /// 串行下载队列推进（v1.7.12）：每帧调用。当前空闲且队列非空时启动下一个，
    /// 实现「主模型 + mmproj 一并下载」的先后串行（一次一个，进度条逐一推进）。
    pub(crate) fn pump_hf_download(&mut self) {
        {
            let p = lock_progress(&self.hf.dl);
            if p.running {
                return;
            }
        }
        if let Some((repo, file)) = self.hf.dl_queue.pop_front() {
            self.start_hf_download(&repo, &file);
        }
    }

    /// 把一批文件加入下载队列并立即推进（v1.7.12）。
    pub(crate) fn enqueue_hf_download(&mut self, items: Vec<(String, String)>) {
        for it in items {
            self.hf.dl_queue.push_back(it);
        }
        self.pump_hf_download();
    }

    /// 主模型「下载」点击（v1.7.12）：若仓库内存在**尚未下载**的 mmproj（视觉投影器），
    /// 先弹「是否一并下载」；否则直接入队下载主模型。
    pub(crate) fn handle_main_download(&mut self, repo: String, file: String) {
        let mmproj = self.hf
            .files
            .iter()
            .find(|f| {
                hf::is_mmproj_file(&f.path)
                    && !hf::is_downloaded(&self.config.models_dir, &repo, &f.path, f.size)
            })
            .map(|f| f.path.clone());
        match mmproj {
            Some(mp) => self.hf.pending_mmproj_prompt = Some((repo, file, mp)),
            None => self.enqueue_hf_download(vec![(repo, file)]),
        }
    }

    /// 启动单个文件下载（后台线程）。由 `pump_hf_download` 统一驱动，一次一个。
    pub(crate) fn start_hf_download(&mut self, repo: &str, file: &str) {
        {
            let p = lock_progress(&self.hf.dl);
            if p.running {
                return;
            }
        }
        let src = self.hf.source;
        let repo = repo.to_string();
        let file = file.to_string();
        let models_dir = std::path::PathBuf::from(&self.config.models_dir);
        // v1.7.0（P1）：用完整 repo 转义作目录名（`/`→`_`），避免 orgA/Model 与
        // orgB/Model 落到同一目录互相覆盖；过滤路径分隔符等非法字符。
        // v1.7.8：转义逻辑抽到 hf::repo_dir_name，与「已下载」判断共用同一规则。
        let repo_dir_name = hf::repo_dir_name(&repo);
        let dest_dir = models_dir.join(repo_dir_name);
        let progress = self.hf.dl.clone();
        let cancel = self.hf.dl_cancel.clone();
        let ctx = self.net.ctx.clone();
        cancel.store(false, Ordering::Relaxed);
        {
            let mut p = lock_progress(&progress);
            *p = HfDlProgress::default();
            p.running = true;
            p.repo = repo.clone();
            p.file = file.clone();
            p.dest = dest_dir.to_string_lossy().to_string();
        }
        // S4-1：串行下载线程不走闸门（自带 cancel/进度语义），只补 panic 兜底。
        let tx_panic = self.net.tx.clone();
        std::thread::spawn(move || {
            let progress_panic = progress.clone();
            let _panic_guard = PanicGuard::new(tx_panic, ctx.clone(), move || {
                let mut p = lock_progress(&progress_panic);
                p.running = false;
                p.msg = "× 下载线程异常终止，已停止本次下载（可重试）".to_string();
                WorkerResult::WorkerPanicked("下载线程异常终止".to_string())
            });
            let res = hf::download(
                src,
                &repo,
                &file,
                &dest_dir,
                |done, total, speed| {
                    let mut p = lock_progress(&progress);
                    p.done = done;
                    p.total = total;
                    p.speed = speed;
                    ctx.request_repaint();
                },
                &cancel,
            );
            let mut p = lock_progress(&progress);
            p.running = false;
            match res {
                Ok(path) => {
                    p.ok = true;
                    p.msg = format!("√ 已下载到 {}（模型与服务刷新后可见）", path.display());
                }
                Err(e) => {
                    p.ok = false;
                    p.msg = format!("× {}", e);
                }
            }
        });
    }

    // ---------- 动作（编排 + 副作用，渲染层在 src/ui/*） ----------

    /// 动作：重新检测后端。
    pub(crate) fn do_detect(&mut self) {
        self.guide.state = GuideState::Detecting;
        self.guide.msg = "正在检测后端…".into();
        self.update_backend();
        self.guide.msg = format!("检测完成：当前为 {} 版", self.guide.detected_backend.label());
        if self.guide.detected_backend == BackendKind::Cuda {
            self.guide.state = GuideState::Ready;
        } else {
            self.guide.state = GuideState::MissingCuda;
        }
    }

    /// 动作：打开官方下载页。
    pub(crate) fn do_open_release(&mut self) {
        match gpu_guide::open_release_page() {
            Ok(_) => {
                let tag = &gpu_guide::DEFAULT_RELEASE_TAG;
                let ver = &gpu_guide::CUDA_VER;
                self.guide.msg = format!(
                    "已打开浏览器。请下载 CUDA 12.4 资产：llama-{}-bin-win-cuda-{}-x64.zip（勿选 cu13）；若解压后缺运行时 DLL，再下载 cudart-llama-bin-win-cuda-{}-x64.zip。",
                    tag, ver, ver
                );
            }
            Err(e) => {
                self.guide.state = GuideState::Error(e.clone());
                self.guide.msg = format!("× {}", e);
            }
        }
    }

    /// 动作：扫描下载目录定位 CUDA 版 zip。
    pub(crate) fn do_scan_zip(&mut self) {
        let hits = gpu_guide::scan_downloads();
        match hits.first() {
            Some(p) => {
                self.guide.zip = Some(p.to_string_lossy().to_string());
                self.guide.msg = format!(
                    "√ 找到 {} 个 CUDA 版 zip，已选中最新的一个。",
                    hits.len()
                );
                // 找到 zip 后状态回到可应用
                if matches!(self.guide.state, GuideState::MissingCuda) {
                    self.guide.state = GuideState::Ready;
                }
            }
            None => {
                self.guide.zip = None;
                self.guide.msg = "未在下载目录找到 CUDA 版 zip。请确认已下载，或用「手动选择…」指定。".into();
            }
        }
    }

    /// 动作：解压并应用 CUDA 组件包（后台线程）。
    pub(crate) fn do_apply(&mut self) {
        let Some(zip) = self.guide.zip.clone() else {
            self.guide.msg = "请先完成第②步（找到 zip）".into();
            return;
        };
        self.guide.state = GuideState::Applying;
        self.guide.msg = "正在解压并校验 CUDA 组件…".into();
        let cfg = self.config.clone();
        self.net.spawn(move || {
            let r = bk::apply_cuda_bundle(&zip, &cfg);
            WorkerResult::Applied(Box::new(r))
        });
    }

    /// 动作：用 CUDA 版主程序重启服务（后台线程）。
    pub(crate) fn do_restart(&mut self) {
        let Some(model) = self.core.selected.clone() else {
            self.guide.msg = "请先到「模型与服务」选择一个模型".into();
            return;
        };
        self.guide.state = GuideState::Applying;
        self.guide.msg = "正在重启服务（CUDA 版），约需 20-30 秒…".into();
        let cfg = self.config.clone();
        let manager = self.manager.clone();
        self.net.spawn(move || {
            let r = match manager.start(&cfg, &model) {
                Ok(pid) => Ok(format!(
                    "√ 服务已用 CUDA 版启动（PID {}），GPU 加速已生效。",
                    pid
                )),
                Err(e) => Err(e),
            };
            WorkerResult::Restarted(r)
        });
    }

    /// 动作：一键启用 GPU 加速（形态甲 T8，全自动后台线程）。
    ///
    /// 流程：下载（多镜像自动切换）-> 解压主 zip -> 校验 4 DLL（缺则用运行时 zip 补齐，T7）
    /// -> 备份 -> 替换 server_exe -> 改 config -> 自动重启 -> /props 探活。
    /// 重复点击防护（R19）：Downloading 期间按钮已禁用，且此处二次校验。
    pub(crate) fn do_auto_enable(&mut self) {
        if self.guide.state == GuideState::Downloading {
            return;
        }
        self.guide.state = GuideState::Downloading;
        self.guide.msg = "正在一键启用 GPU 加速（自动下载 → 解压 → 校验 → 替换 → 重启）…".into();
        // 重置进度与取消标志
        {
            let mut p = lock_progress(&self.guide.dl_progress);
            *p = DownloadProgress::default();
        }
        self.guide.dl_cancel.store(false, Ordering::Relaxed);

        let cfg = self.config.clone();
        let tag = cfg.default_release_tag.clone();
        let selected = self.core.selected.clone();
        let tx = self.net.tx.clone();
        let ctx = self.net.ctx.clone();
        let manager = self.manager.clone();
        let progress = self.guide.dl_progress.clone();
        let cancel = self.guide.dl_cancel.clone();

        // S4-1：CUDA 组件包下载线程不走闸门（长任务、自带 cancel/进度语义），只补 panic 兜底。
        std::thread::spawn(move || {
            let _panic_guard = PanicGuard::new(tx.clone(), ctx.clone(), move || {
                WorkerResult::AutoEnabled(Err(
                    "下载线程异常终止，请重试「一键启用」；如反复失败请查看日志。".to_string(),
                ))
            });
            // 1) 下载（主包 + 可选运行时包）
            let dl = gpu_guide::download_cuda_bundle(&cfg, &tag, progress.clone(), cancel.clone());
            let result = match dl {
                Ok(outcome) => {
                    // 2) 应用（含运行时 DLL 兜底）
                    {
                        let mut p = lock_progress(&progress);
                        p.stage = DownloadStage::Extracting;
                    }
                    let rt = outcome.runtime_zip.as_ref().map(|p| p.to_string_lossy().to_string());
                    let apply = bk::apply_cuda_bundle_with_runtime(
                        &outcome.program_zip.to_string_lossy(),
                        rt.as_deref(),
                        &cfg,
                    );
                    match apply {
                        Ok(new_cfg) => {
                            {
                                let mut p = lock_progress(&progress);
                                p.stage = DownloadStage::Applying;
                            }
                            // 3) 自动重启（用 CUDA 版主程序）
                            match selected {
                                Some(model) => {
                                    {
                                        let mut p = lock_progress(&progress);
                                        p.stage = DownloadStage::Restarting;
                                    }
                                    match manager.start(&new_cfg, &model) {
                                        Ok(_pid) => {
                                            // 计算实际 GPU 层数（S2-5：统一走 backend::effective_ngl）。
                                            // 走到这里必然是「刚应用 CUDA 组件并用 CUDA 版主程序重启」，
                                            // 故后端按 Cuda 传；守卫关闭时不会取显存快照。
                                            let ngl = if new_cfg.auto_vram_guard {
                                                let size_mb = std::fs::metadata(&model)
                                                    .map(|m| m.len() / 1048576)
                                                    .unwrap_or(0);
                                                let vram = ServiceManager::vram_info();
                                                bk::effective_ngl(
                                                    &new_cfg,
                                                    size_mb,
                                                    BackendKind::Cuda,
                                                    vram.as_ref(),
                                                )
                                            } else {
                                                new_cfg.n_gpu_layers
                                            };
                                            Ok((ngl, outcome.mirror_label.clone()))
                                        }
                                        Err(e) => Err(format!(
                                            "√ 组件已应用，但自动重启失败：{}。可换回备份 llama-server.exe.cpu.bak（CPU 版）或手动到「模型与服务」重启。",
                                            e
                                        )),
                                    }
                                }
                                None => Err(
                                    "组件已应用，但未选择模型，无法自动重启。请到「模型与服务」选择模型后再点「一键启用」或手动重启。"
                                        .to_string(),
                                ),
                            }
                        }
                        Err(e) => Err(format!("下载完成，但应用组件失败：{}", e)),
                    }
                }
                Err(e) => Err(e),
            };
            {
                let mut p = lock_progress(&progress);
                if result.is_ok() {
                    p.stage = DownloadStage::Done;
                }
            }
            let _ = tx.send(WorkerResult::AutoEnabled(result));
            ctx.request_repaint();
        });
    }

}

/// v1.7.7：窗口关闭时清理本 app 管理的 llama-server 子进程。
///
/// 背景（用户反馈）：在软件上点「停止服务」后，若 `terminate_pid` 用不带 `/F` 的温和
/// `taskkill`，llama-server.exe 不会被终止；即使修复了 `/F`，**直接关闭窗口**（未点停止）
/// 时 GUI 进程退出，子进程仍会变成孤儿继续占着端口与显存。这里在 Drop 里做一次
/// 兜底清理：尽力而为（`cleanup_on_exit` 内部全程 `try_lock` + 静默），不 panic、不阻塞
/// UI（进程即将退出）。与「停止服务」共享同一套安全校验：非 llama-server 一律不动。
impl Drop for StationApp {
    fn drop(&mut self) {
        self.manager.cleanup_on_exit(self.config.port);
    }
}

// ---------- 单元测试（v1.4.0 / T20：错误翻译，纯函数） ----------

// ---------- 单元测试（v1.4.0 / T20：错误翻译，纯函数） ----------

// S3-9：测试体量已远超 app.rs 的可读阈值，按 Rust 惯用做法移入同层子模块
// `src/app/tests.rs`；声明仍在 app.rs 内，测试路径不变（`app::tests::*`）。
#[cfg(test)]
mod tests;
