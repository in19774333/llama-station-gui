//! 总览页的纯数据快照（S1-1）。
//!
//! 本模块只负责把 `Config` / `ServiceStatus` / `SysPerf` 中的原始字段转成渲染所需的
//! 文案、颜色与默认值兜底；**完全不接触 `egui::Ui`**。渲染层只读快照字段，因此
//! 这段逻辑可以离线单测，也能在 S3 渲染拆分时整块搬迁而不改状态语义。
//!
//! 所有分支与文案均从 `app.rs::ui_dashboard` 原样搬入，零行为变化。

use crate::backend::ServiceStatus;
use crate::settings::Config;
use crate::sysperf::{self, SysPerf};
use crate::theme as t;

/// 总览页一帧所需的全部展示数据。
///
/// 额外携带 `on` / `port` / 百分比等渲染仍需的标量，避免渲染层回头读 `StationApp`
/// 可变借用；`kpis` 使用 `'static` 生命周期，因为标签全是字面量。
#[derive(Clone, Debug)]
pub(crate) struct DashboardSnapshot {
    pub(crate) kpis: [t::Kpi<'static>; 4],
    pub(crate) model_full: String,
    pub(crate) ctx_line: String,
    pub(crate) ngl: String,
    pub(crate) pid_txt: String,
    /// 12 项运行详情的值（顺序与渲染层标签数组一一对应）。
    pub(crate) details: [String; 12],
    pub(crate) cpu_val: String,
    pub(crate) mem_val: String,
    pub(crate) mem_detail: String,
    pub(crate) gpu_util_val: String,
    pub(crate) gmem_val: String,
    pub(crate) gmem_detail: String,
    pub(crate) gpu_display: String,
    pub(crate) gpu_has_card: bool,
    pub(crate) sampled: bool,
    pub(crate) refresh_label: String,
    // ---- 渲染层仍需的标量（原样从状态抄入，避免闭包内借用 &mut self） ----
    pub(crate) on: bool,
    pub(crate) backend: String,
    pub(crate) port: u16,
    pub(crate) cpu_pct: f32,
    pub(crate) mem_pct: f32,
    pub(crate) gpu_util_pct: f32,
    pub(crate) gpu_mem_pct: f32,
}
/// 从状态构造总览快照（纯函数，无 IO、无 UI）。
///
/// `ngl` / `backend` / `refresh_label` 由调用方算好传入，因为它们分别依赖
/// `StationApp` 的派生字段和采样器运行时状态；本函数只做原样的数据准备搬运。
///
/// S3-9：为满足「单函数 ≤120 行」，把 KPI / 性能格 / 12 项详情格各拆成一个纯函数；
/// 四段之间没有数据依赖，因此拆分不改变任何字段取值与顺序。
pub(crate) fn build_dashboard_snapshot(
    cfg: &Config,
    status: &ServiceStatus,
    perf: &SysPerf,
    ngl: String,
    backend: String,
    sampled: bool,
    refresh_label: String,
) -> DashboardSnapshot {
    let on = status.online;
    let kpis = kpi_cards(status, on);

    // ---- 详情 / 性能文案（原样搬入） ----
    let model_full = if status.model.is_empty() {
        "—".to_string()
    } else {
        status.model.clone()
    };
    let pid_txt = match status.pid {
        Some(p) if on => format!("PID {}", p),
        _ => "—".to_string(),
    };
    let ctx_line = if on {
        format!("{} tokens（配置 {}）", status.ctx, cfg.n_ctx)
    } else {
        format!("—（配置 {}）", cfg.n_ctx)
    };
    let cells = perf_cells(perf, sampled);
    let details = detail_cells(cfg, &ctx_line, &ngl, &pid_txt);

    DashboardSnapshot {
        kpis,
        model_full,
        ctx_line,
        ngl: details[1].clone(),
        pid_txt,
        details,
        cpu_val: cells.cpu_val,
        mem_val: cells.mem_val,
        mem_detail: cells.mem_detail,
        gpu_util_val: cells.gpu_util_val,
        gmem_val: cells.gmem_val,
        gmem_detail: cells.gmem_detail,
        gpu_display: cells.gpu_display,
        gpu_has_card: cells.gpu_has_card,
        sampled,
        refresh_label,
        on,
        backend,
        port: cfg.port,
        cpu_pct: perf.cpu_pct,
        mem_pct: perf.mem_pct,
        gpu_util_pct: perf.gpu_util_pct,
        gpu_mem_pct: perf.gpu_mem_pct,
    }
}

/// 4 张 KPI 卡片（原 `ui_dashboard` 逐字搬入，含颜色分支）。
fn kpi_cards(status: &ServiceStatus, on: bool) -> [t::Kpi<'static>; 4] {
    let model_name = {
        let raw: &str = if status.model.is_empty() { "" } else { &status.model };
        let n = raw.rsplit(['\\', '/']).next().unwrap_or(raw);
        let n = n.strip_suffix(".gguf").unwrap_or(n);
        if n.is_empty() {
            "—".to_string()
        } else if n.chars().count() > 22 {
            format!("{}…", n.chars().take(21).collect::<String>())
        } else {
            n.to_string()
        }
    };
    let ctx_val = if on { status.ctx.to_string() } else { "—".to_string() };
    let slots_val = if on { status.slots.to_string() } else { "—".to_string() };
    let svc_hint = match status.pid {
        Some(pid) if on => format!("PID {}", pid),
        _ => "llama-server".to_string(),
    };
    // 只有 /props 真正返回模型路径时才声称「权重已加载」。
    let model_hint = if !on {
        "未加载"
    } else if status.model.is_empty() {
        "详情不可读"
    } else {
        "权重已加载"
    };
    [
        t::Kpi::new(
            "服务状态",
            if on { "运行中" } else { "未运行" },
            svc_hint,
            if on { t::success() } else { t::danger() },
            if on { t::success() } else { t::danger() },
        ),
        t::Kpi::new(
            "服务中模型",
            model_name,
            model_hint,
            if !on || status.model.is_empty() {
                t::text_mute()
            } else {
                t::text()
            },
            t::accent(),
        ),
        t::Kpi::new(
            "上下文长度",
            ctx_val,
            if on { "tokens" } else { "服务未启动" },
            if on { t::text() } else { t::text_mute() },
            t::info(),
        ),
        t::Kpi::new(
            "并发槽位",
            slots_val,
            if on { "slots" } else { "服务未启动" },
            if on { t::text() } else { t::text_mute() },
            t::warn(),
        ),
    ]
}

/// 性能卡片的 8 个展示格（CPU / 内存 / GPU 利用率 / 显存）。
///
/// 用私有结构承载而非元组：字段名与 `DashboardSnapshot` 一一对应，避免位置错配。
struct PerfCells {
    cpu_val: String,
    mem_val: String,
    mem_detail: String,
    gpu_util_val: String,
    gmem_val: String,
    gmem_detail: String,
    gpu_display: String,
    gpu_has_card: bool,
}

/// 性能卡片文案（原样搬入，含「采样中…／无显卡」兜底分支）。
fn perf_cells(perf: &SysPerf, sampled: bool) -> PerfCells {
    let gpu_name = perf.gpu_name.clone();
    let gpu_has_card = gpu_name != "无显卡" && gpu_name != "采样中…";
    let gpu_display = if gpu_name == "采样中…" {
        "采样中…".to_string()
    } else if gpu_name == "无显卡" {
        "无显卡".to_string()
    } else {
        gpu_name.clone()
    };
    let cpu_val = if sampled {
        format!("{:.0}%", perf.cpu_pct)
    } else {
        "—".to_string()
    };
    let mem_val = if sampled {
        format!("{:.0}%", perf.mem_pct)
    } else {
        "—".to_string()
    };
    let mem_detail = if sampled {
        format!(
            "{} / {}",
            sysperf::fmt_mb(perf.mem_used_mb),
            sysperf::fmt_mb(perf.mem_total_mb)
        )
    } else {
        "正在建立首次基准…".to_string()
    };
    let gpu_util_val = if gpu_has_card {
        format!("{:.0}%", perf.gpu_util_pct)
    } else {
        gpu_display.clone()
    };
    let gmem_val = if gpu_has_card {
        format!("{:.0}%", perf.gpu_mem_pct)
    } else {
        gpu_display.clone()
    };
    let gmem_detail = if gpu_has_card {
        format!(
            "{} / {}",
            sysperf::fmt_mb(perf.gpu_mem_used_mb),
            sysperf::fmt_mb(perf.gpu_mem_total_mb)
        )
    } else if gpu_name == "采样中…" {
        "正在检测显卡…".to_string()
    } else {
        "未检测到 NVIDIA 显卡".to_string()
    };
    PerfCells {
        cpu_val,
        mem_val,
        mem_detail,
        gpu_util_val,
        gmem_val,
        gmem_detail,
        gpu_display,
        gpu_has_card,
    }
}

/// 12 项运行参数格（原样搬入，含空值兜底默认值）。
fn detail_cells(cfg: &Config, ctx_line: &str, ngl: &str, pid_txt: &str) -> [String; 12] {
    let kv_k = if cfg.cache_type_k.is_empty() {
        "f16".to_string()
    } else {
        cfg.cache_type_k.clone()
    };
    let kv_v = if cfg.cache_type_v.is_empty() {
        "f16".to_string()
    } else {
        cfg.cache_type_v.clone()
    };
    let fa_txt = if cfg.flash_attn.is_empty() {
        "auto".to_string()
    } else {
        cfg.flash_attn.clone()
    };
    let rsn_txt = if cfg.reasoning.is_empty() {
        "off".to_string()
    } else {
        cfg.reasoning.clone()
    };
    let auth_txt = if cfg.api_enabled { "已启用" } else { "关闭" };
    let bind_txt = cfg.api_bind_host.clone();
    let slots_txt = if cfg.parallel_slots > 0 {
        cfg.parallel_slots.to_string()
    } else {
        "自动".to_string()
    };
    let batch_txt = if cfg.batch_size > 0 {
        cfg.batch_size.to_string()
    } else {
        "默认 2048".to_string()
    };
    let ubatch_txt = if cfg.ubatch_size > 0 {
        cfg.ubatch_size.to_string()
    } else {
        "默认 512".to_string()
    };
    let threads_txt = if cfg.threads > 0 {
        cfg.threads.to_string()
    } else {
        "自动".to_string()
    };
    [
        ctx_line.to_string(),
        ngl.to_string(),
        pid_txt.to_string(),
        slots_txt,
        threads_txt,
        batch_txt,
        ubatch_txt,
        format!("{} / {}", kv_k, kv_v),
        fa_txt,
        rsn_txt,
        bind_txt,
        auth_txt.to_string(),
    ]
}

// S3-9：测试体量已超出 `ui/*.rs` 的 600 行上限，按 Rust 惯用做法移入
// 同层子模块 `src/ui/snapshot/tests.rs`；声明仍在 snapshot.rs 内。
#[cfg(test)]
mod tests;
