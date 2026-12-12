use super::*;

fn snapshot(
    cfg: &Config,
    status: &ServiceStatus,
    perf: &SysPerf,
    sampled: bool,
) -> DashboardSnapshot {
    build_dashboard_snapshot(
        cfg,
        status,
        perf,
        "20".to_string(),
        "CPU".to_string(),
        sampled,
        "2s".to_string(),
    )
}

#[test]
fn s1_offline_snapshot_shows_placeholders() {
    let s = snapshot(&Config::default(), &ServiceStatus::default(), &SysPerf::default(), false);
    assert_eq!(s.kpis[0].value, "未运行");
    assert_eq!(s.kpis[2].value, "—", "离线时上下文显示为占位符");
    assert_eq!(s.kpis[3].value, "—", "离线时槽位显示为占位符");
    assert_eq!(s.cpu_val, "—");
    assert_eq!(s.mem_val, "—");
    assert_eq!(s.mem_detail, "正在建立首次基准…");
    assert!(!s.sampled);
}

#[test]
fn s1_no_gpu_snapshot_uses_fallback_util_text() {
    let mut perf = SysPerf::default();
    perf.gpu_name = "无显卡".to_string();
    let s = snapshot(&Config::default(), &ServiceStatus::default(), &perf, true);
    assert!(!s.gpu_has_card);
    assert_eq!(s.gpu_display, "无显卡");
    assert_eq!(s.gpu_util_val, "无显卡");
    assert_eq!(s.gmem_val, "无显卡");
    assert_eq!(s.gmem_detail, "未检测到 NVIDIA 显卡");
}

#[test]
fn s1_sampling_gpu_snapshot_shows_detecting_text() {
    let mut perf = SysPerf::default();
    perf.gpu_name = "采样中…".to_string();
    let s = snapshot(&Config::default(), &ServiceStatus::default(), &perf, false);
    assert_eq!(s.gpu_util_val, "采样中…");
    assert_eq!(s.gmem_detail, "正在检测显卡…");
    assert!(!s.gpu_has_card);
}

#[test]
fn s1_ctx_zero_keeps_explicit_zero_and_detail_defaults() {
    let mut cfg = Config::default();
    cfg.n_ctx = 0;
    let mut status = ServiceStatus::default();
    status.online = true;
    status.ctx = 0;
    status.pid = Some(1234);
    let s = snapshot(&cfg, &status, &SysPerf::default(), false);
    assert_eq!(s.ctx_line, "0 tokens（配置 0）");
    assert_eq!(s.pid_txt, "PID 1234");
    assert_eq!(s.details[0], s.ctx_line);
    assert_eq!(s.details[2], s.pid_txt);

    status.online = false;
    let offline = snapshot(&cfg, &status, &SysPerf::default(), false);
    assert_eq!(offline.ctx_line, "—（配置 0）");
    assert_eq!(offline.pid_txt, "—");
}

#[test]
fn s1_model_name_truncated_by_char_and_runtime_defaults() {
    let mut status = ServiceStatus::default();
    status.online = true;
    status.model = "D:/models/这是一个非常非常长的中文模型名称测试-0123456789.gguf".to_string();
    let s = snapshot(&Config::default(), &status, &SysPerf::default(), true);
    let shown = &s.kpis[1].value;
    assert_eq!(shown.chars().count(), 22, "超长名截断后应为 21 字 + 省略号");
    assert!(shown.ends_with('…'));
    assert!(!shown.contains(".gguf"), "扩展名应在截断前剥离");
    assert_eq!(s.model_full, status.model);

    // 12 项运行详情的默认值兜底（顺序与渲染层一致）
    assert_eq!(s.details[7], "f16 / f16");
    assert_eq!(s.details[8], "auto");
    assert_eq!(s.details[9], "off");
    assert_eq!(s.details[3], "自动");
    assert_eq!(s.details[5], "默认 2048");
    assert_eq!(s.details[6], "默认 512");
    assert_eq!(s.details[11], "关闭");
}

// ---------- QA-S1：差分对照（旧内联逻辑 vs 新纯函数，逐字段等价） ----------

/// 旧实现：S1-1 前 `app.rs::ui_dashboard` 的内联数据准备块，逐字复制自 846d0e9。
/// 仅作差分对照的"黄金参考"，用来证明 `build_dashboard_snapshot` 零行为变化——
/// 任何字段不一致都说明搬运改了行为。
struct Legacy {
    kpis: [crate::theme::Kpi<'static>; 4],
    model_full: String,
    ctx_line: String,
    ngl: String,
    pid_txt: String,
    details: [String; 12],
    cpu_val: String,
    mem_val: String,
    mem_detail: String,
    gpu_util_val: String,
    gmem_val: String,
    gmem_detail: String,
    gpu_display: String,
    gpu_has_card: bool,
    sampled: bool,
    refresh_label: String,
    on: bool,
    backend: String,
    port: u16,
    cpu_pct: f32,
    mem_pct: f32,
    gpu_util_pct: f32,
    gpu_mem_pct: f32,
}

fn legacy_snapshot(
    cfg: &Config,
    status: &ServiceStatus,
    perf: &SysPerf,
    ngl: String,
    backend: String,
    sampled: bool,
    refresh_label: String,
) -> Legacy {
    let on = status.online;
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
    let model_hint = if !on {
        "未加载"
    } else if status.model.is_empty() {
        "详情不可读"
    } else {
        "权重已加载"
    };
    let kpis = [
        crate::theme::Kpi::new(
            "服务状态",
            if on { "运行中" } else { "未运行" },
            svc_hint,
            if on { t::success() } else { t::danger() },
            if on { t::success() } else { t::danger() },
        ),
        crate::theme::Kpi::new(
            "服务中模型",
            model_name.clone(),
            model_hint,
            if !on || status.model.is_empty() { t::text_mute() } else { t::text() },
            t::accent(),
        ),
        crate::theme::Kpi::new(
            "上下文长度",
            ctx_val,
            if on { "tokens" } else { "服务未启动" },
            if on { t::text() } else { t::text_mute() },
            t::info(),
        ),
        crate::theme::Kpi::new(
            "并发槽位",
            slots_val,
            if on { "slots" } else { "服务未启动" },
            if on { t::text() } else { t::text_mute() },
            t::warn(),
        ),
    ];
    let model_full = if status.model.is_empty() {
        "—".to_string()
    } else {
        status.model.clone()
    };
    let pid_txt = match status.pid {
        Some(p) if on => format!("PID {}", p),
        _ => "—".to_string(),
    };
    let port = cfg.port;
    let gpu_name = perf.gpu_name.clone();
    let gpu_has_card = gpu_name != "无显卡" && gpu_name != "采样中…";
    let gpu_display = if gpu_name == "采样中…" {
        "采样中…".to_string()
    } else if gpu_name == "无显卡" {
        "无显卡".to_string()
    } else {
        gpu_name.clone()
    };
    let ctx_line = if on {
        format!("{} tokens（配置 {}）", status.ctx, cfg.n_ctx)
    } else {
        format!("—（配置 {}）", cfg.n_ctx)
    };
    let cpu_val = if sampled { format!("{:.0}%", perf.cpu_pct) } else { "—".to_string() };
    let mem_val = if sampled { format!("{:.0}%", perf.mem_pct) } else { "—".to_string() };
    let mem_detail = if sampled {
        format!("{} / {}", sysperf::fmt_mb(perf.mem_used_mb), sysperf::fmt_mb(perf.mem_total_mb))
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
        format!("{} / {}", sysperf::fmt_mb(perf.gpu_mem_used_mb), sysperf::fmt_mb(perf.gpu_mem_total_mb))
    } else if gpu_name == "采样中…" {
        "正在检测显卡…".to_string()
    } else {
        "未检测到 NVIDIA 显卡".to_string()
    };
    let kv_k = if cfg.cache_type_k.is_empty() { "f16".to_string() } else { cfg.cache_type_k.clone() };
    let kv_v = if cfg.cache_type_v.is_empty() { "f16".to_string() } else { cfg.cache_type_v.clone() };
    let fa_txt = if cfg.flash_attn.is_empty() { "auto".to_string() } else { cfg.flash_attn.clone() };
    let rsn_txt = if cfg.reasoning.is_empty() { "off".to_string() } else { cfg.reasoning.clone() };
    let auth_txt = if cfg.api_enabled { "已启用" } else { "关闭" };
    let bind_txt = cfg.api_bind_host.clone();
    let slots_txt = if cfg.parallel_slots > 0 { cfg.parallel_slots.to_string() } else { "自动".to_string() };
    let batch_txt = if cfg.batch_size > 0 { cfg.batch_size.to_string() } else { "默认 2048".to_string() };
    let ubatch_txt = if cfg.ubatch_size > 0 { cfg.ubatch_size.to_string() } else { "默认 512".to_string() };
    let threads_txt = if cfg.threads > 0 { cfg.threads.to_string() } else { "自动".to_string() };
    let details = [
        ctx_line.clone(),
        ngl,
        pid_txt.clone(),
        slots_txt,
        threads_txt,
        batch_txt,
        ubatch_txt,
        format!("{} / {}", kv_k, kv_v),
        fa_txt,
        rsn_txt,
        bind_txt,
        auth_txt.to_string(),
    ];
    Legacy {
        kpis,
        model_full,
        ctx_line,
        ngl: details[1].clone(),
        pid_txt,
        details,
        cpu_val,
        mem_val,
        mem_detail,
        gpu_util_val,
        gmem_val,
        gmem_detail,
        gpu_display,
        gpu_has_card,
        sampled,
        refresh_label,
        on,
        backend,
        port,
        cpu_pct: perf.cpu_pct,
        mem_pct: perf.mem_pct,
        gpu_util_pct: perf.gpu_util_pct,
        gpu_mem_pct: perf.gpu_mem_pct,
    }
}

fn assert_zero_behavior_change(cfg: &Config, status: &ServiceStatus, perf: &SysPerf, sampled: bool) {
    let new = build_dashboard_snapshot(
        cfg, status, perf,
        "20".to_string(), "CPU".to_string(), sampled, "2s".to_string(),
    );
    let old = legacy_snapshot(
        cfg, status, perf,
        "20".to_string(), "CPU".to_string(), sampled, "2s".to_string(),
    );
    for i in 0..4 {
        assert_eq!(new.kpis[i].label, old.kpis[i].label, "KPI{} label", i);
        assert_eq!(new.kpis[i].value, old.kpis[i].value, "KPI{} value", i);
        assert_eq!(new.kpis[i].hint, old.kpis[i].hint, "KPI{} hint", i);
        assert_eq!(new.kpis[i].color, old.kpis[i].color, "KPI{} color", i);
        assert_eq!(new.kpis[i].dot, old.kpis[i].dot, "KPI{} dot", i);
    }
    assert_eq!(new.model_full, old.model_full);
    assert_eq!(new.ctx_line, old.ctx_line);
    assert_eq!(new.ngl, old.ngl);
    assert_eq!(new.pid_txt, old.pid_txt);
    for i in 0..12 {
        assert_eq!(new.details[i], old.details[i], "details[{}]", i);
    }
    assert_eq!(new.cpu_val, old.cpu_val);
    assert_eq!(new.mem_val, old.mem_val);
    assert_eq!(new.mem_detail, old.mem_detail);
    assert_eq!(new.gpu_util_val, old.gpu_util_val);
    assert_eq!(new.gmem_val, old.gmem_val);
    assert_eq!(new.gmem_detail, old.gmem_detail);
    assert_eq!(new.gpu_display, old.gpu_display);
    assert_eq!(new.gpu_has_card, old.gpu_has_card);
    assert_eq!(new.sampled, old.sampled);
    assert_eq!(new.refresh_label, old.refresh_label);
    assert_eq!(new.on, old.on);
    assert_eq!(new.backend, old.backend);
    assert_eq!(new.port, old.port);
    assert_eq!(new.cpu_pct, old.cpu_pct);
    assert_eq!(new.mem_pct, old.mem_pct);
    assert_eq!(new.gpu_util_pct, old.gpu_util_pct);
    assert_eq!(new.gpu_mem_pct, old.gpu_mem_pct);
}

#[test]
fn qa_s1_diff_matrix_old_equals_new() {
    // 1) 全默认：离线、采样未就绪、GPU「采样中…」
    assert_zero_behavior_change(&Config::default(), &ServiceStatus::default(), &SysPerf::default(), false);

    // 2) 在线 + 真机 GPU + 采样就绪
    let mut perf = SysPerf::default();
    perf.gpu_name = "NVIDIA GeForce RTX 4060".to_string();
    perf.cpu_pct = 37.4;
    perf.mem_pct = 62.6;
    perf.mem_used_mb = 10_000;
    perf.mem_total_mb = 16_000;
    perf.gpu_util_pct = 88.8;
    perf.gpu_mem_pct = 45.2;
    perf.gpu_mem_used_mb = 3_600;
    perf.gpu_mem_total_mb = 8_000;
    let mut status = ServiceStatus::default();
    status.online = true;
    status.pid = Some(4242);
    status.model = "C:/models/qwen0.8b-q4_k_m.gguf".to_string();
    status.ctx = 98304;
    status.slots = 2;
    assert_zero_behavior_change(&Config::default(), &status, &perf, true);

    // 3) 无显卡
    let mut perf_no = SysPerf::default();
    perf_no.gpu_name = "无显卡".to_string();
    assert_zero_behavior_change(&Config::default(), &status, &perf_no, true);

    // 4) 在线但模型路径为空（触发「详情不可读」）+ n_ctx=0
    let mut cfg0 = Config::default();
    cfg0.n_ctx = 0;
    let mut status_empty = ServiceStatus::default();
    status_empty.online = true;
    status_empty.pid = None;
    assert_zero_behavior_change(&cfg0, &status_empty, &perf, true);

    // 5) 超长中文模型名 + 反斜杠路径（截断/取 basename 边界）
    let mut status_long = ServiceStatus::default();
    status_long.online = true;
    status_long.model = "D:\\模型\\这是一个非常非常长的中文模型名称测试-0123456789.gguf".to_string();
    assert_zero_behavior_change(&Config::default(), &status_long, &perf, true);

    // 6) 自定义全部运行参数（非默认兜底分支全走一遍）
    let mut cfg_custom = Config::default();
    cfg_custom.port = 9999;
    cfg_custom.cache_type_k = "q8_0".to_string();
    cfg_custom.cache_type_v = "q4_0".to_string();
    cfg_custom.flash_attn = "on".to_string();
    cfg_custom.reasoning = "auto".to_string();
    cfg_custom.api_enabled = true;
    cfg_custom.api_bind_host = "0.0.0.0".to_string();
    cfg_custom.parallel_slots = 4;
    cfg_custom.batch_size = 4096;
    cfg_custom.ubatch_size = 1024;
    cfg_custom.threads = 8;
    assert_zero_behavior_change(&cfg_custom, &status, &perf, true);
}
