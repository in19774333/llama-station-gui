// 发布版不弹出黑色控制台窗口（自检信息仅调试版可见）。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod backend;
mod chat;
mod format;
mod gpu_guide;
mod hf;
mod model_meta;
mod secure_store;
mod settings;
mod state;
mod sysperf;
mod theme;
mod token;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    // v1.7.0（P2）：--help 输出参数说明（release 无控制台，仅在 debug 下可见）。
    #[cfg(debug_assertions)]
    if args.iter().any(|a| a == "--help" || a == "-h") {
        eprintln!(
            "llama-station 用法：\n  --page <name>   直达指定页（dashboard/models/download/chat/settings/logs 等）\n  -h, --help      显示本帮助"
        );
        return Ok(());
    }
    #[cfg(not(debug_assertions))]
    let _ = &args; // release 下 args 仍用于 --page 解析（见下）。

    // 启动自检：仅调试版有用的 stderr 输出（release 为 windows 子系统无控制台，属死代码）。
    #[cfg(debug_assertions)]
    {
        let cfg = settings::Config::load();
        let detected = gpu_guide::detect_backend(&cfg.server_exe);
        eprintln!(
            "[llama-station] 后端检测：{} 版（exe: {}）",
            detected.label(),
            cfg.server_exe
        );
        eprintln!(
            "[llama-station] 一键启用：默认 tag={}，内置镜像源 {} 个（cfg 覆盖 {} 个）",
            cfg.default_release_tag,
            gpu_guide::DOWNLOAD_MIRRORS.len(),
            cfg.download_mirrors.len()
        );
        let mut sampler = sysperf::SysPerfSampler::new(cfg.sysperf_refresh_ms);
        let first = sampler.sample_now();
        eprintln!(
            "[llama-station] 性能采样初始化：刷新间隔 {}ms，采样ok={}，cpu={:.0}% 内存={:.0}%（{} / {}）gpu={} 显存占用={:.0}%",
            cfg.sysperf_refresh_ms,
            first.ok,
            first.cpu_pct,
            first.mem_pct,
            sysperf::fmt_mb(first.mem_used_mb),
            sysperf::fmt_mb(first.mem_total_mb),
            first.gpu_name,
            first.gpu_mem_pct
        );
    }
    // 可选启动参数 --page <name>：直达指定页（仅供截图/自动化，不传则默认总览，不影响正常启动）。
    let mut start_tab = app::Tab::Dashboard;
    for (i, a) in args.iter().enumerate() {
        if a == "--page" {
            if let Some(v) = args.get(i + 1) {
                if let Some(t) = app::Tab::from_arg(v) {
                    start_tab = t;
                }
            }
        } else if let Some(v) = a.strip_prefix("--page=") {
            if let Some(t) = app::Tab::from_arg(v) {
                start_tab = t;
            }
        }
    }
    let (win_size, win_pos) = initial_window_geometry();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("llama-station · llama.cpp 控制台")
            .with_inner_size(win_size)
            .with_min_inner_size([980.0, 620.0])
            .with_position(win_pos)
            .with_icon(load_icon()),
        ..Default::default()
    };
    eframe::run_native(
        "llama-station",
        options,
        Box::new(move |cc| {
            theme::apply_visuals(&cc.egui_ctx);
            setup_chinese_font(cc);
            Ok(Box::new(app::StationApp::new(cc, start_tab)))
        }),
    )
}

/// 由「可用逻辑宽高」算出初始窗口尺寸与位置（逻辑像素）。
///
/// S3-8：从 `initial_window_geometry` 里抽出为纯函数，便于在没有屏幕 / DPI 依赖的
/// 环境里单测钳制规则。行为与抽出前逐字一致：
/// - 尺寸：宽 = 可用宽 - 24（给窗口边框留白），钳到 [980, 1360]；
///   高 = 可用高 - 96（给标题栏 + 任务栏留白），钳到 [620, 840]；
/// - 位置：水平居中、垂直居中再上移 20px（视觉重心略高），两者都不小于 0。
fn clamp_geometry(lw: f32, lh: f32) -> ([f32; 2], [f32; 2]) {
    let w = (lw - 24.0).clamp(980.0, 1360.0);
    let h = (lh - 96.0).clamp(620.0, 840.0);
    let x = ((lw - w) / 2.0).max(0.0);
    let y = ((lh - h) / 2.0 - 20.0).max(0.0);
    ([w, h], [x, y])
}

/// 依据真实屏幕与 DPI 计算初始窗口尺寸与位置（逻辑像素）。
///
/// 关键：先声明 per-monitor DPI 感知，再取屏幕像素与 DPI。否则在高缩放屏幕上
/// 屏幕像素与 winit 的缩放口径不一致，算出的「逻辑尺寸」被再放大一次，
/// 窗口就会超出屏幕（用户看到的「溢出屏幕外」）。
fn initial_window_geometry() -> ([f32; 2], [f32; 2]) {
    #[cfg(target_os = "windows")]
    unsafe {
        use windows_sys::Win32::UI::HiDpi::{
            GetDpiForSystem, GetDpiForWindow, SetProcessDpiAwarenessContext,
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};

        // R2-P2-12：必须接住返回值。宿主（如资源管理器/启动器）已设置 DPI 感知时，
        // 本调用会失败，此时 GetDpiForSystem 与 winit 的缩放口径可能不一致。
        // 失败改以 GetDpiForWindow(0) 取当前进程默认 DPI；仍为 0 再退回
        // GetDpiForSystem（下方 dpi<=0 时走函数末尾的保守几何兜底）。
        let dpi_set_ok =
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) != 0;

        let sw = GetSystemMetrics(SM_CXSCREEN) as f32;
        let sh = GetSystemMetrics(SM_CYSCREEN) as f32;
        let mut dpi = if dpi_set_ok {
            GetDpiForSystem() as f32
        } else {
            GetDpiForWindow(0) as f32
        };
        if dpi <= 0.0 {
            dpi = GetDpiForSystem() as f32;
        }
        if sw > 0.0 && sh > 0.0 && dpi > 0.0 {
            let scale = dpi / 96.0;
            // 预留标题栏与任务栏（钳制规则见 clamp_geometry，已单测锁定）。
            return clamp_geometry(sw / scale, sh / scale);
        }
    }
    ([1360.0, 840.0], [100.0, 60.0])
}

/// 窗口 / 任务栏 / Alt-Tab 图标。
///
/// v1.7.18：由「手绘抽象 L」改为解码内嵌的 256×256 主图标（与 exe 文件图标同源），
/// 保证任务栏与资源管理器外观一致。复用已编译进二进制的 `image` crate（png 特性）。
fn load_icon() -> egui::IconData {
    match image::load_from_memory(include_bytes!("../assets/app_icon_256.png")) {
        Ok(img) => {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            egui::IconData {
                rgba: rgba.into_raw(),
                width: w,
                height: h,
            }
        }
        // 兜底：与旧版一致的手绘圆角方形「L」（理论上不可达，资源随二进制内嵌）。
        Err(_) => fallback_icon(),
    }
}

fn fallback_icon() -> egui::IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let i = (y * size + x) * 4;
            if (4..60).contains(&x) && (4..60).contains(&y) {
                rgba[i..i + 4].copy_from_slice(&[100, 85, 220, 255]);
            }
            let is_l = ((20..27).contains(&x) && (17..47).contains(&y))
                || ((40..47).contains(&y) && (20..46).contains(&x));
            if is_l {
                rgba[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn setup_chinese_font(cc: &eframe::CreationContext<'_>) {
    let mut fonts = egui::FontDefinitions::default();
    // 尝试加载系统中文字体
    let candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ];
    let mut loaded = false;
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "chinese".to_owned(),
                egui::FontData::from_owned(bytes),
            );
            loaded = true;
            break;
        }
    }
    if loaded {
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "chinese".to_owned());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "chinese".to_owned());
    }
    cc.egui_ctx.set_fonts(fonts);
}

#[cfg(test)]
mod geometry_tests {
    use super::*;

    /// S3-8：常规屏（1920×1080 逻辑像素）→ 宽高取上限，居中。
    #[test]
    fn s3_clamp_geometry_normal_screen() {
        let (size, pos) = clamp_geometry(1920.0, 1080.0);
        assert_eq!(size, [1360.0, 840.0]);
        assert_eq!(pos, [280.0, 100.0]);
    }

    /// S3-8：小屏（800×600）→ 宽高取下限，位置不得为负（否则窗口被推出屏幕左/上缘）。
    #[test]
    fn s3_clamp_geometry_tiny_screen_clamps_to_min_and_non_negative_pos() {
        let (size, pos) = clamp_geometry(800.0, 600.0);
        assert_eq!(size, [980.0, 620.0]);
        assert_eq!(pos, [0.0, 0.0], "位置必须钳到 0，不能为负");
    }
}
