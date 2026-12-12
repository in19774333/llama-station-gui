//! GPU 加速引导渲染（S3-7 从 `app.rs` 迁入并拆小）。
//!
//! 只搬**渲染**：`do_detect` / `do_open_release` / `do_scan_zip` / `do_apply` /
//! `do_restart` / `do_auto_enable` 这些编排动作仍留在 `app.rs`（它们会起线程、替换文件、
//! 落盘配置，属于副作用层，不在 UI 层）。
//!
//! 页序不变：状态徽章行 → 显存守卫开关 → 错误区（含重试）→ 主路径（一键启用/进度/已生效）
//! → 手动下载模式折叠（5 步向导）→ 引导消息 + 日志尾部。

use crate::app::{lock_progress, StationApp};
use crate::backend::ServiceManager;
use crate::gpu_guide::{self, BackendKind, DownloadStage, GuideState};
use crate::state::{SaveRequest, SaveSlot, Tab};
use crate::theme::{self as t, NoticeKind};
use eframe::egui::{self, Color32, Vec2};
use std::sync::atomic::Ordering;

impl StationApp {
    /// 引导状态徽章颜色。
    pub(crate) fn guide_color(&self) -> Color32 {
        match &self.guide.state {
            GuideState::Active => t::success(),
            GuideState::Ready | GuideState::Applied => t::warn(),
            GuideState::Error(_) => t::danger(),
            GuideState::Applying | GuideState::Detecting | GuideState::Downloading => t::info(),
            GuideState::Unchecked | GuideState::MissingCuda => t::danger(),
        }
    }

    /// 总览页硬件卡片内的后端横幅（替换原「CPU 版不生效」过时文案）。
    pub(crate) fn ui_backend_banner(&mut self, ui: &mut egui::Ui) {
        if self.guide.detected_backend == BackendKind::Cuda {
            t::notice(
                ui,
                &format!(
                    "√ CUDA 后端已启用 · GPU 卸载 {} 层（显存守卫按当前模型与显存自动计算）",
                    self.ngl_display()
                ),
                NoticeKind::Success,
            );
            ui.add_space(10.0);
            if t::ghost_button(ui, "GPU 加速引导 · 查看详情", false) {
                self.core.tab = Tab::Settings;
            }
        } else if self.guide.state == GuideState::Downloading {
            // 一键启用进行中：直接展示进度（无需跳转）
            self.download_progress_ui(ui);
            ui.add_space(8.0);
            if t::ghost_button(ui, "查看详情", false) {
                self.core.tab = Tab::Settings;
            }
        } else {
            t::notice(
                ui,
                "当前为 CPU 编译版，显卡未参与推理。点击「一键启用 GPU 加速」自动完成（下载→解压→校验→替换→重启）。",
                NoticeKind::Warn,
            );
            ui.add_space(10.0);
            if t::primary_button(ui, "一键启用 GPU 加速", 200.0) {
                self.do_auto_enable();
            }
            ui.add_space(8.0);
            if t::ghost_button(ui, "手动下载模式（备用）", false) {
                self.core.tab = Tab::Settings;
            }
        }
    }

    /// 设置页完整 5 步向导（状态机驱动）。
    pub(crate) fn ui_guide(&mut self, ui: &mut egui::Ui) {
        let full = ui.available_width();
        t::card_frame(t::surface(), 18.0).show(ui, |ui| {
            ui.set_width(full - 36.0);

            self.guide_header_row(ui);

            // 显存守卫开关 + 保护阈值（立即保存，简洁自足）
            ui.add_space(10.0);
            self.guide_guard_row(ui);

            self.guide_error_block(ui);

            ui.add_space(14.0);
            ui.separator();
            ui.add_space(14.0);

            self.guide_main_path(ui);

            ui.add_space(14.0);
            ui.separator();
            ui.add_space(10.0);

            // ---- 手动下载模式（备用）折叠：保留形态乙 5 步向导 ----
            ui.collapsing(
                egui::RichText::new("手动下载模式（备用） · 展开 5 步向导")
                    .strong()
                    .color(t::text_dim()),
                |ui| {
                    self.manual_guide_ui(ui);
                },
            );

            self.guide_msg_and_log(ui);
        });
    }

    /// 状态徽章行：引导状态 + 当前主程序后端。
    fn guide_header_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let label = self.guide.state.label();
            let color = self.guide_color();
            t::badge(ui, &label, color);
            ui.add_space(10.0);
            ui.label(
                egui::RichText::new(format!(
                    "当前主程序后端：{} 版（{}）",
                    self.guide.detected_backend.label(),
                    self.config.server_exe
                ))
                .size(12.0)
                .color(t::text_mute()),
            );
        });
    }

    /// 显存守卫开关 + 保护阈值（改动立即落盘，失败如实反馈）。
    fn guide_guard_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let mut guard = self.config.auto_vram_guard;
            if ui
                .add(egui::Checkbox::new(
                    &mut guard,
                    "自动显存守卫（按显存自动调整 GPU 层数，防 OOM）",
                ))
                .changed()
            {
                self.config.auto_vram_guard = guard;
                // R2-P2-03：落盘失败时在引导页消息区如实反馈（写 guide_msg）。
                // S6-2：成功保持静默、失败才提示——`quiet` 就是这个形态。
                self.request_save(SaveRequest::quiet(
                    SaveSlot::Guide,
                    "× 显存守卫开关已改但保存失败：",
                ));
            }
            ui.add_space(14.0);
            ui.label(egui::RichText::new("保护阈值").size(13.0).color(t::text_dim()));
            let mut reserve = self.config.vram_reserve_mb;
            if ui
                .add(egui::DragValue::new(&mut reserve).speed(64).range(0..=8192))
                .changed()
            {
                self.config.vram_reserve_mb = reserve;
                self.request_save(SaveRequest::quiet(
                    SaveSlot::Guide,
                    "× 显存保护阈值已改但保存失败：",
                ));
            }
            ui.label(egui::RichText::new("MB").size(12.0).color(t::text_mute()));
        });
    }

    /// 错误区（增强：一键重试 + 手动兜底入口，T9）。
    fn guide_error_block(&mut self, ui: &mut egui::Ui) {
        let GuideState::Error(e) = self.guide.state.clone() else {
            return;
        };
        ui.add_space(10.0);
        t::notice(ui, &e, NoticeKind::Error);
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if t::primary_button(ui, "重试一键启用", 160.0) {
                self.do_auto_enable();
            }
            if t::ghost_button(ui, "打开下载页", false) {
                self.do_open_release();
            }
        });
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("手动兜底：①打开下载页 ②我已下载 ③解压并应用（见下方「手动下载模式（备用）」）")
                .size(11.5)
                .color(t::text_mute()),
        );
    }

    /// 主路径：一键启用（形态甲 T8）。
    fn guide_main_path(&mut self, ui: &mut egui::Ui) {
        // 用本地克隆判定分支，避免在 &self.guide.state 借用期间调用 &mut self 方法。
        let state = self.guide.state.clone();
        match &state {
            GuideState::Downloading => self.download_progress_ui(ui),
            GuideState::MissingCuda | GuideState::Error(_) => self.auto_enable_button_ui(ui),
            GuideState::Active => {
                ui.label(
                    egui::RichText::new("√ GPU 加速已生效。CUDA 后端已启用，显卡参与推理。")
                        .size(13.5)
                        .color(t::success()),
                );
            }
            _ => {
                ui.label(
                    egui::RichText::new("当前组件已就绪，可用下方「手动下载模式（备用）」应用/重启；如需重新自动下载请点「一键启用」。")
                        .size(12.5)
                        .color(t::text_dim()),
                );
                ui.add_space(8.0);
                if t::ghost_button(ui, "重新一键启用", false) {
                    self.do_auto_enable();
                }
            }
        }
    }

    /// 引导状态信息 + 服务日志摘要。
    fn guide_msg_and_log(&mut self, ui: &mut egui::Ui) {
        if !self.guide.msg.is_empty() {
            ui.add_space(10.0);
            let ok = self.guide.msg.starts_with("√");
            ui.label(
                egui::RichText::new(&self.guide.msg)
                    .size(12.5)
                    .color(if ok { t::success() } else { t::text_dim() }),
            );
        }
        ui.add_space(10.0);
        ui.label(
            egui::RichText::new("服务日志尾部")
                .size(11.5)
                .strong()
                .color(t::text_mute()),
        );
        ui.add_space(4.0);
        let log = ServiceManager::log_tail();
        ui.add(
            egui::TextEdit::multiline(&mut log.as_str())
                .font(egui::TextStyle::Monospace)
                .desired_rows(4)
                .desired_width(ui.available_width())
                .text_color(t::text_dim()),
        );
    }

    /// 一键启用主按钮（形态甲 T8）：下载/应用/重启全自动。
    fn auto_enable_button_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if t::primary_button(ui, "一键启用 GPU 加速", 220.0) {
                self.do_auto_enable();
            }
            ui.label(
                egui::RichText::new("自动：下载 → 解压 → 校验 → 替换 → 重启，只需点一次")
                    .size(12.0)
                    .color(t::text_mute()),
            );
        });
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("若自动下载失败（网络原因），可展开下方「手动下载模式（备用）」兜底。")
                .size(11.5)
                .color(t::text_mute()),
        );
    }

    /// 下载/应用进度面板（形态甲 T8）：镜像 + 阶段 + 进度条 + 字节/速度 + 取消。
    fn download_progress_ui(&mut self, ui: &mut egui::Ui) {
        let p = lock_progress(&self.guide.dl_progress).clone();
        let stage_text = match p.stage {
            DownloadStage::Resolving => "正在解析下载地址、检查磁盘…",
            DownloadStage::ProgramZip => "正在下载主程序包（llama-server + CUDA 后端）…",
            DownloadStage::RuntimeZip => "正在下载 CUDA 运行时包（补充 DLL）…",
            DownloadStage::Extracting => "正在解压并定位 CUDA 组件…",
            DownloadStage::Verifying => "正在校验 4 个必需 DLL…",
            DownloadStage::Applying => "正在应用（备份/替换/改配置）…",
            DownloadStage::Restarting => "正在重启服务（/props 探活）…",
            DownloadStage::Done => "已完成，正在生效…",
        };
        ui.label(egui::RichText::new(stage_text).size(13.0).strong().color(t::text()));
        ui.add_space(6.0);
        let frac = if p.total_bytes > 0 {
            (p.done_bytes as f32 / p.total_bytes as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ui.add(
            egui::ProgressBar::new(frac)
                .desired_width(ui.available_width())
                .show_percentage(),
        );
        ui.add_space(4.0);
        let done_mb = p.done_bytes / 1048576;
        let total_mb = p.total_bytes / 1048576;
        let speed_mb = p.speed_bps / 1048576.0;
        ui.label(
            egui::RichText::new(format!(
                "{}：{} MB / {} MB · {:.1} MB/s",
                p.file_label, done_mb, total_mb, speed_mb
            ))
            .size(12.0)
            .color(t::text_dim()),
        );
        ui.label(
            egui::RichText::new(format!(
                "第 {}/{} 个镜像源：{}",
                p.attempt, p.total_attempts, p.mirror_label
            ))
            .size(12.0)
            .color(t::text_mute()),
        );
        if let Some(e) = &p.last_error {
            ui.label(
                egui::RichText::new(format!("最近一次失败：{}", e))
                    .size(11.5)
                    .color(t::warn()),
            );
        }
        ui.add_space(6.0);
        if t::ghost_button(ui, "取消", true) {
            self.guide.dl_cancel.store(true, Ordering::Relaxed);
            self.guide.msg = "已请求取消，正在停止…".into();
        }
    }

    /// 手动下载模式（备用）：折叠内的 5 步向导（形态乙保留，自动失败后的降级路径）。
    fn manual_guide_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        let cuda_ready = self.guide.detected_backend == BackendKind::Cuda;
        let zip_found = self.guide.zip.is_some();
        let applied = matches!(self.guide.state, GuideState::Applied | GuideState::Active);
        let active = self.guide.state == GuideState::Active;
        let busy = matches!(self.guide.state, GuideState::Applying | GuideState::Detecting);

        self.manual_step_detect(ui, cuda_ready);
        self.manual_step_open_release(ui, zip_found);
        self.manual_step_scan_zip(ui, zip_found);
        self.manual_step_apply(ui, zip_found, applied, busy);
        self.manual_step_restart(ui, active, busy);
        ui.add_space(4.0);
    }

    /// ① 检测后端。
    fn manual_step_detect(&mut self, ui: &mut egui::Ui, cuda_ready: bool) {
        Self::step_header(
            ui,
            1,
            "检测后端",
            &format!(
                "软件自动判断当前 llama-server 是否为 CUDA 版（当前：{} 版）",
                self.guide.detected_backend.label()
            ),
            cuda_ready,
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if t::ghost_button(ui, "重新检测", false) {
                self.do_detect();
            }
        });
        ui.add_space(12.0);
    }

    /// ② 打开下载页。
    fn manual_step_open_release(&mut self, ui: &mut egui::Ui, zip_found: bool) {
        Self::step_header(
            ui,
            2,
            "① 打开下载页",
            "在浏览器打开 llama.cpp 官方 Releases，下载 cu12.x（win-cuda）资产（约 150-250MB）",
            zip_found,
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if t::primary_button(ui, "① 打开下载页", 150.0) {
                self.do_open_release();
            }
        });
        ui.add_space(12.0);
    }

    /// ③ 我已下载，让软件找一下。
    fn manual_step_scan_zip(&mut self, ui: &mut egui::Ui, zip_found: bool) {
        Self::step_header(
            ui,
            3,
            "② 我已下载，让软件找一下",
            "自动扫描下载目录，定位 llama-*-win-cuda-*.zip（找不到时也可用文件选择器指定）",
            zip_found,
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if t::ghost_button(ui, "② 我已下载，让软件找一下", false) {
                self.do_scan_zip();
            }
            if t::ghost_button(ui, "手动选择…", false) {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("CUDA 压缩包", &["zip"])
                    .pick_file()
                {
                    self.guide.zip = Some(p.to_string_lossy().to_string());
                    self.guide.msg = format!("已指定：{}", p.to_string_lossy());
                }
            }
        });
        if let Some(zip) = &self.guide.zip {
            ui.add_space(6.0);
            let size = std::fs::metadata(zip).map(|m| m.len() / 1048576).unwrap_or(0);
            ui.label(
                egui::RichText::new(format!("找到：{}（约 {} MB）", zip, size))
                    .size(12.5)
                    .color(t::success()),
            );
        }
        ui.add_space(12.0);
    }

    /// ④ 解压并应用（含 DLL 校验清单）。
    fn manual_step_apply(&mut self, ui: &mut egui::Ui, zip_found: bool, applied: bool, busy: bool) {
        Self::step_header(
            ui,
            4,
            "③ 解压并应用",
            "备份旧主程序 -> 解压 -> 校验 4 个必需 DLL -> 自动更新 config.json（server_exe / backend=CUDA）",
            applied,
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let enabled = zip_found && !busy;
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::new(
                        egui::RichText::new("③ 解压并应用")
                            .size(14.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(t::accent_btn())
                    .stroke(t::stroke_none())
                    .rounding(t::radius_ctrl())
                    .min_size(Vec2::new(140.0, 38.0)),
                )
                .clicked()
            {
                self.do_apply();
            }
            if busy {
                ui.spinner();
                ui.label(egui::RichText::new("处理中…").size(12.5).color(t::text_dim()));
            }
        });
        self.dll_checklist_ui(ui);
        ui.add_space(12.0);
    }

    /// ⑤ 重启服务。
    fn manual_step_restart(&mut self, ui: &mut egui::Ui, active: bool, busy: bool) {
        Self::step_header(
            ui,
            5,
            "④ 重启服务",
            "用 CUDA 版主程序重启 llama-server，/props 探活通过后总览徽章变为「已生效」",
            active,
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            // O3：终态（Active）禁用「重启服务」，避免已生效后仍可重复触发
            let enabled = matches!(self.guide.state, GuideState::Applied) && !busy;
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::new(
                        egui::RichText::new("④ 重启服务")
                            .size(14.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(t::accent_btn())
                    .stroke(t::stroke_none())
                    .rounding(t::radius_ctrl())
                    .min_size(Vec2::new(140.0, 38.0)),
                )
                .clicked()
            {
                self.do_restart();
            }
            ui.add_space(10.0);
            ui.label(
                egui::RichText::new("若启动失败，可换回备份 llama-server.exe.cpu.bak（CPU 版）回退")
                    .size(11.5)
                    .color(t::text_mute()),
            );
        });
        ui.add_space(4.0);
    }

    /// 渲染 4 个必需 DLL 的校验清单（√/×）。
    pub(crate) fn dll_checklist_ui(&mut self, ui: &mut egui::Ui) {
        let dll_dir = if self.config.cuda_dir.trim().is_empty() {
            std::path::Path::new(&self.config.server_exe)
                .parent()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default()
        } else {
            self.config.cuda_dir.trim().to_string()
        };
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("CUDA 组件校验：").size(12.0).color(t::text_mute()));
            for dll in gpu_guide::REQUIRED_DLLS {
                let ok = std::path::Path::new(&dll_dir).join(dll).exists();
                let (mark, color) = if ok { ("√", t::success()) } else { ("×", t::danger()) };
                ui.label(
                    egui::RichText::new(format!("{} {}", mark, dll))
                        .size(11.5)
                        .color(color),
                );
                ui.add_space(8.0);
            }
        });
    }
}
