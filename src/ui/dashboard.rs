//! 总览页渲染（S3-2 从 `app.rs` 迁入并拆小）。
//!
//! 拆分只做「切块 + 抽方法」，渲染调用顺序与拆前逐句一致：
//! `page_header` → KPI 带 → 左右双卡 → 引导横幅 → 快速入口。
//! 双卡等高拉伸依赖 `DASH_CARD_CHROME_H`（实测 129.0），左右两卡共用同一常量。

use crate::app::{format_refresh_hint, StationApp, DASH_CARD_CHROME_H};
use crate::state::Tab;
use crate::theme as t;
use crate::ui::snapshot::build_dashboard_snapshot;
use crate::ui::DashboardSnapshot;
use eframe::egui::{self, Vec2};

impl StationApp {
    /// S1-1：总览页纯数据快照入口（渲染层只读返回值，零行为变化）。
    pub(crate) fn dashboard_snapshot(&self) -> DashboardSnapshot {
        build_dashboard_snapshot(
            &self.config,
            &self.core.status,
            &self.core.sys_perf,
            self.ngl_display(),
            self.guide.detected_backend.label().to_string(),
            self.core.sys_sampler.initialized(),
            format_refresh_hint(self.core.sys_sampler.refresh_ms()),
        )
    }

    pub(crate) fn ui_dashboard(&mut self, ui: &mut egui::Ui) {
        let s = self.dashboard_snapshot();
        let on = s.on;
        Self::page_header(
            ui,
            "总览",
            "服务运行状况与系统占用",
            Some((
                if on { "运行正常" } else { "服务未启动" },
                if on { t::success() } else { t::danger() },
            )),
        );
        Self::dashboard_kpis(ui, &s);
        Self::dashboard_two_cards(ui, &s);
        ui.add_space(t::S3);
        self.ui_backend_banner(ui);
        self.dashboard_quick_actions(ui);
    }

    /// KPI 带：四卡严格等宽（窄窗口自动降列，不会被挤掉）。
    fn dashboard_kpis(ui: &mut egui::Ui, s: &DashboardSnapshot) {
        t::kpi_row(ui, &s.kpis);
        ui.add_space(t::S4);
    }

    /// 主体两列：左「服务详情」/ 右「系统性能」，两卡底边严格对齐。
    fn dashboard_two_cards(ui: &mut egui::Ui, s: &DashboardSnapshot) {
        let avail = ui.available_width();
        let gap = t::S4;
        let right_w = 320.0_f32.min((avail * 0.36).max(288.0));
        let left_w = (avail - right_w - gap).max(300.0);

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            // 两列等高：右卡内容随 GPU/采样状态而变（自然高度可变），左卡内容固定。
            // 策略：先渲染右卡测自然高度 → 左卡正文拉伸到右卡总高；
            // 若左卡自然更高（GPU 未检测/未采样，右卡较短），再重渲染右卡拉伸到左卡总高，
            // 保证两卡底边在任何状态下严格对齐。
            let row_h = ui.available_height().max(0.0);
            let row_min = ui.available_rect_before_wrap().min;
            let right_rect = egui::Rect::from_min_size(
                egui::pos2(row_min.x + left_w + gap, row_min.y),
                egui::Vec2::new(right_w, row_h),
            );
            let refresh_str = format!("刷新 · {}", s.refresh_label);
            // 右卡正文（Fn：GPU/显存行随检测状态变高；可重复渲染以拉伸）。
            let right_body = |ui: &mut egui::Ui| {
                Self::dashboard_perf_body(ui, s);
            };
            // 第一遍：右卡按自然高度渲染（min_body=0 不拉伸）。
            let right_h =
                Self::draw_right_card(ui, right_rect, right_w, &refresh_str, 0.0, &right_body);
            // 左卡：正文最小高度 = 右卡总高 − 本卡非正文高（chrome，实测 129），
            // 使左卡底边与右卡严格对齐；左卡自然更高时以内容为准。
            let left_rect = egui::Rect::from_min_size(row_min, egui::Vec2::new(left_w, row_h));
            let left_h = Self::dashboard_service_card(ui, left_rect, left_w, s, right_h);
            // 若左卡自然更高（右卡处于「未采样/无 GPU」较短态），重渲染右卡拉伸对齐。
            if left_h > right_h {
                let _ = Self::draw_right_card(
                    ui,
                    right_rect,
                    right_w,
                    &refresh_str,
                    left_h - DASH_CARD_CHROME_H,
                    &right_body,
                );
            }
        });
    }

    /// 右卡正文：GPU 名称行 + CPU/内存/GPU/显存四项指标行。
    fn dashboard_perf_body(ui: &mut egui::Ui, s: &DashboardSnapshot) {
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
            ui.painter().circle_filled(r.center(), 3.0, t::accent());
            ui.add_space(t::S2);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(&s.gpu_display).size(12.0).color(t::text_dim()),
                )
                .truncate(),
            );
        });
        ui.add_space(t::S3);
        Self::perf_row(
            ui,
            "CPU",
            &s.cpu_val,
            t::info(),
            if s.sampled { "利用率" } else { "正在建立首次基准…" },
            if s.sampled { Some(s.cpu_pct) } else { None },
        );
        Self::perf_row(
            ui,
            "内存",
            &s.mem_val,
            t::accent(),
            &s.mem_detail,
            if s.sampled { Some(s.mem_pct) } else { None },
        );
        Self::perf_row(
            ui,
            "GPU",
            &s.gpu_util_val,
            if s.gpu_has_card { t::success() } else { t::text_mute() },
            if s.gpu_has_card { "利用率 utilization.gpu" } else { &s.gmem_detail },
            if s.gpu_has_card { Some(s.gpu_util_pct) } else { None },
        );
        Self::perf_row(
            ui,
            "显存",
            &s.gmem_val,
            if s.gpu_has_card { t::danger() } else { t::text_mute() },
            &s.gmem_detail,
            if s.gpu_has_card { Some(s.gpu_mem_pct) } else { None },
        );
    }

    /// 左卡「服务详情」：模型/地址 + 12 项运行详情（6 行 × 2 列）+ 就绪提示。
    fn dashboard_service_card(
        ui: &mut egui::Ui,
        left_rect: egui::Rect,
        left_w: f32,
        s: &DashboardSnapshot,
        right_h: f32,
    ) -> f32 {
        let on = s.on;
        Self::ui_at_rect(
            ui,
            left_rect,
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(left_w);
                t::card_titled(
                    ui,
                    "服务详情",
                    Some(&s.backend),
                    |ui| {
                        t::badge(
                            ui,
                            if on { "在线" } else { "离线" },
                            if on { t::success() } else { t::danger() },
                        );
                    },
                    |ui| {
                        ui.set_min_height((right_h - DASH_CARD_CHROME_H).max(0.0));
                        t::kv_row(
                            ui,
                            "模型",
                            &s.model_full,
                            if on { t::text() } else { t::text_mute() },
                        );
                        ui.add_space(t::S3);
                        t::kv_row(
                            ui,
                            "服务地址",
                            &format!("http://127.0.0.1:{}", s.port),
                            t::text_dim(),
                        );
                        ui.add_space(t::S3);
                        Self::dashboard_details_grid(ui, s);
                        ui.add_space(t::S3);
                        t::divider(ui);
                        ui.add_space(t::S3);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(if on {
                                    "服务已就绪：可在「对话」页直接使用，或在「对外服务」页对接 agent。"
                                } else {
                                    "服务未启动：到「模型与服务」选择一个模型并点「启动」。"
                                })
                                .size(11.0)
                                .color(t::text_mute()),
                            )
                            .wrap(),
                        );
                    },
                );
                ui.min_rect().height()
            },
        )
    }

    /// 12 项运行详情改为 2 列排布（6 行 × 2 列），把卡片高度压到约一半，
    /// 消除总览页下方大片留白。kv_row 值较长会按列宽截断，仍可读。
    /// 标签留在渲染层，值来自快照（顺序与 S1-1 搬入前完全一致）。
    fn dashboard_details_grid(ui: &mut egui::Ui, s: &DashboardSnapshot) {
        let details: [(&str, &str); 12] = [
            ("上下文", &s.ctx_line),
            ("GPU 层数", &s.ngl),
            ("进程", &s.pid_txt),
            ("并发槽位", &s.details[3]),
            ("线程数", &s.details[4]),
            ("批大小", &s.details[5]),
            ("微批大小", &s.details[6]),
            ("KV 缓存", &s.details[7]),
            ("Flash-Attn", &s.details[8]),
            ("推理模式", &s.details[9]),
            ("监听地址", &s.details[10]),
            ("API 鉴权", &s.details[11]),
        ];
        ui.columns(2, |cols| {
            for (i, item) in details.iter().enumerate().take(6) {
                if i > 0 {
                    cols[0].add_space(t::S3);
                }
                t::kv_row(&mut cols[0], item.0, item.1, t::text_dim());
            }
            for (i, item) in details.iter().enumerate().skip(6) {
                if i > 6 {
                    cols[1].add_space(t::S3);
                }
                t::kv_row(&mut cols[1], item.0, item.1, t::text_dim());
            }
        });
    }

    /// 快速入口：三张等宽卡（模型与服务 / 开始对话 / 偏好设置）。
    fn dashboard_quick_actions(&mut self, ui: &mut egui::Ui) {
        ui.add_space(t::S5);
        t::section_title(ui, "快速入口", None);
        ui.add_space(t::S3);

        let q_avail = ui.available_width();
        let q_gap = t::S3;
        let q_w = ((q_avail - q_gap * 2.0) / 3.0).floor().max(160.0);
        let actions: [(&str, &str, Tab); 3] = [
            ("模型与服务", "启动 / 切换模型", Tab::Models),
            ("开始对话", "与已加载模型交流", Tab::Chat),
            ("偏好设置", "指定主程序与目录", Tab::Settings),
        ];
        let mut target: Option<Tab> = None;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = q_gap;
            for (title, subtitle, tab) in actions {
                if Self::quick_action(ui, title, subtitle, q_w) {
                    target = Some(tab);
                }
            }
        });
        if let Some(tb) = target {
            self.core.tab = tb;
        }
        ui.add_space(t::S2);
    }
}
