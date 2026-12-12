//! 应用外壳：左侧导航栏 + 主区域分发 + 服务日志页（S3-9 从 `app.rs` 迁入）。
//!
//! 这三个函数是「外壳层」：它们决定**页面容器的嵌套顺序**（SidePanel → CentralPanel
//! → ScrollArea → content()），因此必须集中在一处，任何顺序变化都会改变布局。
//! 约束：与其它 `ui/*.rs` 一样，本文件不含 `std::thread::spawn` / `Command::new` /
//! `Config::save` 等副作用，所有动作都委托给 `app.rs` 的 `do_*` / `refresh` 等方法。

use eframe::egui::{self, Color32, Margin, Stroke, Vec2};

use crate::app::StationApp;
use crate::backend::ServiceManager;
use crate::state::Tab;
use crate::theme as t;

impl StationApp {
    /// 左侧导航栏（品牌区 + 7 个菜单项 + 底部状态/刷新）。
    pub(crate) fn ui_nav_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("nav")
            .exact_width(t::NAV_W)
            .resizable(false)
            .frame(egui::Frame {
                fill: t::sidebar(),
                inner_margin: Margin {
                    left: 16.0,
                    right: 16.0,
                    top: 20.0,
                    bottom: 16.0,
                },
                stroke: Stroke::new(0.0_f32, Color32::TRANSPARENT),
                ..Default::default()
            })
            .show(ctx, |ui| {
                self.nav_brand(ui);

                ui.add_space(t::S7);
                ui.label(egui::RichText::new("导航").size(10.0).strong().color(t::text_mute()));
                ui.add_space(t::S2);

                self.nav_tabs(ui);
                self.nav_footer(ui);
            });
    }

    /// 品牌区（尺寸收敛，避免抢视觉重心）。
    fn nav_brand(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            match &self.brand_icon {
                // v1.7.18：显示羊驼图标（与 exe / 窗口图标同源），圆角底自带。
                Some(tex) => {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
                    ui.painter().image(
                        tex.id(),
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }
                // 回退：手绘圆角方形「L」（测试路径 / 纹理加载失败）。
                None => {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, t::radius_ctrl(), t::accent_btn());
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "L",
                        egui::FontId::new(16.0, egui::FontFamily::Proportional),
                        Color32::WHITE,
                    );
                }
            }
            ui.add_space(10.0);
            ui.vertical(|ui| {
                ui.label(egui::RichText::new("llama-station").size(13.5).strong().color(t::text()));
                ui.label(egui::RichText::new("Control Center").size(10.0).color(t::text_mute()));
            });
        });
    }

    /// 7 个菜单项；切到「总览 / 模型与服务」时顺带刷新（与拆前一致）。
    fn nav_tabs(&mut self, ui: &mut egui::Ui) {
        let tabs: [(Tab, &str); 7] = [
            (Tab::Dashboard, "总览"),
            (Tab::Models, "模型与服务"),
            (Tab::HfDownload, "模型下载"),
            (Tab::Chat, "对话"),
            (Tab::ApiService, "对外服务"),
            (Tab::Settings, "设置"),
            (Tab::ServiceLog, "服务日志"),
        ];
        for (tab, label) in tabs {
            if t::nav_button(ui, label, self.core.tab == tab) {
                self.core.tab = tab;
                if tab == Tab::Dashboard || tab == Tab::Models {
                    self.refresh();
                }
            }
            ui.add_space(2.0);
        }
    }

    /// 底部状态：分隔线 + 状态行 + 刷新时间 + 全宽按钮（钉底，不用卡片）。
    fn nav_footer(&mut self, ui: &mut egui::Ui) {
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            let on = self.core.status.online;
            let c = if on { t::success() } else { t::danger() };
            let w = ui.available_width();
            if ui
                .add_sized(
                    [w, 30.0],
                    egui::Button::new(
                        egui::RichText::new("刷新状态").size(12.0).color(t::text_dim()),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(t::stroke())
                    .rounding(t::radius_ctrl()),
                )
                .clicked()
            {
                self.refresh();
            }
            ui.add_space(t::S2);
            ui.label(
                egui::RichText::new(format!("刷新于 {}", self.core.last_refresh))
                    .size(10.5)
                    .color(t::text_mute()),
            );
            ui.add_space(t::S1);
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.0, c);
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(if on { "服务在线" } else { "服务离线" })
                        .size(12.0)
                        .strong()
                        .color(c),
                );
            });
            // 在线但端口有多个服务 / props 不可读时，必须显式告知，避免误信旧模型信息。
            if on && !self.core.status.error.is_empty() {
                ui.add_space(t::S1);
                ui.label(
                    egui::RichText::new(&self.core.status.error)
                        .size(10.5)
                        .color(t::warn()),
                );
            }
            ui.add_space(t::S3);
            t::divider(ui);
        });
    }

    /// 主区域：对话页独占铺满，其余页面套 ScrollArea + content() 约束后分发。
    pub(crate) fn ui_main_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame {
                fill: t::bg(),
                inner_margin: Margin {
                    left: 28.0,
                    right: 28.0,
                    top: 24.0,
                    bottom: 0.0,
                },
                stroke: Stroke::new(0.0_f32, Color32::TRANSPARENT),
                ..Default::default()
            })
            .show(ctx, |ui| {
                if self.core.tab == Tab::Chat {
                    // 对话页自带「消息区滚动 + 输入框吸底」，不能再套外层 ScrollArea：
                    // 双层滚动会让消息区高度按内容不断收缩，输入框被推到可视区之外。
                    // 关键：直接在主面板 ui 上渲染，不复用 t::content 的 horizontal 包裹
                    // （它会把 `available_height` 归零），也不再套 horizontal+allocate
                    // （嵌套 ui 里 TopBottomPanel::show_inside 的底部条带预留会失效，
                    //   导致输入框被排到可视区之外）。对话页宽度 1096 < CONTENT_MAX，
                    //   无需居中，直接铺满主面板即可让底部面板正确锚定输入框。
                    ui.set_width(ui.available_width());
                    self.ui_chat(ui);
                    return;
                }
                // auto_shrink([false, false]) 是关键：否则 ScrollArea 会把内容宽度
                // 收缩到「最窄内容」的宽度，导致卡片只占窗口左侧一小块、输入框被挤扁。
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        // 所有页面统一受 content() 约束（超宽屏居中，避免内容被拉散）
                        t::content(ui, |ui| match self.core.tab {
                            Tab::Dashboard => self.ui_dashboard(ui),
                            Tab::Models => self.ui_models(ui),
                            Tab::HfDownload => self.ui_hf_download(ui),
                            Tab::ApiService => self.ui_api_service(ui),
                            Tab::Settings => self.ui_settings(ui),
                            Tab::ServiceLog => self.ui_service_log(ui),
                            Tab::Chat => {}
                        });
                        ui.add_space(t::S6);
                    });
            });
    }

    /// v1.5.0：服务日志独立页（左侧菜单「设置」下方）。
    ///
    /// 显示 llama-server 的 `server.log`：历史窗口 20000 字符、行距紧凑、
    /// 可「跟随最新」自动滚到最新日志；关闭后可上滚查看历史。
    pub(crate) fn ui_service_log(&mut self, ui: &mut egui::Ui) {
        Self::page_header(ui, "服务日志", "llama-server 运行日志（server.log）", None);
        ui.add_space(t::S3);

        let log = ServiceManager::log_tail();
        let log_lines: Vec<String> = log.lines().map(|s| s.to_string()).collect();

        // 卡片正文撑满可视高度（扣除 header + 卡片 chrome），日志区随窗口自适应放大。
        let avail_h = ui.available_height();
        let card_h = (avail_h - 190.0).max(320.0);

        let mut do_toggle_follow = false;
        t::card_titled(
            ui,
            "服务日志",
            Some(&format!("{} 行", log_lines.len())),
            |ui| {
                let follow_label = if self.core.log_follow { "跟随最新 √" } else { "跟随最新" };
                if t::tool_button(ui, follow_label) {
                    do_toggle_follow = true;
                }
                if t::tool_button(ui, "复制全部") {
                    ui.ctx().copy_text(log.clone());
                }
            },
            |ui| t::log_view(ui, &log_lines, card_h, "暂无日志", self.core.log_follow),
        );
        if do_toggle_follow {
            self.core.log_follow = !self.core.log_follow;
        }
    }
}
