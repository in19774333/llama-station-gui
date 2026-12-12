//! 通用布局组件（S3-1 从 `app.rs` 迁入）。
//!
//! 这些件在多个页面复用，且都**不持有状态、不做 IO**，因此可以安全地先搬出。
//! 它们保持 `impl StationApp` 形式（都是无 `self` 的关联函数），调用点
//! `Self::page_header(...)` / `Self::perf_row(...)` 一行都不用改。

use crate::app::StationApp;
use crate::theme as t;
use eframe::egui::{self, Color32, Vec2};

impl StationApp {
    pub(crate) fn page_header(
        ui: &mut egui::Ui,
        title: &str,
        subtitle: &str,
        badge: Option<(&str, Color32)>,
    ) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(egui::RichText::new(title).size(23.0).strong().color(t::text()));
                ui.add_space(1.0);
                ui.label(egui::RichText::new(subtitle).size(12.0).color(t::text_mute()));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some((label, color)) = badge {
                    t::badge(ui, label, color);
                }
            });
        });
        ui.add_space(t::S5);
    }

    /// 在显式矩形 + 显式布局上渲染子 Ui 并推进父游标。
    /// egui 0.28 的 allocate_ui_at_rect 会继承父布局（horizontal_top 内为「水平」），
    /// 导致卡片正文被横排；用 child_ui 显式传 top_down 布局，再手动推进游标。
    pub(crate) fn ui_at_rect<R>(
        ui: &mut egui::Ui,
        rect: egui::Rect,
        layout: egui::Layout,
        add: impl FnOnce(&mut egui::Ui) -> R,
    ) -> R {
        let mut child = ui.child_ui(rect, layout, None);
        let ret = add(&mut child);
        let final_rect = child.min_rect();
        ui.advance_cursor_after_rect(final_rect);
        ret
    }

    /// 渲染右卡「系统性能」，正文可设最小高度（用于与左卡等高拉伸）。
    /// body 为 Fn（可重复渲染，供 no-GPU/未采样分支二次拉伸）；min_body>0 时正文至少该高度。
    pub(crate) fn draw_right_card(
        ui: &mut egui::Ui,
        rect: egui::Rect,
        w: f32,
        refresh_str: &str,
        min_body: f32,
        body: &impl Fn(&mut egui::Ui),
    ) -> f32 {
        Self::ui_at_rect(ui, rect, egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_width(w);
            t::card_titled(ui, "系统性能", Some(refresh_str), |_ui| {}, |ui| {
                if min_body > 0.0 {
                    ui.set_min_height(min_body);
                }
                body(ui);
            });
            ui.min_rect().height()
        })
    }

    /// 性能指标行：标签 + 数值（右对齐）+ 细进度条 + 说明。
    /// 行式表达取代旧版 2×2「卡中卡」，消除双重边框，四项天然对齐。
    pub(crate) fn perf_row(
        ui: &mut egui::Ui,
        label: &str,
        value: &str,
        color: Color32,
        detail: &str,
        bar: Option<f32>,
    ) {
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(88.0, 20.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.label(egui::RichText::new(label).size(12.0).color(t::text_dim()));
                },
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(value)
                        .size(13.5)
                        .strong()
                        .color(color),
                );
            });
        });
        ui.add_space(6.0);
        if let Some(p) = bar {
            t::stat_bar(ui, p, color);
            ui.add_space(5.0);
        }
        ui.add(
            egui::Label::new(egui::RichText::new(detail).size(10.5).color(t::text_mute()))
                .truncate(),
        );
        ui.add_space(t::S4);
    }

    pub(crate) fn quick_action(ui: &mut egui::Ui, title: &str, subtitle: &str, width: f32) -> bool {
        let resp = ui.add_sized(
            [width, 72.0],
            egui::Button::new("")
                .fill(t::surface())
                .stroke(t::stroke())
                .rounding(t::radius_card()),
        );
        let rect = resp.rect;
        if resp.hovered() {
            ui.painter().rect_filled(rect, t::radius_card(), t::surface_hi());
        }
        ui.painter().text(
            egui::pos2(rect.left() + 18.0, rect.center().y - 11.0),
            egui::Align2::LEFT_CENTER,
            title,
            egui::FontId::new(13.5, egui::FontFamily::Proportional),
            t::text(),
        );
        ui.painter().text(
            egui::pos2(rect.left() + 18.0, rect.center().y + 11.0),
            egui::Align2::LEFT_CENTER,
            subtitle,
            egui::FontId::new(11.0, egui::FontFamily::Proportional),
            t::text_mute(),
        );
        ui.painter().text(
            egui::pos2(rect.right() - 18.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            ">",
            egui::FontId::new(14.0, egui::FontFamily::Monospace),
            t::text_mute(),
        );
        resp.clicked()
    }

    /// 单步头部：数字圆圈 + 标题 + 说明。
    pub(crate) fn step_header(ui: &mut egui::Ui, idx: usize, title: &str, subtitle: &str, done: bool) {
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(22.0), egui::Sense::hover());
            let fill = if done { t::success() } else { t::surface_hi() };
            ui.painter().circle_filled(rect.center(), 11.0, fill);
            let mark = if done { "√".to_string() } else { idx.to_string() };
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                &mark,
                egui::FontId::new(11.0, egui::FontFamily::Proportional),
                if done { Color32::WHITE } else { t::text() },
            );
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.label(egui::RichText::new(title).size(13.5).strong().color(t::text()));
                ui.label(egui::RichText::new(subtitle).size(11.5).color(t::text_mute()));
            });
        });
    }
}

#[cfg(test)]
mod tests {
    //! S3 QA：`ui_at_rect` 是本次搬迁中「最容易被搬对位置、搬错语义」的一件——
    //! 它的两个不变量（父游标必须推进、子 Ui 布局不能被父布局继承）都是
    //! **纯几何性质**，编译器与既有快照测试都看不见。以下两条用例直接以
    //! 无头 `egui::Context` 渲染并断言几何结果，作为 counter-example 护栏。

    use super::*;

    /// 反例一：删掉 `ui.advance_cursor_after_rect(final_rect)` 后，父游标将
    /// 停在原处，后续控件会与卡片重叠——本用例即会失败。
    #[test]
    fn qa_s3_ui_at_rect_advances_parent_cursor() {
        let ctx = egui::Context::default();
        let mut cursor_before = 0.0_f32;
        let mut cursor_after = 0.0_f32;
        let mut inner_max_y = f32::NEG_INFINITY;

        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let start = ui.cursor().min;
                cursor_before = start.y;
                let rect = egui::Rect::from_min_size(start, egui::Vec2::new(220.0, 90.0));
                let inner = StationApp::ui_at_rect(
                    ui,
                    rect,
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_width(220.0);
                        ui.label("内容");
                        ui.label("第二行");
                        ui.min_rect()
                    },
                );
                inner_max_y = inner.max.y;
                cursor_after = ui.cursor().min.y;
                // 游标之后还要能正常放置控件（不发生重叠）。
                ui.label("后续控件");
            });
        });

        assert!(
            cursor_after > cursor_before,
            "父游标必须推进：before={cursor_before}, after={cursor_after}"
        );
        assert!(
            cursor_after + 0.5 >= inner_max_y,
            "父游标必须越过分块内容底部：cursor={cursor_after}, inner_max_y={inner_max_y}"
        );
    }

    /// 反例二：把 `child_ui(rect, layout, ..)` 换成会继承父布局的
    /// `allocate_ui_at_rect` 后，`horizontal_top` 里的卡片正文会被横排
    /// （两行标签同一 y）——本用例即会失败。
    #[test]
    fn qa_s3_ui_at_rect_child_is_top_down_not_inherited() {
        let ctx = egui::Context::default();
        let mut a = egui::Rect::NOTHING;
        let mut b = egui::Rect::NOTHING;

        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.horizontal_top(|ui| {
                    let rect =
                        egui::Rect::from_min_size(ui.cursor().min, egui::Vec2::new(300.0, 120.0));
                    StationApp::ui_at_rect(
                        ui,
                        rect,
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            a = ui.label("甲").rect;
                            b = ui.label("乙").rect;
                        },
                    );
                });
            });
        });

        assert!(
            b.center().y > a.center().y + 4.0,
            "子 Ui 必须竖直堆叠：a.y={}, b.y={}（被父层 horizontal 继承会相等）",
            a.center().y,
            b.center().y
        );
        assert!(
            (b.left() - a.left()).abs() < 1.0,
            "top_down(Align::Min) 下两行应左对齐：a.x={}, b.x={}",
            a.left(),
            b.left()
        );
    }
}
