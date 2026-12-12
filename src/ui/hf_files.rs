//! HF 文件行渲染（S3-4 从 `app.rs` 迁出，独立成模块以保证单文件 ≤600 行）。
//!
//! `hf_file_row` 供主模型列表与 mmproj（视觉投影器）分区复用；`hf_is_hidden`
//! 是「仅显示 llama.cpp 可用模型」的过滤判据。两者都只读状态、不做 IO。

use crate::app::StationApp;
use crate::hf;
use crate::theme as t;
use eframe::egui::{self, Color32};

impl StationApp {

    /// 该模型是否被「仅显示含所选格式文件」过滤隐藏（预检判定为无匹配即隐藏）。
    pub(crate) fn hf_is_hidden(&self, id: &str) -> bool {
        self.hf.filter_no_match && self.hf.prechecked.get(id) == Some(&false)
    }

    /// 单行文件：路径 + 大小 + 「下载」按钮/「已下载」标签（+ 量化说明）。
    ///
    /// v1.7.8：已下载显示绿色标签（不可点击）；v1.7.10：附量化说明；
    /// v1.7.12：抽出为方法，供主模型列表与 mmproj 分区复用。
    pub(crate) fn hf_file_row(
        &self,
        ui: &mut egui::Ui,
        repo: &str,
        f: &hf::HfFile,
    ) -> Option<(String, String)> {
        let downloaded = hf::is_downloaded(&self.config.models_dir, repo, &f.path, f.size);
        // mmproj 是视觉投影器而非量化权重，不显示量化说明（避免误导）。
        let quant_comment = if hf::is_mmproj_file(&f.path) {
            None
        } else {
            hf::quant_comment(&f.path)
        };
        let mut click: Option<(String, String)> = None;
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&f.path)
                        .size(11.5)
                        .monospace()
                        .color(t::text_dim()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(hf::fmt_size(f.size))
                            .size(11.5)
                            .color(t::text_mute()),
                    );
                    if downloaded {
                        // 绿色填充标签，与「下载」按钮同尺寸，不响应点击。
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(64.0, 24.0), egui::Sense::hover());
                        let painter = ui.painter();
                        painter.rect_filled(rect, t::radius_ctrl(), t::success());
                        painter.text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            "√ 已下载",
                            egui::FontId::proportional(11.5),
                            Color32::WHITE,
                        );
                    } else if ui
                        .add_sized(
                            [64.0, 24.0],
                            egui::Button::new(
                                egui::RichText::new("下载").size(11.5).color(Color32::WHITE),
                            )
                            .fill(t::accent_btn())
                            .rounding(t::radius_ctrl()),
                        )
                        .clicked()
                    {
                        click = Some((repo.to_string(), f.path.clone()));
                    }
                });
            });
            if let Some(c) = quant_comment {
                ui.label(egui::RichText::new(c).size(10.5).color(t::text_mute()));
            }
        });
        click
    }
}
