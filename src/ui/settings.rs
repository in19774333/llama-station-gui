//! 「设置」页渲染（S3-6 从 `app.rs` 迁入并拆小）。
//!
//! 页序保持不变：基础配置卡 → 多模态卡 → GPU 加速区 → 当前生效配置（折叠）→ 使用提示。
//! 多模态徽章的三态判定在 `card_titled` **外**预算——否则头部闭包与正文闭包会同时借用
//! `self`（拆前注释已说明），这一点在拆分后仍然保留。

use crate::app::{format_refresh_hint, StationApp};
use crate::gpu_guide::BackendKind;
use crate::state::{SaveRequest, SaveSlot};
use crate::theme::{self as t};
use eframe::egui::{self, Color32, Vec2};

impl StationApp {
    pub(crate) fn ui_settings(&mut self, ui: &mut egui::Ui) {
        Self::page_header(
            ui,
            "设置",
            "指定 llama.cpp 主程序、模型目录与运行参数",
            None,
        );

        self.settings_basic_card(ui);

        // ---------- 多模态（图片识别，v1.7.11）----------
        ui.add_space(t::S5);
        self.settings_multimodal_card(ui);

        // ---------- GPU 加速 ----------
        ui.add_space(t::S5);
        t::section_title(ui, "GPU 加速", Some("一键启用 CUDA，无需手动改配置"));
        ui.add_space(t::S3);
        self.ui_guide(ui);

        // ---------- 当前配置（折叠）----------
        ui.add_space(t::S4);
        self.settings_config_summary(ui);

        // ---------- 使用提示 ----------
        ui.add_space(t::S4);
        self.settings_tips(ui);
        ui.add_space(t::S2);
    }

    /// 基础配置卡：主程序 / 模型目录 / 端口 / 上下文 / GPU 层数 + 保存按钮。
    fn settings_basic_card(&mut self, ui: &mut egui::Ui) {
        t::card_titled(
            ui,
            "基础配置",
            Some("保存后重启服务生效"),
            |_ui| {},
            |ui| {
                t::setting_row(ui, "主程序", Some("通常是 llama.cpp 的 build\\bin\\llama-server.exe"), |ui| {
                    let mut picked: Option<String> = None;
                    let cur = self.edit.exe.clone();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if t::tool_button(ui, "浏览…") {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("可执行文件", &["exe"])
                                .set_directory(&cur)
                                .pick_file()
                            {
                                picked = Some(p.to_string_lossy().to_string());
                            }
                        }
                        // 输入框吃掉按钮左侧的全部剩余宽度，右侧按钮严格贴边。
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            let w = ui.available_width();
                            t::text_input(ui, &mut self.edit.exe, w, "选择 llama-server.exe");
                        });
                    });
                    if let Some(p) = picked {
                        self.edit.exe = p;
                    }
                });
                ui.add_space(t::S3);
                t::setting_row(ui, "模型目录", Some("放入 .gguf 文件即可，词表文件会自动过滤"), |ui| {
                    let mut picked: Option<String> = None;
                    let cur = self.edit.models.clone();
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if t::tool_button(ui, "浏览…") {
                            if let Some(p) =
                                rfd::FileDialog::new().set_directory(&cur).pick_folder()
                            {
                                picked = Some(p.to_string_lossy().to_string());
                            }
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            let w = ui.available_width();
                            t::text_input(ui, &mut self.edit.models, w, "选择模型目录");
                        });
                    });
                    if let Some(p) = picked {
                        self.edit.models = p;
                    }
                });

                ui.add_space(t::S3);
                t::divider(ui);
                ui.add_space(t::S3);

                t::setting_row(ui, "服务端口", Some("agent 与浏览器都通过该端口访问"), |ui| {
                    t::text_input(ui, &mut self.edit.port, 120.0, "8080");
                });
                ui.add_space(t::S2);
                t::setting_row(ui, "上下文长度", Some("agent 场景建议 ≥ 65536（见「模型与服务」页可行性表）"), |ui| {
                    t::text_input(ui, &mut self.edit.ctx, 120.0, "8192");
                    ui.add_space(t::S2);
                    ui.label(egui::RichText::new("tokens").size(11.5).color(t::text_mute()));
                });
                ui.add_space(t::S2);
                t::setting_row(ui, "GPU 卸载层数", Some("-1 = 全部卸载到 GPU；CPU 后端下该参数不生效"), |ui| {
                    t::text_input(ui, &mut self.edit.gl, 120.0, "-1");
                });

                ui.add_space(t::S4);
                t::divider(ui);
                ui.add_space(t::S3);

                self.settings_save_row(ui);
            },
        );
    }

    /// 「保存设置」按钮 + 保存结果提示。
    fn settings_save_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if t::primary_button(ui, "保存设置", 128.0) {
                self.save_settings();
            }
            if !self.edit.save_msg.is_empty() {
                ui.add_space(t::S3);
                let ok = self.edit.save_msg.starts_with("√");
                ui.label(
                    egui::RichText::new(&self.edit.save_msg)
                        .size(12.5)
                        .color(if ok { t::success() } else { t::danger() }),
                );
            }
        });
    }

    /// 多模态卡徽章三态（"图片识别已启用" / "未使用视觉投影器" / "待保存" / "纯文本模型"）。
    ///
    /// v1.7.13：编辑框已填但尚未保存时显示「待保存」，避免误导用户以为已生效
    /// （此前仅读编辑框，未保存也显示「已启用」）。
    /// v1.7.16：取消「使用视觉投影器」时徽章显示「未使用视觉投影器（纯文本模式）」。
    fn settings_mmproj_state(&self) -> (bool, &'static str, Color32) {
        let mmproj_edit = self.edit.mmproj.trim().to_string();
        let mmproj_saved = self.config.mmproj.trim().to_string();
        if !mmproj_edit.is_empty() {
            if mmproj_edit == mmproj_saved {
                if self.config.use_mmproj {
                    (true, "图片识别已启用", t::success())
                } else {
                    (false, "未使用视觉投影器（纯文本模式）", t::accent())
                }
            } else {
                (false, "待保存（点下方「保存设置」生效）", t::accent())
            }
        } else {
            (false, "纯文本模型", t::text_mute())
        }
    }

    /// 多模态卡：视觉投影器路径 + 「使用视觉投影器」开关（开关变化立即落盘）。
    fn settings_multimodal_card(&mut self, ui: &mut egui::Ui) {
        // 头部徽章状态在 card_titled 外预算（避免头部/正文两个闭包同时借用 self）。
        let mmproj_state = self.settings_mmproj_state();
        t::card_titled(
            ui,
            "多模态（图片识别）",
            Some("保存后重启服务生效"),
            |ui| {
                t::badge(ui, mmproj_state.1, mmproj_state.2);
            },
            |ui| {
                self.settings_mmproj_row(ui);
                ui.add_space(t::S2);
                self.settings_use_mmproj_row(ui);
            },
        );
    }

    /// 「视觉投影器」路径行（浏览按钮 + 输入框）。
    fn settings_mmproj_row(&mut self, ui: &mut egui::Ui) {
        t::setting_row(
            ui,
            "视觉投影器",
            Some("多模态模型的辅助 GGUF（如 mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf）。留空 = 纯文本模型，不支持图片"),
            |ui| {
                let mut picked: Option<String> = None;
                let cur = self.edit.mmproj.clone();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if t::tool_button(ui, "浏览…") {
                        let start_dir = if cur.is_empty() {
                            std::path::PathBuf::from(&self.config.models_dir)
                        } else if let Some(p) = std::path::Path::new(&cur).parent() {
                            p.to_path_buf()
                        } else {
                            std::path::PathBuf::from(&self.config.models_dir)
                        };
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("GGUF 投影器", &["gguf"])
                            .set_directory(if start_dir.exists() {
                                &start_dir
                            } else {
                                std::path::Path::new(".")
                            })
                            .pick_file()
                        {
                            picked = Some(p.to_string_lossy().to_string());
                        }
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let w = ui.available_width();
                        t::text_input(ui, &mut self.edit.mmproj, w, "留空 = 纯文本模型，不支持图片");
                    });
                });
                if let Some(p) = picked {
                    self.edit.mmproj = p;
                }
            },
        );
    }

    /// 「使用视觉投影器」开关。
    ///
    /// v1.7.16：显式开关——勾选 = 按模型自动配套（配套的多模态模型自动附加 --mmproj）；
    /// 取消 = 强制纯文本（任何模型都不附加 --mmproj），并在「模型与服务」页提示。
    fn settings_use_mmproj_row(&mut self, ui: &mut egui::Ui) {
        let mut use_mmproj_changed = false;
        t::setting_row(
            ui,
            "使用视觉投影器",
            Some("勾选：按模型自动配套，配套的多模态模型（如 Qwen3-VL-4B）自动启用识图；取消：任何模型都按纯文本模式启动，不附加视觉投影器"),
            |ui| {
                if ui.checkbox(&mut self.config.use_mmproj, "").changed() {
                    use_mmproj_changed = true;
                }
            },
        );
        if use_mmproj_changed {
            // R2-P2-08：该 checkbox 直接改 config（不走 edit_* 延迟保存），
            // 必须立即落盘并给出可见反馈，否则重启后悄悄回退。
            //
            // S6-2：成功文案里的「启用/关闭」取的是**点击当刻**的值，与原先一致
            // （原实现也在同一帧读 `self.config.use_mmproj`）；落盘交 `tick`。
            let state_text = if self.config.use_mmproj { "启用" } else { "关闭" };
            self.request_save(SaveRequest {
                slot: SaveSlot::EditSave,
                ok: Some(format!(
                    "√ 视觉投影器开关已保存（{}），重启服务后生效",
                    state_text
                )),
                err_prefix: "× 视觉投影器开关已改但保存失败：".into(),
                err_suffix: "（重启后将回退）".into(),
            });
        }
    }

    /// 当前生效配置（只读折叠表）。
    fn settings_config_summary(&mut self, ui: &mut egui::Ui) {
        let rows: [(&str, String); 10] = [
            ("主程序", self.config.server_exe.clone()),
            ("模型目录", self.config.models_dir.clone()),
            ("服务端口", self.config.port.to_string()),
            ("上下文长度", self.config.n_ctx.to_string()),
            ("GPU 卸载层数", self.ngl_display()),
            ("当前后端", format!("{} 版", self.guide.detected_backend.label())),
            (
                "自动显存守卫",
                if self.config.auto_vram_guard { "开启".into() } else { "关闭".into() },
            ),
            ("显存保护阈值", format!("{} MB", self.config.vram_reserve_mb)),
            ("性能刷新间隔", format_refresh_hint(self.core.sys_sampler.refresh_ms())),
            ("API 鉴权", if self.config.api_enabled { "已启用".into() } else { "未启用".into() }),
        ];
        egui::CollapsingHeader::new(
            egui::RichText::new("当前生效配置（只读）")
                .size(13.0)
                .strong()
                .color(t::text_dim()),
        )
        .id_source("cfg_summary")
        .show(ui, |ui| {
            ui.add_space(t::S2);
            t::card(ui, |ui| {
                for (k, v) in rows.iter() {
                    t::kv_row(ui, k, v, t::text_dim());
                    ui.add_space(t::S1);
                }
            });
        });
    }

    /// 使用提示卡（末条随后端状态变化）。
    fn settings_tips(&self, ui: &mut egui::Ui) {
        let backend_tip = if self.guide.detected_backend == BackendKind::Cuda {
            "CUDA 后端已启用，GPU 层数设置已生效"
        } else {
            "CUDA 组件尚未就绪：请用上方「GPU 加速」一键启用"
        };
        t::card_titled(
            ui,
            "使用提示",
            None,
            |_ui| {},
            |ui| {
                for line in [
                    "主程序通常是 llama.cpp 的 build\\bin\\llama-server.exe",
                    "模型目录里放 .gguf 文件，词表文件会自动过滤",
                    "配置文件保存在 exe 同目录的 config.json",
                    backend_tip,
                ] {
                    ui.horizontal_top(|ui| {
                        let (r, _) =
                            ui.allocate_exact_size(Vec2::new(4.0, 4.0), egui::Sense::hover());
                        ui.painter().circle_filled(r.center(), 2.0, t::accent());
                        ui.add_space(t::S2);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(line).size(12.5).color(t::text_dim()),
                            )
                            .wrap(),
                        );
                    });
                    ui.add_space(t::S2);
                }
            },
        );
    }
}
