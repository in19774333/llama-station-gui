//! 「模型与服务」页渲染（S3-3 从 `app.rs` 迁入并拆小）。
//!
//! 切块原则：**只切块，不改语义**。所有 `t::setting_row` 的标签/提示/顺序、控件尺寸、
//! `params_changed |= ...` 的短路性质、以及"动作在闭包外执行（避免借用冲突）"的结构
//! 都与拆前逐句一致。

use crate::app::StationApp;
use crate::backend as bk;
use crate::gpu_guide::BackendKind;
use crate::state::{Busy, SaveRequest, SaveSlot, WorkerResult};
use crate::theme::{self as t, NoticeKind};
use eframe::egui::{self, Color32, Stroke};

/// 模型页在渲染闭包内累积、闭包外统一执行的动作（拆前是 4 个裸 `bool` 局部量）。
#[derive(Default)]
pub(crate) struct ModelsActions {
    do_refresh: bool,
    do_start: bool,
    do_stop: bool,
    params_changed: bool,
}

impl StationApp {
    pub(crate) fn ui_models(&mut self, ui: &mut egui::Ui) {
        Self::page_header(ui, "模型与服务", "管理本地模型库，控制推理服务", None);

        self.models_op_notice(ui);

        let avail = ui.available_width();
        let gap = t::S4;
        let right_w = 320.0_f32.min((avail * 0.36).max(288.0));
        let left_w = (avail - right_w - gap).max(320.0);

        let mut act = ModelsActions::default();
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;

            // ---------- 左：模型库 ----------
            ui.vertical(|ui| {
                ui.set_width(left_w);
                self.model_list_section(ui, &mut act.do_refresh);
            });

            ui.add_space(gap);

            // ---------- 右：运行控制 ----------
            ui.vertical(|ui| {
                ui.set_width(right_w);
                self.launch_control_section(ui, &mut act);
            });
        });

        // 动作在闭包外执行（避免借用冲突）
        self.apply_models_actions(act);

        // ---- 上下文可行性 ----
        self.ui_ctx_feasibility(ui);
        ui.add_space(t::S2);
    }

    /// 顶部操作提示（√ 成功 / 其余信息级）。
    fn models_op_notice(&mut self, ui: &mut egui::Ui) {
        if !self.core.op_msg.is_empty() {
            let kind = if self.core.op_msg.starts_with("√") {
                NoticeKind::Success
            } else {
                NoticeKind::Info
            };
            t::notice(ui, &self.core.op_msg, kind);
            ui.add_space(t::S3);
        }
    }

    /// 左卡「模型库」：刷新按钮 + 可滚动模型行（选中高亮 + 名称/大小）。
    fn model_list_section(&mut self, ui: &mut egui::Ui, do_refresh: &mut bool) {
        t::card_titled(
            ui,
            "模型库",
            Some(&format!("{} 个", self.core.models.len())),
            |ui| {
                if t::tool_button(ui, "刷新") {
                    *do_refresh = true;
                }
            },
            |ui| {
                if self.core.models.is_empty() {
                    Self::model_list_empty(ui, &self.config.models_dir);
                    return;
                }
                ui.set_min_height(196.0);
                egui::ScrollArea::vertical()
                    .id_source("model_list")
                    .max_height(300.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for m in &self.core.models {
                            let sel = self.core.selected.as_deref() == Some(m.path.as_str());
                            let row_w = ui.available_width();
                            let resp = ui.add_sized(
                                [row_w, 40.0],
                                egui::Button::new("")
                                    .fill(if sel {
                                        t::accent_tint()
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(t::stroke_none())
                                    .rounding(t::radius_ctrl()),
                            );
                            let r = resp.rect;
                            if resp.hovered() && !sel {
                                ui.painter().rect_filled(
                                    r,
                                    t::radius_ctrl(),
                                    t::surface_hi(),
                                );
                            }
                            let dot = if sel { t::accent() } else { t::text_mute() };
                            ui.painter().circle_filled(
                                egui::pos2(r.left() + 14.0, r.center().y),
                                3.5,
                                dot,
                            );
                            let text_w = (r.width() - 28.0 - 88.0).max(60.0);
                            let max_chars = ((text_w / 7.6) as usize).max(8);
                            let (name, size_text) = crate::format::format_model_meta_line(
                                &m.name,
                                max_chars,
                                m.size_mb,
                            );
                            ui.painter().text(
                                egui::pos2(r.left() + 28.0, r.center().y),
                                egui::Align2::LEFT_CENTER,
                                &name,
                                egui::FontId::new(13.0, egui::FontFamily::Proportional),
                                if sel { t::text() } else { t::text_dim() },
                            );
                            ui.painter().text(
                                egui::pos2(r.right() - 8.0, r.center().y),
                                egui::Align2::RIGHT_CENTER,
                                &size_text,
                                egui::FontId::new(11.5, egui::FontFamily::Proportional),
                                t::text_mute(),
                            );
                            if resp.clicked() {
                                self.core.selected = Some(m.path.clone());
                            }
                            ui.add_space(2.0);
                        }
                    });
            },
        );
    }

    /// 模型库空态：提示 .gguf 目录位置。
    fn model_list_empty(ui: &mut egui::Ui, models_dir: &str) {
        ui.add_space(t::S5);
        ui.vertical_centered(|ui| {
            ui.label(
                egui::RichText::new("未发现 .gguf 模型")
                    .size(13.5)
                    .strong()
                    .color(t::text_dim()),
            );
            ui.add_space(t::S2);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("把模型文件放到 {}，然后点「刷新」", models_dir))
                        .size(11.5)
                        .color(t::text_mute()),
                )
                .wrap(),
            );
        });
        ui.add_space(t::S5);
    }

    /// 右卡「运行控制」：基础参数 + 高级参数折叠区 + mmproj 提示 + 启停按钮。
    fn launch_control_section(&mut self, ui: &mut egui::Ui, act: &mut ModelsActions) {
        t::card_titled(
            ui,
            "运行控制",
            None,
            |_ui| {},
            |ui| {
                self.launch_basic_rows(ui, &mut act.params_changed);
                ui.add_space(t::S3);
                self.launch_advanced_params(ui, &mut act.params_changed);
                ui.add_space(t::S4);
                t::divider(ui);
                ui.add_space(t::S4);
                self.launch_mmproj_hint(ui);
                self.launch_buttons(ui, &mut act.do_start, &mut act.do_stop);
            },
        );
    }

    /// 基础两项：上下文长度 / GPU 卸载层数 + 后端提示。
    fn launch_basic_rows(&mut self, ui: &mut egui::Ui, params_changed: &mut bool) {
        *params_changed |= t::setting_row(ui, "上下文长度", None, |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.n_ctx)
                    .speed(256)
                    .range(512..=262144),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("tokens").size(11.5).color(t::text_mute()));
            r.changed()
        });
        ui.add_space(t::S2);
        *params_changed |= t::setting_row(ui, "GPU 卸载层数", None, |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.n_gpu_layers).speed(1),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("-1 为全部").size(11.5).color(t::text_mute()));
            r.changed()
        });
        ui.add_space(t::S3);
        let (hint, hc) = if self.guide.detected_backend == BackendKind::Cuda {
            ("CUDA 后端已启用，GPU 层数设置生效", t::text_mute())
        } else {
            ("当前为 CPU 版，该参数暂不生效", t::warn())
        };
        ui.add(egui::Label::new(egui::RichText::new(hint).size(11.0).color(hc)).wrap());
    }

    /// ---- 高级运行参数（§13 / strata 对齐）----
    fn launch_advanced_params(&mut self, ui: &mut egui::Ui, params_changed: &mut bool) {
        ui.add_space(t::S3);
        egui::CollapsingHeader::new(
            egui::RichText::new("高级参数（strata 对齐）")
                .size(12.5)
                .color(t::text()),
        )
        .default_open(false)
        .show(ui, |ui| {
            ui.add_space(t::S2);
            self.advanced_batch_rows(ui, params_changed);
            self.advanced_cache_rows(ui, params_changed);
            self.advanced_spec_rows(ui, params_changed);
            ui.add_space(t::S2);
            ui.label(
                egui::RichText::new("0 / 空 = 交给服务器自动选择，改动后需重启服务生效")
                    .size(11.0)
                    .color(t::text_mute()),
            );
        });
    }

    /// 高级参数组 1：并发槽位 / 线程数 / 批大小 / 微批大小。
    fn advanced_batch_rows(&mut self, ui: &mut egui::Ui, params_changed: &mut bool) {
        *params_changed |= t::setting_row(ui, "并发槽位", Some("并发并行槽位数（-np，0=自动，默认1）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.parallel_slots)
                    .speed(1)
                    .range(0..=256),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=auto").size(11.5).color(t::text_mute()));
            r.changed()
        });
        *params_changed |= t::setting_row(ui, "线程数", Some("计算线程数（-t，0=不设置，默认取物理核心数）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.threads)
                    .speed(1)
                    .range(0..=512),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=auto").size(11.5).color(t::text_mute()));
            r.changed()
        });
        *params_changed |= t::setting_row(ui, "批大小", Some("逻辑批大小（-b，0=不设置）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.batch_size)
                    .speed(64)
                    .range(0..=65536),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=auto").size(11.5).color(t::text_mute()));
            r.changed()
        });
        *params_changed |= t::setting_row(ui, "微批大小", Some("物理批大小（-ub，0=不设置，默认=批大小）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.ubatch_size)
                    .speed(64)
                    .range(0..=65536),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=auto").size(11.5).color(t::text_mute()));
            r.changed()
        });
    }

    /// 高级参数组 2：Flash-Attn / KV 缓存 K、V / CPU MoE 卸载、层数。
    fn advanced_cache_rows(&mut self, ui: &mut egui::Ui, params_changed: &mut bool) {
        *params_changed |= t::setting_row(ui, "Flash-Attn", Some("Flash Attention（--flash-attn on/off/auto，空=auto）"), |ui| {
            let mut r = false;
            egui::ComboBox::from_id_source("fa")
                .selected_text(if self.config.flash_attn.is_empty() {
                    "auto".to_string()
                } else {
                    self.config.flash_attn.clone()
                })
                .width(110.0)
                .show_ui(ui, |ui| {
                    for v in ["", "on", "off", "auto"] {
                        let label = if v.is_empty() { "auto" } else { v };
                        if ui.selectable_label(self.config.flash_attn == v, label).clicked() {
                            self.config.flash_attn = v.to_string();
                            r = true;
                        }
                    }
                });
            r
        });
        *params_changed |= t::setting_row(ui, "KV 缓存 K", Some("KV 缓存键类型（-ctk，空=f16）"), |ui| {
            let mut r = false;
            egui::ComboBox::from_id_source("ctk")
                .selected_text(if self.config.cache_type_k.is_empty() {
                    "f16".to_string()
                } else {
                    self.config.cache_type_k.clone()
                })
                .width(110.0)
                .show_ui(ui, |ui| {
                    for v in ["", "f16", "q8_0", "q4_0", "q4_1", "f32"] {
                        let label = if v.is_empty() { "f16" } else { v };
                        if ui.selectable_label(self.config.cache_type_k == v, label).clicked() {
                            self.config.cache_type_k = v.to_string();
                            r = true;
                        }
                    }
                });
            r
        });
        *params_changed |= t::setting_row(ui, "KV 缓存 V", Some("KV 缓存值类型（-ctv，空=f16）"), |ui| {
            let mut r = false;
            egui::ComboBox::from_id_source("ctv")
                .selected_text(if self.config.cache_type_v.is_empty() {
                    "f16".to_string()
                } else {
                    self.config.cache_type_v.clone()
                })
                .width(110.0)
                .show_ui(ui, |ui| {
                    for v in ["", "f16", "q8_0", "q4_0", "q4_1", "f32"] {
                        let label = if v.is_empty() { "f16" } else { v };
                        if ui.selectable_label(self.config.cache_type_v == v, label).clicked() {
                            self.config.cache_type_v = v.to_string();
                            r = true;
                        }
                    }
                });
            r
        });
        *params_changed |= t::setting_row(ui, "CPU MoE 卸载", Some("将 MoE 专家层卸载到 CPU（-cmoe，默认关）"), |ui| {
            ui.checkbox(&mut self.config.cpu_moe, "")
                .on_hover_text("勾选后专家层由 CPU 计算，可释放显存（-cmoe）")
                .changed()
        });
        *params_changed |= t::setting_row(ui, "CPU MoE 层数", Some("卸载到 CPU 的 MoE 专家层数（-ncmoe，0=不设置）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.n_cpu_moe)
                    .speed(1)
                    .range(0..=256),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=auto").size(11.5).color(t::text_mute()));
            r.changed()
        });
    }

    /// 高级参数组 3：投机解码（类型 / 草稿模型 / 步数）+ 推理模式。
    fn advanced_spec_rows(&mut self, ui: &mut egui::Ui, params_changed: &mut bool) {
        *params_changed |= t::setting_row(ui, "投机解码类型", Some("--spec-type（none/draft-simple/draft-mtp/draft-eagle3/ngram-simple/ngram-cache，空=none）"), |ui| {
            let mut r = false;
            egui::ComboBox::from_id_source("spt")
                .selected_text(if self.config.spec_type.is_empty() || self.config.spec_type == "none" {
                    "none".to_string()
                } else {
                    self.config.spec_type.clone()
                })
                .width(110.0)
                .show_ui(ui, |ui| {
                    // 取值须与 llama-server --spec-type 的实际支持列表一致
                    // （实测本机 b12977：none/draft-simple/draft-eagle3/draft-mtp/draft-dflash/
                    //  draft-dspark/draft-dflash2/draft-lilicorr/ngram-simple/ngram-map-k/
                    //  ngram-map-k4v/ngram-mod/ngram-cache）。
                    for v in ["none", "draft-simple", "draft-mtp", "draft-eagle3", "ngram-simple", "ngram-cache"] {
                        if ui.selectable_label(self.config.spec_type == v, v).clicked() {
                            self.config.spec_type = v.to_string();
                            r = true;
                        }
                    }
                });
            r
        });
        *params_changed |= t::setting_row(ui, "投机草稿模型", Some("--spec-draft-model（空=不设置）"), |ui| {
            let r = ui.add_sized(
                [200.0, t::H_CTRL],
                egui::TextEdit::singleline(&mut self.config.spec_draft_model)
                    .vertical_align(egui::Align::Center),
            );
            if self.config.spec_draft_model.is_empty() {
                let rr = r.rect;
                ui.painter().text(
                    egui::pos2(rr.min.x + 4.0, rr.center().y),
                    egui::Align2::LEFT_CENTER,
                    "草稿模型路径/名称",
                    egui::TextStyle::Body.resolve(ui.style()),
                    ui.visuals().weak_text_color(),
                );
            }
            r.changed()
        });
        *params_changed |= t::setting_row(ui, "投机草稿步数", Some("--spec-draft-n-max（0=默认3）"), |ui| {
            let r = ui.add_sized(
                [110.0, t::H_CTRL],
                egui::DragValue::new(&mut self.config.spec_draft_n_max)
                    .speed(1)
                    .range(0..=16),
            );
            ui.add_space(t::S2);
            ui.label(egui::RichText::new("0=默认3").size(11.5).color(t::text_mute()));
            r.changed()
        });
        *params_changed |= t::setting_row(ui, "推理模式", Some("--reasoning off/on（默认 off）"), |ui| {
            let mut r = false;
            egui::ComboBox::from_id_source("rsn")
                .selected_text(if self.config.reasoning.is_empty() {
                    "off".to_string()
                } else {
                    self.config.reasoning.clone()
                })
                .width(110.0)
                .show_ui(ui, |ui| {
                    for v in ["off", "on"] {
                        if ui.selectable_label(self.config.reasoning == v, v).clicked() {
                            self.config.reasoning = v.to_string();
                            r = true;
                        }
                    }
                });
            r
        });
    }

    /// v1.7.17：仅当「已配置 mmproj + 未勾选使用视觉投影器 + 当前选中
    /// 模型是视觉模型（与 mmproj 配套）」时才提示——纯文本模型（如 Spark）
    /// 纯文本启动本就正确，无需警告。
    fn launch_mmproj_hint(&mut self, ui: &mut egui::Ui) {
        let selected_is_vision = self.core
            .selected
            .as_deref()
            .map(|m| bk::mmproj_matches_model(&self.config.mmproj, m))
            .unwrap_or(false);
        if !self.config.mmproj.is_empty() && !self.config.use_mmproj && selected_is_vision {
            ui.add_space(t::S2);
            t::notice(
                ui,
                "当前模型是视觉模型，但未启用「使用视觉投影器」，将以纯文本模式启动（如需识图，请勾选「使用视觉投影器」）",
                NoticeKind::Warn,
            );
            ui.add_space(t::S2);
        }
    }

    /// 启动 / 停止按钮 + 「处理中…」指示。
    fn launch_buttons(&mut self, ui: &mut egui::Ui, do_start: &mut bool, do_stop: &mut bool) {
        let busy = self.core.busy;
        let bw = ui.available_width();
        let start_enabled = busy == Busy::None && self.core.selected.is_some();
        let start = ui.add_enabled_ui(start_enabled, |ui| {
            ui.add_sized(
                [bw, t::H_BTN_LG],
                egui::Button::new(
                    egui::RichText::new("启动 / 切换模型")
                        .size(13.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(t::accent_btn())
                .stroke(t::stroke_none())
                .rounding(t::radius_ctrl()),
            )
        });
        let start = start.inner;
        if start.clicked() {
            *do_start = true;
        }
        ui.add_space(t::S2);
        let stop = ui.add_enabled_ui(busy == Busy::None, |ui| {
            ui.add_sized(
                [bw, t::H_BTN_LG],
                egui::Button::new(egui::RichText::new("停止服务").size(13.0).color(t::danger()))
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::new(1.0_f32, t::danger().gamma_multiply(0.45)))
                    .rounding(t::radius_ctrl()),
            )
        });
        let stop = stop.inner;
        if stop.clicked() {
            *do_stop = true;
        }
        if busy != Busy::None {
            ui.add_space(t::S2);
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(egui::RichText::new("处理中…").size(12.0).color(t::text_dim()));
            });
        }
    }

    /// 闭包外统一执行累积动作（顺序与拆前一致）。
    fn apply_models_actions(&mut self, act: ModelsActions) {
        if act.do_refresh {
            self.refresh();
        }
        if act.params_changed {
            // R2-P2-03：落盘结果必须如实反馈，磁盘满/只读目录时不得显示假"√"。
            // S6-2：原先这里是「先 persist 再 update_backend」，顺序不影响落盘内容
            // ——`update_backend` 只改 `guide.detected_backend` / `core.status` /
            // `guide.state`，一个都不碰 `self.config`。现改为登记意图后照旧更新，
            // 落盘由 `tick` 完成，写入的仍是同一份 config 快照。
            self.request_save(SaveRequest {
                slot: SaveSlot::CoreOp,
                ok: Some("√ 运行参数已保存，重启服务后生效".into()),
                err_prefix: "× 运行参数已改但保存失败：".into(),
                err_suffix: "（重启后将回退）".into(),
            });
            self.edit.ctx = self.config.n_ctx.to_string();
            self.edit.gl = self.config.n_gpu_layers.to_string();
            self.update_backend();
        }
        if act.do_start {
            if let Some(model) = self.core.selected.clone() {
                self.core.busy = Busy::Starting;
                self.core.op_msg = "正在启动服务（加载模型约需 20-30 秒）…".into();
                let cfg = self.config.clone();
                let manager = self.manager.clone();
                self.net.spawn(move || {
                    let r = manager.start(&cfg, &model);
                    WorkerResult::Started(r)
                });
            }
        }
        if act.do_stop {
            self.core.busy = Busy::Stopping;
            let port = self.config.port;
            let manager = self.manager.clone();
            self.net.spawn(move || {
                let msg = manager.stop(port);
                WorkerResult::Stopped(msg)
            });
        }
    }
}
