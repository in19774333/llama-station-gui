//! 「对话」页渲染（S3-5 从 `app.rs` 迁入并拆小）。
//!
//! 版面结构保持拆前逐句一致：页头 → 离线空态（早退）→ 工具条 → 分隔线 →
//! **底部输入面板**（`TopBottomPanel::bottom`，先占位）→ **消息滚动区**（填满剩余空间）。
//! 先面板后滚动区的顺序不能换：egui 靠这个顺序让滚动区拿到「面板之上的剩余高度」。
//!
//! 图片逻辑沿用 S0-4 的 `image_guard`（20MB / 4096px 硬限），成功/失败路径与拆前一致。

use crate::app::{image_guard, StationApp};
use crate::chat::Message;
use crate::state::{Busy, WorkerResult};
use crate::theme::{self as t, NoticeKind};
use eframe::egui::{self, Color32, Margin, Stroke, Vec2};

impl StationApp {
    pub(crate) fn ui_chat(&mut self, ui: &mut egui::Ui) {
        let on = self.core.status.online;
        Self::page_header(
            ui,
            "对话",
            "直接与已加载的模型交流",
            Some((
                if on { "模型就绪" } else { "服务未启动" },
                if on { t::success() } else { t::danger() },
            )),
        );

        if !on {
            self.chat_offline_state(ui);
            return;
        }

        self.chat_toolbar(ui);
        ui.add_space(t::S3);
        t::divider(ui);
        ui.add_space(t::S3);

        // 输入栏用底部面板锚定在可用区底部，消息滚动区自然填满其上方剩余空间。
        // 这是 egui 处理「底部常驻栏 + 可滚动内容」的规范写法，避免手工计算高度时
        // 因 available_height/auto_shrink 交互导致输入框被顶出可视区或裁切。
        let panel = egui::TopBottomPanel::bottom("chat_input")
            .resizable(false)
            .show_inside(ui, |ui| {
                ui.add_space(t::S2);
                t::card_pad(ui, 8.0, |ui| {
                    self.chat_pending_images(ui);
                    self.chat_input_row(ui);
                });
            });
        let _panel = panel;

        self.chat_message_list(ui);
    }

    /// 离线空态：提示 + 明确的下一步入口（不再只留一条文字）。
    fn chat_offline_state(&mut self, ui: &mut egui::Ui) {
        let msg = if self.core.status.error.is_empty() {
            "服务未运行。请先到「模型与服务」启动一个模型。".to_string()
        } else {
            format!(
                "服务未运行。请先到「模型与服务」启动一个模型。{}",
                self.core.status.error
            )
        };
        t::notice(ui, &msg, NoticeKind::Warn);
        ui.add_space(16.0);

        // 空状态卡片：离线时不再只留一条提示，给出明确的下一步入口。
        let w = ui.available_width();
        t::card_frame(t::surface(), 24.0).show(ui, |ui| {
            ui.set_width((w - 48.0).max(240.0));
            ui.vertical_centered(|ui| {
                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new("暂无可对话的模型")
                        .size(17.0)
                        .strong()
                        .color(t::text_dim()),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("先在「模型与服务」选择一个 .gguf 模型并启动服务，再回到这里开始对话。")
                        .size(13.0)
                        .color(t::text_mute()),
                );
                ui.add_space(16.0);
                if t::primary_button(ui, "前往模型与服务", 180.0) {
                    self.core.tab = crate::state::Tab::Models;
                    self.refresh();
                }
                ui.add_space(16.0);
            });
        });
    }

    /// 工具条：温度 / 添加图片 / 清空 / 消息数（单行）。
    fn chat_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("温度").size(12.0).color(t::text_mute()));
            ui.add_space(t::S2);
            ui.add_sized(
                [150.0, 22.0],
                egui::Slider::new(&mut self.chat.temperature, 0.0..=2.0).show_value(true),
            );
            ui.add_space(t::S4);
            self.chat_add_image(ui);
            ui.add_space(t::S4);
            if t::tool_button(ui, "清空对话") {
                self.chat.history.clear();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{} 条消息", self.chat.history.len()))
                        .size(11.5)
                        .color(t::text_mute()),
                );
            });
        });
    }

    /// v1.7.11 / S4-2：添加图片（多模态）。
    ///
    /// S4-2 前：`std::fs::read` + 整图解码 + `to_rgba8` 全在 UI 线程，4000×3000 的图
    /// 会卡住一帧几百毫秒。现在**全部重活搬进 `net.spawn` 的 worker**：
    /// worker 读文件 → `image_guard` 硬限制 → 解码 → RGBA；UI 线程只 `load_texture`。
    fn chat_add_image(&mut self, ui: &mut egui::Ui) {
        if !t::tool_button(ui, "添加图片") {
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .add_filter("图片", &["png", "jpg", "jpeg", "webp", "gif", "bmp"])
            .pick_file()
        else {
            return;
        };
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "image".into());
        // S0-4 的 20MiB / 4096² 硬限制不变，只是改在 worker 里执行。
        // S4-2b：先记在途，解码回来才核销；期间的「发送」会被挡住，避免图被静默丢掉。
        self.chat.pending_decodes += 1;
        self.net.spawn(move || {
            let r = match image_guard(&path) {
                Ok((bytes, _size_desc)) => match image::load_from_memory(&bytes) {
                    Ok(img) => {
                        let rgba = img.to_rgba8();
                        let size = [rgba.width() as usize, rgba.height() as usize];
                        let color =
                            egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                        Ok((bytes, color))
                    }
                    Err(_) => Err("图片内容无法解码（文件可能已损坏）".to_string()),
                },
                Err(e) => Err(e),
            };
            WorkerResult::ImageDecoded(name, r)
        });
    }

    /// ---- v1.7.11：待发送图片缩略图条（有图片时才显示）----
    fn chat_pending_images(&mut self, ui: &mut egui::Ui) {
        if self.chat.pending_images.is_empty() {
            return;
        }
        if self.config.mmproj.trim().is_empty() {
            t::notice(
                ui,
                "当前模型未配置视觉投影器（设置→多模态→视觉投影器），图片可能无法识别",
                NoticeKind::Warn,
            );
            ui.add_space(t::S2);
        }
        let mut remove: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            for (i, (_name, _bytes, tex)) in self.chat.pending_images.iter().enumerate() {
                ui.vertical(|ui| {
                    ui.add(egui::Image::new(tex).max_size(Vec2::new(72.0, 72.0)));
                    if t::tool_button(ui, "移除") {
                        remove = Some(i);
                    }
                });
                ui.add_space(t::S2);
            }
        });
        if let Some(i) = remove {
            // 丢弃被移除的纹理（TextureHandle 为 must_use）。
            let _ = self.chat.pending_images.remove(i);
        }
        ui.add_space(t::S2);
    }

    /// 输入行：输入框 + 发送按钮 + 思考圈圈槽位。
    fn chat_input_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            // 输入行：输入框 + 发送按钮 + 思考圈圈槽位。
            // 为圈圈预留固定宽度槽位：否则圈圈加在发送按钮之后会把整行
            // 顶出卡片右缘，被窗口/屏幕边缘裁切（仅剩半截圆环）。
            let spacing = ui.spacing().item_spacing.x;
            let send_w = 78.0;
            let spinner_w = 30.0;
            let input_w =
                (ui.available_width() - send_w - spinner_w - spacing * 2.0).max(140.0);
            let input = ui.add_sized(
                [input_w, 38.0],
                egui::TextEdit::singleline(&mut self.chat.input)
                    .font(egui::FontId::new(13.5, egui::FontFamily::Proportional))
                    .margin(Margin::symmetric(10.0, 8.0))
                    .vertical_align(egui::Align::Center),
            );
            if self.chat.input.is_empty() {
                let r = input.rect;
                ui.painter().text(
                    egui::pos2(r.min.x + 10.0, r.center().y),
                    egui::Align2::LEFT_CENTER,
                    "输入消息，按 Ctrl + Enter 发送",
                    egui::FontId::new(13.5, egui::FontFamily::Proportional),
                    ui.visuals().weak_text_color(),
                );
            }
            let can_send = self.core.busy == Busy::None;
            let send = ui.add_enabled_ui(can_send, |ui| {
                ui.add_sized(
                    [send_w, 38.0],
                    egui::Button::new(
                        egui::RichText::new("发送").size(14.5).strong().color(Color32::WHITE),
                    )
                    .fill(t::accent_btn())
                    .stroke(t::stroke_none())
                    .rounding(t::radius_ctrl()),
                )
            });
            let send = send.inner;
            let enter_sent = input.lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter) && i.modifiers.ctrl);
            if (send.clicked() || enter_sent) && can_send {
                self.chat_try_send();
            }
            // 思考圈圈：固定宽度槽位，水平居中，不溢出、不跳动。
            ui.allocate_ui_with_layout(
                Vec2::new(spinner_w, 38.0),
                egui::Layout::centered_and_justified(egui::Direction::LeftToRight),
                |ui| {
                    if self.core.busy == Busy::Chatting {
                        ui.add(egui::Spinner::new().size(18.0));
                    }
                },
            );
        });
    }

    /// 发送：文本 + （可选）图片原始字节 → 入历史 → 后台请求。
    ///
    /// S4-2：历史里存 `(文件名, 原始字节)` 而不是 `data:...;base64,...`——
    /// Base64 由 worker 线程里的 `chat::send` 现场生成，UI 线程零编码。
    fn chat_try_send(&mut self) {
        // S4-2b：图片还在后台解码时不许发送——此刻 `pending_images` 尚未装入那张图，
        // 发了就会静默丢图（文本却照常发出）。提示而不是静默 return，用户才知道要等。
        if self.chat.send_blocked_by_decoding() {
            self.core.op_msg = "图片正在处理中，请稍候再发送".to_string();
            return;
        }
        let text = self.chat.input.trim().to_string();
        let blobs: Vec<(String, Vec<u8>)> = self
            .chat
            .pending_images
            .iter()
            .map(|(name, bytes, _)| (name.clone(), bytes.clone()))
            .collect();
        if text.is_empty() && blobs.is_empty() {
            return;
        }
        if blobs.is_empty() {
            self.chat.history.push(Message::user(text));
        } else {
            self.chat.history.push(Message::user_with_blobs(text, blobs));
        }
        self.chat.pending_images.clear();
        self.trim_history();
        self.chat.input.clear();
        self.core.busy = Busy::Chatting;
        let port = self.config.port;
        let model = self.core.status.model.clone();
        let history = self.chat.history.clone();
        let temp = self.chat.temperature as f64;
        // 启用鉴权时把 token 传给请求；否则服务端返回 401「Invalid API Key」
        // （chat::send 会据此加 Authorization 头）。拷贝为 String 以跨线程移动。
        let token = self.api_token_opt().map(|s| s.to_string());
        self.net.spawn(move || {
            let r = crate::chat::send(port, &model, &history, temp, token.as_deref());
            WorkerResult::Chat(r)
        });
    }

    /// 消息区：填满底部输入面板上方的剩余空间（面板已先预留底部条带）。
    fn chat_message_list(&mut self, ui: &mut egui::Ui) {
        let msg_h = ui.available_height();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                // 填满消息区，空状态与消息气泡都在这块区域内排版；短内容不触发滚动条。
                ui.set_min_height(msg_h.max(160.0));
                if self.chat.history.is_empty() {
                    ui.vertical_centered(|ui| {
                        ui.add_space(60.0);
                        ui.label(
                            egui::RichText::new("开始一段对话")
                                .size(18.0)
                                .strong()
                                .color(t::text_dim()),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new("输入下方内容并按 Ctrl + Enter 发送")
                                .size(13.0)
                                .color(t::text_mute()),
                        );
                    });
                }
                for msg in &self.chat.history {
                    Self::chat_bubble(ui, msg);
                    ui.add_space(10.0);
                }
            });
    }

    /// 单条消息气泡：用户右对齐、模型左对齐；气泡宽度随窗口自适应。
    fn chat_bubble(ui: &mut egui::Ui, msg: &Message) {
        let is_user = msg.role == "user";
        // 气泡最大宽度随窗口自适应（约 72%），并限制上下界，避免超长行溢出。
        let max_bubble = (ui.available_width() * 0.72).clamp(300.0, 680.0);
        let bubble = |ui: &mut egui::Ui| {
            let bg = if is_user { t::accent_tint() } else { t::surface() };
            let stroke_c = if is_user {
                t::accent().gamma_multiply(0.5)
            } else {
                t::border()
            };
            egui::Frame {
                inner_margin: Margin::symmetric(14.0, 10.0),
                fill: bg,
                rounding: t::radius_card(),
                stroke: Stroke::new(1.0_f32, stroke_c),
                ..Default::default()
            }
            .show(ui, |ui| {
                // 关键：Frame 会继承父级布局，必须显式切回垂直布局，
                // 否则「角色名」与消息正文会挤在同一行，长文本还会横向溢出。
                ui.vertical(|ui| {
                    ui.set_max_width(max_bubble - 30.0);
                    ui.label(
                        egui::RichText::new(if is_user { "你" } else { "模型" })
                            .size(11.5)
                            .strong()
                            .color(if is_user { t::accent() } else { t::success() }),
                    );
                    ui.add_space(4.0);
                    if let Some(imgs) = &msg.images {
                        if !imgs.is_empty() {
                            ui.label(
                                egui::RichText::new(format!("图片 ×{}", imgs.len()))
                                    .size(11.5)
                                    .strong()
                                    .color(t::accent()),
                            );
                            ui.add_space(4.0);
                        }
                    }
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&msg.content).size(13.5).color(t::text()),
                        )
                        .wrap(),
                    );
                });
            });
        };
        if is_user {
            // 用户消息右对齐：right_to_left 布局让气泡紧贴右侧，
            // 不再依赖「可用宽度 - 固定值」估算（短消息会悬在中间）。
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                bubble(ui);
            });
        } else {
            ui.horizontal(|ui| {
                ui.add_space(2.0);
                bubble(ui);
            });
        }
    }
}
