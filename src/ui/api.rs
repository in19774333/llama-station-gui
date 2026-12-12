//! 「对外服务」页渲染 + 连接自检（S3-6 从 `app.rs` 迁入并拆小）。
//!
//! 页序不变：页头 → 接入配置卡 → 客户端配置指引卡 → 连接自检。
//! 安全语义逐条保留：
//! - 局域网开关走 `lan_allowed` 拦截（无鉴权不允许监听 0.0.0.0），且**不落盘**；
//! - 所有落盘（`persist`）结果如实反馈到 `api_msg`，不显示假「√」。

use crate::app::{lan_allowed, StationApp};
use crate::state::{ConnOutcome, SaveRequest, SaveSlot, WorkerResult};
use crate::theme::{self as t, NoticeKind};
use crate::model_meta::{self as mm, ctx_fix_button_visible};
use eframe::egui::{self, Color32, Vec2};

impl StationApp {
    /// 对外服务独立页：给其他 AI 智能体接入本机模型（OpenAI 兼容）。
    /// 管理 token、展示 base_url、注入鉴权（启动时生效）、给出接入指引。
    /// 由设置页迁出为独立菜单（v1.3.1），避免旧区块右侧按钮被截断。
    pub(crate) fn ui_api_service(&mut self, ui: &mut egui::Ui) {
        let on = self.core.status.online;
        Self::page_header(
            ui,
            "对外服务",
            "把本机模型暴露为 OpenAI 兼容端点，供其他 AI 智能体接入",
            Some((
                if on { "服务在线" } else { "服务未运行" },
                if on { t::success() } else { t::danger() },
            )),
        );

        let base_url = format!("http://{}:{}/v1", self.config.api_bind_host, self.config.port);
        let web_host = if self.config.api_bind_host == "0.0.0.0" {
            "127.0.0.1".to_string()
        } else {
            self.config.api_bind_host.clone()
        };
        let web_url = format!("http://{}:{}", web_host, self.config.port);
        let model_id = if self.core.status.model.is_empty() {
            "（先启动模型）".to_string()
        } else {
            self.core.status.model.clone()
        };
        let token_display = if self.config.api_token.is_empty() {
            "（未设置，点击右侧生成）".to_string()
        } else if self.guide.show_api_token {
            self.config.api_token.clone()
        } else {
            "••••••••••••••••••••".to_string()
        };

        self.api_access_card(ui, &base_url, &token_display, &model_id);

        // ---------- 客户端配置指引 ----------
        ui.add_space(t::S4);
        self.api_client_guide_card(ui, &base_url, &web_url);

        // ---- v1.4.0 / T20：连接自检 + 错误翻译 ----
        self.ui_conn_check(ui);
    }

    /// 接入配置卡：鉴权开关 / Base URL / Token / 当前模型 / 局域网开关 / 结果提示。
    fn api_access_card(
        &mut self,
        ui: &mut egui::Ui,
        base_url: &str,
        token_display: &str,
        model_id: &str,
    ) {
        let auth_on = self.config.api_enabled;
        t::card_titled(
            ui,
            "接入配置",
            Some("修改后需重启服务生效"),
            |ui| {
                if auth_on {
                    t::badge(ui, "鉴权已启用", t::success());
                } else {
                    t::badge(ui, "未启用鉴权", t::text_mute());
                }
            },
            |ui| {
                self.api_auth_toggle_row(ui);

                ui.add_space(t::S3);
                t::divider(ui);
                ui.add_space(t::S3);

                self.api_base_url_row(ui, base_url);
                ui.add_space(t::S2);
                self.api_token_row(ui, token_display);
                ui.add_space(t::S2);
                self.api_model_row(ui, model_id);
                ui.add_space(t::S2);
                Self::api_model_id_hint(ui);

                ui.add_space(t::S3);
                t::divider(ui);
                ui.add_space(t::S3);

                self.api_lan_row(ui);
                self.api_msg_notice(ui);
            },
        );
    }

    /// 「启用 API 鉴权」开关（改动立即落盘）。
    fn api_auth_toggle_row(&mut self, ui: &mut egui::Ui) {
        let mut enabled = self.config.api_enabled;
        if t::toggle_row(
            ui,
            "启用 API 鉴权",
            Some("开启后启动服务时注入 token，未携带正确 token 的请求会被拒绝（401）"),
            &mut enabled,
        ) {
            self.config.api_enabled = enabled;
            // R2-P2-03：如实反馈落盘结果。
            // S6-2：只登记保存意图，落盘与提示由 `tick` 统一处理。
            self.request_save(SaveRequest {
                slot: SaveSlot::GuideApi,
                ok: Some("√ 已更新，重启服务后生效".into()),
                err_prefix: "× 鉴权开关已改但保存失败：".into(),
                err_suffix: "（重启后将回退）".into(),
            });
        }
    }

    /// Base URL 行 + 复制按钮。
    fn api_base_url_row(&mut self, ui: &mut egui::Ui, base_url: &str) {
        let base_url_owned = base_url.to_string();
        t::field_row(ui, "Base URL", base_url, false, false, |ui| {
            if t::tool_button(ui, "复制") {
                ui.ctx().copy_text(base_url_owned.clone());
                self.guide.api_msg = "√ 已复制 base_url".into();
            }
        });
    }

    /// API Token 行：复制 / 生成 / 显示切换。
    fn api_token_row(&mut self, ui: &mut egui::Ui, token_display: &str) {
        t::field_row(ui, "API Token", token_display, true, false, |ui| {
            if t::tool_button(ui, "复制") {
                ui.ctx().copy_text(self.config.api_token.clone());
                self.guide.api_msg = "√ 已复制 token".into();
            }
            if t::tool_button(ui, "生成") {
                // v1.7.0（P2）：系统 RNG 降级时提示 token 强度降低。
                let (token, degraded) = crate::token::generate_token_checked();
                self.config.api_token = token;
                self.guide.show_api_token = true;
                // S6-2：成功文案在点击当刻就定好（`degraded` 是此刻的事实），
                // 落盘结果只决定用这一条还是用失败文案——与原先三路 match 等价。
                let ok = if degraded {
                    "⚠ 已生成并保存 token，但系统随机源不可用、强度已降低（重启后生效）"
                } else {
                    "√ 已生成并保存新 token（重启后生效）"
                };
                self.request_save(SaveRequest {
                    slot: SaveSlot::GuideApi,
                    ok: Some(ok.to_string()),
                    err_prefix: "× token 已生成但保存失败：".into(),
                    // 这一条原先**没有**「重启后将回退」后缀，逐字保留。
                    err_suffix: String::new(),
                });
            }
            if t::tool_button(ui, if self.guide.show_api_token { "隐藏" } else { "显示" }) {
                self.guide.show_api_token = !self.guide.show_api_token;
            }
        });
    }

    /// 当前模型行 + 复制按钮。
    fn api_model_row(&mut self, ui: &mut egui::Ui, model_id: &str) {
        t::field_row(
            ui,
            "当前模型",
            model_id,
            false,
            self.core.status.model.is_empty(),
            |ui| {
                if !self.core.status.model.is_empty() && t::tool_button(ui, "复制") {
                    ui.ctx().copy_text(self.core.status.model.clone());
                    self.guide.api_msg = "√ 已复制模型 id".into();
                }
            },
        );
    }

    /// model 字段填写说明。
    fn api_model_id_hint(ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add_space(t::LABEL_W);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "agent 的 model 字段填上面这个完整 id；只接受短名的客户端可填文件名（如 Qwen3.5-0.8B-Q4_0.gguf）。",
                    )
                    .size(11.0)
                    .color(t::text_mute()),
                )
                .wrap(),
            );
        });
    }

    /// 「允许局域网访问」开关（无鉴权时拦截，且不落盘）。
    fn api_lan_row(&mut self, ui: &mut egui::Ui) {
        let mut lan = self.config.api_bind_host == "0.0.0.0";
        if t::toggle_row(
            ui,
            "允许局域网访问",
            Some("关闭 = 仅本机（127.0.0.1）；开启 = 监听 0.0.0.0，需防火墙放行且务必先启用鉴权"),
            &mut lan,
        ) {
            // R2-P1-01：拦截而非自动放权——网页端不校验 token，
            // 无鉴权的 0.0.0.0 会让同网段任意设备直接访问内置网页与推理能力。
            if lan && !lan_allowed(self.config.api_enabled, !self.config.api_token.is_empty()) {
                self.guide.api_msg = "× 请先启用 API 鉴权并生成 token，再允许局域网访问（网页端不校验 token）".into();
                // 不改变 self.config.api_bind_host，也不落盘。
            } else {
                self.config.api_bind_host = if lan {
                    "0.0.0.0".to_string()
                } else {
                    "127.0.0.1".to_string()
                };
                // R2-P2-03：如实反馈落盘结果。
                self.request_save(SaveRequest {
                    slot: SaveSlot::GuideApi,
                    ok: Some("√ 已更新监听地址，重启后生效".into()),
                    err_prefix: "× 监听地址已改但保存失败：".into(),
                    err_suffix: "（重启后将回退）".into(),
                });
            }
        }
    }

    /// 操作结果提示（√ 用 Success，其余按 Error）。
    fn api_msg_notice(&self, ui: &mut egui::Ui) {
        if !self.guide.api_msg.is_empty() {
            ui.add_space(t::S3);
            t::notice(
                ui,
                &self.guide.api_msg,
                if self.guide.api_msg.starts_with("√") {
                    NoticeKind::Success
                } else {
                    NoticeKind::Error
                },
            );
        }
    }

    /// 客户端配置指引卡：4 步 + 网页提示。
    fn api_client_guide_card(&self, ui: &mut egui::Ui, base_url: &str, web_url: &str) {
        t::card_titled(
            ui,
            "客户端配置指引",
            Some("CodeBuddy / Cline / Cursor / Continue"),
            |_ui| {},
            |ui| {
                let steps: [(&str, String); 4] = [
                    ("1", "在客户端里添加模型提供方，类型选「OpenAI-compatible」。".to_string()),
                    ("2", format!("Base URL 填：{}", base_url)),
                    ("3", "API Key 填上面的 token；若未启用鉴权可留空。".to_string()),
                    (
                        "4",
                        format!(
                            "局域网设备访问时，把 Base URL 的 127.0.0.1 换成本机内网 IP（可用 {} 在浏览器验证）。",
                            web_url
                        ),
                    ),
                ];
                for (idx, text) in steps.iter() {
                    Self::api_step_row(ui, idx, text);
                    ui.add_space(t::S2);
                }

                ui.add_space(t::S1);
                t::notice(
                    ui,
                    &format!(
                        "浏览器打开 {} 可直接用网页对话，网页不校验 token；token 仅作用于 /v1 API。token 保存在本机 config.json，请勿分享。",
                        web_url
                    ),
                    NoticeKind::Info,
                );
            },
        );
    }

    /// 指引中的单步：圆形序号 + 说明。
    fn api_step_row(ui: &mut egui::Ui, idx: &str, text: &str) {
        ui.horizontal_top(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(20.0, 20.0), egui::Sense::hover());
            ui.painter().circle_filled(rect.center(), 9.0, t::accent_tint());
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                idx,
                egui::FontId::new(10.5, egui::FontFamily::Proportional),
                t::accent(),
            );
            ui.add_space(t::S2);
            ui.add(
                egui::Label::new(egui::RichText::new(text).size(12.5).color(t::text_dim())).wrap(),
            );
        });
    }

    /// v1.4.0 / T20：「连接自检」区块（对外服务页）。
    ///
    /// 用户故障现场：agent 报 `400 ... exceeds the available context size (8192 tokens)`，
    /// 但用户只看到一串英文，不知道该调什么。这里把同一类错误翻译成「下一步动作」，
    /// 并提供「一键调到推荐值」。
    pub(crate) fn ui_conn_check(&mut self, ui: &mut egui::Ui) {
        self.ensure_meta();
        ui.add_space(18.0);
        t::section_title(ui, "连接自检", Some("用一次真实请求验证 agent 能否接入"));
        ui.add_space(10.0);

        let cur_ctx = self.config.n_ctx;

        t::card_frame(t::surface(), 18.0).show(ui, |ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Agent 客户端（CodeBuddy / Cline / Cursor 等）首轮请求通常 3–6 万 tokens；当前 n_ctx = {}，不够时服务端会直接返回 400（不会自动截断）。",
                    cur_ctx
                ))
                .size(12.5)
                .color(t::text_mute()),
            );
            ui.add_space(10.0);

            self.conn_check_action_row(ui);

            let Some(outcome) = self.guide.conn.clone() else {
                return;
            };
            ui.add_space(10.0);
            let (text, kind) = self.conn_text(&outcome);
            t::notice(ui, &text, kind);

            if let ConnOutcome::CtxExceed { prompt_tokens, .. } = outcome {
                ui.add_space(10.0);
                self.conn_check_ctx_fix(ui, prompt_tokens);
            }
        });
    }

    /// 自检按钮 + 进行中提示。
    fn conn_check_action_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let btn = ui
                .add_enabled_ui(!self.guide.conn_busy, |ui| {
                    ui.add_sized(
                        [160.0, 38.0],
                        egui::Button::new(
                            egui::RichText::new("测试连接")
                                .size(14.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(t::accent_btn())
                        .stroke(t::stroke_none())
                        .rounding(t::radius_ctrl()),
                    )
                })
                .inner;
            if btn.clicked() {
                self.guide.conn_busy = true;
                self.guide.conn = None;
                // host 为 0.0.0.0（监听所有网卡）时，本机请求必须用 127.0.0.1
                let host = if self.config.api_bind_host == "0.0.0.0" {
                    "127.0.0.1".to_string()
                } else {
                    self.config.api_bind_host.clone()
                };
                let port = self.config.port;
                let token = self.api_token_opt().map(|s| s.to_string());
                self.net.spawn(move || {
                    let out = StationApp::conn_test_worker(host, port, token);
                    WorkerResult::ConnTested(out)
                });
            }
            if self.guide.conn_busy {
                ui.spinner();
                ui.label(
                    egui::RichText::new("正在请求模型（提示词预填可能耗时数十秒）…")
                        .size(12.5)
                        .color(t::text_dim()),
                );
            }
        });
    }

    /// 「上下文不足」时的一键修复按钮 / 无法修复说明。
    fn conn_check_ctx_fix(&mut self, ui: &mut egui::Ui, prompt_tokens: u64) {
        let rec = self.recommend_ctx(prompt_tokens);
        ui.horizontal(|ui| {
            if ctx_fix_button_visible(rec, prompt_tokens) {
                if t::primary_button(ui, &format!("一键调到推荐值（{}）", rec), 200.0) {
                    self.apply_ctx(rec);
                    self.guide.api_msg =
                        format!("√ 已把上下文设为 {}，重启服务后再次「测试连接」验证", rec);
                    self.guide.conn = None;
                }
            } else if rec > 0 {
                // v1.4.2：显存只够比本次请求还小的档位 —— 给按钮等于骗用户
                // 「点了就好了」，实际重启后必然再撞同一个 400。
                ui.label(
                    egui::RichText::new(format!(
                        "显存最多只支持 {} 档，承载不了本次 {} tokens 请求：请换更小量化的模型，或减少请求上下文。",
                        rec, prompt_tokens
                    ))
                    .size(12.0)
                    .color(t::danger()),
                );
            } else {
                ui.label(
                    egui::RichText::new(
                        "无法给出安全推荐值（显存信息缺失或模型过大）：请手动把上下文调大后重启。",
                    )
                    .size(12.0)
                    .color(t::warn()),
                );
            }
        });
    }

    /// 把自检结果翻译成「结论 + 下一步动作」文案（T20）。
    pub(crate) fn conn_text(&self, outcome: &ConnOutcome) -> (String, NoticeKind) {
        match outcome {
            ConnOutcome::Ok(detail) => (
                format!("√ 连接正常，服务已响应（{}）", detail),
                NoticeKind::Success,
            ),
            ConnOutcome::Auth(detail) => (
                format!(
                    "× token 不匹配：请确认 agent 里填的 apiKey 与上方 token 一致（{}）",
                    detail
                ),
                NoticeKind::Error,
            ),
            ConnOutcome::CtxExceed {
                prompt_tokens,
                n_ctx,
                raw,
            } => {
                let pt = *prompt_tokens;
                let nc = if *n_ctx > 0 {
                    *n_ctx
                } else {
                    self.config.n_ctx.max(0) as u64
                };
                // 2 倍余量（agent 多轮对话会持续增长）；解析不到 token 数时给通用下限 65536。
                let need = if pt > 0 { pt.saturating_mul(2) } else { 65536 };
                let kv_desc = match &self.core.meta {
                    Some(m) => {
                        let kv_total = mm::kv_mb(m, need.min(u32::MAX as u64) as u32);
                        format!(
                            "当前模型每个 token KV 需 {}，{} tokens 合计需 {}",
                            mm::fmt_kv_per_token(m),
                            need,
                            mm::fmt_mb_gb(kv_total)
                        )
                    }
                    None => "（模型元数据不可读，无法估算 KV 显存）".to_string(),
                };
                let text = if pt > 0 {
                    format!(
                        "× 上下文不足：请求 {} tokens > 当前 n_ctx {}。请把上下文调到 ≥ {}（{}）。n_ctx 是硬上限，服务端不会自动截断。原始报错：{}",
                        pt, nc, need, kv_desc, raw
                    )
                } else {
                    format!(
                        "× 上下文不足（服务端未给出 token 数）：请把上下文调到 ≥ {}（{}）。n_ctx 是硬上限，服务端不会自动截断。原始报错：{}",
                        need, kv_desc, raw
                    )
                };
                (text, NoticeKind::Error)
            }
            ConnOutcome::NoResponse(detail) => (
                format!("× 服务未启动或无响应：请先启动模型（{}）", detail),
                NoticeKind::Error,
            ),
            ConnOutcome::Other(detail) => (
                format!("× 连接异常：{}", detail),
                NoticeKind::Warn,
            ),
        }
    }
}
