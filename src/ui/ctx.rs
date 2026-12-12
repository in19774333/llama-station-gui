//! 「上下文可行性」面板渲染（S3-4 从 `app.rs` 迁出，独立成模块以保证单文件 ≤600 行）。
//!
//! 回答用户的真实问题：「agent 首轮要 5 万 tokens，我该把 n_ctx 调到多大？调完显存够吗？」
//! 全部数值来自 GGUF 元数据 + 显存快照（`core.sys_perf`，2s 采样，绝不在此调 nvidia-smi）。
//!
//! 拆分只做切块：概览四指标 → 滑轨（含刻度绘制）→ 实时读出 + 超限提示 → 推荐值 → agent 建议，
//! 渲染顺序与拆前逐句一致；`apply` 仍在闭包外落到 `apply_ctx`。

use crate::app::StationApp;
use crate::backend as bk;
use crate::model_meta as mm;
use crate::theme::{self as t, NoticeKind};
use eframe::egui;

impl StationApp {


    /// 回答用户的真实问题：「agent 首轮要 5 万 tokens，我该把 n_ctx 调到多大？调完显存够吗？」
    /// 全部数值来自 GGUF 元数据 + 显存快照（`self.core.sys_perf`，2s 采样，绝不在此调 nvidia-smi）。
    pub(crate) fn ui_ctx_feasibility(&mut self, ui: &mut egui::Ui) {
        self.ensure_meta();

        ui.add_space(t::S4);

        let avail = self.avail_vram_mb();
        let reserve = self.config.vram_reserve_mb.max(0) as u64;
        let meta = self.core.meta.clone();
        let meta_err = self.core.meta_err.clone();
        let cur_ctx = self.config.n_ctx;
        let mut apply: Option<u32> = None;

        t::card_titled(
            ui,
            "上下文可行性",
            Some("调多大够 agent 用、又不爆显存"),
            |_ui| {},
            |ui| {
                let Some(m) = meta.as_ref() else {
                    let why = if meta_err.is_empty() {
                        "未选择模型".to_string()
                    } else {
                        meta_err.clone()
                    };
                    t::notice(
                        ui,
                        &format!(
                            "无法读取模型元数据（{}）：仍可手动设置上下文，但不做显存估算。",
                            why
                        ),
                        NoticeKind::Warn,
                    );
                    return;
                };

                let mm_mb = mm::model_mb(m);

                // ① 概览指标（四段，用底色块分隔而不是堆一行文字）
                Self::ctx_overview_chips(ui, m, mm_mb, avail, reserve);

                // ② 上下文滑轨（8K–1M，对数刻度，拖拽选择）—— v1.5.0：取代原 7 行档位表，更省空间。
                ui.add_space(t::S4);
                let sel_ctx = Self::ctx_slider(ui, cur_ctx, &mut apply);

                // ③ 实时读出（随拖拽即时更新）：选中值 · 需KV · 合计 · 状态
                // ④ 超限提示（仅当选中值确实放不下时）
                Self::ctx_live_readout(ui, m, mm_mb, avail, reserve, sel_ctx);

                // ⑤ 推荐值与结论
                ui.add_space(t::S4);
                Self::ctx_recommend_row(ui, m, mm_mb, avail, reserve, cur_ctx, &mut apply);

                ui.add_space(t::S2);
                t::divider(ui);
                ui.add_space(t::S3);
                Self::ctx_agent_hint(ui, sel_ctx);
            },
        );

        if let Some(ctx) = apply {
            self.apply_ctx(ctx);
        }
    }

    /// ① 概览四指标：模型体积 / 架构 / KV per token / 可用显存。
    fn ctx_overview_chips(
        ui: &mut egui::Ui,
        m: &crate::model_meta::ModelMeta,
        mm_mb: u64,
        avail: u64,
        reserve: u64,
    ) {
        ui.horizontal_wrapped(|ui| {
            let items: [(&str, String); 4] = [
                ("模型体积", mm::fmt_mb_gb(mm_mb)),
                ("架构", m.arch.clone()),
                ("KV / token", mm::fmt_kv_per_token(m)),
                (
                    "可用显存",
                    if avail > 0 {
                        format!("{}（预留 {}）", mm::fmt_mb_gb(avail), mm::fmt_mb_gb(reserve))
                    } else {
                        "未知".to_string()
                    },
                ),
            ];
            for (k, v) in items.iter() {
                egui::Frame {
                    inner_margin: egui::Margin::symmetric(10.0, 6.0),
                    fill: t::surface_hi(),
                    rounding: t::radius_sm(),
                    stroke: t::stroke_none(),
                    ..Default::default()
                }
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(*k).size(12.0).color(t::text_mute()));
                        ui.add_space(8.0);
                        ui.label(egui::RichText::new(v).size(14.0).strong().color(t::text()));
                    });
                });
                ui.add_space(4.0);
            }
        });
    }

    /// ② 上下文滑轨 + 刻度绘制；返回当前选中值（拖拽中为实时值）。
    ///
    /// v1.5.1 修复「滑轨过小」：egui `Slider` 的宽度来自 `spacing.slider_width`（默认仅 100px），
    /// 与 `add_sized` 无关——所以之前滑轨只有 ~100px，远小于卡片。这里显式把 slider_width
    /// 撑满整行、并把 interact_size 抬高，让滑轨 + 滑块按卡片全宽渲染。
    fn ctx_slider(ui: &mut egui::Ui, cur_ctx: i64, apply: &mut Option<u32>) -> i64 {
        const CTX_MIN: i64 = 8192;
        const CTX_MAX: i64 = 1048576;
        let mut sel_ctx: i64 = cur_ctx.clamp(CTX_MIN, CTX_MAX);
        let slider_full_w = ui.available_width();
        let old_slider_w = ui.spacing().slider_width;
        let old_interact_y = ui.spacing().interact_size.y;
        ui.spacing_mut().slider_width = slider_full_w.max(160.0);
        ui.spacing_mut().interact_size.y = 46.0; // 更高：滑块直径 ~37px，更醒目
        let slider_resp = ui.add(
            egui::Slider::new(&mut sel_ctx, CTX_MIN..=CTX_MAX)
                .logarithmic(true)
                .show_value(false)
                .trailing_fill(true),
        );
        ui.spacing_mut().slider_width = old_slider_w;
        ui.spacing_mut().interact_size.y = old_interact_y;
        // 释放时吸附到最近的档位（TICKS）并应用（拖拽过程只做实时预览）。
        // 说明：值始终落在刻度档位上，避免出现 47321 这类「不整」的 n_ctx。
        if slider_resp.drag_stopped() {
            let snapped = crate::app::TICKS
                .iter()
                .min_by_key(|t| t.abs_diff(sel_ctx))
                .copied()
                .unwrap_or(CTX_MIN);
            *apply = Some(snapped as u32);
        }

        // 刻度：8K/16K/32K/48K/64K/96K/128K/256K/512K/1M（在对数轴上按真实位置绘制）。
        // S0-5：TICKS 已从 `mm::CTX_TIERS` 派生，推荐档位与滑轨刻度同源（不再只到 256K）；
        // 512K / 1M 仍需自行确认显存与模型训练上下文是否支持。
        // 标签只标 2 的幂（48K/96K 仅保留刻度线）——对数轴 8K→1M 跨度 128 倍，
        // 中段档位间距仅 ~51px，若都标文字会互相重叠（实测 32K/48K/64K/96K/128K 挤成一团）。
        let active_tick = crate::app::TICKS
            .iter()
            .min_by_key(|t| t.abs_diff(sel_ctx))
            .copied()
            .unwrap_or(CTX_MIN);
        let srect = slider_resp.rect;
        let log_min = (CTX_MIN as f64).ln();
        let log_span = ((CTX_MAX as f64).ln() - log_min).max(1e-9);
        for &tk in crate::app::TICKS.iter() {
            let frac = ((tk as f64).ln() - log_min) / log_span;
            let x = srect.left() + (frac as f32) * srect.width();
            let col = if tk == active_tick { t::accent() } else { t::text_mute() };
            ui.painter().line_segment(
                [egui::pos2(x, srect.bottom() + 4.0), egui::pos2(x, srect.bottom() + 11.0)],
                egui::Stroke::new(1.5_f32, col),
            );
            // 仅 2 的幂档位标文字，避免中段标签重叠
            if (tk as u64).is_power_of_two() {
                let lbl = if tk >= 1048576 {
                    "1M".to_string()
                } else {
                    format!("{}K", tk / 1024)
                };
                ui.painter().text(
                    egui::pos2(x, srect.bottom() + 26.0),
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::proportional(12.0),
                    if tk == active_tick { t::accent() } else { t::text_mute() },
                );
            }
        }
        sel_ctx
    }

    /// ③ 实时读出 + ④ 超限提示。
    fn ctx_live_readout(
        ui: &mut egui::Ui,
        m: &crate::model_meta::ModelMeta,
        mm_mb: u64,
        avail: u64,
        reserve: u64,
        sel_ctx: i64,
    ) {
        let kv = mm::kv_mb(m, sel_ctx as u32);
        let total = kv.saturating_add(mm_mb);
        let fit = avail > 0 && bk::vram_fit_check(mm_mb, kv, avail, reserve);
        ui.add_space(t::S4);
        ui.horizontal(|ui| {
            let val_lbl = if sel_ctx >= 1048576 {
                "1,048,576".to_string()
            } else {
                format!("{} K", sel_ctx / 1024)
            };
            ui.label(
                egui::RichText::new(format!("选中 {}", val_lbl))
                    .size(14.0)
                    .strong()
                    .color(t::text()),
            );
            ui.add_space(t::S3);
            ui.label(
                egui::RichText::new(format!("需 KV {}", mm::fmt_mb_gb(kv)))
                    .size(13.0)
                    .color(t::text_dim()),
            );
            ui.add_space(t::S3);
            ui.label(
                egui::RichText::new(format!("合计 {}", mm::fmt_mb_gb(total)))
                    .size(13.0)
                    .color(if avail > 0 && !fit { t::danger() } else { t::text_dim() }),
            );
            ui.add_space(t::S3);
            if avail == 0 {
                t::chip(ui, "显存未知", t::text_mute());
            } else if fit {
                t::chip(ui, "可用", t::success());
            } else {
                t::chip(ui, "超出显存", t::danger());
            }
        });
        if avail > 0 && !fit {
            ui.add_space(t::S2);
            t::notice(
                ui,
                &format!(
                    "{} + {} > 可用 {} − 预留 {}：可能 OOM 或极慢，请左移滑轨或换更小量化模型。",
                    mm::fmt_mb_gb(mm_mb),
                    mm::fmt_mb_gb(kv),
                    mm::fmt_mb_gb(avail),
                    mm::fmt_mb_gb(reserve)
                ),
                NoticeKind::Error,
            );
        }
    }

    /// ⑤ 推荐值按钮 + 结论（显存未知 / 可推荐 / 权重超预算 / 连 8K 都放不下）。
    fn ctx_recommend_row(
        ui: &mut egui::Ui,
        m: &crate::model_meta::ModelMeta,
        mm_mb: u64,
        avail: u64,
        reserve: u64,
        cur_ctx: i64,
        apply: &mut Option<u32>,
    ) {
        let rec = if avail > 0 {
            mm::max_feasible_ctx(m, avail, reserve)
        } else {
            0
        };
        let weights_over_budget = avail > 0 && mm_mb > avail.saturating_sub(reserve);

        ui.horizontal(|ui| {
            if avail == 0 {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "显存未知（无 NVIDIA 显卡或 nvidia-smi 不可用）：请手动按经验设置。",
                        )
                        .size(12.0)
                        .color(t::text_mute()),
                    )
                    .wrap(),
                );
            } else if rec > 0 {
                if t::primary_button(ui, &format!("应用推荐（{}）", rec), 170.0) {
                    *apply = Some(rec);
                }
                ui.add_space(t::S3);
                ui.label(
                    egui::RichText::new(format!("= {} K，当前为 {} K", rec / 1024, cur_ctx / 1024))
                        .size(11.5)
                        .color(t::text_mute()),
                );
            } else if weights_over_budget {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!(
                            "模型 {} 已超过显存预算 {}：服务会自动混合卸载（部分层留在内存），上下文请从 8K/16K 实测；想上大上下文请换 Q4 量化。",
                            mm::fmt_mb_gb(mm_mb),
                            mm::fmt_mb_gb(avail.saturating_sub(reserve))
                        ))
                        .size(12.0)
                        .color(t::warn()),
                    )
                    .wrap(),
                );
            } else {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "显存不足以承载最小档位（8K）：请换更小的量化模型，或关闭占用显存的程序。",
                        )
                        .size(12.0)
                        .color(t::danger()),
                    )
                    .wrap(),
                );
            }
        });

        if weights_over_budget {
            ui.add_space(t::S2);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "注：「合计」按「模型全量卸载 + F16 KV」估算；混合卸载时 KV 只有一部分在显存，实际可用上下文以实测为准。",
                    )
                    .size(11.0)
                    .color(t::text_mute()),
                )
                .wrap(),
            );
        }
    }

    /// 底部 agent 接入建议（< 64K 时用警示色）。
    fn ctx_agent_hint(ui: &mut egui::Ui, sel_ctx: i64) {
        let hint_color = if sel_ctx < 65536 { t::warn() } else { t::text_mute() };
        ui.add(
            egui::Label::new(
                egui::RichText::new(
                    "agent 接入建议 ≥ 65536：CodeBuddy / Cline / Cursor 等首轮请求通常 3–6 万 tokens，n_ctx 是硬上限，服务端不会自动截断。",
                )
                .size(11.5)
                .color(hint_color),
            )
            .wrap(),
        );
    }
}
