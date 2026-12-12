//! 「模型下载」页 + 上下文可行性面板渲染（S3-4 从 `app.rs` 迁入并拆小）。
//!
//! 借用策略与拆前一致：搜索控制卡内部先把 `self.hf.*` 读进局部变量再渲染，
//! 渲染完写回——因为闭包里需要 `&mut` 局部值，直接借 `self` 会与右侧闭包冲突。
//! 动作（搜索/检测/切源/展开/下载）经 `HfUiActions` 累积，闭包外统一执行。

use crate::app::StationApp;
use crate::format::{format_dl_progress, hf_result_title};
use crate::hf;
use crate::state::Tab;
use crate::state::WorkerResult;
use crate::theme as t;
use eframe::egui::{self, Color32};
use std::sync::atomic::Ordering;
use std::time::Duration;

/// 本页在渲染闭包内累积、闭包外统一执行的动作。
#[derive(Default)]
pub(crate) struct HfUiActions {
    do_detect: bool,
    pending_toggle: Option<String>,
    pending_dl: Option<(String, String)>,
    /// v1.7.12：单独点击 mmproj 行的「下载」（直接下载投影器本身，不弹「一并下载」）。
    pending_mmproj_dl: Option<(String, String)>,
    go_models: bool,
}

/// 搜索控制卡的视图状态（拆前是 8 个裸局部变量）。
struct HfSearchView<'a> {
    query: &'a mut String,
    searching: bool,
    src: &'a mut hf::RepoSource,
    src_checked: bool,
    search_msg: &'a str,
    src_statuses: &'a [(hf::RepoSource, Result<Duration, String>)],
    filter_no_match: &'a mut bool,
    src_clicked: &'a mut bool,
}

impl StationApp {
    pub(crate) fn ui_hf_download(&mut self, ui: &mut egui::Ui) {
        // 首次进入：后台探测各源可达性（探测含网络请求，禁止阻塞 UI 线程）。
        if !self.hf.source_checked && !self.hf.detecting {
            self.hf.detecting = true;
            self.net.hf_detect_gen = self.net.hf_detect_gen.wrapping_add(1);
            let gen = self.net.hf_detect_gen;
            self.net.spawn(move || {
                let probe = hf::detect_source();
                WorkerResult::HfSourceDetected(gen, probe)
            });
        }

        Self::page_header(
            ui,
            "模型下载",
            "从国内源搜索并下载大语言模型（ModelScope 魔搭 · hf-mirror.com 镜像）",
            None,
        );
        ui.add_space(t::S3);

        let mut act = HfUiActions::default();
        self.hf_search_card(ui, &mut act);

        ui.add_space(t::S3);
        self.hf_precheck_progress(ui);
        self.hf_results_card(ui, &mut act);

        // 应用待处理动作（避免遍历 self.hf.results 时可变借用）。
        self.apply_hf_actions(act);

        ui.add_space(t::S3);
        self.hf_download_progress(ui);
        self.hf_mmproj_prompt(ui);
    }

    /// ---- 搜索控制卡 ----
    fn hf_search_card(&mut self, ui: &mut egui::Ui, act: &mut HfUiActions) {
        let mut do_search = false;
        // 局部状态：body 闭包需 `&mut`，避免与 right 闭包同时借用 self 冲突。
        let mut query = self.hf.query.clone();
        let searching = self.hf.searching;
        let mut src = self.hf.source;
        let src_checked = self.hf.source_checked;
        let search_msg = self.hf.search_msg.clone();
        let src_statuses = self.hf.source_statuses.clone();
        let mut src_clicked = false;
        let mut filter_no_match = self.hf.filter_no_match;

        let mut view = HfSearchView {
            query: &mut query,
            searching,
            src: &mut src,
            src_checked,
            search_msg: &search_msg,
            src_statuses: &src_statuses,
            filter_no_match: &mut filter_no_match,
            src_clicked: &mut src_clicked,
        };

        t::card_titled(
            ui,
            "搜索模型",
            Some("输入关键词，点击搜索（仅保留 llama.cpp 可加载的 GGUF 主模型）"),
            |ui| {
                if t::tool_button(ui, "检测源") {
                    act.do_detect = true;
                }
            },
            |ui| {
                Self::hf_search_body(ui, &mut view, &mut do_search);
            },
        );

        // 写回 + 派生动作（顺序与拆前一致）。
        self.hf.query = query;
        let filter_changed = filter_no_match != self.hf.filter_no_match;
        self.hf.filter_no_match = filter_no_match;
        // 过滤开关变化：若已有结果且开启过滤，重新预检。
        if filter_changed && !self.hf.results.is_empty() && filter_no_match {
            self.spawn_hf_precheck();
        } else if filter_changed && !filter_no_match {
            // 关闭过滤：清空判定，恢复显示全部。
            self.hf.prechecked.clear();
            self.hf.precheck_total = 0;
            self.hf.precheck_done = 0;
        }
        if src_clicked {
            // 用户显式点击切换源：采用所选源（标记已检测，跳过自动探测）。
            self.hf.source = src;
            self.hf.source_checked = true;
            // v1.7.0：切源使在途搜索/文件/预检结果失效，避免旧源结果覆盖新源。
            self.net.hf_query_gen = self.net.hf_query_gen.wrapping_add(1);
            self.net.hf_files_gen = self.net.hf_files_gen.wrapping_add(1);
            self.net.hf_precheck_gen = self.net.hf_precheck_gen.wrapping_add(1);
            self.net.precheck_cancel.store(true, Ordering::Relaxed);
            // R2-P1-02：世代自增后旧结果会被过期分支直接丢弃，不会再走到
            // `HfSearched`/`HfFiles` 分支里的 busy 复位；收尾逻辑统一收进
            // `HfState::discard_stale()`（S2-3），过期分支本身保持不变。
            // 在那里复位会误清新一代的在途标志。
            self.hf.discard_stale();
            self.hf.search_msg = format!("源：{}（手动选择）", src.label());
        }
        if act.do_detect {
            self.hf.source_checked = false;
            self.hf.detecting = false;
            self.hf.search_msg = "正在检测各源…".into();
            self.net.hf_detect_gen = self.net.hf_detect_gen.wrapping_add(1);
        }
        if do_search {
            self.spawn_hf_search();
        }
    }

    /// 搜索卡正文：关键词行 → 源行 → 过滤开关 → 各源可达性。
    fn hf_search_body(ui: &mut egui::Ui, v: &mut HfSearchView<'_>, do_search: &mut bool) {
        Self::hf_keyword_row(ui, v.query, v.searching, do_search);
        ui.add_space(t::S2);
        Self::hf_source_row(ui, v);
        ui.add_space(t::S2);
        ui.horizontal(|ui| {
            ui.checkbox(v.filter_no_match, "仅显示 llama.cpp 可用模型")
                .on_hover_text("搜索后后台检查每个仓库的文件列表：隐藏不含主模型 GGUF 的仓库（跳过纯 pytorch/transformer、AWQ/GPTQ/FP8、仅 mmproj 视觉投影器的结果）");
        });
        // 各源可达性（自动检测后展示）
        if !v.src_statuses.is_empty() {
            ui.add_space(t::S2);
            Self::hf_status_row(ui, v.src_statuses);
        }
    }

    /// 关键词输入 + 搜索按钮（Enter 亦可触发）。
    fn hf_keyword_row(
        ui: &mut egui::Ui,
        query: &mut String,
        searching: bool,
        do_search: &mut bool,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("关键词").size(12.5).color(t::text_dim()));
            let w = (ui.available_width() - 120.0).max(160.0);
            let resp = ui.add_sized(
                [w, t::H_CTRL],
                egui::TextEdit::singleline(query).vertical_align(egui::Align::Center),
            );
            if query.is_empty() {
                // egui 0.28 的 hint_text 固定绘制在输入框顶部（不参与 vertical_align），
                // 手动在垂直中心绘制提示词，使其与输入文本同样居中。
                let r = resp.rect;
                ui.painter().text(
                    egui::pos2(r.min.x + 4.0, r.center().y),
                    egui::Align2::LEFT_CENTER,
                    "如：Qwen2.5-7B / Llama-3-8B-Instruct-GGUF",
                    egui::TextStyle::Body.resolve(ui.style()),
                    ui.visuals().weak_text_color(),
                );
            }
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                *do_search = true;
            }
            let label = if searching { "搜索中…" } else { "搜索" };
            let btn = ui.add_sized(
                [96.0, t::H_CTRL],
                egui::Button::new(egui::RichText::new(label).size(13.0).color(Color32::WHITE))
                    .fill(t::accent_btn())
                    .rounding(t::radius_ctrl()),
            );
            if btn.clicked() && !searching {
                *do_search = true;
            }
        });
    }

    /// 源选择 + 当前源/消息。
    fn hf_source_row(ui: &mut egui::Ui, v: &mut HfSearchView<'_>) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("源").size(12.5).color(t::text_dim()));
            for s in hf::RepoSource::ALL {
                let resp = ui.selectable_value(&mut *v.src, s, s.short());
                if resp.clicked() {
                    // 显式点击才视为「手动选择」；自动检测结果不触发此分支。
                    *v.src_clicked = true;
                }
                resp.on_hover_text(format!("{} · {}", s.label(), s.desc()));
            }
            ui.add_space(t::S2);
            let (label, col) = if v.src_checked {
                (format!("{}（自动检测）", v.src.label()), t::success())
            } else {
                ("检测中…".to_string(), t::text_mute())
            };
            ui.label(egui::RichText::new(label).size(12.0).color(col));
            if !v.search_msg.is_empty() {
                ui.add_space(t::S3);
                ui.label(egui::RichText::new(v.search_msg).size(12.0).color(t::text_dim()));
            }
        });
    }

    /// 各源可达性（自动检测后展示）。
    fn hf_status_row(
        ui: &mut egui::Ui,
        src_statuses: &[(hf::RepoSource, Result<Duration, String>)],
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("可达性：").size(11.5).color(t::text_mute()));
            for (s, r) in src_statuses {
                match r {
                    Ok(d) => {
                        ui.label(
                            egui::RichText::new(format!("{} {:.1}s", s.short(), d.as_secs_f64()))
                                .size(11.5)
                                .color(t::success()),
                        );
                    }
                    // 当前源集均为国内源，探测 Err 即网络不可达。
                    Err(_) => {
                        ui.label(
                            egui::RichText::new(format!("{} 不可达", s.short()))
                                .size(11.5)
                                .color(t::danger()),
                        );
                    }
                }
                ui.add_space(t::S2);
            }
        });
    }

    /// ---- 预检进度 ----
    fn hf_precheck_progress(&mut self, ui: &mut egui::Ui) {
        if self.hf.filter_no_match
            && self.hf.precheck_total > 0
            && self.hf.precheck_done < self.hf.precheck_total
        {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(
                    egui::RichText::new(format!(
                        "检查格式匹配… {}/{}",
                        self.hf.precheck_done, self.hf.precheck_total
                    ))
                    .size(11.5)
                    .color(t::text_mute()),
                );
            });
            ui.add_space(t::S2);
        }
    }

    /// ---- 搜索结果卡 ----
    fn hf_results_card(&mut self, ui: &mut egui::Ui, act: &mut HfUiActions) {
        if self.hf.results.is_empty() {
            return;
        }
        let visible = self.hf
            .results
            .iter()
            .filter(|m| !self.hf_is_hidden(&m.id))
            .count();
        let title = hf_result_title(visible, self.hf.results.len(), self.hf.filter_no_match);
        t::card_titled(
            ui,
            "搜索结果",
            Some(&title),
            |_ui| {},
            |ui| {
                for m in &self.hf.results {
                    // 过滤：所选格式下无匹配文件的模型直接隐藏。
                    if self.hf_is_hidden(&m.id) {
                        continue;
                    }
                    self.hf_result_entry(ui, m, act);
                    ui.add_space(3.0);
                    t::divider(ui);
                }
            },
        );
    }

    /// 单条搜索结果：展开箭头 + 仓库名 + 下载/点赞 + 任务与更新时间 + （展开时）文件列表。
    fn hf_result_entry(&self, ui: &mut egui::Ui, m: &hf::HfModel, act: &mut HfUiActions) {
        let expanded = self.hf.sel_repo == m.id;
        ui.horizontal(|ui| {
            let arrow = if expanded { "▼" } else { "▶" };
            if ui
                .add(egui::Button::new(arrow).rounding(t::radius_ctrl()))
                .clicked()
            {
                act.pending_toggle = Some(m.id.clone());
            }
            ui.label(egui::RichText::new(&m.id).size(13.0).strong().color(t::text()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("↓{} ♥{}", m.downloads, m.likes))
                        .size(11.5)
                        .color(t::text_mute()),
                );
                if m.gated {
                    ui.add_space(t::S2);
                    t::badge(ui, "gated", t::danger());
                }
            });
        });
        // 模型信息行：任务标签 + 最后修改（满足「列出相关信息」）
        ui.horizontal(|ui| {
            ui.add_space(22.0);
            let tag = if m.task.is_empty() {
                "模型".to_string()
            } else {
                m.task.clone()
            };
            let mod_date = if m.last_modified.is_empty() {
                String::new()
            } else {
                // R2-P2-01：按字符截取，避免按字节切片切断多字节 UTF-8 导致 egui panic。
                format!(" · 更新于 {}", crate::app::short_modified(&m.last_modified, 10))
            };
            ui.label(
                egui::RichText::new(format!("{}{}", tag, mod_date))
                    .size(10.5)
                    .color(t::text_mute()),
            );
        });
        if expanded {
            self.hf_result_files(ui, m, act);
        }
    }

    /// 展开后的文件行（主模型 + 视觉投影器分区），内联：遍历中只能读 self，动作经标志回传。
    fn hf_result_files(&self, ui: &mut egui::Ui, m: &hf::HfModel, act: &mut HfUiActions) {
        if self.hf.files_loading && self.hf.sel_repo == m.id {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(egui::RichText::new("加载文件…").size(11.5).color(t::text_mute()));
            });
        } else if !self.hf.files_err.is_empty() && self.hf.sel_repo == m.id {
            ui.label(
                egui::RichText::new(&self.hf.files_err)
                    .size(11.5)
                    .color(t::danger()),
            );
        } else {
            let matched: Vec<&hf::HfFile> = self.hf
                .files
                .iter()
                .filter(|f| self.hf.format.matches(&f.path, &m.id))
                .collect();
            // v1.7.12：仓库内的视觉投影器（mmproj）单独列出，供用户
            // 识别「该模型支持图片识别」，并可单独下载。
            let mmproj: Vec<&hf::HfFile> = self.hf
                .files
                .iter()
                .filter(|f| hf::is_mmproj_file(&f.path))
                .collect();
            if matched.is_empty() && mmproj.is_empty() {
                ui.label(
                    egui::RichText::new("该格式无匹配文件")
                        .size(11.5)
                        .color(t::text_mute()),
                );
            }
            for f in matched {
                // 主模型行：点击下载 → handle_main_download（可能弹「一并下载」）。
                if let Some(dl) = self.hf_file_row(ui, &m.id, f) {
                    act.pending_dl = Some(dl);
                }
            }
            if !mmproj.is_empty() {
                ui.add_space(t::S2);
                ui.label(
                    egui::RichText::new("视觉投影器（图片识别）")
                        .size(10.5)
                        .strong()
                        .color(t::accent()),
                );
                for f in &mmproj {
                    // mmproj 单独点击 = 直接下载该文件（它就是投影器本身）。
                    if let Some(dl) = self.hf_file_row(ui, &m.id, f) {
                        act.pending_mmproj_dl = Some(dl);
                    }
                }
            }
        }
    }

    /// 闭包外统一执行累积动作（顺序与拆前一致）。
    fn apply_hf_actions(&mut self, act: HfUiActions) {
        if let Some(repo) = act.pending_toggle {
            if self.hf.sel_repo == repo {
                self.hf.sel_repo.clear();
                self.hf.files.clear();
                self.hf.files_err.clear();
            } else {
                self.hf.sel_repo = repo.clone();
                self.spawn_hf_files(&repo);
            }
        }
        // 主模型下载：经 handle_main_download（可能先弹「是否一并下载 mmproj」）。
        if let Some((repo, file)) = act.pending_dl {
            self.handle_main_download(repo, file);
        }
        // mmproj 单独下载：直接入队（它就是投影器，无「一并下载」语义）。
        if let Some((repo, file)) = act.pending_mmproj_dl {
            self.enqueue_hf_download(vec![(repo, file)]);
        }
        if act.go_models {
            self.core.tab = Tab::Models;
            self.refresh();
        }
    }

    /// ---- 下载进度 / 结果 ----
    fn hf_download_progress(&mut self, ui: &mut egui::Ui) {
        let dl = crate::app::lock_progress(&self.hf.dl).clone();
        let mut go_models = false;
        if dl.running {
            t::card_titled(
                ui,
                "正在下载",
                None,
                |ui| {
                    if t::tool_button(ui, "取消") {
                        self.hf.dl_cancel.store(true, Ordering::Relaxed);
                        // v1.7.12：取消当前下载时清空后续队列，避免自动跳下一个文件。
                        self.hf.dl_queue.clear();
                    }
                },
                |ui| {
                    ui.label(
                        egui::RichText::new(format!("{} · {}", dl.repo, dl.file))
                            .size(12.5)
                            .color(t::text()),
                    );
                    ui.add_space(t::S2);
                    let (frac, percent, detail) =
                        format_dl_progress(dl.done, dl.total, dl.speed);
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(ui.available_width())
                            .text(percent),
                    );
                    ui.add_space(t::S2);
                    ui.label(
                        egui::RichText::new(detail)
                            .size(11.5)
                            .color(t::text_mute()),
                    );
                },
            );
        } else if !dl.msg.is_empty() {
            let c = if dl.ok { t::success() } else { t::danger() };
            ui.label(egui::RichText::new(&dl.msg).size(12.5).color(c));
            if dl.ok {
                ui.add_space(t::S2);
                if ui
                    .add_sized(
                        [120.0, 28.0],
                        egui::Button::new(egui::RichText::new("去模型与服务").size(12.0)),
                    )
                    .clicked()
                {
                    go_models = true;
                }
            }
        }
        if go_models {
            self.core.tab = Tab::Models;
            self.refresh();
        }
    }

    /// v1.7.12：主模型下载时检测到未下载的 mmproj → 弹「是否一并下载」确认框。
    /// 三选一（是，一起下载 / 仅下载主模型 / 取消），窗口无关闭按钮，必须明确选择。
    fn hf_mmproj_prompt(&mut self, ui: &mut egui::Ui) {
        let Some((repo, main_file, mmproj_file)) = self.hf.pending_mmproj_prompt.clone() else {
            return;
        };
        let mmproj_base = mmproj_file.rsplit('/').next().unwrap_or(&mmproj_file);
        let mut chosen: Option<bool> = None; // Some(true)=一并, Some(false)=仅主模型
        let mut cancelled = false;
        egui::Window::new("下载视觉投影器？")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.set_min_width(320.0);
                ui.label(
                    egui::RichText::new("该模型附带视觉投影器（图片识别所需）：")
                        .size(12.5)
                        .color(t::text()),
                );
                ui.add_space(t::S2);
                ui.label(
                    egui::RichText::new(mmproj_base)
                        .size(12.0)
                        .monospace()
                        .color(t::accent()),
                );
                ui.add_space(t::S3);
                ui.label(
                    egui::RichText::new("是否一并下载视觉投影器，以启用图片识别？")
                        .size(11.5)
                        .color(t::text_mute()),
                );
                ui.add_space(t::S4);
                ui.horizontal(|ui| {
                    if t::primary_button(ui, "是，一起下载", 128.0) {
                        chosen = Some(true);
                    }
                    if t::tool_button(ui, "仅下载主模型") {
                        chosen = Some(false);
                    }
                    if t::tool_button(ui, "取消") {
                        cancelled = true;
                    }
                });
            });
        if let Some(both) = chosen {
            self.hf.pending_mmproj_prompt = None;
            if both {
                self.enqueue_hf_download(vec![(repo.clone(), main_file), (repo, mmproj_file)]);
            } else {
                self.enqueue_hf_download(vec![(repo, main_file)]);
            }
        } else if cancelled {
            self.hf.pending_mmproj_prompt = None;
        }
    }
}
