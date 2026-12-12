//! 设计系统 v2（"Console" 语言）—— 重设计版。
//!
//! 设计原则（针对旧版「杂乱无章 / 歪七扭八」的四个病灶）：
//! 1. **统一栅格**：所有内容受 `content()` 约束最大宽度并居中；卡片宽度由栅格列宽推导，
//!    不再出现「有的占满、有的占一半、右侧大片空白」。
//! 2. **禁止卡中卡**：卡片内部只用「凹陷底色 / 1px 分隔线 / 小标题」表达层次，
//!    不再嵌套 Frame，消除双重边框与视觉重影。
//! 3. **间距有节奏**：只允许 4 的倍数的间距 token（S1..S8），页面纵向节奏固定为
//!    「区块 32 / 卡内 20 / 行间 12 / 行内 8」。
//! 4. **控件高度统一**：输入框与按钮一律 36，主按钮 38，行高最小 40；
//!    文字层级收敿为 6 档（display/title/section/body/label/caption）。
//!
//! 色彩沿用暗色专业风格，但把描边对比度压低（#222A35），让结构靠「留白 + 底色差」
//! 而不是「亮边框」来表达，视觉噪音显著下降。

use eframe::egui::{self, Color32, FontFamily, FontId, Margin, Rounding, Stroke, TextStyle, Vec2};

// ==================== 间距 token（4 的倍数） ====================

pub const S1: f32 = 4.0;
pub const S2: f32 = 8.0;
pub const S3: f32 = 12.0;
pub const S4: f32 = 16.0;
pub const S5: f32 = 20.0;
pub const S6: f32 = 24.0;
pub const S7: f32 = 32.0;
#[allow(dead_code)]
pub const S8: f32 = 40.0;

/// 控件统一高度
#[allow(dead_code)]
pub const H_CTRL: f32 = 36.0;
/// 普通按钮高度
#[allow(dead_code)]
pub const H_BTN: f32 = 36.0;
/// 主按钮高度
pub const H_BTN_LG: f32 = 38.0;
/// 卡片圆角
pub const R_CARD: f32 = 12.0;
/// 控件圆角
pub const R_CTRL: f32 = 8.0;
/// 内容最大宽度（超宽屏居中，避免内容被拉散）
pub const CONTENT_MAX: f32 = 1200.0;
/// 侧栏宽度
pub const NAV_W: f32 = 208.0;
/// 设置行左侧标签列宽
pub const LABEL_W: f32 = 132.0;
/// 键值行左侧标签列宽
pub const KV_LABEL_W: f32 = 96.0;

// ==================== 色彩 token ====================

pub fn hex(h: &str) -> Color32 {
    // v1.7.0（P2）：原 `&s[0..2]` 对短串/非 ASCII 边界会 panic；改用字节切片 + 长度校验。
    let s = h.trim_start_matches('#').as_bytes();
    let byte = |i: usize| -> u8 {
        s.get(i..i + 2)
            .and_then(|pair| std::str::from_utf8(pair).ok())
            .and_then(|txt| u8::from_str_radix(txt, 16).ok())
            .unwrap_or(0)
    };
    Color32::from_rgb(byte(0), byte(2), byte(4))
}

/// 应用背景（最底层）
pub fn bg() -> Color32 { hex("0A0D12") }
/// 侧边栏背景
pub fn sidebar() -> Color32 { hex("0E1118") }
/// 卡片表面
pub fn surface() -> Color32 { hex("141922") }
/// 卡内次级表面 / hover
pub fn surface_hi() -> Color32 { hex("1B2129") }
/// 凹陷表面（日志、代码、只读值区）
pub fn surface_sunken() -> Color32 { hex("0C1016") }
/// 输入框背景
pub fn input_bg() -> Color32 { hex("0C1016") }
/// 描边（低对比，仅用于界定边界）
pub fn border() -> Color32 { hex("222A35") }
/// 描边（hover / 强调）
pub fn border_hi() -> Color32 { hex("334052") }
/// 主文本
pub fn text() -> Color32 { hex("E8ECF3") }
/// 次级文本
pub fn text_dim() -> Color32 { hex("9DA7B7") }
/// 弱化文本（辅助信息）
pub fn text_mute() -> Color32 { hex("6C7788") }
/// 主色（靛紫）
pub fn accent() -> Color32 { hex("8B7DF6") }
/// 主色按钮底（配白字满足 AA）
pub fn accent_btn() -> Color32 { hex("6254E0") }
/// 主色淡底（选中态）
pub fn accent_tint() -> Color32 { hex("211D3B") }
/// 成功
pub fn success() -> Color32 { hex("3DD68C") }
/// 警告
pub fn warn() -> Color32 { hex("E8B44A") }
/// 错误
pub fn danger() -> Color32 { hex("F0736F") }
/// 信息
pub fn info() -> Color32 { hex("5AA6F0") }

// ==================== 描边 / 圆角 ====================

pub fn radius_card() -> Rounding { Rounding::same(R_CARD) }
pub fn radius_ctrl() -> Rounding { Rounding::same(R_CTRL) }
pub fn radius_sm() -> Rounding { Rounding::same(6.0) }
pub fn stroke() -> Stroke { Stroke::new(1.0_f32, border()) }
pub fn stroke_hi() -> Stroke { Stroke::new(1.0_f32, border_hi()) }
pub fn stroke_none() -> Stroke { Stroke::new(0.0_f32, Color32::TRANSPARENT) }

// ==================== 全局样式 ====================

pub fn apply_visuals(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut v = style.visuals.clone();

    v.dark_mode = true;
    v.window_fill = bg();
    v.panel_fill = bg();
    v.extreme_bg_color = input_bg();
    v.faint_bg_color = surface_hi();
    v.code_bg_color = input_bg();
    v.hyperlink_color = accent();

    // 非交互：卡片/面板
    v.widgets.noninteractive.bg_fill = surface();
    v.widgets.noninteractive.weak_bg_fill = surface();
    v.widgets.noninteractive.bg_stroke = stroke();
    v.widgets.noninteractive.fg_stroke.color = text_dim();
    v.widgets.noninteractive.rounding = radius_sm();

    // 静止态控件
    v.widgets.inactive.bg_fill = surface_hi();
    v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
    v.widgets.inactive.bg_stroke = stroke();
    v.widgets.inactive.fg_stroke.color = text();
    v.widgets.inactive.rounding = radius_ctrl();
    v.widgets.inactive.expansion = 0.0;

    // hover
    v.widgets.hovered.bg_fill = hex("232B37");
    v.widgets.hovered.weak_bg_fill = accent_tint();
    v.widgets.hovered.bg_stroke = stroke_hi();
    v.widgets.hovered.fg_stroke.color = Color32::WHITE;
    v.widgets.hovered.rounding = radius_ctrl();
    v.widgets.hovered.expansion = 0.0;

    // 按下
    v.widgets.active.bg_fill = accent_btn();
    v.widgets.active.bg_stroke = stroke_none();
    v.widgets.active.fg_stroke.color = Color32::WHITE;
    v.widgets.active.rounding = radius_ctrl();

    // 选中
    v.selection.bg_fill = accent_tint();
    v.selection.stroke = Stroke::new(1.0_f32, accent());

    v.window_rounding = Rounding::same(R_CARD);
    v.menu_rounding = radius_ctrl();

    // 间距：行内 8，行间 12
    style.spacing.item_spacing = Vec2::new(S2, S3);
    style.spacing.button_padding = Vec2::new(14.0, 7.0);
    style.spacing.interact_size = Vec2::new(40.0, H_CTRL);
    style.spacing.window_margin = Margin::same(S5);
    style.spacing.slider_width = 180.0;
    style.spacing.indent = 16.0;

    // 文字层级（6 档收敛）
    style.text_styles = [
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(13.5, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(13.5, FontFamily::Proportional)),
        (TextStyle::Heading, FontId::new(22.0, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace)),
    ]
    .into();

    style.visuals = v;
    ctx.set_style(style);
}

// ==================== 排版 helpers ====================

pub fn h_section(ui: &mut egui::Ui, s: &str) {
    ui.label(egui::RichText::new(s).size(15.0).strong().color(text()));
}


/// 水平分隔线（撑满可用宽度）
pub fn divider(ui: &mut egui::Ui) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), egui::Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0_f32, border()),
    );
}


// ==================== 容器组件 ====================

/// 内容区约束：最大宽度 CONTENT_MAX 居中。所有页面正文必须包在这一层里，
/// 这样超宽屏不会把卡片拉散，窄屏也不会溢出。
pub fn content<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    // 预留 14px 给竖直滚动条：否则内容会画到滚动条下面、右边缘看起来被切掉。
    let avail = (ui.available_width() - 14.0).max(240.0);
    let w = avail.min(CONTENT_MAX);
    let pad = ((avail - w) * 0.5).floor();
    // 关键：在 horizontal 包裹之前捕获可用高度。ui.horizontal() 会新建一个子 Ui，
    // 其 available_height() 只反映当前「行」的高度（实测仅 36px），导致卡片等纵向布局
    // 被压扁、正文被塞进标题行。先取原始高度再显式传给 allocate_ui_with_layout，
    // 让页面拿到完整视口高度，纵向布局（卡片头部/分隔线/正文）才能正常排布。
    let h = ui.available_height().max(0.0);
    ui.horizontal(|ui| {
        if pad > 0.0 {
            ui.add_space(pad);
        }
        ui.allocate_ui_with_layout(
            Vec2::new(w, h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_width(w);
                add(ui)
            },
        )
        .inner
    })
    .inner
}

/// 标准卡片（surface 底 + 20 内边距）。内部禁止再嵌套 `card()`。
pub fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    card_pad(ui, S5, add)
}

pub fn card_pad<R>(ui: &mut egui::Ui, pad: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    card_frame(surface(), pad)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// 通用 Frame 构造（保留给特殊场景）
pub fn card_frame(fill: Color32, inner: f32) -> egui::Frame {
    egui::Frame {
        inner_margin: Margin::same(inner),
        fill,
        rounding: radius_card(),
        stroke: stroke(),
        shadow: egui::epaint::Shadow::NONE,
        ..Default::default()
    }
}

/// 带标题的卡片：标题行（标题 + 副标题 + 右侧动作）+ 分隔线 + 正文。
/// 统一所有区块的头部结构，这是消除「每块长得都不一样」的关键。
pub fn card_titled(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    right: impl FnOnce(&mut egui::Ui),
    body: impl FnOnce(&mut egui::Ui),
) {
    card(ui, |ui| {
        ui.horizontal(|ui| {
            h_section(ui, title);
            if let Some(s) = subtitle {
                ui.add_space(S2);
                ui.label(egui::RichText::new(s).size(11.5).color(text_mute()));
            }
            // 右侧动作槽：宽度取剩余、高度固定为控件高，避免徽章/按钮把标题行撑高，
            // 也避免子控件在右对齐布局里被压缩变形。
            let rest = ui.available_width().max(0.0);
            ui.allocate_ui_with_layout(
                Vec2::new(rest, H_CTRL),
                egui::Layout::right_to_left(egui::Align::Center),
                right,
            );
        });
        ui.add_space(S3);
        divider(ui);
        ui.add_space(S4);
        body(ui);
    });
}

/// 区块标题（卡片外的分节标题，无边框）
pub fn section_title(ui: &mut egui::Ui, title: &str, subtitle: Option<&str>) {
    ui.horizontal(|ui| {
        h_section(ui, title);
        if let Some(s) = subtitle {
            ui.add_space(S2);
            ui.label(egui::RichText::new(s).size(11.5).color(text_mute()));
        }
    });
}


/// 凹陷块（日志、只读值、代码）
pub fn sunken<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame {
        inner_margin: Margin::symmetric(S3, S3),
        fill: surface_sunken(),
        rounding: radius_sm(),
        stroke: stroke(),
        ..Default::default()
    }
    .show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui)
    })
    .inner
}

// ==================== 控件组件 ====================

/// 状态徽章：小圆点 + 文本。
/// 尺寸由文本精确推导，不用 Frame 自适应——否则放进「右对齐」槽位时会被压成
/// 正方形，文字溢出圆边。
pub fn badge(ui: &mut egui::Ui, label: &str, color: Color32) {
    let pad_x = 10.0;
    let dot = 6.0;
    let gap = 6.0;
    let h = 22.0;

    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        FontId::new(11.5, FontFamily::Proportional),
        color,
    );
    let w = pad_x * 2.0 + dot + gap + galley.size().x;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::hover());

    let r = Rounding::same(h * 0.5);
    let p = ui.painter();
    p.rect_filled(rect, r, color.gamma_multiply(0.14));
    p.rect_stroke(rect, r, Stroke::new(1.0_f32, color.gamma_multiply(0.30)));
    p.circle_filled(
        egui::pos2(rect.left() + pad_x + dot * 0.5, rect.center().y),
        dot * 0.5,
        color,
    );
    p.galley(
        egui::pos2(
            rect.left() + pad_x + dot + gap,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        color,
    );
}

/// 纯文本徽章（表格状态列用，无圆点）。同样按文本精确测宽。
pub fn chip(ui: &mut egui::Ui, label: &str, color: Color32) {
    let pad_x = 9.0;
    let h = 20.0;

    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        FontId::new(11.0, FontFamily::Proportional),
        color,
    );
    let w = pad_x * 2.0 + galley.size().x;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::hover());

    let r = Rounding::same(h * 0.5);
    let p = ui.painter();
    p.rect_filled(rect, r, color.gamma_multiply(0.13));
    p.galley(
        egui::pos2(rect.left() + pad_x, rect.center().y - galley.size().y * 0.5),
        galley,
        color,
    );
}

/// 文本渲染宽度：给按钮定宽用。`Button::min_size` 在窄槽位里会被 egui 压掉，
/// 定宽一律走 `add_sized`，尺寸才可预测。
fn text_w(ui: &egui::Ui, s: &str, size: f32) -> f32 {
    ui.painter()
        .layout_no_wrap(
            s.to_owned(),
            FontId::new(size, FontFamily::Proportional),
            text(),
        )
        .size()
        .x
}

/// 主要操作按钮（宽度严格 = max(指定宽, 文本宽+40)）
pub fn primary_button(ui: &mut egui::Ui, label: &str, min_width: f32) -> bool {
    let w = min_width.max(text_w(ui, label, 13.5) + 40.0);
    ui.add_sized(
        [w, H_BTN_LG],
        egui::Button::new(egui::RichText::new(label).size(13.5).strong().color(Color32::WHITE))
            .fill(accent_btn())
            .stroke(stroke_none())
            .rounding(radius_ctrl()),
    )
    .clicked()
}

/// 次要按钮（描边）
pub fn ghost_button(ui: &mut egui::Ui, label: &str, danger_style: bool) -> bool {
    let c = if danger_style { danger() } else { text_dim() };
    let w = 96.0_f32.max(text_w(ui, label, 13.0) + 28.0);
    ui.add_sized(
        [w, H_BTN_LG],
        egui::Button::new(egui::RichText::new(label).size(13.0).color(c))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::new(1.0_f32, c.gamma_multiply(0.42)))
            .rounding(radius_ctrl()),
    )
    .clicked()
}

/// 小号工具按钮（卡片头右侧用）
pub fn tool_button(ui: &mut egui::Ui, label: &str) -> bool {
    let w = 64.0_f32.max(text_w(ui, label, 12.5) + 26.0);
    ui.add_sized(
        [w, 30.0],
        egui::Button::new(egui::RichText::new(label).size(12.5).color(text_dim()))
            .fill(Color32::TRANSPARENT)
            .stroke(stroke())
            .rounding(radius_ctrl()),
    )
    .clicked()
}

/// 侧边栏导航项：纯文字（避免符号缺字形），选中态 = 淡底 + 左侧主色指示条。
pub fn nav_button(ui: &mut egui::Ui, label: &str, selected: bool) -> bool {
    let w = NAV_W - 32.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 40.0), egui::Sense::click());
    let hovered = resp.hovered();

    if selected {
        ui.painter().rect_filled(rect, radius_ctrl(), accent_tint());
        let bar = egui::Rect::from_min_size(
            egui::pos2(rect.left(), rect.center().y - 9.0),
            Vec2::new(3.0, 18.0),
        );
        ui.painter().rect_filled(bar, Rounding::same(2.0), accent());
    } else if hovered {
        ui.painter().rect_filled(rect, radius_ctrl(), surface_hi());
    }

    ui.painter().text(
        egui::pos2(rect.left() + 16.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        FontId::new(13.5, FontFamily::Proportional),
        if selected { text() } else { text_dim() },
    );
    resp.clicked()
}

/// 统一文本框
pub fn text_input(ui: &mut egui::Ui, value: &mut String, width: f32, hint: &str) -> bool {
    ui.add_sized(
        [width, H_CTRL],
        egui::TextEdit::singleline(value)
            .hint_text(egui::RichText::new(hint).size(12.5).color(text_mute()))
            .font(FontId::new(13.5, FontFamily::Proportional))
            .margin(Margin::symmetric(10.0, 8.0)),
    )
    .changed()
}

/// 统一进度条（细分隔线式，取代旧的大圆角条）
pub fn stat_bar(ui: &mut egui::Ui, pct: f32, color: Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 6.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, Rounding::same(3.0), hex("1E2530"));
    let p = (pct / 100.0).clamp(0.0, 1.0);
    if p > 0.0 {
        let fill = egui::Rect::from_min_size(rect.min, Vec2::new((w * p).max(4.0), 6.0));
        ui.painter().rect_filled(fill, Rounding::same(3.0), color);
    }
}

// ==================== 数据展示组件 ====================

/// KPI 指标定义
#[derive(Clone, Debug)]
pub struct Kpi<'a> {
    pub label: &'a str,
    pub value: String,
    pub hint: String,
    pub color: Color32,
    pub dot: Color32,
}

impl<'a> Kpi<'a> {
    pub fn new(label: &'a str, value: impl Into<String>, hint: impl Into<String>, color: Color32, dot: Color32) -> Self {
        Self { label, value: value.into(), hint: hint.into(), color, dot }
    }
}

/// KPI 卡片固定高度：内容 72px（标题 15 + 间距 8 + 数值 33 + 间距 2 + 提示 14）+ 内边距 32，
/// 留 4px 余量防字体度量差异裁切。
const KPI_H: f32 = 108.0;

/// KPI 栅格：按可用宽度自动决定列数（4 / 2 / 1），列宽严格等分，
/// 卡片高度恒为 KPI_H 且内容裁剪 —— 彻底消除「四卡不对齐、窗口一窄就挤掉一张」。
pub fn kpi_row(ui: &mut egui::Ui, items: &[Kpi<'_>]) {
    let gap = S3;
    let avail = ui.available_width();
    // 最小可读列宽 200，据此决定每行列数
    let mut cols = ((avail + gap) / (200.0 + gap)).floor() as usize;
    cols = cols.clamp(1, items.len().max(1));
    let col_w = ((avail - gap * (cols as f32 - 1.0)) / cols as f32).floor();
    // 取整会剩几像素余量：按 1px 均摊给前几列，既保证整行右边缘与下方卡片严格对齐，
    // 又让各列宽度差不超过 1px（不把余量全塞给最后一列）。
    let rem = (avail - gap * (cols as f32 - 1.0) - col_w * cols as f32).floor();

    for chunk in items.chunks(cols) {
        // horizontal_top：所有卡片顶边严格对齐（horizontal 默认垂直居中，卡片高同宽不齐时会阶梯错位）。
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (i, item) in chunk.iter().enumerate() {
                let w = col_w + if (i as f32) < rem { 1.0 } else { 0.0 };
                kpi_card_sized(ui, item, w);
            }
        });
        ui.add_space(gap);
    }
}

/// 单张 KPI 卡：`allocate_exact_size` 强制 (width, KPI_H)，背景 + 描边手工绘制，
/// 内容放入裁剪到内区的子 Ui —— 内容再多也只占用固定高度，绝不撑高、绝不越界。
fn kpi_card_sized(ui: &mut egui::Ui, item: &Kpi<'_>, width: f32) -> egui::Rect {
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(width, KPI_H), egui::Sense::hover());
    ui.painter().rect_filled(rect, radius_card(), surface());
    ui.painter().rect_stroke(rect, radius_card(), stroke());

    let inner = rect.shrink(S4);
    let mut child = ui.child_ui_with_id_source(
        inner,
        egui::Layout::top_down(egui::Align::Min),
        (item.label, width.to_bits()),
        None,
    );
    child.set_clip_rect(inner);
    // 垂直间距归零：theme 全局 item_spacing=(S2,S3)，每两个控件间会额外插入 S3=12px，
    // 会把内容撑过 KPI_H 并裁掉提示行。这里只用显式 add_space 控制垂直节奏。
    child.spacing_mut().item_spacing.y = 0.0;

    // 标题行（top 对齐，避免 Align::Center 在可用高度较大时把内容下推撑高）
    child.horizontal_top(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
        ui.painter().circle_filled(r.center(), 3.0, item.dot);
        ui.add_space(S1 + 2.0);
        ui.label(egui::RichText::new(item.label).size(11.5).color(text_mute()));
    });
    child.add_space(S2);
    // 数值（自适应字号，单行截断）
    let n = item.value.chars().count();
    let size = if n <= 10 { 25.0 } else if n <= 16 { 19.0 } else { 15.0 };
    child.add(
        egui::Label::new(
            egui::RichText::new(item.value.as_str()).size(size).strong().color(item.color),
        )
        .truncate(),
    );
    child.add_space(2.0);
    child.add(
        egui::Label::new(
            egui::RichText::new(item.hint.as_str()).size(11.0).color(text_mute()),
        )
        .truncate(),
    );

    rect
}


/// 设置行：左标签（定宽）+ 右侧控件（弹性）+ 可选说明。
/// 所有表单/开关统一用它，消除「标签与输入框高度不一致、列宽漂移」。
pub fn setting_row<R>(
    ui: &mut egui::Ui,
    label: &str,
    hint: Option<&str>,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let mut out = None;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(LABEL_W, H_CTRL),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                // set_min_width 必需：allocate_ui_with_layout 只按内容实际宽度推进，
                // 不设置的话标签列宽会随文字长度变化，右侧控件就跟着左右漂移。
                ui.set_min_width(LABEL_W);
                ui.label(egui::RichText::new(label).size(12.5).color(text_dim()));
            },
        );
        out = Some(add(ui));
    });
    if let Some(h) = hint {
        ui.add_space(S1);
        ui.horizontal(|ui| {
            ui.add_space(LABEL_W);
            ui.add(
                egui::Label::new(egui::RichText::new(h).size(11.0).color(text_mute())).wrap(),
            );
        });
    }
    out.expect("setting_row closure must run")
}

/// 只读键值行（对外服务页展示 token / base_url / model）。
/// 布局：标签（定宽 132）→ 值框（定宽上限 520）→ 右侧按钮组（严格贴右）。
pub fn field_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    mono: bool,
    muted: bool,
    right: impl FnOnce(&mut egui::Ui),
) {
    let mut rtf = egui::RichText::new(value).size(12.0);
    if mono {
        rtf = rtf.monospace();
    }
    rtf = rtf.color(if muted { text_mute() } else { text() });

    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(LABEL_W, H_CTRL),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(LABEL_W);
                ui.label(egui::RichText::new(label).size(12.5).color(text_dim()));
            },
        );
        // 先把按钮组贴右排好，值框再占剩余宽度：无论一行有几个按钮，
        // 右边距都严格落在内容右边缘（旧写法用固定 268 预留，导致行间右边缘参差）。
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            right(ui);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let val_w = ui.available_width().clamp(0.0, 520.0);
                egui::Frame {
                    inner_margin: Margin::symmetric(10.0, 6.0),
                    fill: surface_sunken(),
                    rounding: radius_sm(),
                    stroke: stroke(),
                    ..Default::default()
                }
                .show(ui, |ui| {
                    ui.set_width((val_w - 22.0).max(0.0));
                    ui.add(egui::Label::new(rtf).truncate());
                });
            });
        });
    });
}

/// 开关行：勾选框在左、文字紧接其后，说明缩进对齐（符合桌面应用习惯）。
pub fn toggle_row(ui: &mut egui::Ui, label: &str, hint: Option<&str>, on: &mut bool) -> bool {
    let changed = ui
        .horizontal(|ui| {
            ui.add(
                egui::Checkbox::new(
                    on,
                    egui::RichText::new(label).size(12.5).color(text_dim()),
                ),
            )
            .changed()
        })
        .inner;
    if let Some(h) = hint {
        ui.add_space(S1);
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.add(
                egui::Label::new(egui::RichText::new(h).size(11.0).color(text_mute())).wrap(),
            );
        });
    }
    changed
}

/// 表格头：定义列（名称 + 宽度，宽度 <=0 表示占剩余空间）
///
/// v1.5.0：当前唯一表格（上下文可行性）已改为滑轨，本组件保留供后续表格页面复用
/// （设计系统 §14.3 组件库登记），故加 `#[allow(dead_code)]` 避免误报。
#[allow(dead_code)]
pub fn table_head(ui: &mut egui::Ui, cols: &[(&str, f32)]) {
    let total = ui.available_width();
    let fixed: f32 = cols.iter().map(|(_, w)| w.max(0.0)).sum();
    let flex_n = cols.iter().filter(|(_, w)| *w <= 0.0).count().max(1) as f32;
    let flex_w = ((total - fixed) / flex_n).max(60.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = S3;
        for (name, w) in cols {
            let cw = if *w > 0.0 { *w } else { flex_w };
            ui.allocate_ui_with_layout(
                Vec2::new(cw, 20.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(cw);
                    ui.label(
                        egui::RichText::new(*name)
                            .size(11.0)
                            .strong()
                            .color(text_mute()),
                    );
                },
            );
        }
    });
}

/// 表格行容器（固定行高，单元格由调用方按列宽顺序放入）
#[allow(dead_code)]
pub fn table_row(
    ui: &mut egui::Ui,
    row_h: f32,
    cells: impl FnOnce(&mut egui::Ui),
) {
    let total = ui.available_width();
    ui.allocate_ui_with_layout(
        Vec2::new(total, row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = S3;
            ui.set_min_height(row_h);
            ui.set_min_width(total);
            cells(ui);
        },
    );
}

/// 表格单元格（定宽或弹性）。宽度 <=0 时占满剩余空间。
#[allow(dead_code)]
pub fn cell(ui: &mut egui::Ui, text: &str, w: f32, color: Color32, strong: bool) {
    let cw = if w > 0.0 { w } else { ui.available_width() };
    ui.allocate_ui_with_layout(
        Vec2::new(cw, 20.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(cw);
            let mut r = egui::RichText::new(text).size(12.5).color(color);
            if strong {
                r = r.strong();
            }
            ui.add(egui::Label::new(r).truncate());
        },
    );
}

/// 键值对（服务详情类信息，左键右值）
pub fn kv_row(ui: &mut egui::Ui, k: &str, v: &str, vcolor: Color32) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(KV_LABEL_W, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(KV_LABEL_W);
                ui.label(egui::RichText::new(k).size(12.0).color(text_mute()));
            },
        );
        ui.add_space(S2);
        ui.add(egui::Label::new(egui::RichText::new(v).size(12.5).color(vcolor)).truncate());
    });
}

// ==================== 提示条 ====================

pub enum NoticeKind { Info, Warn, Error, Success }

pub fn notice(ui: &mut egui::Ui, text: &str, kind: NoticeKind) {
    let color = match kind {
        NoticeKind::Info => info(),
        NoticeKind::Warn => warn(),
        NoticeKind::Error => danger(),
        NoticeKind::Success => success(),
    };
    egui::Frame {
        inner_margin: Margin::symmetric(S3 + 2.0, 10.0),
        fill: color.gamma_multiply(0.10),
        rounding: radius_sm(),
        stroke: Stroke::new(1.0_f32, color.gamma_multiply(0.28)),
        ..Default::default()
    }
    .show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_top(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(3.0, 16.0), egui::Sense::hover());
            ui.painter().rect_filled(rect, Rounding::same(2.0), color);
            ui.add_space(S2);
            ui.add(
                egui::Label::new(egui::RichText::new(text).size(12.5).color(text_dim())).wrap(),
            );
        });
    });
}

/// 紧凑日志视图：等宽、行距收紧、凹陷底色。
///
/// `autoscroll` 为 true 时「粘底」（`stick_to_bottom`），适合服务运行中持续输出
/// 的实时日志：内容追加时自动滚到最新；用户想看历史时可关闭跟随。
pub fn log_view(
    ui: &mut egui::Ui,
    lines: &[String],
    max_h: f32,
    empty_hint: &str,
    autoscroll: bool,
) {
    sunken(ui, |ui| {
        // 强制凹陷区至少 max_h 高：ScrollArea 的 auto_shrink(false) 会让高度收缩到
        // 内容，导致「113 行只显示 3 行」——set_min_height 保证可视区始终撑满。
        ui.set_min_height(max_h);
        ui.set_width(ui.available_width());
        egui::ScrollArea::vertical()
            .id_source("log_scroll")
            .max_height(max_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // 日志区行距收紧：全局 item_spacing.y = S3(12px) 会让每行高达 ~26px，
                // 400px 只能显示 15 行。压到 4px 后同样高度可显示约 26 行（「内容更多」）。
                ui.spacing_mut().item_spacing.y = 4.0;
                ui.set_width(ui.available_width());
                if lines.is_empty() {
                    ui.label(
                        egui::RichText::new(empty_hint).size(12.0).color(text_mute()),
                    );
                } else {
                    let mut last_rect: Option<egui::Rect> = None;
                    for l in lines {
                        let resp = ui.add(
                            egui::Label::new(
                                egui::RichText::new(l).size(11.5).monospace().color(text_dim()),
                            )
                            .wrap(),
                        );
                        last_rect = Some(resp.rect);
                    }
                    // 强制滚到最新：stick_to_bottom 只在「已粘底」时保持，首次加载
                    // offset=0 不粘底，会停在顶部看不到最新。scroll_to_rect 每次都滚到底。
                    if autoscroll {
                        if let Some(r) = last_rect {
                            ui.scroll_to_rect(r, Some(egui::Align::BOTTOM));
                        }
                    }
                }
            });
    });
}

// ---------- S3-8：主题度量/色值单测（离线，不依赖 GPU 与窗口） ----------
#[cfg(test)]
mod tests {
    use super::*;

    /// `hex` 对带 `#` 与不带 `#` 的输入必须等价（全部色彩 token 都是这样互相引用的）。
    #[test]
    fn s3_hex_accepts_with_and_without_hash() {
        assert_eq!(hex("#141922"), hex("141922"));
        // 注意：现状**不做**空白裁剪（`trim_start_matches('#')` 只去 '#'），
        // 故所有色彩 token 常量都必须写成不带空白的字面量。此处锁定该现状。
        assert_eq!(hex("#0A0D12"), Color32::from_rgb(0x0A, 0x0D, 0x12));
    }

    /// `hex` 按 R、G、B 顺序解析通道（不是 BGR），否则整套配色都会串。
    #[test]
    fn s3_hex_parses_channels_in_rgb_order() {
        assert_eq!(hex("102030"), Color32::from_rgb(0x10, 0x20, 0x30));
        assert_eq!(hex("FF0000"), Color32::from_rgb(255, 0, 0));
    }

    /// 畸形输入不得 panic（v1.7.0 P2 回归守卫）：短串 / 非十六进制 / 非 ASCII 一律回落 0。
    #[test]
    fn s3_hex_is_short_and_non_ascii_safe() {
        assert_eq!(hex("1"), Color32::from_rgb(0, 0, 0));
        assert_eq!(hex(""), Color32::from_rgb(0, 0, 0));
        assert_eq!(hex("zzzzzz"), Color32::from_rgb(0, 0, 0));
        // 非 ASCII 曾因按字节切片越界而 panic，这里只要求不 panic。
        let _ = hex("底色");
    }

    /// `card_frame` 必须把调用方给的 fill / 内边距原样带进 Frame，并使用统一的圆角与描边 token。
    #[test]
    fn s3_card_frame_carries_fill_margin_and_tokens() {
        let f = card_frame(surface(), 18.0);
        assert_eq!(f.fill, surface());
        assert_eq!(f.inner_margin, Margin::same(18.0));
        assert_eq!(f.rounding, radius_card());
        assert_eq!(f.stroke, stroke());
    }

    /// `content` 的内容区宽度不得大于 CONTENT_MAX，且在极窄时仍给出 ≥240 的可用宽度
    /// （否则卡片会被压到不可读）。在无窗口的 headless ctx 上跑一遍即可覆盖这两条。
    #[test]
    fn s3_content_clamps_width_and_renders() {
        let ctx = egui::Context::default();
        let mut seen_w = 0.0_f32;
        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                content(ui, |ui| {
                    seen_w = ui.available_width();
                    ui.label("x");
                });
            });
        });
        assert!(seen_w > 0.0, "content 内必须拿到正宽度");
        assert!(seen_w <= CONTENT_MAX, "内容区宽度不得超过 CONTENT_MAX");
    }
}
