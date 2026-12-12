//! 纯文案格式化（S1-2）。
//!
//! 本模块只把状态数据转成展示字符串/进度标量，不依赖 `self`、不接触 `egui::Ui`、
//! 不做 IO。所有规则从 `app.rs` 原样搬入，零行为变化；新增单测可离线覆盖边界。

use crate::hf;
use crate::model_meta as mm;

/// 按**字符**（非字节）截断，避免把中文/emoji 切成非法 UTF-8。
///
/// 超限时在末尾追加 `…`（占一个字符），因此结果最多为 `max_chars` 个字符。
pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out.replace('\n', " ")
}

/// HF 搜索结果卡片标题：`可见数 / 总数 个` 或 `总数 个`（过滤关闭时）。
pub(crate) fn hf_result_title(visible: usize, total: usize, filter_no_match: bool) -> String {
    if filter_no_match {
        format!("{} / {} 个", visible, total)
    } else {
        format!("{} 个", total)
    }
}

/// 模型列表行的两段纯文案：`(按字符截断的模型名, 体积文本)`。
///
/// 模型名含中文/emoji 时必须按字符截断；体积沿用 `mm::fmt_mb_gb`，
/// 与搬入前 `truncate_text(&m.name, max_chars)` + `mm::fmt_mb_gb(m.size_mb)` 完全一致。
pub(crate) fn format_model_meta_line(name: &str, max_chars: usize, size_mb: u64) -> (String, String) {
    (truncate_chars(name, max_chars), mm::fmt_mb_gb(size_mb))
}

/// 下载进度展示三元组：`(0..=1 进度, "xx.x%" 文本, "已下载 / 总量 · 速度" 明细)`。
///
/// `total == 0` 表示服务端未给 Content-Length：进度视为 0、总量显示「未知」，
/// 与搬入前 `ui_hf_download` 的分支逐字一致。
pub(crate) fn format_dl_progress(done: u64, total: u64, speed: f64) -> (f32, String, String) {
    let frac = if total > 0 {
        (done as f32 / total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let percent = format!("{:.1}%", frac * 100.0);
    let speed_txt = if speed > 0.0 {
        format!("{}/s", hf::fmt_size(speed as u64))
    } else {
        "计算中…".to_string()
    };
    let total_txt = if total > 0 {
        hf::fmt_size(total)
    } else {
        "未知".to_string()
    };
    let detail = format!("{} / {} · {}", hf::fmt_size(done), total_txt, speed_txt);
    (frac, percent, detail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s1_hf_result_title_toggles_visible_count() {
        assert_eq!(hf_result_title(3, 10, true), "3 / 10 个");
        assert_eq!(hf_result_title(10, 10, true), "10 / 10 个");
        assert_eq!(hf_result_title(3, 10, false), "10 个", "关闭过滤时不显示可见数");
    }

    #[test]
    fn s1_format_model_meta_line_handles_chinese_and_size() {
        let (name, size) = format_model_meta_line("中文repo标题测试超长", 4, 5 * 1024);
        assert_eq!(name, "中文re…", "按字符截断，不得切出非法 UTF-8");
        assert_eq!(size, "5.0 GB");
        let (short, small) = format_model_meta_line("model.gguf", 20, 512);
        assert_eq!(short, "model.gguf");
        assert_eq!(small, "512 MB");
    }

    #[test]
    fn s1_format_dl_progress_boundaries() {
        let (f0, p0, d0) = format_dl_progress(0, 100, 0.0);
        assert!((f0 - 0.0).abs() < 1e-6);
        assert_eq!(p0, "0.0%");
        assert_eq!(d0, "0 B / 100 B · 计算中…");

        let (f50, p50, _) = format_dl_progress(50, 100, 512.0);
        assert!((f50 - 0.5).abs() < 1e-6);
        assert_eq!(p50, "50.0%");

        let (f100, p100, _) = format_dl_progress(200, 100, 0.0);
        assert!((f100 - 1.0).abs() < 1e-6, "done 超 total 时进度必须 clamp");
        assert_eq!(p100, "100.0%");
    }

    #[test]
    fn s1_format_dl_progress_unknown_total() {
        let (frac, percent, detail) = format_dl_progress(1234, 0, 1024.0);
        assert!((frac - 0.0).abs() < 1e-6, "无 Content-Length 时进度为 0");
        assert_eq!(percent, "0.0%");
        assert_eq!(detail, "1 KB / 未知 · 1 KB/s");
    }

    #[test]
    fn s1_truncate_chars_utf8_and_newline() {
        assert_eq!(truncate_chars("中文内容", 2), "中文…");
        assert_eq!(truncate_chars("😀😃😄", 2), "😀😃…");
        assert_eq!(truncate_chars("ab", 5), "ab", "不超限时不追加省略号");
        assert_eq!(truncate_chars("a\nb", 5), "a b", "换行归一化为空格");
        assert_eq!(truncate_chars("", 3), "");
    }
}
