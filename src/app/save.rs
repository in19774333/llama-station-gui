//! 配置落盘：命令通道 + 真正的写盘（S6-2）。
//!
//! 背景：`src/ui/mod.rs` 从 S3 起就立着「本目录不得出现副作用」的规矩，但
//! `persist()`（磁盘写）一直留在渲染函数里，7 处。egui 是立即模式，`ui.add()`
//! 的点击判定发生在渲染通道内，于是「点一下 → 当场写盘」把 IO 抖进了绘制帧。
//!
//! 现在分工是：
//! - 渲染层只调 [`crate::app::StationApp::request_save`] 登记意图（`SaveRequest`）；
//! - [`crate::app::StationApp::drain_saves`] 在 `tick` 里、**渲染之前**落盘一次，
//!   再把结果按各自的 `slot` 回填成提示。
//!
//! 语义没变：`config` 的改动仍在点击当帧完成（界面立刻反映），保存的内容仍是
//! 同一份全量快照；只有「写磁盘」这个副作用的时机从绘制中挪到了帧首。
//!
//! **为什么从 `app.rs` 分出来**：`app.rs` 已顶到 1500 行硬线；且「保存」这件事
//! 有独立的一套东西（命令类型、写盘后端、结果文案）值得一个独立入口。

use super::StationApp;
use crate::state::{SaveRequest, SaveSlot};

impl StationApp {
    /// v1.7.0（P1）：统一配置落盘入口——失败时记录日志，避免静默吞错。
    /// 返回 Result 供需要用户可见反馈的调用点使用。
    pub(crate) fn persist(&self) -> Result<(), String> {
        match self.config.save() {
            Ok(()) => Ok(()),
            Err(e) => {
                eprintln!("[config] 保存失败：{}", e);
                Err(e)
            }
        }
    }
    /// S6-2：渲染层登记一次「保存配置」意图（**不落盘**）。
    ///
    /// 渲染函数里所有 `persist()` 都换成它。真正的 `config.save()` 由
    /// [`StationApp::drain_saves`] 在 `tick` 里执行——于是 `src/ui/*.rs` 恢复
    /// 「无副作用」，而点击当帧的 `config` 改动照旧立刻生效（界面无延迟）。
    pub(crate) fn request_save(&mut self, req: SaveRequest) {
        self.pending_saves.push(req);
    }

    /// S6-2：落盘一次，再把结果按各自 `slot` 回填成提示。
    ///
    /// 为什么一帧只写一次：`config.save()` 写的是 `self.config` 的**全量快照**，
    /// 同一帧内连点两个开关，两次写的字节完全相同。合并成一次既省 IO，也不改变
    /// 结果——每条请求的提示仍逐条给（成功文案各不同，失败则各报各的前缀）。
    pub(super) fn drain_saves(&mut self) {
        if self.pending_saves.is_empty() {
            return;
        }
        let reqs = std::mem::take(&mut self.pending_saves);
        let saved = self.persist();
        self.apply_save_results(&reqs, &saved);
    }

    /// S6-2：把「落盘结果 + 攒下的请求」翻成用户可见提示（**纯状态机，不碰磁盘**）。
    ///
    /// 落盘结果由参数注入，因此这条逻辑可以完全离线测试——否则每测一次保存文案
    /// 就要往 `target/debug/deps/config.json` 真写一次。
    pub(super) fn apply_save_results(&mut self, reqs: &[SaveRequest], saved: &Result<(), String>) {
        for req in reqs {
            let msg = match saved {
                Ok(()) => req.ok.clone(),
                Err(e) => Some(format!("{}{}{}", req.err_prefix, e, req.err_suffix)),
            };
            let Some(msg) = msg else { continue };
            match req.slot {
                SaveSlot::GuideApi => self.guide.api_msg = msg,
                SaveSlot::Guide => self.guide.msg = msg,
                SaveSlot::EditSave => self.edit.save_msg = msg,
                SaveSlot::CoreOp => self.core.op_msg = msg,
            }
        }
    }

}
