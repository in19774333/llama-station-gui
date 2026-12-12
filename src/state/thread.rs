//! 裸线程基建（S6-1 从 `state/mod.rs` 搬出，纯搬迁）。
//!
//! 目前只有 [`PanicGuard`] 与它的配套文案提取函数。抽出来是因为它们与「状态数据」
//! 「并发闸门」都无关：任何不走 `NetHub::spawn` 闸门的裸线程都要用它。

use super::*;

/// S4-1：裸线程（不走 `NetHub::spawn` 闸门）的 panic 兜底。
///
/// S5-4：从 `app.rs` 下沉到此处——它是纯线程基础设施，与 `NetHub`/`SlotGuard`
/// 同属「后台线程治理」，留在 UI 壳里只会让 `app.rs` 越堆越厚。
///
/// 用法：放在线程闭包的**首行**。正常退出时 `Drop` 什么都不做；一旦闭包 panic，
/// `Drop` 在展开过程中执行清理闭包并把结果回传，避免「线程静默死亡 → 进度条/按钮
/// 永久停在进行中」。比 `catch_unwind` 包住整个闭包体的改动面小得多。
pub(crate) struct PanicGuard<C: FnOnce() -> WorkerResult> {
    tx: std::sync::mpsc::Sender<WorkerResult>,
    ctx: egui::Context,
    on_panic: Option<C>,
}

impl<C: FnOnce() -> WorkerResult> PanicGuard<C> {
    pub(crate) fn new(tx: std::sync::mpsc::Sender<WorkerResult>, ctx: egui::Context, on_panic: C) -> Self {
        Self { tx, ctx, on_panic: Some(on_panic) }
    }
}

impl<C: FnOnce() -> WorkerResult> Drop for PanicGuard<C> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        if let Some(f) = self.on_panic.take() {
            let _ = self.tx.send(f());
        }
        self.ctx.request_repaint();
    }
}

/// S0-2 / S4-1：从 panic payload 提取可读文案（`panic!("{}")` 为 String，`panic!("x")` 为 &str）。
///
/// 放在 `state` 是因为 [`NetHub::spawn`] 需要它；`app::worker_panic_message`
/// 再基于此生成用户可见的中文提示。
pub(crate) fn panic_payload_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "未知异常".to_string())
}

