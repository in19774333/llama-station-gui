//! `NetHub` 的并发闸门（S6-1 从 `state/mod.rs` 搬出，纯搬迁）。
//!
//! 职责：限制同时在途的后台 worker 数、满载时**不阻塞调用方**地把任务排队、
//! 用 worker 线程复用而非扩线程来消化队列、以及状态刷新的在途去重。
//!
//! 之所以独立成文件：这块内容的变更原因（并发/死锁/丢任务）与「状态数据长什么样」
//! 完全不同，S4-1 与 S5-3 都在这里动过刀，混在 1400 行的 `mod.rs` 里谁也看不出来。
//!
//! 可见性说明：`impl NetHub` 写在本模块，但 `NetHub` 的私有字段（`slots` /
//! `status_inflight` / `pending`）定义在父模块 `state`。子模块可以访问父模块的
//! 私有项，因此这里能直接读写它们——这也是把闸门拆成**子**模块而不是平级模块的原因。

use super::*;

impl NetHub {
    /// S4-1：并发闸门上限（同时最多 4 个 `spawn` worker）。
    pub(crate) const MAX_SLOTS: usize = 4;

    /// S4-1：当前在途 worker 数（测试与压测用）。
    pub(crate) fn busy_slots(&self) -> usize {
        self.slots.load(Ordering::SeqCst)
    }

    /// S5-3：当前排队等槽位的任务数（仅测试与压测用）。
    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// S5-3：**非阻塞**抢一个槽位——满则返回 `None`，调用线程一步都不等。
    ///
    /// S4-1 的 `acquire` 会在这里让步自旋至多 400ms（QA：「可接受但可优化」）。
    /// 现在改成调用方立刻拿到结论：要么拿到槽位，要么把任务塞进待办队列。
    fn try_acquire(&self) -> Option<SlotGuard> {
        loop {
            let cur = self.busy_slots();
            if cur >= Self::MAX_SLOTS {
                return None;
            }
            // check-then-act 会竞态：必须在 CAS 里比较同一个 `cur`。
            if self
                .slots
                .compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Some(SlotGuard(self.slots.clone()));
            }
        }
    }

    /// S5-3：把任务交给一个**空闲的** worker 线程执行；`guard` 必须由调用方保证已占用。
    ///
    /// worker 循环的意义：这是「线程复用」而不是「线程池扩容」。一个 worker 干完
    /// 手头的活后**继续持有同一个槽位**去接队列里的下一个任务，因此：
    /// - 线程数上限仍然是 `MAX_SLOTS`（S4-1 的初衷不变）；
    /// - 排队任务的启动延迟是一次 `send` 的开销，而不是「等下一帧」；
    /// - 槽位计数完全不用换手（不存在「释放了又被别人抢走」的记账窗口）。
    fn launch(&self, first: Job, guard: SlotGuard) {
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let pending = self.pending.clone();
        std::thread::spawn(move || {
            // `_guard` 在本线程结束（含 panic 展开）时释放槽位。
            let _guard = guard;
            let mut job = first;
            loop {
                let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
                    Ok(r) => r,
                    Err(payload) => {
                        let msg = panic_payload_text(payload.as_ref());
                        // 不用 eprintln!：它会在 stderr 写入失败时 panic，造成捕获后的"二次 panic"。
                        let _ = std::io::Write::write_fmt(
                            &mut std::io::stderr(),
                            format_args!("[worker] 后台任务异常：{}\n", msg),
                        );
                        WorkerResult::WorkerPanicked(msg)
                    }
                };
                if tx.send(result).is_err() {
                    // 接收端已关闭（应用退出）：静默丢弃，避免退出期噪声。
                }
                // 唤醒 UI 立即重绘，不必等待周期性心跳。
                ctx.request_repaint();
                // 复用本线程与本槽位接手下一个待办；队列空才退出（退出时归还槽位）。
                let next = pending.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                match next {
                    Some(j) => job = j,
                    None => break,
                }
            }
        });
    }

    /// S5-3：在后台线程执行任务，带**非阻塞并发闸门**与**panic 隔离**。
    ///
    /// 语义：抢到槽位就立刻起线程跑；抢不到就把任务放进待办队列并**立即返回**。
    /// 队列由两条路径消费，任一条都能保证任务不悬空：
    /// ① 正在跑的 worker 干完手头的活后顺手取走（下一次 `send` 的延迟）；
    /// ② 每帧 `drain_pending`（兜住「worker 刚判断队列为空、随即有人入队」的竞态，
    ///    此时 `_guard` 尚未释放，槽位马上就会空出来）。
    /// 任务只会「晚一点跑」，绝不会被丢弃——丢弃会让 busy 标志永久为 true。
    pub(crate) fn spawn<F>(&self, f: F)
    where
        F: FnOnce() -> WorkerResult + Send + 'static,
    {
        let job: Job = Box::new(f);
        match self.try_acquire() {
            Some(guard) => self.launch(job, guard),
            None => self.pending.lock().unwrap_or_else(|e| e.into_inner()).push_back(job),
        }
    }

    /// S5-3：把待办队列里的任务派给空闲槽位；每帧调一次（`StationApp::tick`）。
    ///
    /// 全部是非阻塞操作，满载时立刻返回。上限 `MAX_SLOTS` 次派发后自然退出，
    /// 不会因为队列很长而长时间占住 UI 线程。
    pub(crate) fn drain_pending(&self) {
        loop {
            let job = self.pending.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let Some(job) = job else { return };
            match self.try_acquire() {
                Some(guard) => self.launch(job, guard),
                None => {
                    // 又满了：放回队首（**不能丢**），等下一次释放或下一帧。
                    self.pending.lock().unwrap_or_else(|e| e.into_inner()).push_front(job);
                    return;
                }
            }
        }
    }

    /// S4-1：状态刷新在途去重——`true` 表示本次允许发起，`false` 表示已有在途请求。
    pub(crate) fn begin_status(&self) -> bool {
        self.status_inflight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    /// S4-1：状态刷新收尾（无论成功、过期还是 panic 都必须调用，否则去重位永久为 true）。
    pub(crate) fn end_status(&self) {
        self.status_inflight.store(false, Ordering::SeqCst);
    }
}

/// S4-1：并发槽位守卫——`Drop` 时把在途计数减一。
///
/// 之所以做成守卫而不是手工 `fetch_sub`：worker 内 `catch_unwind` 只能兜住 panic，
/// 若在 send 之后手动释放，任何提前 return / `?` / panic 路径都会漏减，配额会被永久吃光。
pub(crate) struct SlotGuard(Arc<AtomicUsize>);

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

