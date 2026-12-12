//! 并发闸门 / worker 线程复用 / 状态刷新在途去重（S4-1 + S5-3 的单测，S6-1 纯搬迁）。

use super::*;

// ---------- S4-1：并发闸门 + 状态刷新在途去重（14 例） ----------

/// 测试用 NetHub：不需要真实窗口，`egui::Context::default()` 即可。
fn hub() -> NetHub {
    NetHub::new(eframe::egui::Context::default())
}

/// 等待条件成立（最多 2s），避免用固定 sleep 造成偶发失败。
fn wait_until(mut f: impl FnMut() -> bool) -> bool {
    for _ in 0..2000 {
        if f() {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

/// `MAX_SLOTS` 是常量契约：4。改这个数会改变全局并发上限，必须显式改测试。
#[test]
fn s4_gate_max_slots_is_four() {
    assert_eq!(NetHub::MAX_SLOTS, 4);
}

/// 并发 8：闸门保证同时运行的 worker 不超过 4 个（观测峰值）。
#[test]
fn s4_gate_limits_peak_concurrency_to_max() {
    use std::sync::atomic::AtomicUsize;
    let h = hub();
    let peak = Arc::new(AtomicUsize::new(0));
    for _ in 0..8 {
        let peak2 = peak.clone();
        let h2_slots_probe = h.slots.clone();
        h.spawn(move || {
            // 进入任务时记录当前占用，随后停留一小会儿制造重叠。
            let cur = h2_slots_probe.load(Ordering::SeqCst);
            peak2.fetch_max(cur, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(20));
            WorkerResult::Stopped("ok".into())
        });
    }
    // 8 个任务全部完成后，在途数必须归零（不泄漏配额）。
    assert!(
        wait_until(|| h.busy_slots() == 0),
        "全部任务结束后在途槽位必须归零，实际 {}",
        h.busy_slots()
    );
    assert!(
        peak.load(Ordering::SeqCst) <= NetHub::MAX_SLOTS,
        "并发峰值 {} 超过上限 {}",
        peak.load(Ordering::SeqCst),
        NetHub::MAX_SLOTS
    );
    assert_eq!(h.slots.load(Ordering::SeqCst), 0);
}

/// 第 5 个任务必须等到有槽位释放才进入（不能 5 个同时跑）。
#[test]
fn s5_spawn_does_not_block_when_saturated() {
    let h = hub();
    let entered = Arc::new(AtomicUsize::new(0));
    let start = std::time::Instant::now();
    for _ in 0..4 {
        let entered2 = entered.clone();
        h.spawn(move || {
            entered2.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(30));
            WorkerResult::Stopped("ok".into())
        });
    }
    // 前 4 个已经占满：第 5 个 spawn 必须**立刻返回**（入队），不得阻塞调用线程。
    let entered3 = entered.clone();
    h.spawn(move || {
        entered3.fetch_add(1, Ordering::SeqCst);
        WorkerResult::Stopped("ok".into())
    });
    assert!(
        start.elapsed() < std::time::Duration::from_millis(50),
        "S5-3：满载时 spawn 不得阻塞调用线程，实际耗时 {:?}",
        start.elapsed()
    );
    assert!(wait_until(|| h.busy_slots() == 0), "最终必须全部归还槽位");
    assert_eq!(entered.load(Ordering::SeqCst), 5, "5 个任务都必须真正执行（不丢任务）");
}

/// panic 的 worker 也必须归还槽位（SlotGuard 的 Drop 在展开时执行）。
#[test]
fn s4_gate_releases_slot_on_panic() {
    let h = hub();
    h.spawn(|| panic!("boom-in-gate"));
    assert!(wait_until(|| h.busy_slots() == 0), "panic 后槽位必须归还");
    // 并且 panic 被转成 WorkerPanicked 回传（不静默死亡）。
    let rx = h.rx.as_ref().expect("测试 hub 自带接收端");
    let got = rx.recv_timeout(std::time::Duration::from_secs(2));
    match got {
        Ok(WorkerResult::WorkerPanicked(msg)) => assert!(msg.contains("boom-in-gate"), "{}", msg),
        other => panic!("panic 必须转成 WorkerPanicked，实际 {:?}", other.map(|r| gen_kind_of(&r))),
    }
}

/// 正常任务：结果原样回传，槽位归还。
#[test]
fn s4_gate_delivers_result_and_releases() {
    let h = hub();
    h.spawn(|| WorkerResult::Stopped("done".into()));
    let rx = h.rx.as_ref().expect("接收端");
    match rx.recv_timeout(std::time::Duration::from_secs(2)) {
        Ok(WorkerResult::Stopped(m)) => assert_eq!(m, "done"),
        other => panic!("必须收到 Stopped，实际 {:?}", other.is_ok()),
    }
    assert!(wait_until(|| h.busy_slots() == 0));
}

/// 空任务连续 20 次：不得泄漏槽位（回归"配额被吃光导致永久等待"）。
#[test]
fn s4_gate_many_spawns_do_not_leak_slots() {
    let h = hub();
    for _ in 0..20 {
        h.spawn(|| WorkerResult::Stopped(String::new()));
    }
    assert!(wait_until(|| h.busy_slots() == 0), "20 次 spawn 后必须归零");
    assert_eq!(h.pending_len(), 0, "20 个任务量级不该有任何排队残留");
}

/// QA（S4 独立回归）→ S5-3 改写：满载路径的真实压测。
///
/// **S5-3 刻意改变了这条路径的契约**，本用例随之改写而不是删除：
/// QA 原版锁的是「满 4 槽后调用线程让步等待 ≥300ms、超时**超额放行**」；
/// S5-3 按 QA 自己的建议（「可接受但可优化」）去掉了阻塞与超额放行，
/// 改为「入队 + worker 线程复用」。原版四件事里 ①③④ 原封保留，②与新契约
/// 直接冲突（新契约明确**不允许**在途数超过 `MAX_SLOTS`），故替换为
/// 「不阻塞 + 排队不丢 + 并发仍然封顶」。
#[test]
fn qa_s4_gate_overflow_still_runs_and_returns_quota() {
    use std::sync::atomic::AtomicUsize;
    let h = hub();
    let done = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));

    // 4 个长任务占满全部槽位。
    for _ in 0..NetHub::MAX_SLOTS {
        let done2 = done.clone();
        let probe2 = h.slots.clone();
        let peak2 = peak.clone();
        h.spawn(move || {
            peak2.fetch_max(probe2.load(Ordering::SeqCst), Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(300));
            done2.fetch_add(1, Ordering::SeqCst);
            WorkerResult::Stopped(String::new())
        });
    }
    assert_eq!(
        h.busy_slots(),
        NetHub::MAX_SLOTS,
        "前置条件：4 次 spawn 后槽位必须已满"
    );

    // 第 5、6 个：满载时 spawn **必须立刻返回**并进队列（不阻塞、不丢弃）。
    let t0 = std::time::Instant::now();
    for _ in 0..2 {
        let done3 = done.clone();
        let probe3 = h.slots.clone();
        let peak3 = peak.clone();
        h.spawn(move || {
            peak3.fetch_max(probe3.load(Ordering::SeqCst), Ordering::SeqCst);
            done3.fetch_add(1, Ordering::SeqCst);
            WorkerResult::Stopped(String::new())
        });
    }
    let enqueue_cost = t0.elapsed();
    assert!(
        enqueue_cost < std::time::Duration::from_millis(50),
        "S5-3：满载时 spawn 不得阻塞调用线程（S4 会卡 400ms），实际 {:?}",
        enqueue_cost
    );
    assert!(
        h.pending_len() > 0 || done.load(Ordering::SeqCst) > 0,
        "满载提交的任务必须进了队列（或被已空闲的 worker 立刻接手），不能凭空消失"
    );

    // ①③④：全部任务都要真正执行、一个都不许丢，且结束后配额归零。
    assert!(
        wait_until(|| done.load(Ordering::SeqCst) == NetHub::MAX_SLOTS + 2),
        "{} 个任务必须全部真正执行（不丢任务），实际 {}",
        NetHub::MAX_SLOTS + 2,
        done.load(Ordering::SeqCst)
    );
    assert!(
        wait_until(|| h.busy_slots() == 0),
        "排队任务的槽位也必须归还，实际残留 {}",
        h.busy_slots()
    );
    assert!(wait_until(|| h.pending_len() == 0), "队列必须被清空");

    // ②（新）：并发**永远**不超过 MAX_SLOTS——这是替换掉「超额放行」的核心。
    let observed = peak.load(Ordering::SeqCst);
    assert!(
        observed <= NetHub::MAX_SLOTS,
        "并发必须被封顶在 {}，实际观测到 {}",
        NetHub::MAX_SLOTS,
        observed
    );
}

/// 在途去重：第一次 `begin_status` 成功，第二次被拒；`end_status` 后可再次发起。
#[test]
fn s4_begin_status_dedupes_then_reopens() {
    let h = hub();
    assert!(h.begin_status(), "首次必须允许");
    assert!(!h.begin_status(), "在途期间必须拒绝第二个");
    h.end_status();
    assert!(h.begin_status(), "收尾后必须允许再次发起");
}

/// 过期结果也要解除在途标记（否则刷新会永久停摆）。
#[test]
fn s4_end_status_clears_even_for_stale() {
    let h = hub();
    assert!(h.begin_status());
    // 模拟"结果过期但仍要 end_status"的 handler 顺序
    h.end_status();
    assert!(h.begin_status(), "过期结果收尾后在途标记必须已清");
}

/// S4-2b：解码在途时禁止发送，核销后恢复；下溢不得 panic。
///
/// 这是 S4-2「把解码搬进 worker」引入的退化的哨兵：若没人拦，用户选完大图
/// 立刻点发送，那张图会被静默丢掉，而文本照发——消息内容不再等价。
#[test]
fn s4_decoding_guard_blocks_send_until_cleared() {
    let mut c = ChatState {
        history: Vec::new(),
        input: String::new(),
        temperature: 0.7,
        chat_scroll: false,
        pending_images: Vec::new(),
        pending_decodes: 0,
    };
    assert!(!c.send_blocked_by_decoding(), "无在途解码时不得拦截发送");

    c.pending_decodes += 1;
    c.pending_decodes += 1;
    assert!(c.send_blocked_by_decoding(), "两张图在解码，必须拦截");

    // 每个 ImageDecoded 只核销一次（成功/失败都要走这里）
    c.pending_decodes = c.pending_decodes.saturating_sub(1);
    assert!(c.send_blocked_by_decoding(), "还剩一张时必须继续拦截");
    c.pending_decodes = c.pending_decodes.saturating_sub(1);
    assert!(!c.send_blocked_by_decoding(), "全部回来后才放行");

    // 多用一次 saturating_sub 也不能下溢成 usize::MAX（否则发送永久禁用）
    c.pending_decodes = c.pending_decodes.saturating_sub(1);
    assert_eq!(c.pending_decodes, 0);
    assert!(!c.send_blocked_by_decoding());
}

/// S5-3：`drain_pending` 真的会把队列里的任务派出去（不是摆设）。
///
/// 这里直接把任务塞进队列来构造「队列非空 + 槽位空闲」这个状态——正常
/// `spawn` 不会留下它（抢不到槽位才入队，入队时槽位必然占满），但它是
/// 「worker 刚判断队列为空、随即有人入队、然后 worker 退出」那个竞态的终态。
#[test]
fn s5_drain_pending_dispatches_queued_job() {
    let h = hub();
    let ran = Arc::new(AtomicUsize::new(0));
    let r = ran.clone();
    h.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(Box::new(move || {
            r.fetch_add(1, Ordering::SeqCst);
            WorkerResult::Stopped("queued".into())
        }));
    assert_eq!(h.pending_len(), 1, "前置条件：队列里有 1 个任务");
    assert_eq!(h.busy_slots(), 0, "前置条件：槽位全空");

    h.drain_pending();

    assert!(
        wait_until(|| ran.load(Ordering::SeqCst) == 1),
        "drain_pending 必须把排队任务派发并执行"
    );
    assert!(wait_until(|| h.busy_slots() == 0), "派发后槽位必须归还");
    assert!(wait_until(|| h.pending_len() == 0), "队列必须清空");
}

/// S5-3：满载时 `drain_pending` 既不派发（不超额）也不丢任务（放回队首）。
#[test]
fn s5_drain_pending_keeps_job_when_still_saturated() {
    let h = hub();
    let release = Arc::new(AtomicBool::new(false));
    for _ in 0..NetHub::MAX_SLOTS {
        let r = release.clone();
        h.spawn(move || {
            while !r.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            WorkerResult::Stopped(String::new())
        });
    }
    assert_eq!(h.busy_slots(), NetHub::MAX_SLOTS, "前置条件：满载");

    h.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(Box::new(|| WorkerResult::Stopped(String::new())));
    h.drain_pending();

    assert_eq!(h.pending_len(), 1, "满载时 drain 不得把任务弄丢");
    assert_eq!(
        h.busy_slots(),
        NetHub::MAX_SLOTS,
        "满载时 drain 不得超额派发"
    );

    release.store(true, Ordering::SeqCst);
    assert!(wait_until(|| h.busy_slots() == 0), "释放后槽位必须归还");
    assert!(
        wait_until(|| h.pending_len() == 0),
        "槽位释放后排队任务必须被消费，实际残留 {}",
        h.pending_len()
    );
}

/// QA（S5 最终验收）：队列**不重不漏**——逐任务编号计数。
///
/// 工程师的 40 任务用例只断言「一共跑了 40 次」（`done == 40`），而
/// "某个任务被执行两次 + 另一个被跳过"这个组合**净额同样是 40**，
/// 用总计数根本发现不了。这里给每个任务编号并逐号断言"恰好一次"，
/// 才真正证明队列没丢任务、worker 复用没重复领取（pop 与 push_front 都在锁内）。
#[test]
fn qa_s5_queue_runs_each_job_exactly_once() {
    const N: usize = 100;
    let h = hub();
    let hits: Arc<Vec<AtomicUsize>> =
        Arc::new((0..N).map(|_| AtomicUsize::new(0)).collect());
    for i in 0..N {
        let hits2 = hits.clone();
        h.spawn(move || {
            hits2[i].fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(1));
            WorkerResult::Stopped(String::new())
        });
    }
    assert!(
        wait_until(|| {
            h.drain_pending();
            (0..N).all(|i| hits[i].load(Ordering::SeqCst) >= 1)
        }),
        "{} 个任务必须全部被派发执行",
        N
    );
    // 再放一会儿并继续 drain：若存在「同一任务被两个消费者各跑一次」，
    // 计数会在这里冒成 2，而不是被总量断言掩盖。
    std::thread::sleep(std::time::Duration::from_millis(150));
    h.drain_pending();
    for i in 0..N {
        assert_eq!(
            hits[i].load(Ordering::SeqCst),
            1,
            "任务 {} 必须恰好执行一次（0=丢了，>1=被重复领取）",
            i
        );
    }
    assert!(wait_until(|| h.busy_slots() == 0), "配额必须归零");
    assert!(wait_until(|| h.pending_len() == 0), "队列必须清空");
}

/// S5-3：40 个任务（10 倍于上限）一个都不许丢，且结束后配额与队列全归零。
///
/// 等条件时顺带调 `drain_pending`，与生产里 `StationApp::tick` 每帧调它一致：
/// 线程复用是快路径，每帧 drain 是兜住「worker 恰好全部退出」竞态的保底。
/// 只靠复用而不 drain 的话，测试会偶发失败——那正是生产里必须有 drain 的原因。
#[test]
fn s5_many_queued_jobs_all_run_and_quota_returns() {
    let h = hub();
    let done = Arc::new(AtomicUsize::new(0));
    for _ in 0..40 {
        let d = done.clone();
        h.spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(3));
            d.fetch_add(1, Ordering::SeqCst);
            WorkerResult::Stopped(String::new())
        });
    }
    assert!(
        wait_until(|| {
            h.drain_pending();
            done.load(Ordering::SeqCst) == 40
        }),
        "40 个任务必须全部执行（不丢任务），实际完成 {}",
        done.load(Ordering::SeqCst)
    );
    assert!(wait_until(|| h.busy_slots() == 0), "配额必须归零");
    assert!(wait_until(|| h.pending_len() == 0), "队列必须清空");
}