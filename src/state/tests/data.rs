//! 数据子状态与世代号过期判定（S2 的单测，S6-1 纯搬迁）。

use super::*;

// ---- 1~5：5 个种类的世代号过期矩阵 ----

#[test]
fn s2_status_stale_matrix() {
    // (当前世代号, 结果携带的世代号, 期望「已过期」)
    let table = [(0u64, 0u64, false), (1, 0, true), (0, 1, true), (7, 7, false), (9, 8, true)];
    for (cur, got, want) in table {
        let mut m = Machine::new();
        m.net.status_gen = cur;
        assert_eq!(m.net.stale(GenKind::Status, got), want, "cur={cur} got={got}");
    }
}

#[test]
fn s2_hf_query_stale_matrix() {
    let table = [(0u64, 0u64, false), (2, 1, true), (2, 2, false), (3, 5, true)];
    for (cur, got, want) in table {
        let mut m = Machine::new();
        m.net.hf_query_gen = cur;
        assert_eq!(m.net.stale(GenKind::HfQuery, got), want, "cur={cur} got={got}");
    }
}

#[test]
fn s2_hf_files_stale_matrix() {
    let table = [(0u64, 0u64, false), (4, 3, true), (4, 4, false), (1, 0, true)];
    for (cur, got, want) in table {
        let mut m = Machine::new();
        m.net.hf_files_gen = cur;
        assert_eq!(m.net.stale(GenKind::HfFiles, got), want, "cur={cur} got={got}");
    }
}

#[test]
fn s2_hf_detect_stale_matrix() {
    let table = [(0u64, 0u64, false), (5, 4, true), (5, 5, false), (2, 3, true)];
    for (cur, got, want) in table {
        let mut m = Machine::new();
        m.net.hf_detect_gen = cur;
        assert_eq!(m.net.stale(GenKind::HfDetect, got), want, "cur={cur} got={got}");
    }
}

#[test]
fn s2_hf_precheck_stale_matrix() {
    let table = [(0u64, 0u64, false), (6, 5, true), (6, 6, false), (0, 1, true)];
    for (cur, got, want) in table {
        let mut m = Machine::new();
        m.net.hf_precheck_gen = cur;
        assert_eq!(m.net.stale(GenKind::HfPrecheck, got), want, "cur={cur} got={got}");
    }
}

// ---- 6~10：跨种类 / 回绕 / 请求接替 / 在途标志 ----

#[test]
fn s2_fresh_state_accepts_gen_zero() {
    let m = Machine::new();
    for kind in GATED {
        assert!(!m.net.stale(kind, 0), "初始世代号应为 0：{kind:?}");
        assert_eq!(*gen_of(&m.net, kind), 0, "初始世代号应为 0：{kind:?}");
    }
}

fn gen_of(net: &NetHub, kind: GenKind) -> &u64 {
    match kind {
        GenKind::Status => &net.status_gen,
        GenKind::HfQuery => &net.hf_query_gen,
        GenKind::HfFiles => &net.hf_files_gen,
        GenKind::HfDetect => &net.hf_detect_gen,
        GenKind::HfPrecheck => &net.hf_precheck_gen,
    }
}

#[test]
fn s2_stale_has_no_cross_kind_talk() {
    // 逐个种类自增，只有自己会过期；其余 4 个种类的在途结果不受影响。
    for bumped in GATED {
        let mut m = Machine::new();
        m.start(bumped);
        for other in GATED {
            let want_stale = other == bumped;
            assert_eq!(
                m.net.stale(other, 0),
                want_stale,
                "自增 {bumped:?} 后 {other:?} 的过期判定错误"
            );
        }
    }
}

#[test]
fn s2_stale_survives_gen_wraparound() {
    // wrapping_add 回绕后，旧世代（u64::MAX）必须判为过期，新世代（0）不得误判。
    for kind in GATED {
        let mut m = Machine::new();
        *gen_mut(&mut m.net, kind) = u64::MAX;
        let new_gen = m.start(kind);
        assert_eq!(new_gen, 0, "回绕后应为 0：{kind:?}");
        assert!(m.net.stale(kind, u64::MAX), "回绕前的世代应过期：{kind:?}");
        assert!(!m.net.stale(kind, 0), "回绕后的世代应有效：{kind:?}");
    }
}

#[test]
fn s2_second_request_supersedes_first() {
    for kind in GATED {
        let mut m = Machine::new();
        let first = m.start(kind);
        assert!(m.accept(kind, first));
        let second = m.start(kind);
        assert!(m.accept(kind, second), "最新一代必须被接受：{kind:?}");
        assert!(!m.accept(kind, first), "上一代必须被判过期：{kind:?}");
    }
}

#[test]
fn s2_stale_result_keeps_in_flight_flags() {
    // 契约：过期判定是纯观察，不能顺带复位忙碌标志——复位只发生在「结果生效」之后。
    for kind in [
        GenKind::HfQuery,
        GenKind::HfFiles,
        GenKind::HfDetect,
        GenKind::HfPrecheck,
    ] {
        let mut m = Machine::new();
        let first = m.start(kind);
        let second = m.start(kind);
        assert!(!m.accept(kind, first), "上一代应过期：{kind:?}");
        assert!(m.in_flight(kind), "新请求仍在途，忙碌标志不得被复位：{kind:?}");
        assert!(m.accept(kind, second), "最新一代应生效：{kind:?}");
    }
    // Status 无忙碌标志：过期判定同样不得改动世代号本身。
    let mut m = Machine::new();
    let first = m.start(GenKind::Status);
    let second = m.start(GenKind::Status);
    assert!(m.net.stale(GenKind::Status, first));
    assert_eq!(m.net.status_gen, second, "过期判定不得推进世代号");
}

// ---- 11~15：discard_stale（切源收尾） ----

/// 造一个「有一堆在途/已展示旧源数据」的 hf 状态。
fn hf_with_stale_data() -> HfState {
    let mut hf = HfState::new();
    hf.searching = true;
    hf.detecting = true;
    hf.files_loading = true;
    hf.search_msg = "正在搜索「旧」…".to_string();
    hf.files_err = "× 旧源超时".to_string();
    hf.results = vec![model("Old/Repo")];
    hf.files = vec![file("old.gguf")];
    hf.prechecked.insert("Old/Repo".to_string(), true);
    hf.files_cache.insert("Old/Repo".to_string(), vec![file("old.gguf")]);
    hf.precheck_total = 3;
    hf.precheck_done = 2;
    hf
}

#[test]
fn s2_discard_stale_clears_busy_flags() {
    let mut hf = hf_with_stale_data();
    hf.discard_stale();
    assert!(!hf.searching);
    // 注意：`detecting` 不归 discard_stale 管（切源不动探测请求，保持既有语义）。
    assert!(hf.detecting, "discard_stale 不得改动 detecting");
    assert!(!hf.files_loading);
    assert!(hf.files_err.is_empty(), "旧源错误必须清掉");
}

#[test]
fn s2_discard_stale_clears_result_caches() {
    let mut hf = hf_with_stale_data();
    hf.discard_stale();
    assert!(hf.results.is_empty(), "旧源搜索结果必须清掉");
    assert!(hf.files.is_empty(), "旧源文件列表必须清掉");
    assert!(hf.prechecked.is_empty(), "旧源格式判定必须清掉");
}

#[test]
fn s2_discard_stale_zeroes_precheck_counters() {
    let mut hf = hf_with_stale_data();
    hf.discard_stale();
    assert_eq!(hf.precheck_total, 0);
    assert_eq!(hf.precheck_done, 0);
}

#[test]
fn s2_discard_stale_preserves_user_selection() {
    let mut hf = hf_with_stale_data();
    hf.query = "qwen".to_string();
    hf.sel_repo = "New/Repo".to_string();
    hf.source = hf::RepoSource::HfMirror;
    hf.format = hf::HfFormat::Gguf;
    hf.filter_no_match = false;
    hf.dl_queue.push_back(("A/B".to_string(), "a.gguf".to_string()));
    hf.pending_mmproj_prompt = Some(("A/B".into(), "a.gguf".into(), "mmproj.gguf".into()));
    hf.discard_stale();
    assert_eq!(hf.query, "qwen", "关键词属于用户输入，不得被清");
    assert_eq!(hf.sel_repo, "New/Repo", "当前展开的仓库不得被清");
    assert_eq!(hf.source, hf::RepoSource::HfMirror);
    assert_eq!(hf.format, hf::HfFormat::Gguf);
    assert!(!hf.filter_no_match);
    assert_eq!(hf.dl_queue.len(), 1, "下载队列是用户意图，不得被清");
    assert!(hf.pending_mmproj_prompt.is_some(), "待确认提示不得被清");
}

#[test]
fn s2_discard_stale_is_idempotent() {
    let mut hf = hf_with_stale_data();
    hf.discard_stale();
    let once = (
        hf.searching,
        hf.files_loading,
        hf.search_msg.clone(),
        hf.files_err.clone(),
        hf.results.len(),
        hf.precheck_done,
    );
    hf.discard_stale();
    let twice = (
        hf.searching,
        hf.files_loading,
        hf.search_msg.clone(),
        hf.files_err.clone(),
        hf.results.len(),
        hf.precheck_done,
    );
    assert_eq!(once, twice, "重复收尾必须稳定（可重入）");
}

// ---- 16~18：finish_busy / 变体世代归属 ----

#[test]
fn s2_finish_busy_matrix() {
    // Busy 的每个非 None 变体都要能归位（含幂等的 None → None）。
    for start in [Busy::Starting, Busy::Stopping, Busy::Chatting, Busy::None] {
        let mut core = CoreState::new(Tab::Models, 1000);
        core.busy = start;
        core.finish_busy();
        assert_eq!(core.busy, Busy::None, "finish_busy 未归位：{start:?}");
    }
}

#[test]
fn s2_finish_busy_leaves_other_fields() {
    let mut core = CoreState::new(Tab::Models, 1000);
    core.busy = Busy::Chatting;
    core.op_msg = "√ 保留".to_string();
    core.last_refresh = "12:00:00".to_string();
    core.log_follow = false;
    core.finish_busy();
    assert_eq!(core.busy, Busy::None);
    assert_eq!(core.op_msg, "√ 保留", "finish_busy 只动 busy");
    assert_eq!(core.last_refresh, "12:00:00");
    assert!(!core.log_follow);
    // 幂等
    core.finish_busy();
    assert_eq!(core.busy, Busy::None);
}

#[test]
fn s2_worker_result_gen_gating_is_exhaustive() {
    // 5 个带世代号的变体 → 对应 GenKind；其余 8 个变体不参与世代判定。
    let gated = [
        (
            WorkerResult::StatusRefreshed(0, ServiceStatus::default()),
            GenKind::Status,
        ),
        (WorkerResult::HfSearched(0, Ok(Vec::new())), GenKind::HfQuery),
        (
            WorkerResult::HfFiles(0, "a/b".to_string(), Ok(Vec::new())),
            GenKind::HfFiles,
        ),
        (
            WorkerResult::HfSourceDetected(
                0,
                hf::SourceProbe {
                    chosen: hf::RepoSource::ModelScope,
                    statuses: Vec::new(),
                },
            ),
            GenKind::HfDetect,
        ),
        (
            WorkerResult::HfPreChecked(0, "a/b".to_string(), Ok(Vec::new())),
            GenKind::HfPrecheck,
        ),
    ];
    for (r, want) in gated {
        assert_eq!(gen_kind_of(&r), Some(want), "世代归属错误");
    }
    let ungated = [
        WorkerResult::Started(Ok(1)),
        WorkerResult::Stopped("s".to_string()),
        WorkerResult::Chat(Ok("c".to_string())),
        WorkerResult::Applied(Box::new(Ok(Config::default()))),
        WorkerResult::Restarted(Ok("r".to_string())),
        WorkerResult::Rollback(Err("x".to_string())),
        WorkerResult::AutoEnabled(Ok((1, "m".to_string()))),
        WorkerResult::ConnTested(ConnOutcome::Ok("ok".to_string())),
        WorkerResult::WorkerPanicked("boom".to_string()),
    ];
    for r in ungated {
        assert_eq!(gen_kind_of(&r), None, "非世代变体不得参与过期判定");
    }
}

// ---------- QA-S2：切源与过期结果的整链独立验证（不复用工程师断言顺序） ----------

/// 独立复现「搜索在途 → 用户切源 → 新一轮搜索 → 旧世代结果迟到」整链：
/// (a) 切源后按钮可重试（searching=false）且旧结果清空；
/// (b) 旧世代结果到达必须判过期，且**不得**清掉新一代在途 busy；
/// (c) 新世代结果到达才复位 busy。
#[test]
fn qa_s2_switch_source_midsearch_chain() {
    let mut m = Machine::new();

    // 1) 第一轮搜索在途（gen=1）
    let first = m.start(GenKind::HfQuery);
    assert!(m.hf.searching, "首轮搜索应置位 busy");

    // 2) 已展示旧源结果后，用户切源：世代自增 + discard_stale（复刻 app 切源块）
    m.hf.results = vec![model("Old/Repo")];
    m.hf.files = vec![file("old.gguf")];
    *gen_mut(&mut m.net, GenKind::HfQuery) = first.wrapping_add(1);
    m.hf.discard_stale();

    // (a) 切源后可重试 + 旧结果清空
    assert!(!m.hf.searching, "切源后搜索按钮必须恢复可点");
    assert!(m.hf.results.is_empty(), "旧源结果必须清空");
    assert!(m.hf.files.is_empty(), "旧源文件列表必须清空");
    // discard_stale 不碰 files_cache / detecting（与 S1 内联收尾一致）
    assert!(m.hf.files_cache.is_empty(), "初始无缓存，discard 后仍应空");

    // 3) 新一轮搜索在途（gen=2）
    let second = m.start(GenKind::HfQuery);
    assert_eq!(second, first.wrapping_add(2));
    assert!(m.hf.searching, "新一轮搜索重新置位 busy");

    // (b) 旧世代（first）结果迟到：判过期，且不得误清新一代 busy
    assert!(!m.accept(GenKind::HfQuery, first), "旧世代结果必须过期");
    assert!(m.hf.searching, "过期结果不得误清新一代的在途 busy");

    // (c) 新世代（second）结果到达：接受后才复位 busy（复刻 handler 分支）
    if m.accept(GenKind::HfQuery, second) {
        m.hf.searching = false;
    }
    assert!(!m.hf.searching, "新世代结果生效后 busy 应复位");
}
