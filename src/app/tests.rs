use super::*;
// S4-1：`panic_payload_text` 随 `NetHub::spawn` 迁入 `state`，测试仍按原路径断言。
use crate::state::panic_payload_text;
// S5-4：`recommend_ctx_pure` 下沉到 `model_meta` 后不再经过 `app`，测试显式引入；
// `ModelMeta` 同理（`app.rs` 生产代码已不再需要它，不能为了测试留个无用 import）。
use crate::model_meta::{ctx_fix_button_visible, ModelMeta};
use std::path::PathBuf;

/// 用户真实报错原文（llama-server 400）：必须被识别为「上下文不足」并解出两个数字。
#[test]
fn classify_exceed_context_error_parses_numbers() {
    let body = r#"{"error":{"code":400,"message":"request (53498 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":53498,"n_ctx":8192}}"#;
    match StationApp::classify_conn_error(400, body) {
        ConnOutcome::CtxExceed { prompt_tokens, n_ctx, .. } => {
            assert_eq!(prompt_tokens, 53498);
            assert_eq!(n_ctx, 8192);
        }
        other => panic!("应翻译为上下文不足，实际 {:?}", other),
    }
}

/// 无 JSON 的纯文本报错：用文本兜底解析 n_ctx（request (...) / available context size (...)`）。
#[test]
fn classify_exceed_context_error_falls_back_to_text() {
    let body = "request (4812 tokens) exceeds the available context size (4096 tokens), try increasing it";
    match StationApp::classify_conn_error(400, body) {
        ConnOutcome::CtxExceed { prompt_tokens, n_ctx, .. } => {
            assert_eq!(prompt_tokens, 4812);
            assert_eq!(n_ctx, 4096);
        }
        other => panic!("应翻译为上下文不足，实际 {:?}", other),
    }
}

/// 401 / 403 -> token 不匹配；其他 400 -> 原样展示；5xx -> 原样展示。
#[test]
fn classify_other_statuses() {
    assert!(matches!(StationApp::classify_conn_error(401, ""), ConnOutcome::Auth(_)));
    assert!(matches!(StationApp::classify_conn_error(403, "nope"), ConnOutcome::Auth(_)));
    let other = StationApp::classify_conn_error(400, r#"{"error":"bad request"}"#);
    match other {
        ConnOutcome::Other(s) => assert!(s.contains("400"), "应保留状态码，实际 {}", s),
        o => panic!("普通 400 不应被误判为上下文不足，实际 {:?}", o),
    }
    match StationApp::classify_conn_error(500, "boom") {
        ConnOutcome::Other(s) => assert!(s.contains("500") && s.contains("boom")),
        o => panic!("5xx 应原样展示，实际 {:?}", o),
    }
}

#[test]
fn num_after_and_truncate_helpers() {
    assert_eq!(num_after("request (53498 tokens)", "request ("), Some(53498));
    assert_eq!(num_after("no numbers here", "request ("), None);
    assert_eq!(truncate_text("中文内容", 2), "中文…");
    assert_eq!(truncate_text("ab", 5), "ab");
}

// ---------- R2 修复的纯函数护栏 ----------

#[test]
fn lan_allowed_requires_auth_and_token() {
    assert!(!lan_allowed(false, false), "无鉴权不得放行局域网");
    assert!(!lan_allowed(false, true), "仅 token、未启用鉴权不得放行");
    assert!(!lan_allowed(true, false), "启用鉴权但 token 为空不得放行");
    assert!(lan_allowed(true, true), "鉴权 + token 齐备才放行");
}

#[test]
fn short_modified_keeps_utf8_intact() {
    assert_eq!(short_modified("2026-12-11T08:30:00Z", 10), "2026-12-11");
    // 汉字每个 3 字节：按字符截取不得 panic，且恰好取 3 个。
    assert_eq!(short_modified("中文日期测试", 3), "中文日");
    // emoji 每个 4 字节：取 2 个。
    assert_eq!(short_modified("😀😃😄😁", 2), "😀😃");
    assert_eq!(short_modified("", 10), "");
    assert_eq!(short_modified("abc", 10), "abc", "n 大于字符数时原样返回");
}

#[test]
fn refresh_overflow_preserves_heartbeat_remainder() {
    let period = Duration::from_secs(STATUS_REFRESH_SECS); // 5s
    assert_eq!(refresh_overflow(Duration::from_secs(4), period), Duration::ZERO);
    assert_eq!(refresh_overflow(Duration::from_secs(5), period), Duration::ZERO);
    assert_eq!(refresh_overflow(Duration::from_secs(6), period), Duration::from_secs(1));
    assert_eq!(refresh_overflow(Duration::from_secs(12), period), Duration::from_secs(7));
    // 长时间挂起：调用点会把余数 clamp 到一个周期，避免逐帧补帧风暴。
    assert_eq!(refresh_overflow(Duration::from_secs(3600), period).min(period), period);

    // 模拟 2s 心跳下的真实触发点：保留余数后应为 6/10/16/20…（间隔 4/6 交替，平均 5s）。
    // 用相对 t=0 的虚拟计时器验证算法，无需真实时钟。
    let beat = Duration::from_secs(2);
    let mut timer = Duration::ZERO;
    let mut triggers: Vec<u64> = Vec::new();
    for n in 1..=15u32 {
        let now = beat * n;
        let elapsed = now - timer;
        if elapsed >= period {
            triggers.push(now.as_secs());
            timer = now - refresh_overflow(elapsed, period);
        }
    }
    assert_eq!(triggers, vec![6, 10, 16, 20, 26, 30], "保留余数后触发点应 4/6s 交替");

    // 反证：旧实现（触发后 timer = now）恒为 6s 倍数——证明本修复不是 no-op。
    let mut old_timer = Duration::ZERO;
    let mut old_triggers: Vec<u64> = Vec::new();
    for n in 1..=15u32 {
        let now = beat * n;
        if now - old_timer >= period {
            old_triggers.push(now.as_secs());
            old_timer = now;
        }
    }
    assert_eq!(old_triggers, vec![6, 12, 18, 24, 30]);
    assert_ne!(triggers, old_triggers, "修复必须实际改变触发节奏");
}

// ---------- v1.4.1 / P3-1：一键推荐绝不能给会 OOM 的值 ----------

fn meta_35b_iq3() -> ModelMeta {
    // 真实元数据：41 层 / KV 头 2 / k=v=256 / 训练上下文 1048576 / 29 GB
    ModelMeta {
        arch: "qwen4exp".into(),
        n_layer: 41,
        n_head_kv: 2,
        k_len: 256,
        v_len: 256,
        n_ctx_train: 1048576,
        size_bytes: 29 * 1024 * 1048576,
    }
}

fn meta_08b() -> ModelMeta {
    ModelMeta {
        arch: "qwen35".into(),
        n_layer: 24,
        n_head_kv: 2,
        k_len: 256,
        v_len: 256,
        n_ctx_train: 262144,
        size_bytes: 537 * 1048576,
    }
}

/// 主锁死用例：35B(29 GB) + 6 GB 卡 + agent 实报 pt=53498 ⇒ 推荐值必须是 **0**。
/// 旧实现会算出 need=106996 → 返回 131072（与面板「128K 超出显存」自相矛盾，点下去必 OOM）。
#[test]
fn recommend_ctx_returns_zero_when_no_tier_fits() {
    let m = meta_35b_iq3();
    assert_eq!(
        recommend_ctx_pure(Some(&m), 5000, 512, 53498),
        0,
        "显存放不下时必须返回 0，绝不能给 131072"
    );
    // 即便 token 数很小（need=8192）也不得瞎给：任何档位都放不下就是 0
    assert_eq!(recommend_ctx_pure(Some(&m), 5000, 512, 1), 0);
}

/// 正例：0.8B + 6000 可用 ⇒ 推荐 98304（96K，放得下且留对话余量）。
#[test]
fn recommend_ctx_uses_max_feasible_when_fits() {
    let m = meta_08b();
    assert_eq!(recommend_ctx_pure(Some(&m), 6000, 512, 53498), 98304);
    // 预算收紧 ⇒ 自动退到 48K / 32K
    assert_eq!(recommend_ctx_pure(Some(&m), 3400, 512, 53498), 49152);
    assert_eq!(recommend_ctx_pure(Some(&m), 2600, 512, 53498), 32768);
}

/// 无显存信息（avail=0，非 NVIDIA / nvidia-smi 不可用）时才退化为「≥2N」启发式，
/// 且不得超过模型训练上下文。
#[test]
fn recommend_ctx_falls_back_only_without_vram_info() {
    let m = meta_08b();
    assert_eq!(recommend_ctx_pure(Some(&m), 0, 512, 53498), 131072);
    let mut capped = meta_08b();
    capped.n_ctx_train = 65536;
    assert_eq!(recommend_ctx_pure(Some(&capped), 0, 512, 53498), 65536);
    // 连元数据都没有：同样只是启发式，不得 panic
    assert_eq!(recommend_ctx_pure(None, 0, 512, 53498), 131072);
}

// ---------- v1.4.2：推荐值小于请求 tokens 时不渲染一键按钮 ----------

/// QA 实跑场景锁死：
/// - `0.8B + avail=1400 + reserve=512 + pt=53498` → rec=4096 < pt ⇒ **不渲染按钮**
///   （点了重启后必然再撞同一个 400，且与「请调到 ≥ 2N」文案自相矛盾）；
/// - `4B-Q8 + avail=6000 + reserve=512 + pt=53498` → rec 远小于 pt ⇒ 不渲染；
/// - `0.8B + avail=6000` → rec=98304 ≥ 53498 ⇒ 渲染；
/// - `35B` → rec=0 ⇒ 不渲染（走「无法给出安全推荐值」提示）；
/// - pt=0（服务端未给出 token 数）⇒ 保持旧行为，渲染。
#[test]
fn ctx_fix_button_visibility_rules() {
    // 用真实链路先算 rec，再判可见性，避免测试与实现脱钩
    let m08 = meta_08b();
    let rec_tight = recommend_ctx_pure(Some(&m08), 1400, 512, 53498);
    assert_eq!(rec_tight, 4096, "0.8B + avail=1400 应只能给 4096，实际 {}", rec_tight);
    assert!(
        !ctx_fix_button_visible(rec_tight, 53498),
        "rec({}) < pt(53498) 时不得渲染一键按钮",
        rec_tight
    );

    let m4b = ModelMeta {
        arch: "qwen35".into(),
        n_layer: 32,
        n_head_kv: 4,
        k_len: 256,
        v_len: 256,
        n_ctx_train: 262144,
        size_bytes: 4588 * 1048576,
    };
    let rec_4b = recommend_ctx_pure(Some(&m4b), 6000, 512, 53498);
    assert!(rec_4b > 0 && (rec_4b as u64) < 53498, "4B+6GB 的 rec 应 >0 且 < pt，实际 {}", rec_4b);
    assert!(!ctx_fix_button_visible(rec_4b, 53498));

    let rec_ok = recommend_ctx_pure(Some(&m08), 6000, 512, 53498);
    assert_eq!(rec_ok, 98304);
    assert!(ctx_fix_button_visible(rec_ok, 53498), "98304 ≥ 53498 应渲染按钮");

    let rec_none = recommend_ctx_pure(Some(&meta_35b_iq3()), 5000, 512, 53498);
    assert_eq!(rec_none, 0);
    assert!(!ctx_fix_button_visible(rec_none, 53498), "rec=0 不得渲染按钮");

    // 恰好相等：服务器能装下，允许渲染（判定用 >=）
    assert!(ctx_fix_button_visible(53498, 53498));
    assert!(!ctx_fix_button_visible(53497, 53498));
    // pt 解析失败（0）时保持旧行为，不误伤
    assert!(ctx_fix_button_visible(4096, 0));
}

// ---------- S0-6：护栏单测（全部离线，不依赖网络 / 真实 GPU） ----------

static S0_TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

/// 生成进程内唯一临时路径，避免并行测试互相覆盖。
fn s0_temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = S0_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("llama_s0_{}_{}_{}.{}", tag, std::process::id(), seq, ext))
}

/// worker panic 收尾夹具：与 `StationApp::handle_worker_result` 复用同一纯函数。
struct BusyFixture {
    busy: Busy,
    conn_busy: bool,
    hf_searching: bool,
    hf_files_loading: bool,
    op_msg: String,
}

impl BusyFixture {
    fn all_busy() -> Self {
        Self {
            busy: Busy::Starting,
            conn_busy: true,
            hf_searching: true,
            hf_files_loading: true,
            op_msg: String::new(),
        }
    }

    fn settle_panic(&mut self, payload: &str) {
        settle_busy(&mut BusyFlags {
            busy: &mut self.busy,
            conn_busy: &mut self.conn_busy,
            hf_searching: &mut self.hf_searching,
            hf_files_loading: &mut self.hf_files_loading,
        });
        self.op_msg = worker_panic_message(payload);
    }
}

#[test]
fn s0_image_guard_accepts_small_valid_png() {
    let path = s0_temp_path("image_ok", "png");
    image::RgbImage::from_pixel(64, 32, image::Rgb([12, 34, 56]))
        .save(&path)
        .expect("测试图片应可写入临时目录");
    let (bytes, desc) = image_guard(&path).expect("合法小图应通过守卫");
    assert!(!bytes.is_empty(), "应保留原始字节供发送使用");
    assert_eq!(desc, "64×32");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn s0_image_guard_rejects_over_20mb_file() {
    let path = s0_temp_path("image_big", "png");
    let file = std::fs::File::create(&path).expect("应能创建临时文件");
    file.set_len(MAX_IMAGE_BYTES + 1).expect("应能设置稀疏文件大小");
    drop(file);
    let err = image_guard(&path).expect_err("超过 20MiB 必须被拒绝");
    assert!(err.contains("超过"), "错误信息应说明超限原因：{}", err);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn s0_image_guard_rejects_missing_path() {
    let path = s0_temp_path("image_missing", "png");
    let err = image_guard(&path).expect_err("不存在的路径必须返回错误而非 panic");
    assert!(err.contains("无法读取图片文件"), "实际：{}", err);
}

#[test]
fn s0_image_guard_rejects_oversized_dimensions() {
    let path = s0_temp_path("image_dims", "png");
    image::RgbImage::from_pixel(MAX_IMAGE_DIM + 1, 1, image::Rgb([0, 0, 0]))
        .save(&path)
        .expect("测试图片应可写入临时目录");
    let err = image_guard(&path).expect_err("宽超过 4096 必须被拒绝");
    assert!(err.contains("尺寸"), "错误信息应说明尺寸超限：{}", err);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn s0_ctx_tiers_tail_is_512k_and_1m() {
    assert_eq!(mm::CTX_TIERS.len(), 11);
    assert_eq!(mm::CTX_TIERS[9], 524288);
    assert_eq!(mm::CTX_TIERS[10], 1048576);
    for pair in mm::CTX_TIERS.windows(2) {
        assert!(pair[0] < pair[1], "档位必须严格升序：{:?}", pair);
    }
}

#[test]
fn s0_ctx_slider_ticks_derived_from_ctx_tiers() {
    assert_eq!(TICKS.len(), mm::CTX_TIERS.len() - 1, "4K 低于滑轨下限，不派生为刻度");
    assert_eq!(TICKS[0], 8192);
    assert_eq!(*TICKS.last().expect("刻度非空"), 1048576);
    for (tick, tier) in TICKS.iter().zip(mm::CTX_TIERS.iter().skip(1)) {
        assert_eq!(*tick, *tier as i64, "滑轨刻度必须与 CTX_TIERS 逐项一致");
    }
}

#[test]
fn s0_settle_busy_resets_business_busy() {
    let mut f = BusyFixture::all_busy();
    f.settle_panic("worker exploded");
    assert_eq!(f.busy, Busy::None);
    assert!(!f.op_msg.is_empty(), "panic 必须有用户可见提示");
}

#[test]
fn s0_settle_busy_resets_conn_busy() {
    let mut f = BusyFixture::all_busy();
    f.settle_panic("conn exploded");
    assert!(!f.conn_busy);
    assert!(!f.op_msg.is_empty());
}

#[test]
fn s0_settle_busy_resets_hf_searching() {
    let mut f = BusyFixture::all_busy();
    f.settle_panic("search exploded");
    assert!(!f.hf_searching);
    assert!(!f.op_msg.is_empty());
}

#[test]
fn s0_settle_busy_resets_hf_files_loading() {
    let mut f = BusyFixture::all_busy();
    f.settle_panic("files exploded");
    assert!(!f.hf_files_loading);
    assert!(!f.op_msg.is_empty());
}

#[test]
fn s0_worker_panic_all_flags_settled_and_message_visible() {
    let mut f = BusyFixture::all_busy();
    f.settle_panic("panic payload");
    assert_eq!(f.busy, Busy::None);
    assert!(!f.conn_busy && !f.hf_searching && !f.hf_files_loading);
    assert!(f.op_msg.contains("后台任务异常"));
    assert!(f.op_msg.contains("panic payload"));
    // payload 支持 &str / String / 未知类型三种形态，均不得二次 panic
    assert_eq!(panic_payload_text(&"literal"), "literal");
    assert_eq!(panic_payload_text(&String::from("owned")), "owned");
    assert_eq!(panic_payload_text(&42u32), "未知异常");
}

// ---------- QA 独立回归（S0）：不复用工程师自测，锁死关键反例 ----------

/// QA-S0-2：真实 panic 在 worker 线程内被 catch_unwind 捕获，结果经通道送达，
/// handler 收尾后四个 busy 标志全复位。`spawn_worker` 依赖 egui::Context 与完整
/// StationApp，无法纯离线直接构造；此处 1:1 复刻其 catch_unwind + mpsc +
/// panic_payload_text + settle_busy 链路，spawn_worker 本体另由 git diff 逐行核对。
#[test]
fn qa_s0_worker_panic_end_to_end_isolation() {
    let (tx, rx) = std::sync::mpsc::channel::<WorkerResult>();
    let worker_tx = tx.clone();
    let worker = std::thread::spawn(move || {
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> WorkerResult { panic!("qa-s0-worker-boom") },
        )) {
            Ok(r) => r,
            Err(payload) => WorkerResult::WorkerPanicked(panic_payload_text(payload.as_ref())),
        };
        let _ = worker_tx.send(result);
    });

    // (a) 主测试线程存活 = 未崩溃；(b) panic 后仍收到结构化消息
    let received = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("panic 后仍必须收到 WorkerPanicked，worker 不得静默死亡");
    worker.join().expect("worker 线程不得因未捕获 panic 而崩溃");

    match received {
        WorkerResult::WorkerPanicked(msg) => assert_eq!(msg, "qa-s0-worker-boom"),
        _ => panic!("应收到 WorkerPanicked"),
    }

    // (c) handler 复用同一 settle_busy：四个标志全复位且提示可见
    let mut flags = BusyFixture::all_busy();
    flags.settle_panic("qa-s0-worker-boom");
    assert_eq!(flags.busy, Busy::None);
    assert!(!flags.conn_busy && !flags.hf_searching && !flags.hf_files_loading);
    assert!(flags.op_msg.contains("后台任务异常"));
}

/// QA-S0-5（P2-11 no-op 教训）：派生刻度必须与旧硬编码逐项相同，
/// 否则"看似统一"实则改变了拖拽吸附行为。
#[test]
fn qa_s0_ticks_byte_identical_to_legacy_literals() {
    const LEGACY_TICKS: [i64; 10] = [
        8192, 16384, 32768, 49152, 65536, 98304, 131072, 262144, 524288, 1048576,
    ];
    assert_eq!(TICKS, LEGACY_TICKS, "S0-5 不得改变滑轨吸附档位");
}

/// QA-S0-5 反例：滑轨拖到 1M 后「应用推荐」不得回拉到 256K。
/// 0.8B KV≈48KB/token ⇒ 1M 约需 48GB；给 64GB 预算且模型训练上下文=1M，
/// 推荐值必须落在 1M（若仍用旧 CTX_TIERS/旧 cap 会退回 256K）。
#[test]
fn qa_s0_recommend_can_reach_1m_without_256k_clamp() {
    let mut m = meta_08b();
    m.n_ctx_train = 1048576;
    assert_eq!(mm::max_feasible_ctx(&m, 65536, 512), 1048576);
    assert_eq!(recommend_ctx_pure(Some(&m), 65536, 512, 1), 1048576);

    // 元数据缺失（n_ctx_train=0）时 cap 也应来自 CTX_TIERS 末项，而非写死 256K
    m.n_ctx_train = 0;
    assert_eq!(mm::max_feasible_ctx(&m, 65536, 512), 1048576);

    // 中等显存仍走原有档位，不得因补档位而跳档
    assert_eq!(mm::max_feasible_ctx(&meta_08b(), 6000, 512), 98304);
}

/// QA-S0-4：守卫 Err 时调用方能写出非空 op_msg；成功路径保留原始字节与尺寸描述。
#[test]
fn qa_s0_image_guard_error_message_and_success_bytes() {
    let missing = s0_temp_path("qa_image_missing", "png");
    let err = image_guard(&missing).expect_err("不存在路径必须返回 Err（不得 panic）");
    let op_msg = format!("× 添加图片失败：{}", err);
    assert!(op_msg.contains("无法读取图片文件"), "实际 op_msg：{}", op_msg);

    let ok_path = s0_temp_path("qa_image_ok", "png");
    image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3]))
        .save(&ok_path)
        .expect("测试图片应可写入临时目录");
    let (bytes, desc) = image_guard(&ok_path).expect("合法图片必须通过守卫");
    assert!(!bytes.is_empty(), "成功路径必须保留原始字节供发送");
    assert_eq!(desc, "8×8");
    let _ = std::fs::remove_file(&ok_path);
}

// ---------- S4-6：回归哨兵（纯函数，离线） ----------

/// worker panic 的用户提示：必须带可操作前缀，且超长内容被截断到 200 字符。
#[test]
fn s4_worker_panic_message_prefix_and_truncate() {
    let short = worker_panic_message("索引越界");
    assert!(short.starts_with("× 后台任务异常"), "前缀必须明确：{}", short);
    assert!(short.contains("索引越界"), "必须带上原始 panic 文案：{}", short);
    let long = worker_panic_message(&"x".repeat(5000));
    assert!(long.chars().count() < 400, "超长 panic 必须被截断，实际 {} 字符", long.chars().count());
}

/// 刷新间隔提示：整数秒不带小数，非整数保留 1 位。
#[test]
fn s4_format_refresh_hint_rounding() {
    assert_eq!(format_refresh_hint(2000), "2s");
    assert_eq!(format_refresh_hint(1500), "1.5s");
    assert_eq!(format_refresh_hint(250), "0.2s");
    assert_eq!(format_refresh_hint(60000), "60s");
}

/// 按字符截断：中文/emoji 不得被切成非法 UTF-8；超限时追加 `…`，
/// 未超限则原样返回（**不得**凭空多出省略号）。换行统一压成空格。
#[test]
fn s4_truncate_text_cjk_and_emoji() {
    assert_eq!(truncate_text("中文截断测试", 2), "中文…", "超限必须带省略号");
    assert_eq!(truncate_text("🙂🙂🙂", 2), "🙂🙂…", "emoji 按字符计，不得切半");
    assert_eq!(truncate_text("abc", 10), "abc", "短于上限时原样返回，不加省略号");
    assert_eq!(truncate_text("abcd", 3), "abc…", "恰好超 1 个字符也要标记");
    assert_eq!(truncate_text("", 3), "");
    assert_eq!(truncate_text("a\nb", 10), "a b", "换行压成空格，避免撑破单行标题");
}

/// LAN 开关真值表：只有「启用鉴权 且 token 非空」才允许 0.0.0.0。
#[test]
fn s4_lan_allowed_truth_table() {
    assert!(!lan_allowed(false, false));
    assert!(!lan_allowed(false, true), "未启用鉴权时即使有 token 也不允许");
    assert!(!lan_allowed(true, false), "启用鉴权但 token 为空也不允许");
    assert!(lan_allowed(true, true));
}

/// 「一键调到推荐值」按钮可见性：`rec` 是显存能支持的最大档位，
/// 只有它 **≥ 本次请求的 prompt tokens** 时才给按钮——否则点了重启必然再撞同一个 400。
#[test]
fn s4_ctx_fix_button_visibility_boundary() {
    assert!(!ctx_fix_button_visible(0, 0), "无推荐值（显存放不下最小档）时不给按钮");
    assert!(!ctx_fix_button_visible(0, 8000), "推荐值为 0 时即便知道 prompt 也不给");
    assert!(ctx_fix_button_visible(8192, 0), "服务端未给出 token 数时保持旧行为，不误伤");
    assert!(
        !ctx_fix_button_visible(4096, 8000),
        "推荐值 < prompt（QA 实跑 4096 vs 53498）时必须不给按钮，避免二次撞 400"
    );
    assert!(ctx_fix_button_visible(8192, 8000), "推荐值够用才提示");
    assert!(ctx_fix_button_visible(8192, 8192), "恰好等于时给按钮（边界含等号）");
    assert!(!ctx_fix_button_visible(8191, 8192), "差 1 都不行，边界必须严格");
}

/// 目录不是图片：必须拒绝并给出原因（不能读目录当文件）。
#[test]
fn s4_image_guard_rejects_directory() {
    let dir = s0_temp_path("dir_guard", "d");
    std::fs::create_dir_all(&dir).expect("创建临时目录");
    let r = image_guard(&dir);
    assert!(r.is_err(), "目录必须被拒绝");
    let _ = std::fs::remove_dir_all(&dir);
}

/// 未到周期时余数为 0（不得为负、不得 panic）。
#[test]
fn s4_refresh_overflow_zero_when_under_period() {
    use std::time::Duration;
    assert_eq!(
        refresh_overflow(Duration::from_millis(200), Duration::from_secs(5)),
        Duration::ZERO
    );
    assert_eq!(
        refresh_overflow(Duration::from_secs(7), Duration::from_secs(5)),
        Duration::from_secs(2)
    );
}

/// `num_after` 取第一个匹配模式之后的数字（错误翻译依赖它）。
#[test]
fn s4_num_after_multiple_patterns() {
    let body = "request (53498 tokens) exceeds the available context size (8192 tokens)";
    assert_eq!(num_after(body, "request ("), Some(53498));
    assert_eq!(num_after(body, "context size ("), Some(8192));
    assert_eq!(num_after(body, "不存在 ("), None);
}

/// 多字节前缀截取：不得跨越 UTF-8 边界 panic。
#[test]
fn s4_short_modified_mixed_width() {
    assert_eq!(short_modified("2024-06-01T12:00:00Z", 10), "2024-06-01");
    assert_eq!(short_modified("中文日期字符串", 3), "中文日");
    assert_eq!(short_modified("短", 10), "短");
}


// ---------- S5-1：整帧渲染 smoke（headless，无需 CreationContext / GPU） ----------

/// 构造一个不依赖 `eframe::CreationContext` 的实例 + 它的 `egui::Context`。
///
/// `Config::default()` 的 models_dir / server_exe 指向不存在的路径，正好覆盖
/// 「后端未就绪」这条最常被用户撞上、却从未被整帧渲染过的分支。
fn smoke_app(tab: Tab) -> (StationApp, egui::Context) {
    let ctx = egui::Context::default();
    let app = StationApp::new_headless(crate::settings::Config::default(), ctx.clone(), tab);
    (app, ctx)
}

/// 跑一帧（`StationApp::tick` 的完整内容：poll_worker / 队列 / 采样 / 侧栏 / 主面板）。
fn smoke_frame(app: &mut StationApp, ctx: &egui::Context) {
    let _out = ctx.run(egui::RawInput::default(), |ctx| app.tick(ctx));
}

/// 所有页面枚举（新增 Tab 变体时这里会因 `match` 不含而提醒补测试）。
const S5_TABS: [Tab; 7] = [
    Tab::Dashboard,
    Tab::Models,
    Tab::HfDownload,
    Tab::Chat,
    Tab::ApiService,
    Tab::Settings,
    Tab::ServiceLog,
];

/// 7 个页面逐一整帧渲染：S4 之前 7 个 `ui_*` 一条 UI 级断言都没有。
#[test]
fn s5_smoke_every_tab_renders_without_panic() {
    for tab in S5_TABS {
        let (mut app, ctx) = smoke_app(tab);
        assert_eq!(app.core.tab, tab, "起始页必须被 new_headless 采纳");
        smoke_frame(&mut app, &ctx);
        // 连跑 3 帧：第 2 帧起有上一次的布局状态（如 ScrollArea 记忆、hover），
        // 单帧通过不代表多帧稳定。
        smoke_frame(&mut app, &ctx);
        smoke_frame(&mut app, &ctx);
    }
}

/// 同一个实例连续切完 7 个页面：覆盖「切页时旧页状态污染新页」这一类问题。
#[test]
fn s5_smoke_switch_all_tabs_on_one_instance() {
    let (mut app, ctx) = smoke_app(Tab::Dashboard);
    for tab in S5_TABS {
        app.core.tab = tab;
        smoke_frame(&mut app, &ctx);
    }
    // 切回第一页再跑一帧（旧页残留的滚动/焦点状态不能让它 panic）
    app.core.tab = Tab::Dashboard;
    smoke_frame(&mut app, &ctx);
}

/// 对话页带历史 + 待发图片：消息气泡、缩略图条、空状态三条分支都要能画出来。
#[test]
fn s5_smoke_chat_with_history_and_pending_state() {
    let (mut app, ctx) = smoke_app(Tab::Chat);
    app.chat.history.push(Message::user("第一条提问".to_string()));
    app.chat.history.push(Message::assistant("一条较长的助手回答，用于撑开气泡宽度，验证自动换行不会 panic。".to_string()));
    app.chat.history.push(Message::user("第三条".to_string()));
    app.chat.input = "正在输入的草稿".to_string();
    app.chat.pending_decodes = 1;
    smoke_frame(&mut app, &ctx);
    app.chat.pending_decodes = 0;
    smoke_frame(&mut app, &ctx);
}

/// 各种「忙碌 / 报错」状态下的整帧渲染：这些分支平时只在故障时出现，最容易画崩。
#[test]
fn s5_smoke_busy_and_error_states() {
    for busy in [Busy::None, Busy::Starting, Busy::Stopping, Busy::Chatting] {
        let (mut app, ctx) = smoke_app(Tab::Dashboard);
        app.core.busy = busy;
        app.core.op_msg = "× 示例错误提示：模型文件不存在".to_string();
        app.edit.save_msg = "× 端口必须是 1-65535".to_string();
        smoke_frame(&mut app, &ctx);
    }
    // 空模型列表 + 已选中一条不存在的路径（用户删了文件后重启）
    let (mut app, ctx) = smoke_app(Tab::Models);
    app.core.selected = Some("D:/不存在/model.gguf".to_string());
    smoke_frame(&mut app, &ctx);
}

/// 引导页三种状态 + 连接检查的忙碌态，逐状态各渲染一帧。
#[test]
fn s5_smoke_guide_states_render() {
    for st in [
        GuideState::Unchecked,
        GuideState::MissingCuda,
        GuideState::Active,
        GuideState::Error("下载失败".to_string()),
    ] {
        let (mut app, ctx) = smoke_app(Tab::Dashboard);
        app.guide.state = st;
        app.guide.conn_busy = true;
        smoke_frame(&mut app, &ctx);
    }
}

/// 多帧稳定性：同一页连跑 12 帧，`window_fitted` 这种一次性标志不得让后续帧 panic。
#[test]
fn s5_smoke_twelve_frames_stay_stable() {
    let (mut app, ctx) = smoke_app(Tab::Settings);
    for _ in 0..12 {
        smoke_frame(&mut app, &ctx);
    }
    assert!(app.core.window_fitted, "首帧应完成一次窗口适配标记");
}

/// `new_headless` 的契约：不碰 GUI 也能把启动流程（scan_models / refresh /
/// update_backend）跑完，且 `net` 拿到的是**传入的那个** Context。
#[test]
fn s5_new_headless_wires_given_context_and_startup_state() {
    let ctx = egui::Context::default();
    let app = StationApp::new_headless(crate::settings::Config::default(), ctx.clone(), Tab::Models);
    assert_eq!(app.core.tab, Tab::Models);
    assert!(app.core.busy == Busy::None, "启动后不应处于忙碌态");
    // 起始页/模型扫描都已执行。**不断言列表是否为空**——`Config::default()` 的
    // models_dir 指向开发者本机的真实目录，空了满了都正常，断言它只会锁死环境。
    // 断言的是 refresh() 的不变量：只有扫到模型才会自动选中，二者必须同真同假。
    assert_eq!(
        app.core.models.is_empty(),
        app.core.selected.is_none(),
        "refresh() 的不变量被破坏：有模型却没选中，或没模型却选中了"
    );
}


// ---------- S5-6：headless 驱动 apply_* / handle_worker_result 回填路径 ----------
//
// S5-1 之前这条路径**一条测试都没有**：`handle_worker_result` 的 17 个分支全靠
// 人工点。现在有了 `new_headless`，可以直接把 `WorkerResult` 灌进去，断言状态机
// 的回填结果（busy 复位、提示文案、图片入列、世代号去重）。

/// panic 回填：busy 必须复位、op_msg 带可操作前缀、在途解码计数清零。
#[test]
fn s5_headless_worker_panicked_resets_all_busy_flags() {
    let (mut app, _ctx) = smoke_app(Tab::Dashboard);
    app.core.busy = Busy::Starting;
    app.hf.searching = true;
    app.hf.files_loading = true;
    app.guide.conn_busy = true;
    app.chat.pending_decodes = 2;
    app.net.begin_status();

    app.handle_worker_result(Some(WorkerResult::WorkerPanicked("索引越界".to_string())));

    assert_eq!(app.core.busy, Busy::None, "busy 必须复位");
    assert!(!app.hf.searching && !app.hf.files_loading, "HF 两个忙标志必须复位");
    assert!(!app.guide.conn_busy, "连接自检忙标志必须复位");
    assert_eq!(app.chat.pending_decodes, 0, "在途解码计数必须清零，否则发送永久禁用");
    assert!(app.core.op_msg.contains("后台任务异常"), "{}", app.core.op_msg);
    assert!(app.core.op_msg.contains("索引越界"), "必须带上原始 panic 文案：{}", app.core.op_msg);
    // 在途标记必须解除，否则状态刷新永久停摆
    assert!(app.net.begin_status(), "panic 回填后状态刷新必须能重新发起");
}

/// 图片解码成功：UI 线程只 load_texture → 纹理入列、在途计数核销、原始字节保留。
#[test]
fn s5_headless_image_decoded_pushes_texture_and_clears_counter() {
    let (mut app, _ctx) = smoke_app(Tab::Chat);
    app.chat.pending_decodes = 1;
    let color = egui::ColorImage::from_rgba_unmultiplied([2, 2], &[255u8; 16]);

    app.handle_worker_result(Some(WorkerResult::ImageDecoded(
        "cat.png".to_string(),
        Ok((vec![1u8, 2, 3], color)),
    )));

    assert_eq!(app.chat.pending_images.len(), 1, "图片必须进入待发列表");
    assert_eq!(app.chat.pending_images[0].0, "cat.png", "文件名要保留");
    assert_eq!(app.chat.pending_images[0].1, vec![1, 2, 3], "原始字节要保留（发送时编码用）");
    assert_eq!(app.chat.pending_decodes, 0, "在途计数必须核销");
    assert!(!app.chat.send_blocked_by_decoding(), "解码完成后必须允许发送");
}

/// 图片解码失败：文案与拆分前逐字一致，且**同样**核销在途计数（否则发送永久禁用）。
#[test]
fn s5_headless_image_decode_error_uses_original_wording() {
    let (mut app, _ctx) = smoke_app(Tab::Chat);
    app.chat.pending_decodes = 1;

    app.handle_worker_result(Some(WorkerResult::ImageDecoded(
        "broken.png".to_string(),
        Err("图片内容无法解码（文件可能已损坏）".to_string()),
    )));

    assert!(app.chat.pending_images.is_empty(), "失败不得入列");
    assert_eq!(
        app.core.op_msg,
        "× 添加图片失败：图片内容无法解码（文件可能已损坏）",
        "文案必须与拆分前逐字一致"
    );
    assert_eq!(app.chat.pending_decodes, 0, "失败也必须核销在途计数");
}

/// 停止结果：busy 从 Stopping 复位，并如实反映服务端状态。
#[test]
fn s5_headless_stopped_result_clears_busy() {
    let (mut app, _ctx) = smoke_app(Tab::Dashboard);
    app.core.busy = Busy::Stopping;

    app.handle_worker_result(Some(WorkerResult::Stopped("服务已停止".to_string())));

    assert_eq!(app.core.busy, Busy::None, "停止结果回来后必须解除忙状态");
    assert!(app.core.op_msg.contains("服务已停止"), "{}", app.core.op_msg);
}

/// 陈旧的状态刷新结果也必须解除在途标记（否则刷新永久停摆——S4-1 的坑）。
#[test]
fn s5_headless_stale_status_result_still_clears_inflight() {
    let (mut app, _ctx) = smoke_app(Tab::Dashboard);
    // `new_headless` → `refresh()` 已经发起过一次状态刷新，在途位本来就是 true；
    // 这里再调 begin_status 会返回 false（去重生效），所以不能用它当前置条件。
    // 造一个过期世代号：状态刷新结果带的是旧 gen
    let stale_gen = app.net.status_gen.wrapping_sub(1);
    app.handle_worker_result(Some(WorkerResult::StatusRefreshed(
        stale_gen,
        crate::backend::ServiceStatus::default(),
    )));
    assert!(app.net.begin_status(), "陈旧结果回来后也必须能重新发起刷新");
}

/// 聊天空回复：busy 复位且不 panic（服务端返回空串是最常见的边界）。
#[test]
fn s5_headless_chat_result_clears_busy() {
    let (mut app, _ctx) = smoke_app(Tab::Chat);
    app.core.busy = Busy::Chatting;
    app.chat.history.push(Message::user("问题".to_string()));

    app.handle_worker_result(Some(WorkerResult::Chat(Ok(String::new()))));

    assert_eq!(app.core.busy, Busy::None, "空回复也必须解除忙状态");
    // 记录**既有行为**（S5 不改正常路径，故只锁定不修正）：服务端回空串时，
    // `apply_chat_result` 仍会 push 一条内容为空的 assistant 消息。这是既有的
    // 小瑕疵（对话里出现一个空气泡），已在报告里作为遗留项列出，不属本阶段范围。
    let assistant: Vec<&Message> = app
        .chat
        .history
        .iter()
        .filter(|m| m.role == "assistant")
        .collect();
    assert_eq!(assistant.len(), 1, "既有行为：空回复也会写一条助手消息");
    assert!(assistant[0].content.is_empty(), "内容是空串（不是占位文案）");
    assert!(app.chat.chat_scroll, "回填后应请求滚到底部");
}

/// QA（S5 最终验收）：smoke 不能只是"调用了没 panic"，必须证明**真的画了东西、
/// 且画的内容随状态变化**。
///
/// 工程师的 7 个 smoke 用例断言的是"不 panic"——一个只剩侧栏、正文整块没渲染的
/// 页面同样能满足它。这里加两道判据：
/// ① 每页一帧的绘制指令数必须显著大于"只有侧栏"的量级；
/// ② 给对话页塞入历史消息后，绘制指令数必须**变多**（正文真的跟着状态画）。
#[test]
fn qa_s5_smoke_frames_actually_paint_and_react_to_state() {
    let mut counts = Vec::new();
    for tab in S5_TABS {
        let (mut app, ctx) = smoke_app(tab);
        let out = ctx.run(egui::RawInput::default(), |ctx| app.tick(ctx));
        let n = out.shapes.len();
        assert!(
            n >= 30,
            "{:?} 页一帧只产出 {} 条绘制指令，疑似正文未渲染",
            tab,
            n
        );
        counts.push((tab, n));
    }
    // 7 个页面画出来的东西不可能一模一样：至少有 3 种不同的指令数量。
    let distinct: std::collections::BTreeSet<usize> = counts.iter().map(|(_, n)| *n).collect();
    assert!(
        distinct.len() >= 3,
        "各页绘制指令数过于雷同（{:?}），疑似渲染被短路",
        counts
    );

    // ② 内容敏感性：对话页**在线时**塞进 3 条消息后，绘制指令必须增多。
    //
    // 注意：`ui_chat` 在 `status.online == false` 时会走离线空态并 `return`，
    // 消息列表/输入栏/待发图片条**一条都不会执行**。工程师的
    // `s5_smoke_chat_with_history_and_pending_state` 没有置 online，所以它
    // 覆盖的其实是离线空态——线上那条主路径至今零覆盖。这里补上。
    let (mut app, ctx) = smoke_app(Tab::Chat);
    app.core.status.online = true;
    app.core.status.model = "test-model".to_string();
    let empty = ctx.run(egui::RawInput::default(), |ctx| app.tick(ctx)).shapes.len();
    app.chat.history.push(Message::user("第一条".to_string()));
    app.chat.history.push(Message::assistant("第二条回复".to_string()));
    app.chat.history.push(Message::user("第三条".to_string()));
    let filled = ctx.run(egui::RawInput::default(), |ctx| app.tick(ctx)).shapes.len();
    assert!(
        filled > empty,
        "在线对话页有历史({}) 的绘制指令数必须多于空列表({})，否则说明消息没被真正渲染",
        filled,
        empty
    );
}


// ---------- S6-2：保存配置下沉为命令（渲染层不再落盘） ----------

/// 渲染层登记保存 → **不落盘、不写提示**（两件事都推给 `tick`）。
///
/// 这条直接盯着「副作用是否真的离开了渲染路径」：如果哪天有人又在 UI 里
/// 顺手调 `persist()`，`request_save` 之后提示就会提前出现，本断言会失败。
#[test]
fn s6_request_save_only_enqueues() {
    let (mut app, _ctx) = smoke_app(Tab::ApiService);
    assert!(app.pending_saves.is_empty(), "初始队列必须为空");

    app.request_save(SaveRequest {
        slot: SaveSlot::GuideApi,
        ok: Some("√ 已更新，重启服务后生效".into()),
        err_prefix: "× 鉴权开关已改但保存失败：".into(),
        err_suffix: "（重启后将回退）".into(),
    });

    assert_eq!(app.pending_saves.len(), 1, "必须进队列");
    assert_eq!(app.guide.api_msg, "", "登记阶段不得写提示（那要等落盘结果）");
}

/// 四个写回点各归各位：`slot` 决定写哪条提示，不能串台。
#[test]
fn s6_apply_save_results_routes_to_each_slot() {
    let (mut app, _ctx) = smoke_app(Tab::Settings);
    let ok = Result::<(), String>::Ok(());
    let reqs = [
        (SaveSlot::GuideApi, "api", "api_err"),
        (SaveSlot::Guide, "guide", "guide_err"),
        (SaveSlot::EditSave, "edit", "edit_err"),
        (SaveSlot::CoreOp, "core", "core_err"),
    ];
    for (slot, ok_text, err_prefix) in reqs {
        app.apply_save_results(
            &[SaveRequest {
                slot,
                ok: Some(ok_text.to_string()),
                err_prefix: err_prefix.to_string(),
                err_suffix: "!".to_string(),
            }],
            &ok,
        );
    }

    assert_eq!(app.guide.api_msg, "api");
    assert_eq!(app.guide.msg, "guide");
    assert_eq!(app.edit.save_msg, "edit");
    assert_eq!(app.core.op_msg, "core");
}

/// 失败文案 = 前缀 + 错误原文 + 后缀，**逐字**还原原来的 `format!`。
///
/// 特意覆盖两种形状：带「（重启后将回退）」的（6 处），和不带的（生成 token 那处）。
#[test]
fn s6_apply_save_results_error_wording_is_exact() {
    let (mut app, _ctx) = smoke_app(Tab::ApiService);
    let err = Err::<(), String>("磁盘已满".to_string());

    app.apply_save_results(
        &[
            SaveRequest {
                slot: SaveSlot::GuideApi,
                ok: Some("不该出现".into()),
                err_prefix: "× 鉴权开关已改但保存失败：".into(),
                err_suffix: "（重启后将回退）".into(),
            },
            SaveRequest {
                slot: SaveSlot::Guide,
                ok: Some("也不该出现".into()),
                err_prefix: "× token 已生成但保存失败：".into(),
                err_suffix: String::new(),
            },
        ],
        &err,
    );

    // 同一帧内多条请求按顺序回填，后一条覆盖前一条所在字段？——不会：它们写的是不同字段。
    assert_eq!(
        app.guide.api_msg, "× 鉴权开关已改但保存失败：磁盘已满（重启后将回退）",
        "带后缀的形态必须逐字一致"
    );
    assert_eq!(
        app.guide.msg, "× token 已生成但保存失败：磁盘已满",
        "token 那处原本就没有回退后缀，不能擅自加上"
    );
}

/// 成功且 `ok == None`：保持静默（引导页两个开关原来就只报错、不报成功）。
#[test]
fn s6_apply_save_results_quiet_success_keeps_silent() {
    // 引导区没有独立 Tab（它嵌在总览/模型页里），`guide.msg` 与 Tab 无关。
    let (mut app, _ctx) = smoke_app(Tab::Dashboard);
    app.guide.msg = "原有提示".to_string();

    app.apply_save_results(
        &[SaveRequest::quiet(
            SaveSlot::Guide,
            "× 显存守卫开关已改但保存失败：",
        )],
        &Ok(()),
    );

    assert_eq!(app.guide.msg, "原有提示", "成功时必须保持静默，不得清掉或覆盖原提示");
}

/// 端到端：点一下 → 下一帧 `tick` 真的落盘一次，且提示出现在该出现的地方。
///
/// 这条会真的写 `config.json`——写的是**测试二进制所在目录**
/// （`target/debug/deps/`，在 D 盘），不是用户的真实配置。这也是本项唯一碰盘
/// 的用例：其余都走 `apply_save_results` 注入结果，保持零 IO。
#[test]
fn s6_tick_drains_saves_and_reports_success() {
    let (mut app, ctx) = smoke_app(Tab::ApiService);
    let path = crate::settings::config_path_for_test();
    let _ = std::fs::remove_file(&path);

    // 模拟「用户点了鉴权开关」：config 改动 + 登记保存（与 UI 里的顺序一致）
    app.config.api_enabled = true;
    app.request_save(SaveRequest {
        slot: SaveSlot::GuideApi,
        ok: Some("√ 已更新，重启服务后生效".into()),
        err_prefix: "× 鉴权开关已改但保存失败：".into(),
        err_suffix: "（重启后将回退）".into(),
    });
    assert!(app.pending_saves.len() == 1, "前置条件：队列里有 1 条");

    smoke_frame(&mut app, &ctx);

    assert!(app.pending_saves.is_empty(), "tick 必须清空队列");
    assert_eq!(
        app.guide.api_msg, "√ 已更新，重启服务后生效",
        "落盘成功后必须给成功文案"
    );
    let text = std::fs::read_to_string(&path).expect("config.json 必须真的被写出来");
    assert!(
        text.contains("\"api_enabled\": true"),
        "落盘内容必须反映点击当帧的改动：{}",
        text
    );
    let _ = std::fs::remove_file(&path);
}

/// 静态哨兵：渲染层**不得**再出现任何副作用。
///
/// `src/ui/mod.rs` 从 S3 起就写着「本目录不得出现 std::thread::spawn / Command::new /
/// Config::save 等副作用」，但 `persist()` 一直留在渲染函数里、7 处，直到 S6-2 才清掉。
/// 光有注释管不住人——这条测试把注释变成断言：谁再往 UI 里塞副作用，这里先红。
#[test]
fn s6_ui_layer_has_no_side_effects() {
    // 去掉行注释再匹配：`ui/mod.rs` 的文档里就提到过这些词，直接 contains 会自伤。
    fn code_only(src: &str) -> String {
        src.lines()
            .map(|l| match l.find("//") {
                Some(i) => &l[..i],
                None => l,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    // 目录扫而不是硬编码文件列表：硬编码的清单会随「新增一个 ui 文件」悄悄失效，
    // 而这正是最需要被它拦住的时候。`CARGO_MANIFEST_DIR` 是编译期常量，不依赖 CWD。
    //
    // 必须**递归**：`snapshot/` 这类子目录同样是渲染层的一部分，只扫顶层等于给它
    // 留后门（S6 复评实测：把探针放进 `src/ui/snapshot/` 时，非递归版本照样是绿的）。
    // 名字带相对路径（`snapshot/xxx.rs`），失败时才看得出是哪一层漏的。
    // 用 `file_type()`（不跟随符号链接）判断目录，顺带免疫符号链接环。
    fn collect_rs(dir: &std::path::Path, rel: &str, out: &mut Vec<(String, String)>) {
        let entries = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("必须能读到 {}：{}", dir.display(), e));
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            let leaf = entry.file_name().to_string_lossy().to_string();
            let name = if rel.is_empty() {
                leaf
            } else {
                format!("{}/{}", rel, leaf)
            };
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                collect_rs(&path, &name, out);
            } else if path.extension().map(|x| x == "rs").unwrap_or(false) {
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("必须能读到 {}：{}", path.display(), e));
                out.push((name, text));
            }
        }
    }

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ui");
    let mut sources: Vec<(String, String)> = Vec::new();
    collect_rs(&dir, "", &mut sources);
    // 空表等于空测：目录读失败/为空时必须炸，而不是"零违规"地通过。
    assert!(
        sources.len() >= 9,
        "src/ui 下只扫到 {} 个 .rs 文件，明显不对（目录：{}）",
        sources.len(),
        dir.display()
    );
    sources.sort_by(|a, b| a.0.cmp(&b.0));
    const BANNED: [&str; 5] = [
        ".persist()",
        ".save()",
        "Command::new(",
        "thread::spawn(",
        "load_texture(",
    ];

    for (name, src) in &sources {
        let code = code_only(src);
        for bad in BANNED {
            assert!(
                !code.contains(bad),
                "{} 不得包含副作用 `{}`：渲染层只准登记意图（见 SaveRequest），\
                 落盘/起进程/建线程一律留在 app.rs",
                name,
                bad
            );
        }
    }
}
