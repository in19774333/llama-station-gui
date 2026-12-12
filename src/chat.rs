use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// v1.7.11：多模态图片（OpenAI `image_url` data URI 列表）。`None` = 纯文本消息（保持既有行为）。
    /// 带图消息在 `send()` 里会被序列化成 OpenAI `content` 数组（text + image_url parts）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    /// S4-2：图片**原始字节**（文件名, bytes），历史里只存这个，**不常驻 Base64**。
    ///
    /// 为什么要有这个字段：原先 `images` 里存的是 `data:image/png;base64,...`，
    /// 一张 20MB 图片在历史里就是 ~27MB 的 String，且每轮请求都要重新克隆一次。
    /// 改为存原始字节后：① 内存变为 1×（原来 1.37×）；② Base64 编码被推到 worker
    /// 线程的 `send()` 里做（UI 线程零编码）；③ 多轮重发语义不变（每轮仍会带上图片）。
    ///
    /// `images` 字段保留：老调用点/单测仍用它表达"已编码好的 data URI"，
    /// `send()` 优先用 `image_blobs`，没有再回退到 `images`。
    #[serde(skip)]
    pub image_blobs: Option<Vec<(String, Vec<u8>)>>,
}

impl Message {
    pub fn user(content: String) -> Self {
        Self { role: "user".into(), content, images: None, image_blobs: None }
    }
    pub fn assistant(content: String) -> Self {
        Self { role: "assistant".into(), content, images: None, image_blobs: None }
    }
    /// S4-2：带图用户消息（存**原始字节**，Base64 延迟到 worker 里的 `send()` 生成）。
    pub fn user_with_blobs(content: String, blobs: Vec<(String, Vec<u8>)>) -> Self {
        Self { role: "user".into(), content, images: None, image_blobs: Some(blobs) }
    }
}

/// 对话历史上限（轮数）：UI 存储与请求发送共用，防止无界增长。
pub const MAX_HISTORY_TURNS: usize = 20;

/// 裁剪对话历史为最近 `max_turns` 轮（每轮 = user + assistant）。
/// v1.7.0（P1）：防止长对话无界增长导致内存膨胀、payload 过大触发上下文溢出。
/// 保证从成对边界开始裁剪，不会把 user/assistant 拆开。
pub fn trim_history(history: &[Message], max_turns: usize) -> Vec<Message> {
    if max_turns == 0 || history.len() <= max_turns.saturating_mul(2) {
        return history.to_vec();
    }
    // 从后往前定位第 max_turns 个 user 消息作为起点：保证从完整轮次开始，
    // 且不依赖消息严格交替（末尾未完成的 user 提问会被保留）。
    let mut users_seen = 0usize;
    let mut start = history.len();
    for (i, m) in history.iter().enumerate().rev() {
        if m.role == "user" {
            users_seen += 1;
            if users_seen == max_turns {
                start = i;
                break;
            }
        }
    }
    history[start..].to_vec()
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

/// RFC 4648 标准 base64 编码（v1.7.11，图片 → data URI）。
///
/// 手写实现（不引入 base64 crate 依赖）：用标准字母表 `A-Za-z0-9+/`，3 字节 → 4 字符，
/// 不足 3 字节用 `=` 补齐。
pub fn encode_base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        out.push(A[((n >> 18) & 63) as usize] as char);
        out.push(A[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { A[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { A[(n & 63) as usize] as char } else { '=' });
    }
    out
}

/// 由文件路径扩展名推断图片 MIME（v1.7.11，默认 png）。
pub fn image_mime(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => "image/png",
    }
}

/// 构造 OpenAI 图片 data URI（`data:<mime>;base64,<b64>`，v1.7.11）。
pub fn image_data_uri(path: &str, bytes: &[u8]) -> String {
    format!("data:{};base64,{}", image_mime(path), encode_base64(bytes))
}

/// 调用 /v1/chat/completions（非流式，简单可靠）。
///
/// `api_key`：启用 API 鉴权（`config.api_enabled` 且 token 非空）时传入，请求会带
/// `Authorization: Bearer <token>` 头；否则传 `None`，保持无鉴权请求（兼容旧行为）。
/// v1.7.11：支持多模态 —— 带 `images` 的用户消息被序列化成 OpenAI `content` 数组
/// （`[{type:text,...},{type:image_url,...}]`），纯文本消息仍用字符串，兼容服务端。
/// S4-2：构造 `/v1/chat/completions` 请求体（纯函数，离线可测）。
///
/// 抽出它的意义：① 让"图片走 `image_blobs` 现场编码"这条路径能被单测直接断言；
/// ② `send()` 只保留网络与错误翻译。**Base64 在此函数内生成**——它总是运行在
/// 调用方的线程里（生产路径 = `net.spawn` 的 worker，不是 UI 线程）。
pub fn build_request_body(
    model_hint: &str,
    history: &[Message],
    temperature: f64,
) -> serde_json::Value {
        // v1.7.0：只发送最近 20 轮，控制请求体积与上下文占用。
    // v1.7.11：手工构造 OpenAI 兼容 messages（纯文本=字符串 content；带图=content 数组），
    // 不直接序列化 Message struct（其 `images` 字段非 OpenAI content 形态）。
    // S4-2：`image_blobs` 优先——Base64/data URI 在**本函数所在线程**（worker）内生成，
    // UI 线程只负责把原始字节搬进历史。没有 blobs 的老路径回退到已编码的 `images`。
    let image_uris = |m: &Message| -> Vec<String> {
        match (&m.image_blobs, &m.images) {
            (Some(blobs), _) if !blobs.is_empty() => blobs
                .iter()
                .map(|(name, bytes)| image_data_uri(name, bytes))
                .collect(),
            (_, Some(imgs)) => imgs.clone(),
            _ => Vec::new(),
        }
    };
    let messages: Vec<serde_json::Value> =
        trim_history(history, MAX_HISTORY_TURNS)
            .iter()
            .map(|m| match image_uris(m) {
                imgs if !imgs.is_empty() => {
                    let mut parts: Vec<serde_json::Value> = Vec::with_capacity(imgs.len() + 1);
                    if !m.content.trim().is_empty() {
                        parts.push(serde_json::json!({"type": "text", "text": m.content}));
                    }
                    for img in &imgs {
                        parts.push(serde_json::json!(
                            {"type": "image_url", "image_url": {"url": img}}
                        ));
                    }
                    serde_json::json!({"role": m.role, "content": parts})
                }
                _ => serde_json::json!({"role": m.role, "content": m.content}),
            })
            .collect();
    serde_json::json!({
        "model": model_hint,
        "messages": messages,
        "temperature": temperature,
        "stream": false,
    })
}

pub fn send(
    port: u16,
    model_hint: &str,
    history: &[Message],
    temperature: f64,
    api_key: Option<&str>,
) -> Result<String, String> {
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", port);
    let body = build_request_body(model_hint, history, temperature);
    let mut post = ureq::post(&url).timeout(std::time::Duration::from_secs(180));
    if let Some(k) = api_key {
        if !k.is_empty() {
            post = post.set("Authorization", &format!("Bearer {}", k));
        }
    }
    let resp = post
        .send_json(&body)
        .map_err(|e| format!("请求失败：{}", e))?;
    let parsed: ChatResponse = resp.into_json().map_err(|e| format!("解析失败：{}", e))?;
    parsed
        .choices
        .first()
        .map(|c| c.message.content.clone())
        .ok_or_else(|| "响应中没有内容".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(n: usize) -> Vec<Message> {
        let mut v = Vec::new();
        for i in 0..n {
            if i % 2 == 0 {
                v.push(Message::user(format!("u{}", i / 2)));
            } else {
                v.push(Message::assistant(format!("a{}", i / 2)));
            }
        }
        v
    }

    #[test]
    fn trim_history_keeps_recent_turns_paired() {
        let h = hist(12); // 6 轮
        let t = trim_history(&h, 2); // 保留最近 2 轮 = 4 条
        assert_eq!(t.len(), 4);
        assert_eq!(t[0].content, "u4");
        assert_eq!(t[1].content, "a4");
        assert_eq!(t[2].content, "u5");
        assert_eq!(t[3].content, "a5");
    }

    #[test]
    fn trim_history_noop_when_short() {
        let h = hist(4);
        assert_eq!(trim_history(&h, 20).len(), 4);
        assert_eq!(trim_history(&h, 0).len(), 4, "max_turns=0 视为不裁剪");
    }

    #[test]
    fn trim_history_handles_odd_count() {
        // 5 条（user/assistant×2 + 末尾未完成 user），保留 1 轮：
        // 末尾 user 是当前提问，必须保留；起点为完整配对边界。
        let h = hist(5);
        let t = trim_history(&h, 1);
        assert!(!t.is_empty());
        assert_eq!(t.last().unwrap().role, "user", "末尾未完成提问应保留");
        // 除末尾外必须成对（user/assistant 交替）。
        for w in t.chunks(2) {
            if w.len() == 2 {
                assert_eq!(w[0].role, "user");
                assert_eq!(w[1].role, "assistant");
            }
        }
    }

    // v1.7.11：base64 编码 RFC 4648 已知向量。
    #[test]
    fn encode_base64_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    // v1.7.11：MIME 推断 + data URI 前缀。
    #[test]
    fn image_mime_and_data_uri() {
        assert_eq!(image_mime("a.png"), "image/png");
        assert_eq!(image_mime("a.JPG"), "image/jpeg");
        assert_eq!(image_mime("a.webp"), "image/webp");
        assert_eq!(image_mime("a.gif"), "image/gif");
        assert_eq!(image_mime("a.bmp"), "image/bmp");
        assert_eq!(image_mime("noext"), "image/png", "未知扩展默认 png");
        let uri = image_data_uri("x.png", b"hello");
        assert!(uri.starts_with("data:image/png;base64,"), "got {}", uri);
        assert_eq!(uri, "data:image/png;base64,aGVsbG8=");
    }
    /// 构造"已编码好 data URI"的老式带图消息（v1.7.11 形态，S4-2 后仅测试使用）。
    fn legacy_user(content: &str, images: Vec<&str>) -> Message {
        Message {
            role: "user".into(),
            content: content.into(),
            images: Some(images.into_iter().map(|s| s.to_string()).collect()),
            image_blobs: None,
        }
    }

    // ---------- S4-2：请求体构造（图片延迟编码） ----------

    /// 带 blobs 的用户消息：data URI 在 `build_request_body` 内现场生成，
    /// 且 content 变成 OpenAI 的 parts 数组（text + image_url）。
    #[test]
    fn s4_body_with_blobs_builds_data_uri() {
        let msg = Message::user_with_blobs("看图".into(), vec![("a.png".to_string(), b"hello".to_vec())]);
        let body = build_request_body("m", &[msg], 0.7);
        let content = &body["messages"][0]["content"];
        assert!(content.is_array(), "带图消息 content 必须是数组：{}", content);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "看图");
        assert_eq!(content[1]["type"], "image_url");
        assert_eq!(content[1]["image_url"]["url"], "data:image/png;base64,aGVsbG8=");
        assert_eq!(body["stream"], false);
        assert_eq!(body["temperature"], 0.7);
    }

    /// 纯文本消息保持字符串 content（服务端兼容性不能破）。
    #[test]
    fn s4_body_text_only_stays_string() {
        let body = build_request_body("m", &[Message::user("hi".into())], 0.5);
        assert_eq!(body["messages"][0]["content"], "hi");
        assert!(body["messages"][0]["content"].is_string());
    }

    /// blobs 优先于历史遗留的 `images`（同一消息两者都有时以 blobs 为准）。
    #[test]
    fn s4_body_blobs_take_precedence_over_images() {
        let mut msg = legacy_user("x", vec!["data:image/png;base64,OLD"]);
        msg.image_blobs = Some(vec![("b.jpg".to_string(), b"hi".to_vec())]);
        let body = build_request_body("m", &[msg], 0.0);
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,aGk=",
            "blobs 存在时必须重新编码，不能沿用旧的 images"
        );
    }

    /// 无 blobs 的老路径（`user_with_images`）继续原样使用已编码 URI。
    #[test]
    fn s4_body_legacy_images_path_unchanged() {
        let msg = legacy_user("x", vec!["data:image/png;base64,AA=="]);
        let body = build_request_body("m", &[msg], 0.0);
        assert_eq!(body["messages"][0]["content"][1]["image_url"]["url"], "data:image/png;base64,AA==");
    }

    /// 只有图片没有文本时，不额外塞空 text part（否则部分服务端会报空文本）。
    #[test]
    fn s4_body_image_only_has_no_text_part() {
        let msg = Message::user_with_blobs("   ".into(), vec![("a.png".to_string(), b"z".to_vec())]);
        let body = build_request_body("m", &[msg], 0.0);
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["type"], "image_url");
    }
    /// 历史裁剪后，保留消息上的 image_blobs 必须原样还在（不能裁掉图片数据）。
    #[test]
    fn s4_history_blobs_survive_trim() {
        let mut h: Vec<Message> = Vec::new();
        for i in 0..15 {
            let m = if i == 14 {
                Message::user_with_blobs(format!("q{}", i), vec![("a.png".into(), vec![1, 2, 3])])
            } else {
                Message::user(format!("q{}", i))
            };
            h.push(m);
            h.push(Message::assistant(format!("a{}", i)));
        }
        let trimmed = trim_history(&h, 4);
        let last_user = trimmed.iter().rev().find(|m| m.role == "user").expect("应有 user");
        let blobs = last_user.image_blobs.as_ref().expect("图片字节必须保留");
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].1, vec![1, 2, 3]);
    }

    /// 多图顺序必须与用户添加顺序一致（parts 里 text 之后依次排列）。
    #[test]
    fn s4_body_multiple_images_keep_order() {
        let msg = Message::user_with_blobs(
            "三张".into(),
            vec![
                ("1.png".to_string(), b"a".to_vec()),
                ("2.jpg".to_string(), b"b".to_vec()),
                ("3.bmp".to_string(), b"c".to_vec()),
            ],
        );
        let body = build_request_body("m", &[msg], 0.0);
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 4, "1 个 text + 3 个 image_url");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,YQ==");
        assert_eq!(parts[2]["image_url"]["url"], "data:image/jpeg;base64,Yg==");
        assert_eq!(parts[3]["image_url"]["url"], "data:image/bmp;base64,Yw==");
    }

    /// `image_blobs` 不参与序列化（历史/日志里绝不出现原图字节）。
    #[test]
    fn s4_message_serde_excludes_blobs() {
        let msg = Message::user_with_blobs("x".into(), vec![("a.png".into(), vec![0xde, 0xad])]);
        let json = serde_json::to_string(&msg).unwrap();
        assert!(!json.contains("image_blobs"), "序列化结果不得包含 image_blobs：{}", json);
        assert!(!json.contains("images"), "无 images 时应跳过该字段：{}", json);
        assert!(json.contains("\"role\":\"user\""));
    }
}

