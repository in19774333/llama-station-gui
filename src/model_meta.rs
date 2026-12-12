//! GGUF 头部轻量解析 + 上下文可行性计算（v1.4.0 增量 / T18）。
//!
//! ## 为什么需要它
//!
//! 用户把本机 llama-server 当 OpenAI 端点接给 AI agent（CodeBuddy / Cline / Cursor 等），
//! agent 首轮请求常见 3–6 万 tokens，而软件默认 `n_ctx = 8192` —— 服务端直接返回：
//!
//! ```text
//! 400 request (53498 tokens) exceeds the available context size (8192 tokens), try increasing it
//! ```
//!
//! **实测结论（不可推翻）**：`--context-shift` 对「提示本身超长」无效（4096 + shift 下
//! 4812 token 请求依旧 400），服务端不会自动截断。唯一出路是**调大 n_ctx**。
//! 而 n_ctx 能吃多大，取决于「模型权重 + KV 缓存」能否塞进显存 —— KV 缓存大小必须由
//! 模型元数据（层数 / KV 头数 / head_dim）算出来，因此需要读 GGUF 头部。
//!
//! ## KV 缓存公式（F16）
//!
//! ```text
//! 每 token 字节数 = block_count × head_count_kv × (key_length + value_length) × 2
//! ```
//!
//! 其中最后的 `× 2` 是 F16 元素的字节数（不是「K/V 两份」——K/V 两份已由
//! `key_length + value_length` 表达）。实测量纲校验（GTX 1660 Ti 6GB 真机）：
//!
//! | 模型 | block_count | head_count_kv | k_len + v_len | 结果 |
//! |---|---|---|---|---|
//! | Qwen3.5-0.8B-Q4_0 | 24 | 2 | 512 | 48 KB/token |
//! | Qwen3.5-4B-Q8_0 | 32 | 4 | 512 | 128 KB/token |
//! | Qwen4-35B-A3B-AD-IQ3_S | 41 | 2 | 512 | 82 KB/token |
//!
//! 48 KB × 8192 = 384 MB；48 KB × 65536 = 3.0 GB（0.8B + 64K 实测总显存 2463 MB，可用）。
//!
//! ## 解析策略（零新增 crate）
//!
//! - 只读**头部**：magic / version / counts / KV 列表，**不碰 tensor 数据**（用 `seek` 跳过）；
//! - KV 值按 type 0..12 完整跳过（含 string / array），否则后续解析全部错位；
//! - 只对白名单 key 解析值（避免把词表里几万个字符串读进内存，见 R31）；
//! - 任何异常（文件不存在 / magic 错 / 版本不支持 / 字段缺失）→ `Err`，**绝不 panic**。

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

/// key 长度上限（防御畸形文件导致超大内存分配，R31）。
const MAX_KEY_LEN: u64 = 64 * 1024;
/// KV 条目数上限（同理，防御畸形文件）。
const MAX_KV_COUNT: u64 = 1_000_000;
/// `key_length` / `value_length` 缺失时的兜底 head_dim。
/// 取 256（偏保守：宁可高估 KV 显存，也不要低估后 OOM）。见 R31。
pub const KV_LEN_FALLBACK: u32 = 256;

/// 上下文档位候选集合（含 48K / 96K 非 2 的幂档，尾部补 512K / 1M 与滑轨对齐）。
///
/// 为什么不止 2 的幂：0.8B 在 6GB 卡上 F16 KV 每 token 48 KB —— 64K=3.0 GB、96K=4.6 GB、
/// 128K=6.0 GB。**96K（98304）常是「既放得下又留余量」的最优档**：agent 首轮 5.3 万
/// tokens 用它才有后续多轮对话的余量，而 128K 往往刚好爆显存。
pub const CTX_TIERS: [u32; 11] = [
    4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 262144, 524288, 1048576,
];

/// 面板展示用档位（8K/16K/32K/48K/64K/96K/128K，按产品设计）。
///
/// v1.5.0：UI 已改为 8K–1M 对数滑轨（`ui_ctx_feasibility` 内 `TICKS`），本常量不再被
/// 绘制路径引用，仅保留供测试（`ctx_tiers_are_ascending_and_contain_non_power_of_two`）
/// 与设计文档登记；若后续恢复档位表可直接复用。
#[allow(dead_code)]
pub const CTX_DISPLAY_TIERS: [u32; 7] = [8192, 16384, 32768, 49152, 65536, 98304, 131072];

/// GGUF 头部中与「上下文可行性」相关的模型元数据。
#[derive(Clone, Debug, Default)]
pub struct ModelMeta {
    /// 架构名（`general.architecture`，如 `qwen35` / `llama`）——用于拼其它 key 前缀。
    pub arch: String,
    /// 层数（`{arch}.block_count`）。
    pub n_layer: u32,
    /// KV 头数（`{arch}.attention.head_count_kv`；GQA 时小于 head_count）。
    pub n_head_kv: u32,
    /// K 的 head_dim（`{arch}.attention.key_length`，缺失时用 rope/embd 推导）。
    pub k_len: u32,
    /// V 的 head_dim（`{arch}.attention.value_length`，缺失时与 `k_len` 相同）。
    pub v_len: u32,
    /// 训练上下文上限（`{arch}.context_length`）；0 = 元数据缺失。
    pub n_ctx_train: u32,
    /// 模型文件字节数（= 权重近似体积）。
    pub size_bytes: u64,
}

// ---------- KV 值载体 ----------

/// 白名单 key 的解析结果（只保留数值 / 字符串两种，数组取数值最大值）。
#[derive(Clone, Debug)]
enum NumVal {
    U(u64),
    F(f64),
    S(String),
    /// 无法归纳为单一数值（如字符串数组）——读取时已完整跳过，安全忽略。
    Other,
}

impl NumVal {
    fn as_u64(&self) -> Option<u64> {
        match self {
            NumVal::U(v) => Some(*v),
            NumVal::F(v) if v.is_finite() && *v >= 0.0 => Some(*v as u64),
            _ => None,
        }
    }
}

// ---------- 基础读取（BufReader + 栈上定长缓冲，零逐元素分配） ----------
//
// 性能约束（v1.4.1 / P2-1）：词表数组常有 70 万条以上字符串，旧实现每条 `read_u64`
// 都会 `vec![0u8; 8]` 堆分配 + 一次裸 `File::seek` 系统调用 → 单模型解析 1.1~1.9s；
// 而该函数在 UI 绘制路径（`ensure_meta`）被调用，切模型那一帧会冻结。
// 现改为：`BufReader<File>`（64 KB 缓冲）+ 栈上 `[u8; N]` + `seek_relative`（不丢缓冲）。

/// 统一的缓冲读取器类型（`BufReader::seek_relative` 需要 `R: Seek`，`File` 满足）。
type Reader = BufReader<File>;

/// 缓冲容量：GGUF KV 区通常几十 KB ~ 几 MB，64 KB 能覆盖绝大多数小读与跳转。
const BUF_CAPACITY: usize = 64 * 1024;

fn read_u8(r: &mut Reader) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut Reader) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut Reader) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut Reader) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut Reader) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64(r: &mut Reader) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

/// 读取长度为 `len` 的 UTF-8 字节序列（key / 关注的字符串值）。
/// 会分配一次，但只会发生「元数据条数」这么多次，不影响热路径。
fn read_text(r: &mut Reader, len: u64) -> io::Result<String> {
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

/// 向前跳过 `n` 字节（不读入内存）。
///
/// 用 `BufReader::seek_relative` 而非 `File::seek`：目标仍在缓冲内时只调整游标
/// （零系统调用、不丢缓冲），字符串数组的几十万次跳转因此从 syscall 变成内存操作。
fn skip(r: &mut Reader, n: u64) -> io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    let step = n.min(i64::MAX as u64) as i64;
    r.seek_relative(step)
}

/// 定长标量类型（0..12）的字节宽度；string / array 返回 `None`（变长）。
fn elem_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1), // uint8 / int8 / bool
        2 | 3 => Some(2),     // uint16 / int16
        4..=6 => Some(4), // uint32 / int32 / float32
        10..=12 => Some(8), // uint64 / int64 / float64
        _ => None,            // 8 = string、9 = array，变长
    }
}

fn io_msg(what: &str, e: io::Error) -> String {
    format!("{}失败：{}（文件可能不完整或不是 GGUF）", what, e)
}

/// 完整跳过一条 KV 的值（含 string / array），保证后续解析不错位。
fn skip_value(f: &mut Reader, ty: u32) -> Result<(), String> {
    match ty {
        8 => {
            let n = read_u64(f).map_err(|e| io_msg("读取字符串长度", e))?;
            skip(f, n).map_err(|e| io_msg("跳过字符串", e))
        }
        9 => {
            let et = read_u32(f).map_err(|e| io_msg("读取数组元素类型", e))?;
            let cnt = read_u64(f).map_err(|e| io_msg("读取数组长度", e))?;
            if et == 8 {
                // 字符串数组（典型：tokenizer.ggml.tokens）：逐条跳长度 + 内容
                if cnt > MAX_KV_COUNT {
                    return Err(format!("数组元素过多：{}（疑似文件损坏）", cnt));
                }
                for _ in 0..cnt {
                    let l = read_u64(f).map_err(|e| io_msg("读取字符串长度", e))?;
                    skip(f, l).map_err(|e| io_msg("跳过字符串", e))?;
                }
                Ok(())
            } else {
                let es = elem_size(et)
                    .ok_or_else(|| format!("不支持嵌套数组（元素类型 {}）", et))?;
                let total = cnt
                    .checked_mul(es)
                    .ok_or_else(|| "数组字节数溢出（疑似文件损坏）".to_string())?;
                skip(f, total).map_err(|e| io_msg("跳过数组", e))
            }
        }
        t => {
            let es = elem_size(t)
                .ok_or_else(|| format!("未知的 GGUF 值类型：{}", t))?;
            skip(f, es).map_err(|e| io_msg("跳过标量", e))
        }
    }
}

/// 解析一条「关注 key」的值（只保留数值 / 字符串；数组取数值最大值）。
fn parse_value(f: &mut Reader, ty: u32) -> Result<NumVal, String> {
    match ty {
        0 => Ok(NumVal::U(read_u8(f).map_err(|e| io_msg("读数", e))? as u64)),
        1 => Ok(NumVal::U(
            (read_u8(f).map_err(|e| io_msg("读数", e))? as i8) as i64 as u64,
        )),
        2 => Ok(NumVal::U(read_u16(f).map_err(|e| io_msg("读数", e))? as u64)),
        3 => Ok(NumVal::U(
            (read_u16(f).map_err(|e| io_msg("读数", e))? as i16) as i64 as u64,
        )),
        4 => Ok(NumVal::U(read_u32(f).map_err(|e| io_msg("读数", e))? as u64)),
        5 => Ok(NumVal::U(read_u32(f).map_err(|e| io_msg("读数", e))? as i32 as i64 as u64)),
        6 => Ok(NumVal::F(read_f32(f).map_err(|e| io_msg("读数", e))? as f64)),
        7 => Ok(NumVal::U(read_u8(f).map_err(|e| io_msg("读数", e))? as u64)),
        8 => {
            let n = read_u64(f).map_err(|e| io_msg("读取字符串长度", e))?;
            if n > MAX_KEY_LEN * 256 {
                return Err(format!("字符串过长：{} 字节（疑似文件损坏）", n));
            }
            Ok(NumVal::S(
                read_text(f, n).map_err(|e| io_msg("读取字符串", e))?,
            ))
        }
        9 => {
            // 数组：逐元素读，数值取最大值（head_count_kv 允许逐层给出）。
            // 元素类型 / 长度已在调用点之前读入，这里只处理「值」，绝不再读一遍头。
            let et = read_u32(f).map_err(|e| io_msg("读取数组元素类型", e))?;
            let cnt = read_u64(f).map_err(|e| io_msg("读取数组长度", e))?;
            if et == 8 {
                // 字符串数组（典型：tokenizer.ggml.tokens）：完整跳过，安全忽略
                if cnt > MAX_KV_COUNT {
                    return Err(format!("数组元素过多：{}（疑似文件损坏）", cnt));
                }
                for _ in 0..cnt {
                    let l = read_u64(f).map_err(|e| io_msg("读取字符串长度", e))?;
                    skip(f, l).map_err(|e| io_msg("跳过字符串", e))?;
                }
                return Ok(NumVal::Other);
            }
            let Some(es) = elem_size(et) else {
                return Err(format!("不支持嵌套数组（元素类型 {}）", et));
            };
            if cnt > MAX_KV_COUNT {
                // 异常长度：按定宽直接跳过，安全忽略
                skip(f, cnt.saturating_mul(es)).map_err(|e| io_msg("跳过数组", e))?;
                return Ok(NumVal::Other);
            }
            let mut max_u: u64 = 0;
            for _ in 0..cnt {
                match parse_value(f, et)? {
                    NumVal::U(v) => max_u = max_u.max(v),
                    NumVal::F(v) => max_u = max_u.max(v.max(0.0) as u64),
                    _ => return Err("数组元素无法归纳为数值".into()),
                }
            }
            Ok(NumVal::U(max_u))
        }
        10 => Ok(NumVal::U(read_u64(f).map_err(|e| io_msg("读数", e))?)),
        11 => Ok(NumVal::U(
            read_u64(f).map_err(|e| io_msg("读数", e))? as i64 as u64,
        )),
        12 => Ok(NumVal::F(read_f64(f).map_err(|e| io_msg("读数", e))?)),
        t => Err(format!("未知的 GGUF 值类型：{}", t)),
    }
}

/// 是否为「上下文可行性」需要的 key（后缀匹配，前缀由 arch 决定）。
fn is_meta_key(key: &str) -> bool {
    const SUFFIXES: [&str; 8] = [
        ".block_count",
        ".attention.head_count_kv",
        ".attention.head_count",
        ".attention.key_length",
        ".attention.value_length",
        ".context_length",
        ".embedding_length",
        ".rope.dimension_count",
    ];
    SUFFIXES.iter().any(|s| key.ends_with(s))
}

/// 视觉投影器 / 词表类 GGUF 的架构名，不能作为 `llama-server -m` 的主模型。
///
/// 典型误选：`mmproj-F32.gguf` 的 `general.architecture = clip`。这类文件没有
/// transformer 的 `{arch}.block_count` / KV 头信息，旧代码会报出含义不明的
/// `缺少有效的 clip.block_count`；这里提前拦截并给出可操作说明。
fn is_non_llm_arch(arch: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    matches!(a.as_str(), "clip" | "mmproj" | "vision") || a.ends_with("_mmproj")
}

// ---------- 主入口 ----------

/// 只读 GGUF 头部，提取上下文可行性所需的元数据。
///
/// 不读取 tensor 数据（`seek_relative` 跳过），因此对大模型（30 GB）也是毫秒级；
/// 全程 `BufReader` 缓冲 + 栈上定长缓冲，词表数组的几十万次跳转不产生堆分配与系统调用。
/// 任何异常都返回 `Err`（绝不 panic），由调用方决定降级展示。
/// 打开模型文件并校验 GGUF 头部，返回 `(读取器, KV 数量, 文件字节数)`。
///
/// S5-5：从 `read_gguf_meta` 抽出。头部校验（magic / 版本 / KV 计数 / 文件长度）
/// 全是「格式不对就给出可操作错误」的独立关注点，混在解析主流程里把函数抬到 123 行；
/// 抽出来后主流程只剩「读 KV → 取结构参数」。语句顺序与错误文案逐字不变。
fn open_and_read_header(path: &Path) -> Result<(BufReader<File>, u64, u64), String> {
    let file = File::open(path)
        .map_err(|e| format!("无法打开模型文件：{}（{}）", path.display(), e))?;
    let size_bytes = file
        .metadata()
        .map_err(|e| format!("无法读取模型文件大小：{}", e))?
        .len();
    if size_bytes < 16 {
        return Err("文件过小，不是有效的 GGUF".into());
    }
    let mut f = BufReader::with_capacity(BUF_CAPACITY, file);

    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| io_msg("读取 magic", e))?;
    if magic != *b"GGUF" {
        return Err("不是 GGUF 文件（magic 校验失败）".into());
    }
    let version = read_u32(&mut f).map_err(|e| io_msg("读取版本号", e))?;
    // v1 的计数/长度字段是 u32，v2/v3 才是 u64；本模块统一按 u64 解析，故只支持 v2/v3。
    if !(2..=3).contains(&version) {
        return Err(format!(
            "不支持的 GGUF 版本：{}（GGUF v1 太旧，请用 v2/v3）",
            version
        ));
    }
    let tensor_count = read_u64(&mut f).map_err(|e| io_msg("读取张量数量", e))?;
    let kv_count = read_u64(&mut f).map_err(|e| io_msg("读取元数据数量", e))?;
    let _ = tensor_count; // 张量信息在 KV 之后，本模块无需读取
    if kv_count == 0 || kv_count > MAX_KV_COUNT {
        return Err(format!("GGUF 元数据数量异常：{}（疑似文件损坏）", kv_count));
    }
    Ok((f, kv_count, size_bytes))
}

pub fn read_gguf_meta(path: &Path) -> Result<ModelMeta, String> {
    // v1.7.4：MTP（多令牌预测/投机解码）草稿模型不能作为主模型 `-m` 启动。
    // ggml-org 把草稿模型命名为 `mtp-*.gguf`（与 mmproj/ggml-vocab 同为辅助文件）。
    // 文件名检查**先于**内容校验——即使文件损坏/为空也应给出可操作的指引，而不是
    // 让用户把它当主模型启动后 0xc0000005 崩溃。注意不能按架构过滤：Qwen4-35B-A3B
    // 主模型与草稿模型共享 `qwen4exp` 架构，只能依赖文件名约定。
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("mtp-") || lower.ends_with("-mtp") || lower.contains("-mtp-") {
            return Err(
                "该文件是 MTP（多令牌预测/投机解码）草稿模型，不能作为主模型启动；它是配合主模型做投机解码用的。请选择主 GGUF 模型文件（如 Qwen4-35B-A3B-*.gguf）。"
                    .into(),
            );
        }
    }
    let (mut f, kv_count, size_bytes) = open_and_read_header(path)?;

    let mut arch = String::new();
    let mut nums: HashMap<String, NumVal> = HashMap::new();

    for _ in 0..kv_count {
        let klen = read_u64(&mut f).map_err(|e| io_msg("读取 key 长度", e))?;
        if klen == 0 || klen > MAX_KEY_LEN {
            return Err(format!("key 长度异常：{}（疑似文件损坏）", klen));
        }
        let key = read_text(&mut f, klen).map_err(|e| io_msg("读取 key", e))?;
        let ty = read_u32(&mut f).map_err(|e| io_msg("读取值类型", e))?;

        if key == "general.architecture" {
            match parse_value(&mut f, ty)? {
                NumVal::S(s) => arch = s,
                _ => return Err("general.architecture 不是字符串".into()),
            }
        } else if is_meta_key(&key) {
            let v = parse_value(&mut f, ty)?;
            nums.insert(key, v);
        } else {
            // 不关注的 key（含巨大的 tokenizer 词表）：完整跳过，不分配内存
            skip_value(&mut f, ty)?;
        }
    }

    if arch.is_empty() {
        return Err("缺少 general.architecture（不是标准 GGUF）".into());
    }
    if is_non_llm_arch(&arch) {
        return Err(format!(
            "该文件是视觉投影模型（架构 {}），不能作为主模型启动；请选择主 GGUF 文件。",
            arch
        ));
    }

    // 按 `{arch}.xxx` 取值
    let get = |suffix: &str| -> Option<u64> {
        nums.get(&format!("{}.{}", arch, suffix)).and_then(|v| v.as_u64())
    };

    let n_layer = get("block_count")
        .filter(|v| *v > 0 && *v <= 1000)
        .ok_or_else(|| format!("缺少有效的 {}.block_count", arch))? as u32;
    let n_head_kv = get("attention.head_count_kv")
        .or_else(|| get("attention.head_count"))
        .filter(|v| *v > 0 && *v <= 1024)
        .ok_or_else(|| format!("缺少有效的 {}.attention.head_count_kv", arch))? as u32;

    // head_dim：优先 key_length -> rope.dimension_count -> embedding_length/head_count -> 兜底 256
    let head_dim = get("attention.key_length")
        .or_else(|| get("rope.dimension_count"))
        .or_else(|| {
            let embd = get("embedding_length")?;
            let heads = get("attention.head_count")?;
            embd.checked_div(heads)
        })
        .filter(|v| *v > 0 && *v <= 65536)
        .unwrap_or(KV_LEN_FALLBACK as u64) as u32;

    let k_len = get("attention.key_length")
        .filter(|v| *v > 0)
        .unwrap_or(head_dim as u64) as u32;
    let v_len = get("attention.value_length")
        .filter(|v| *v > 0)
        .unwrap_or(k_len as u64) as u32;
    let n_ctx_train = get("context_length").unwrap_or(0).min(u32::MAX as u64) as u32;

    Ok(ModelMeta {
        arch,
        n_layer,
        n_head_kv,
        k_len,
        v_len,
        n_ctx_train,
        size_bytes,
    })
}

// ---------- 计算（纯函数，可单测） ----------

/// KV 缓存「每 token 字节数」（F16）。
///
/// `block_count × head_count_kv × (key_length + value_length) × 2 字节`
///
/// 量纲校验：0.8B(24/2/256+256) = 49152 B = 48 KB；4B(32/4) = 131072 B = 128 KB。
pub fn kv_bytes_per_token(m: &ModelMeta) -> u64 {
    let dim = (m.k_len as u64).saturating_add(m.v_len as u64);
    (m.n_layer as u64)
        .saturating_mul(m.n_head_kv as u64)
        .saturating_mul(dim)
        .saturating_mul(2) // F16 = 2 字节/元素
}

/// 指定上下文下的 KV 缓存显存（MB，向上取整）。
pub fn kv_mb(m: &ModelMeta, n_ctx: u32) -> u64 {
    let bytes = kv_bytes_per_token(m).saturating_mul(n_ctx as u64);
    bytes.saturating_add(1048575) / 1048576
}

/// 模型权重体积（MB，向上取整）。
pub fn model_mb(m: &ModelMeta) -> u64 {
    m.size_bytes.saturating_add(1048575) / 1048576
}

/// 在 `avail_vram_mb`（可用显存）内，返回**最大可行**的 n_ctx 档位。
///
/// - 预算 = 可用显存 - 预留（`reserve_mb`）- 模型体积；
/// - 只从 `CTX_TIERS` 的档位里挑（多为接近 2 的幂的整档，另含 49152 / 98304
///   这类针对 0.8B + 6GB 卡优化的档位；档位已覆盖到 1M，与 UI 滑轨同源），
///   且不超过模型训练上下文 `n_ctx_train`；是否能给出 512K / 1M 仍取决于显存预算，
///   不存在"推荐档位只到 256K"的人为上限；
/// - 没有任何档位放得下 → 返回 `0`（调用方据此禁用「应用推荐」并提示换更小模型/量化）。
pub fn max_feasible_ctx(m: &ModelMeta, avail_vram_mb: u64, reserve_mb: u64) -> u32 {
    if kv_bytes_per_token(m) == 0 {
        return 0;
    }
    let budget = avail_vram_mb
        .saturating_sub(reserve_mb)
        .saturating_sub(model_mb(m));
    // 训练上下文上限：0（元数据缺失）时放开到最大档位
    let cap = if m.n_ctx_train == 0 {
        *CTX_TIERS.last().unwrap_or(&262144)
    } else {
        m.n_ctx_train
    };
    let mut best: u32 = 0;
    for &tier in CTX_TIERS.iter() {
        if tier > cap {
            break;
        }
        if kv_mb(m, tier) <= budget {
            best = tier;
        }
    }
    best
}

/// 推荐上下文档位的**纯函数**（S5-4 从 `app.rs` 下沉：它只依赖本模块的
/// `max_feasible_ctx` / `CTX_TIERS`，留在 UI 壳里等于把策略焊死在渲染层）。
/// 规则（v1.4.1 / P3-1）：
/// - 有显存信息（`avail_mb > 0`）→ **只信显存**：直接返回 `max_feasible_ctx`，
///   其值为 `0` 表示「连最小档位都放不下」，必须原样返回 `0`（调用方据此禁用一键按钮），
///   绝不再按 `2×need_tokens` 抖出一个会 OOM 的档位；
/// - 无显存信息（非 NVIDIA / nvidia-smi 不可用）→ 退化为「≥ 2×need_tokens 的最小档位」，
///   并以模型训练上下文为上限。
pub(crate) fn recommend_ctx_pure(
    meta: Option<&ModelMeta>,
    avail_mb: u64,
    reserve_mb: u64,
    need_tokens: u64,
) -> u32 {
    let need = need_tokens.saturating_mul(2).max(8192);
    match meta {
        Some(m) if avail_mb > 0 => max_feasible_ctx(m, avail_mb, reserve_mb),
        Some(m) => {
            let cap = if m.n_ctx_train == 0 { 262144 } else { m.n_ctx_train };
            CTX_TIERS
                .iter()
                .copied()
                .find(|&t| (t as u64) >= need && t <= cap)
                .unwrap_or(cap)
        }
        None => CTX_TIERS
            .iter()
            .copied()
            .find(|&t| (t as u64) >= need)
            .unwrap_or(262144),
    }
}

/// 「一键调到推荐值」按钮是否应渲染（v1.4.2 纯函数；S5-4 从 `app.rs` 下沉）。
///
/// 反例（QA 实跑）：0.8B + avail=1400 → rec=4096 < 本次请求 53498 tokens。若仍给按钮，
/// 用户点了重启后**必然再撞同一个 400**，还与上方「请把上下文调到 ≥ 2N」自相矛盾。
///
/// 规则：
/// - `rec == 0`（显存连最小档位都放不下）→ 不渲染（走「无法给出安全推荐值」提示）；
/// - `prompt_tokens == 0`（服务端未给出 token 数、解析失败）→ **保持旧行为**渲染，不误伤；
/// - 其余 → 仅当 `rec >= prompt_tokens` 才渲染（否则渲染「显存最多只支持 N 档」提示）。
pub(crate) fn ctx_fix_button_visible(rec: u32, prompt_tokens: u64) -> bool {
    if rec == 0 {
        return false;
    }
    if prompt_tokens == 0 {
        return true;
    }
    (rec as u64) >= prompt_tokens
}

/// 人类可读的「每 token KV 大小」（如 `48 KB` / `1.5 KB`）。
pub fn fmt_kv_per_token(m: &ModelMeta) -> String {
    let b = kv_bytes_per_token(m);
    if b == 0 {
        "—".to_string()
    } else if b.is_multiple_of(1024) {
        format!("{} KB", b / 1024)
    } else {
        format!("{:.1} KB", b as f64 / 1024.0)
    }
}

/// MB → 人类可读（`≥1024 MB` 用 GB，保留 1 位小数）。
pub fn fmt_mb_gb(mb: u64) -> String {
    if mb >= 1024 {
        format!("{:.1} GB", mb as f64 / 1024.0)
    } else {
        format!("{} MB", mb)
    }
}

// ---------- 单元测试 ----------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    // ---- 测试专用：构造最小 GGUF 头部字节流 ----

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // type 4 = uint32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, v: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // type 8 = string
        push_str(buf, v);
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // type 9 = array
        buf.extend_from_slice(&8u32.to_le_bytes()); // 元素类型 string
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            push_str(buf, it);
        }
    }

    fn push_kv_u32_array(buf: &mut Vec<u8>, key: &str, items: &[u32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes()); // 元素类型 uint32
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            buf.extend_from_slice(&it.to_le_bytes());
        }
    }

    /// 构造一份「0.8B 参数 + 含字符串数组干扰项」的最小 GGUF 头部。
    fn build_gguf_08b() -> Vec<u8> {
        let mut kv: Vec<u8> = Vec::new();
        let mut count = 0u64;
        push_kv_str(&mut kv, "general.architecture", "qwen35");
        count += 1;
        // 干扰项：字符串数组（模拟 tokenizer.ggml.tokens），必须被完整跳过
        push_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &["<pad>", "hello", "世", "界界"]);
        count += 1;
        // 干扰项：uint32 数组
        push_kv_u32_array(&mut kv, "llama.attention.head_count_kv", &[4, 4]);
        count += 1;
        push_kv_u32(&mut kv, "qwen35.block_count", 24);
        count += 1;
        push_kv_u32(&mut kv, "qwen35.attention.head_count_kv", 2);
        count += 1;
        push_kv_u32(&mut kv, "qwen35.attention.key_length", 256);
        count += 1;
        push_kv_u32(&mut kv, "qwen35.attention.value_length", 256);
        count += 1;
        push_kv_u32(&mut kv, "qwen35.context_length", 262144);
        count += 1;

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&count.to_le_bytes()); // kv_count
        buf.extend_from_slice(&kv);
        buf
    }

    /// 写临时文件（零新增 crate：用进程号 + 纳秒做唯一名）。
    fn write_temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "llama_station_test_{}_{}_{}.gguf",
            std::process::id(),
            nanos,
            name
        ));
        let mut f = File::create(&p).expect("创建临时文件失败");
        f.write_all(bytes).expect("写入临时文件失败");
        f.flush().ok();
        p
    }

    /// 写**指定文件名**（不带前缀）的临时文件——用于「按文件名判定」的单测
    /// （如 MTP 草稿模型必须命中 `mtp-*` 约定，文件名须以 `mtp-` 开头，无法用
    /// write_temp 的前缀模板）。调用方负责删除。
    fn write_named_temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(name);
        let mut f = File::create(&p).expect("创建临时文件失败");
        f.write_all(bytes).expect("写入临时文件失败");
        f.flush().ok();
        p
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

    fn meta_4b() -> ModelMeta {
        ModelMeta {
            arch: "qwen35".into(),
            n_layer: 32,
            n_head_kv: 4,
            k_len: 256,
            v_len: 256,
            n_ctx_train: 262144,
            size_bytes: 4588 * 1048576,
        }
    }

    fn meta_35b() -> ModelMeta {
        ModelMeta {
            arch: "qwen4moe".into(),
            n_layer: 41,
            n_head_kv: 2,
            k_len: 256,
            v_len: 256,
            n_ctx_train: 1048576,
            size_bytes: 31 * 1024 * 1048576,
        }
    }

    // ---- KV 公式量纲（与主理人真机实测对齐） ----

    #[test]
    fn kv_bytes_per_token_matches_measured_08b() {
        // 48 KB/token；8K = 384 MB（实测一致）
        assert_eq!(kv_bytes_per_token(&meta_08b()), 48 * 1024);
        assert_eq!(kv_mb(&meta_08b(), 8192), 384);
        assert_eq!(kv_mb(&meta_08b(), 65536), 3072);
    }

    #[test]
    fn kv_bytes_per_token_matches_measured_4b() {
        // 128 KB/token；8K = 1024 MB（实测一致）
        assert_eq!(kv_bytes_per_token(&meta_4b()), 128 * 1024);
        assert_eq!(kv_mb(&meta_4b(), 8192), 1024);
        assert_eq!(kv_mb(&meta_4b(), 32768), 4096);
    }

    #[test]
    fn kv_bytes_per_token_matches_measured_35b() {
        // 82 KB/token（41 × 2 × 512 × 2 = 83968 B = 82 KB）
        assert_eq!(kv_bytes_per_token(&meta_35b()), 83968);
        assert_eq!(fmt_kv_per_token(&meta_35b()), "82 KB");
    }

    // ---- 推荐档位（6GB 卡场景） ----

    #[test]
    fn max_feasible_ctx_08b_on_6gb_allows_64k_or_more() {
        // 6000 MB 可用 - 512 预留 - 537 模型 = 4951 MB 预算；
        // 64K 需 3072 MB ✓，96K 需 4608 MB ✓（最优档），128K 需 6144 MB ✗
        let got = max_feasible_ctx(&meta_08b(), 6000, 512);
        assert_eq!(got, 98304, "0.8B 在 6GB 卡上应推荐 96K（留余量），实际 {}", got);
        assert!(got >= 65536);
    }

    #[test]
    fn max_feasible_ctx_picks_48k_tier_when_64k_too_tight() {
        // 3400 - 512 - 537 = 2351 MB 预算：48K 需 2304 MB ✓、64K 需 3072 MB ✗ -> 48K
        assert_eq!(max_feasible_ctx(&meta_08b(), 3400, 512), 49152);
        // 同理在更紧的预算下应退到 32K（1536 MB）
        assert_eq!(max_feasible_ctx(&meta_08b(), 2600, 512), 32768);
    }

    #[test]
    fn ctx_tiers_are_ascending_and_contain_non_power_of_two() {
        // 档位必须严格升序（max_feasible_ctx 依赖升序遍历取最优）
        for w in CTX_TIERS.windows(2) {
            assert!(w[0] < w[1], "档位必须升序：{} >= {}", w[0], w[1]);
        }
        // 48K / 96K 非 2 的幂档必须存在（0.8B 上 96K 是「放下且有对话余量」的最优档）
        assert!(CTX_TIERS.contains(&49152));
        assert!(CTX_TIERS.contains(&98304));
        for t in CTX_DISPLAY_TIERS {
            assert!(CTX_TIERS.contains(&t), "展示档位 {} 必须在候选集合内", t);
        }
    }

    #[test]
    fn max_feasible_ctx_4b_on_6gb_capped_at_16k() {
        // 6000 - 512 - 4588 = 900 MB 预算；8K 需 1024 MB（放不下）-> 4K（512 MB）
        let got = max_feasible_ctx(&meta_4b(), 6000, 512);
        assert!(got <= 16384, "4B 在 6GB 卡上不应推荐 >16K，实际 {}", got);
        assert_eq!(got, 4096);
    }

    #[test]
    fn max_feasible_ctx_none_fits_returns_zero() {
        // 显存只剩 100 MB：任何档位都放不下 -> 0（调用方据此禁用推荐按钮）
        assert_eq!(max_feasible_ctx(&meta_08b(), 100, 0), 0);
    }

    #[test]
    fn max_feasible_ctx_respects_train_ctx() {
        let mut m = meta_08b();
        m.n_ctx_train = 8192; // 训练上下文只有 8K：不得推荐更高
        assert_eq!(max_feasible_ctx(&m, 24000, 512), 8192);
    }

    #[test]
    fn max_feasible_ctx_reserve_saturates() {
        // 预留 > 可用：不应 panic / 不应下溢
        assert_eq!(max_feasible_ctx(&meta_08b(), 100, 1000), 0);
    }

    // ---- 真实解析（合成 GGUF 字节流） ----

    #[test]
    fn read_gguf_meta_parses_minimal_file() {
        let bytes = build_gguf_08b();
        let p = write_temp("minimal", &bytes);
        let m = read_gguf_meta(&p).expect("应能解析合成 GGUF");
        let _ = std::fs::remove_file(&p);

        assert_eq!(m.arch, "qwen35");
        assert_eq!(m.n_layer, 24);
        assert_eq!(m.n_head_kv, 2);
        assert_eq!(m.k_len, 256);
        assert_eq!(m.v_len, 256);
        assert_eq!(m.n_ctx_train, 262144);
        assert_eq!(m.size_bytes, bytes.len() as u64);
        // 关键：字符串数组干扰项被完整跳过，后续 KV 未错位
        assert_eq!(kv_bytes_per_token(&m), 48 * 1024);
        assert_eq!(fmt_kv_per_token(&m), "48 KB");
    }

    #[test]
    fn read_gguf_meta_bad_magic_returns_err() {
        let bytes = b"NOPExxxxxxxxxxxxxxxxxxxx".to_vec();
        let p = write_temp("badmagic", &bytes);
        let r = read_gguf_meta(&p);
        let _ = std::fs::remove_file(&p);
        assert!(r.is_err(), "非 GGUF 应返回 Err");
        assert!(r.unwrap_err().contains("GGUF"));
    }

    #[test]
    fn read_gguf_meta_rejects_clip_projector_with_actionable_message() {
        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "clip");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        bytes.extend_from_slice(&kv);

        let p = write_temp("clip-projector", &bytes);
        let err = read_gguf_meta(&p).unwrap_err();
        let _ = std::fs::remove_file(&p);

        assert!(err.contains("视觉投影模型"), "实际：{}", err);
        assert!(err.contains("不能作为主模型"), "实际：{}", err);
        assert!(!err.contains("clip.block_count"), "不应再暴露无意义的底层字段错误");
    }

    // v1.7.4：MTP（多令牌预测/投机解码）草稿模型不能作为主模型 `-m` 启动
    // （llama-server 加载时 0xc0000005 崩溃）。文件名检查先于内容校验——即使
    // 文件损坏/为空也应给出可操作的指引。
    #[test]
    fn read_gguf_meta_rejects_mtp_draft_by_filename() {
        // 空文件（内容任意即可）：文件名命中 `mtp-*` 约定就必须先被拦截。
        let p = write_named_temp("mtp-Qwen4-35B-A3B-BF16.gguf", b"");
        let err = read_gguf_meta(&p).unwrap_err();
        let _ = std::fs::remove_file(&p);
        assert!(err.contains("MTP"), "应点名 MTP，实际：{}", err);
        assert!(err.contains("草稿模型"), "应说明是草稿模型，实际：{}", err);
        assert!(err.contains("不能作为主模型"), "应说明不能作为主模型，实际：{}", err);
    }

    /// 合法主模型（Qwen4-35B-A3B，与草稿模型共享 `qwen4exp` 架构）：同名空文件
    /// **不得**命中 MTP 分支，继续走原内容校验（空文件 -> 「文件过小」）。
    #[test]
    fn read_gguf_meta_does_not_reject_legitimate_main_model_by_name() {
        let p = write_named_temp("Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf", b"");
        let err = read_gguf_meta(&p).unwrap_err();
        let _ = std::fs::remove_file(&p);
        assert!(!err.contains("MTP"), "合法主模型不应被 MTP 分支拦截，实际：{}", err);
        assert!(
            err.contains("过小") || err.contains("GGUF"),
            "应继续走原内容校验（空文件 -> 过小/非 GGUF），实际：{}",
            err
        );
    }

    /// P3-2（v1.4.1）：v1 的计数/长度字段是 u32，本模块统一按 u64 解析，
    /// 故必须**明确拒绝 v1**（旧代码声称 v1~v3 兼容，实际 v1 文件必然解析失败）。
    #[test]
    fn read_gguf_meta_rejects_gguf_v1() {
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&1u32.to_le_bytes()); // version 1
        bytes.extend_from_slice(&0u32.to_le_bytes()); // tensor_count (u32 in v1)
        bytes.extend_from_slice(&1u32.to_le_bytes()); // kv_count (u32 in v1)
        push_kv_str(&mut bytes, "general.architecture", "llama");
        let p = write_temp("v1", &bytes);
        let r = read_gguf_meta(&p);
        let _ = std::fs::remove_file(&p);
        let err = r.expect_err("GGUF v1 必须返回 Err");
        assert!(err.contains("v1"), "错误文案应点名 v1 太旧，实际：{}", err);
        assert!(err.contains("v2"), "错误文案应指引 v2/v3，实际：{}", err);
    }

    #[test]
    fn read_gguf_meta_empty_file_returns_err() {
        let p = write_temp("empty", b"");
        let r = read_gguf_meta(&p);
        let _ = std::fs::remove_file(&p);
        assert!(r.is_err(), "空文件应返回 Err");
    }

    #[test]
    fn read_gguf_meta_missing_path_returns_err() {
        let p = std::env::temp_dir().join("llama_station_no_such_model_xyz.gguf");
        let _ = std::fs::remove_file(&p);
        assert!(read_gguf_meta(&p).is_err(), "不存在的文件应返回 Err");
    }

    #[test]
    fn read_gguf_meta_truncated_returns_err() {
        let mut bytes = build_gguf_08b();
        bytes.truncate(bytes.len() / 2); // 截断 KV 值 -> 读失败
        let p = write_temp("truncated", &bytes);
        let r = read_gguf_meta(&p);
        let _ = std::fs::remove_file(&p);
        assert!(r.is_err(), "截断文件应返回 Err 而非 panic");
    }

    #[test]
    fn read_gguf_meta_derives_head_dim_when_key_length_absent() {
        // 无 key_length / value_length：用 embedding_length / head_count 推导 head_dim
        let mut kv: Vec<u8> = Vec::new();
        let mut count = 0u64;
        push_kv_str(&mut kv, "general.architecture", "llama");
        count += 1;
        push_kv_u32(&mut kv, "llama.block_count", 32);
        count += 1;
        push_kv_u32(&mut kv, "llama.attention.head_count", 32);
        count += 1;
        push_kv_u32(&mut kv, "llama.attention.head_count_kv", 8);
        count += 1;
        push_kv_u32(&mut kv, "llama.embedding_length", 4096);
        count += 1;

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&kv);

        let p = write_temp("derive", &buf);
        let m = read_gguf_meta(&p).expect("应能推导 head_dim");
        let _ = std::fs::remove_file(&p);

        assert_eq!(m.k_len, 128, "4096 / 32 = 128");
        assert_eq!(m.v_len, 128);
        assert_eq!(kv_bytes_per_token(&m), 32 * 8 * 256 * 2);
    }

    #[test]
    fn fmt_helpers_are_sane() {
        assert_eq!(fmt_mb_gb(384), "384 MB");
        assert_eq!(fmt_mb_gb(3072), "3.0 GB");
        assert_eq!(fmt_mb_gb(1024), "1.0 GB");
    }

    /// 解析耗时 bench（可选）：设置 `LLAMA_STATION_BENCH_GGUF="路径1;路径2"` 时逐文件计时打印。
    ///
    /// 用法：`LLAMA_STATION_BENCH_GGUF="a.gguf;b.gguf" cargo test --release bench_gguf_parse_optional -- --nocapture`
    #[test]
    fn bench_gguf_parse_optional() {
        let Ok(spec) = std::env::var("LLAMA_STATION_BENCH_GGUF") else {
            return;
        };
        for p in spec.split(';').filter(|s| !s.trim().is_empty()) {
            let path = std::path::Path::new(p.trim());
            let t0 = std::time::Instant::now();
            let r = read_gguf_meta(path);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            match r {
                Ok(m) => println!(
                    "[bench] {:>8.1} ms  {:<62} 层数={} KV头={} 每token={}KB",
                    ms,
                    p.trim(),
                    m.n_layer,
                    m.n_head_kv,
                    kv_bytes_per_token(&m) / 1024
                ),
                Err(e) => println!("[bench] {:>8.1} ms  {:<62} 解析失败：{}", ms, p.trim(), e),
            }
        }
    }

    /// 真实模型回归（可选）：设置 `LLAMA_STATION_MODELS_DIR` 时逐个解析真实 GGUF 并打印
    /// KV per token（未设置则直接跳过，不影响普通 `cargo test`）。
    ///
    /// 用 `cargo test -- --nocapture` 查看输出，用于确认公式与真机实测（48/128/82 KB）吻合。
    #[test]
    fn real_models_optional_smoke() {
        let Ok(dir) = std::env::var("LLAMA_STATION_MODELS_DIR") else {
            return;
        };
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return;
        };
        let mut paths: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .map(|x| x.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            })
            // 主理人关注的 3 个真实模型（其余如 ggml-vocab-* 跳过，避免噪音）
            .filter(|p| {
                !p.file_name()
                    .map(|n| n.to_string_lossy().to_lowercase().starts_with("ggml-vocab"))
                    .unwrap_or(true)
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            return;
        }
        for p in paths {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            match read_gguf_meta(&p) {
                Ok(m) => {
                    println!(
                        "[真实模型] {}\n  架构={} 层数={} KV头={} k_len={} v_len={} 训练上下文={} 体积={}\n  每 token KV={} · 8K={} · 64K={} · 96K={} · 6GB卡最大可行档位={}",
                        name,
                        m.arch,
                        m.n_layer,
                        m.n_head_kv,
                        m.k_len,
                        m.v_len,
                        m.n_ctx_train,
                        fmt_mb_gb(model_mb(&m)),
                        fmt_kv_per_token(&m),
                        fmt_mb_gb(kv_mb(&m, 8192)),
                        fmt_mb_gb(kv_mb(&m, 65536)),
                        fmt_mb_gb(kv_mb(&m, 98304)),
                        max_feasible_ctx(&m, 5000, 512),
                    );
                }
                Err(e) => println!("[真实模型] {} 解析失败：{}", name, e),
            }
        }
    }

    // ---------- S5-5：新抽出的头部校验（原来埋在 123 行的 read_gguf_meta 里） ----------

    /// 拼一个只有头部的 GGUF：magic + version(u32) + tensor_count(u64) + kv_count(u64)。
    fn gguf_header(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&version.to_le_bytes());
        v.extend_from_slice(&tensor_count.to_le_bytes());
        v.extend_from_slice(&kv_count.to_le_bytes());
        v
    }

    /// 小于 16 字节：连头部都装不下，必须报「文件过小」而不是读越界/panic。
    #[test]
    fn s5_header_rejects_too_small_file() {
        let p = write_temp("tiny", &gguf_header(3, 0, 0)[..8].to_vec());
        let e = open_and_read_header(&p).expect_err("8 字节文件必须被拒");
        let _ = std::fs::remove_file(&p);
        assert!(e.contains("文件过小"), "错误文案必须可操作：{}", e);
    }

    /// magic 不对：明确说「不是 GGUF 文件」，不能落到后续解析里报出莫名其妙的错。
    #[test]
    fn s5_header_rejects_bad_magic() {
        let mut bytes = gguf_header(3, 0, 1);
        bytes[0] = b'X';
        let p = write_temp("badmagic", &bytes);
        let e = open_and_read_header(&p).expect_err("magic 错必须被拒");
        let _ = std::fs::remove_file(&p);
        assert!(e.contains("不是 GGUF 文件"), "{}", e);
    }

    /// GGUF v1 的计数是 u32，本模块只按 u64 解析 → 必须明确拒绝而不是读错位。
    #[test]
    fn s5_header_rejects_unsupported_version() {
        let p = write_temp("v1", &gguf_header(1, 0, 1));
        let e = open_and_read_header(&p).expect_err("v1 必须被拒");
        let _ = std::fs::remove_file(&p);
        assert!(e.contains("不支持的 GGUF 版本"), "{}", e);

        // v2 是支持的下界
        let p2 = write_temp("v2", &gguf_header(2, 0, 1));
        let ok = open_and_read_header(&p2);
        let _ = std::fs::remove_file(&p2);
        assert!(ok.is_ok(), "v2 必须被接受：{:?}", ok.err());
    }

    /// kv_count 为 0 或超上限：疑似损坏，必须在进入 KV 循环前就拒绝。
    #[test]
    fn s5_header_rejects_absurd_kv_count() {
        let p = write_temp("kv0", &gguf_header(3, 0, 0));
        let e = open_and_read_header(&p).expect_err("kv_count=0 必须被拒");
        let _ = std::fs::remove_file(&p);
        assert!(e.contains("元数据数量异常"), "{}", e);

        let p2 = write_temp("kvhuge", &gguf_header(3, 0, MAX_KV_COUNT + 1));
        let e2 = open_and_read_header(&p2).expect_err("kv_count 超上限必须被拒");
        let _ = std::fs::remove_file(&p2);
        assert!(e2.contains("元数据数量异常"), "{}", e2);
    }

    // ---------- S6-3：GGUF 解析器的变异测试 ----------
    //
    // `read_gguf_meta` 吃的是**用户从网上下回来的文件**：magic / 版本 / kv_count /
    // 数组长度 / 字符串长度全靠手写校验。在 S6-3 之前它只有 4 条 happy-path 边界
    // 用例，等于「防御性代码写了但没人验证它真能挡住」。
    //
    // 这里不引入 cargo-fuzz（环境重、CI 上难跑），而是**确定性变异 + catch_unwind**：
    // 同一 seed 永远产生同一批输入，失败可复现；断言只有一条——
    // **返回 Ok 或 Err 都行，但不许 panic、不许把进程撑爆**。

    /// 确定性 LCG（Numerical Recipes 常数）。取高位：LCG 的低位周期很短，
    /// 直接 `% n` 会得到肉眼可见的规律，变异质量差。
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    /// 按种子造一个变异体。`kind` 只用于失败时报出是哪一类，便于复现。
    fn mutate_gguf(rng: &mut Lcg, valid: &[u8], max_len: usize) -> (Vec<u8>, &'static str) {
        match rng.below(8) {
            // 1) 全 0 / 全 0xFF：最短的「不是文件」的形状
            0 => {
                let n = rng.below(max_len.min(256));
                (vec![0u8; n], "all-zero")
            }
            1 => {
                let n = rng.below(max_len.min(256));
                (vec![0xFFu8; n], "all-0xFF")
            }
            // 2) 纯随机字节
            2 => {
                let n = rng.below(max_len.min(1024));
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push((rng.next() & 0xFF) as u8);
                }
                (v, "random")
            }
            // 3) 合法文件 + 若干字节翻转（最容易打进深层分支的一类）
            3 => {
                let mut v = valid.to_vec();
                let flips = 1 + rng.below(8);
                for _ in 0..flips {
                    if v.is_empty() {
                        break;
                    }
                    let i = rng.below(v.len());
                    v[i] ^= (rng.next() & 0xFF) as u8;
                }
                (v, "bitflip")
            }
            // 4) 合法文件在随机位置截断（模拟下载中断的残缺 GGUF）
            4 => {
                let cut = rng.below(valid.len().max(1));
                (valid[..cut.min(valid.len())].to_vec(), "truncated")
            }
            // 5) 合法头部 + 超长 kv_count（把「疑似损坏」那条上限逼出来）
            5 => {
                let mut v = gguf_header(3, 0, u64::MAX - rng.below(1024) as u64);
                v.extend_from_slice(&valid[24.min(valid.len())..]);
                (v, "huge-kv-count")
            }
            // 6) 合法头部 + 声明一个天文数字长度的字符串值
            6 => {
                let mut v = gguf_header(3, 0, 1);
                // key: 长度 4 + "gen."（凑一个非 meta key，走 skip_value 分支）
                v.extend_from_slice(&4u64.to_le_bytes());
                v.extend_from_slice(b"gen.");
                v.extend_from_slice(&8u32.to_le_bytes()); // 类型 = 字符串
                v.extend_from_slice(&(1u64 << 40).to_le_bytes()); // 1 TiB
                (v, "absurd-string-len")
            }
            // 7) 合法文件 + 尾部垃圾（多余字节不应改变结论）
            _ => {
                let mut v = valid.to_vec();
                let extra = rng.below(512);
                for _ in 0..extra {
                    v.push((rng.next() & 0xFF) as u8);
                }
                (v, "tail-garbage")
            }
        }
    }

    /// 2000 个确定性变异体喂给 `read_gguf_meta`：**一个都不许 panic**。
    ///
    /// 为什么这条值得存在：解析器的每一条上限（`MAX_KEY_LEN` / `MAX_KV_COUNT` /
    /// `checked_mul` / `skip_value` 的递归深度）都只在「恶意输入」下才生效，
    /// 正常模型文件永远走不到。没有这种测试，那些分支就是**写完即死**的代码。
    #[test]
    fn s6_gguf_parser_never_panics_on_mutated_input() {
        use std::io::{Seek, Write};
        const ITERS: usize = 2000;
        const MAX_LEN: usize = 64 * 1024; // 输入上限：避免某次变异拖慢整个测试
        let valid = build_gguf_08b();
        let path = std::env::temp_dir().join(format!(
            "llama_station_fuzz_{}.gguf",
            std::process::id()
        ));
        // 固定种子：失败时 `cargo test s6_gguf` 能**原样复现**同一串输入。
        let mut rng = Lcg::new(0x5EED_6007_0000_0001u64);
        // 复用同一个写句柄：2000 次「create + close」在 Windows 上要 2s 以上
        // （每次新建文件都会触发一次杀毒扫描），复用它之后降到 0.4s 量级。
        // 解析侧仍是按路径打开的只读句柄，测的依然是真实文件读取路径。
        let mut wf = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("创建临时文件失败");

        let mut ok_count = 0usize;
        for i in 0..ITERS {
            let (bytes, kind) = mutate_gguf(&mut rng, &valid, MAX_LEN);
            assert!(
                bytes.len() <= MAX_LEN,
                "第 {} 个变异体（{}）超过输入上限：{} 字节",
                i,
                kind,
                bytes.len()
            );
            // 截断到 0 再写，等价于每次覆盖一个新文件，但不新建 inode。
            wf.set_len(0).expect("截断临时文件失败");
            wf.seek(std::io::SeekFrom::Start(0)).expect("定位失败");
            wf.write_all(&bytes).expect("写临时文件失败");
            wf.flush().expect("刷盘失败");

            // `read_gguf_meta` 只读文件，捕获 panic 即可；LeakSanitizer 之类不参与。
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                read_gguf_meta(&path)
            }));
            match outcome {
                Ok(Ok(_)) => ok_count += 1,
                Ok(Err(_)) => {} // 拒绝也是正确行为
                Err(_) => {
                    // 失败时把输入落盘，便于本地复现（而不是只留一句 panic）
                    let dump = std::env::temp_dir()
                        .join(format!("gguf_fuzz_fail_{}_{}.bin", std::process::id(), i));
                    let _ = std::fs::write(&dump, &bytes);
                    panic!(
                        "第 {} 个变异体（{}，{} 字节）导致 read_gguf_meta panic\
                         ——解析器不得对任意输入 panic。输入已存到 {}：{:?}",
                        i,
                        kind,
                        bytes.len(),
                        dump.display(),
                        dump
                    );
                }
            }
        }
        let _ = std::fs::remove_file(&path);

        // 粗哨兵，防止「解析器被改成照单全收」也能过测试。
        //
        // 实测基线：固定种子下 2000 个变异体里有 **286 个仍被接受**——它们基本都是
        // 「尾部垃圾」与「翻转落在张量数据区」这两类：解析器只看头部与 KV，尾部
        // 多余字节本来就不该改变结论。所以阈值取 1/4（500）而不是 0，既留了余量，
        // 又能在「校验被删掉」时立刻报警。
        assert!(
            ok_count < ITERS / 4,
            "变异体里竟然有 {}/{} 个被当成合法模型——校验明显失效了",
            ok_count,
            ITERS
        );
    }

    /// 已知的恶性输入必须被**明确拒绝**（不只是「没崩」）。
    ///
    /// 这条盯的是「这些形状的输入不会被当成合法模型」：全 0xFF / 空 / 短文件 /
    /// kv_count 溢出 / 截断——这几条各自对应解析器里一个具体判断，删掉对应判断这里就红。
    ///
    /// ⚠️ 「1 TiB 字符串长度」**不在**上述之列，别拿它当守卫存在的证据：`skip()` 就是
    /// 纯 `seek_relative`，本来**没有**长度上限；它之所以被拒，是因为 1 TiB 跳完之后
    /// 文件直接 EOF、读不到 `general.architecture`，属于**顺带**被拒（实测：删掉
    /// `MAX_KV_COUNT` 那条判断，它照样是 Err）。这条真正锁住的只有一件事——
    /// 「不会按声明长度去分配内存」。真要挡住"巨大但跳得到"的长度，得加
    /// `MAX_VALUE_LEN`，那是行为变更，留 backlog。
    #[test]
    fn s6_gguf_parser_rejects_malicious_inputs() {
        let valid = build_gguf_08b();
        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            ("空文件", Vec::new()),
            ("15 字节", vec![0u8; 15]),
            ("全 0xFF", vec![0xFFu8; 256]),
            ("全 0", vec![0u8; 256]),
            ("kv_count 溢出", gguf_header(3, 0, u64::MAX)),
            ("截断到头部中间", valid[..8].to_vec()),
        ];
        // 声明 1 TiB 的字符串值：只保证「不会按该长度分配内存」，不保证有长度守卫
        // ——它被拒是 skip 之后 EOF（没有 general.architecture）的结果，见上面的说明。
        let mut huge_str = gguf_header(3, 0, 1);
        huge_str.extend_from_slice(&4u64.to_le_bytes());
        huge_str.extend_from_slice(b"gen.");
        huge_str.extend_from_slice(&8u32.to_le_bytes());
        huge_str.extend_from_slice(&(1u64 << 40).to_le_bytes());
        cases.push(("1 TiB 字符串长度", huge_str));

        for (name, bytes) in cases {
            let p = write_temp(&format!("bad_{}", bytes.len()), &bytes);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                read_gguf_meta(&p)
            }));
            let _ = std::fs::remove_file(&p);
            match r {
                Ok(Err(e)) => assert!(!e.is_empty(), "{}：拒绝时必须有可读原因", name),
                Ok(Ok(_)) => panic!("{}：必须被拒绝，实际却被当成合法模型", name),
                Err(_) => panic!("{}：不得 panic", name),
            }
        }
    }
}
