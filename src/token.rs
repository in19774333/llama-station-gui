//! 对外 API 服务（§12 / T15）：鉴权 token 生成。
//!
//! 优先使用 Windows 系统级加密随机数（BCryptGenRandom + BCRYPT_USE_SYSTEM_PREFERRED_RNG）。
//! 若该调用失败（极少见，如系统 RNG 服务异常），回退到基于时间/进程/地址随机化的
//! xorshift 伪随机（**非密码学安全**），保证 token 仍可生成、UI 流程不中断。
//! 降级原因通过代码注释记录，便于后续排查。

/// 每字节编码为 2 个小写 hex 字符（如 [0xAB, 0x01] -> "ab01"）。纯函数，可单测。
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

/// 生成 32 字符（16 字节）小写 hex 鉴权 token。
///
/// - 首选：BCryptGenRandom（系统级加密 RNG）。
/// - 回退：SystemTime 纳秒异或进程/地址随机化种子 + xorshift（记录降级原因）。
#[allow(dead_code)] // 兼容公共 API：UI 使用 generate_token_checked 以获取降级提示。
pub fn generate_token() -> String {
    generate_token_checked().0
}

/// 同 `generate_token()`，额外返回「是否使用了降级伪随机」（v1.7.0 / P2）。
/// UI 可据此提示用户「系统随机源不可用，token 强度降低」。
pub fn generate_token_checked() -> (String, bool) {
    let mut buf = [0u8; 16];
    if bcrypt_random(&mut buf) {
        return (hex_encode(&buf), false);
    }
    // 降级：系统 RNG 不可用（BCryptGenRandom 失败）。用时间/进程/地址做种子，
    // xorshift 生成 16 字节。注意：这是伪随机，仅作兜底，勿用于高安全场景。
    let addr_seed = (&0u8 as *const u8 as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
        ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ addr_seed;
    for chunk in buf.chunks_mut(8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let bytes = seed.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    (hex_encode(&buf), true)
}

/// 用 BCryptGenRandom 填充 `buf`。成功返回 true。
fn bcrypt_random(buf: &mut [u8]) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Security::Cryptography::{
            BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        };
        const STATUS_SUCCESS: i32 = 0;
        // BCRYPT_USE_SYSTEM_PREFERRED_RNG（=0x2）：使用系统首选 RNG，hAlgorithm 传 null。
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        status == STATUS_SUCCESS
    }
    #[cfg(not(windows))]
    {
        let _ = buf;
        false
    }
}

// ---------- 单元测试 ----------

#[cfg(test)]
mod tests {
    use super::*;

    /// hex_encode 已知输入输出。
    #[test]
    fn qa_hex_encode_known() {
        assert_eq!(hex_encode(&[0xAB, 0x01]), "ab01");
        assert_eq!(hex_encode(&[0x00, 0xFF]), "00ff");
        assert_eq!(hex_encode(&[]), "");
        assert_eq!(hex_encode(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0]), "123456789abcdef0");
    }

    /// generate_token 返回 32 字符、全为小写 hex。
    #[test]
    fn qa_generate_token_shape() {
        let t = generate_token();
        assert_eq!(t.len(), 32, "token 应为 32 字符");
        assert!(
            t.chars().all(|c| "0123456789abcdef".contains(c)),
            "token 应全为小写 [0-9a-f]，实际：{t}"
        );
    }

    /// 两次调用大概率不同（32 字符随机，碰撞概率可忽略）。
    #[test]
    fn qa_generate_token_unique() {
        let a = generate_token();
        let b = generate_token();
        assert_ne!(a, b, "两次生成的 token 应不同");
    }
}
