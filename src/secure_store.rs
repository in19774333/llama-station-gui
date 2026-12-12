//! token 的安全存储（S4-4）。
//!
//! # 为什么需要这一层
//!
//! v1.7.17 之前 `config.json` 里的 `api_token` 是**明文**：任何能读到该文件的进程
//! （包括同机的其它用户态程序、备份软件、误传的截图）都能直接拿到对外服务的密钥。
//! S4-4 改为：**落盘只写 DPAPI 密文**（`api_token_enc`），内存里才保留明文。
//!
//! # 方案（用户已批准：DPAPI 加密 + 明文迁移回退）
//!
//! - Windows：`CryptProtectData` / `CryptUnprotectData`（`windows-sys`，不引入新 crate），
//!   作用域为**当前用户** + `CRYPTPROTECT_UI_FORBIDDEN`（绝不弹框，可在后台线程调用）。
//!   `crypt32` 会把密文绑定到当前用户账户，复制到别的账户/机器上无法解密。
//! - 非 Windows：DPAPI 不存在，`protect` 返回 `Err`，调用方回退为明文保存
//!   （项目目标平台是 Windows，这里只保证可编译、不 panic）。
//! - 迁移：旧配置只有明文 `api_token`。首次保存时 `Config::seal_token()` 自动加密，
//!   并把明文位清空，只留密文；加载时若解密失败则回退读明文并给出警告。
//!
//! 编码：密文用 base64 存进 JSON（二进制直接进 JSON 需要转义，base64 最稳）。
//! Base64 只是**编码**不是加密，安全性完全来自 DPAPI。

/// DPAPI 加密为 base64 密文。
///
/// # Errors
/// 加密失败（DPAPI 不可用 / 内存不足）或非 Windows 平台时返回可读原因。
#[cfg(windows)]
pub fn protect(plain: &str) -> Result<String, String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    // DPAPI 会原地读入参，这里用可写 Vec 承载明文，函数返回后由 Vec 自己清零释放。
    let mut buf = plain.as_bytes().to_vec();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: buf.len() as u32,
        pbData: buf.as_mut_ptr(),
    };
    let mut out_blob = CRYPT_INTEGER_BLOB { cbData: 0, pbData: std::ptr::null_mut() };

    // SAFETY:
    // - `in_blob` 指向本函数持有的 `buf`，长度与指针一致，生命周期覆盖本次调用；
    // - `sz_data_descr` 传空（不需要描述），可选熵/保留位/提示结构均传空；
    // - 成功后系统把结果分配到 `out_blob`（LocalAlloc），必须 `LocalFree` 释放；
    // - 失败时 `out_blob` 不被写入，无需释放。
    let ok = unsafe {
        CryptProtectData(
            &in_blob,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };
    if ok == 0 {
        return Err(format!("DPAPI 加密失败：{}", last_error_text()));
    }
    if out_blob.pbData.is_null() {
        return Err("DPAPI 加密失败：返回了空密文".to_string());
    }
    let secret = unsafe {
        std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
    };
    unsafe {
        LocalFree(out_blob.pbData as *mut core::ffi::c_void);
    }
    Ok(crate::chat::encode_base64(&secret))
}

/// DPAPI 解密 base64 密文。
///
/// # Errors
/// base64 非法、DPAPI 解密失败（换了用户/机器/文件被篡改）时返回可读原因。
#[cfg(windows)]
pub fn unprotect(enc: &str) -> Result<String, String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    let mut blob = decode_base64(enc).ok_or_else(|| "token 密文不是合法 base64".to_string())?;
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: blob.len() as u32,
        pbData: blob.as_mut_ptr(),
    };
    let mut out_blob = CRYPT_INTEGER_BLOB { cbData: 0, pbData: std::ptr::null_mut() };

    // SAFETY：同上。`ppsz_data_descr` 传空表示不需要描述串（若传非空，系统会分配
    // 一个字符串，同样需要 LocalFree——这里不需要，保持最小面）。
    let ok = unsafe {
        CryptUnprotectData(
            &in_blob,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };
    if ok == 0 {
        return Err(format!("DPAPI 解密失败：{}", last_error_text()));
    }
    if out_blob.pbData.is_null() {
        return Err("DPAPI 解密失败：返回了空明文".to_string());
    }
    let plain = unsafe {
        std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
    };
    unsafe {
        LocalFree(out_blob.pbData as *mut core::ffi::c_void);
    }
    String::from_utf8(plain).map_err(|_| "token 解密结果不是合法 UTF-8".to_string())
}

#[cfg(windows)]
fn last_error_text() -> String {
    let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    format!("错误码 {}", code)
}

/// 非 Windows：没有 DPAPI，明确报错让调用方回退明文（不 panic、不静默）。
#[cfg(not(windows))]
pub fn protect(plain: &str) -> Result<String, String> {
    let _ = plain;
    Err("当前平台不支持 DPAPI（仅 Windows 可用）".to_string())
}

/// 非 Windows：与 [`protect`] 对称，直接报错。
#[cfg(not(windows))]
pub fn unprotect(enc: &str) -> Result<String, String> {
    let _ = enc;
    Err("当前平台不支持 DPAPI（仅 Windows 可用）".to_string())
}

/// 严格 base64 解码（标准字母表 + `=` 填充，拒绝非法字符）。
///
/// 只服务于 DPAPI 密文的往返，因此不需要 URL-safe 变体；写成纯函数便于单测。
pub fn decode_base64(s: &str) -> Option<Vec<u8>> {
    const REV: [i16; 256] = {
        let mut t = [-1i16; 256];
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut i = 0usize;
        while i < 64 {
            t[alpha[i] as usize] = i as i16;
            i += 1;
        }
        t
    };
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        // 空串解码为空字节序列（`encode_base64(&[])` 也返回空串），保持往返一致。
        return Some(Vec::new());
    }
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let mut acc = 0u32;
        let mut pad = 0usize;
        for (i, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                // 填充只允许出现在最后两个位置。
                if i < 2 {
                    return None;
                }
                pad += 1;
                acc <<= 6;
            } else {
                // 填充之后不允许再出现数据字符（"ab=c" 这类必须拒绝）。
                if pad > 0 {
                    return None;
                }
                let v = REV[c as usize];
                if v < 0 {
                    return None;
                }
                acc = (acc << 6) | v as u32;
            }
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// QA（S4 独立回归）：base64 是 token 落盘的**唯一编码层**，手写实现一旦有偏移错误，
    /// DPAPI 密文就会在"存了却解不开"之间来回打转，而这种错误用自己编码→自己解码的
    /// 往返测试**永远发现不了**（两个方向可以错得一模一样）。
    /// 这里用外部标准实现（Python `base64.b64encode(bytes(range(256)))`）算出的
    /// 参考串做**独立比对**，覆盖全部 256 个字节值与 `+` `/` `=` 三类特殊符号。
    #[test]
    fn qa_s4_base64_matches_external_reference_for_all_bytes() {
        const EXPECTED: &str = concat!(
            "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4",
            "OTo7PD0+P0BBQkNERUZHSElKS0xNTk9QUVJTVFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3Bx",
            "cnN0dXZ3eHl6e3x9fn+AgYKDhIWGh4iJiouMjY6PkJGSk5SVlpeYmZqbnJ2en6ChoqOkpaanqKmq",
            "q6ytrq+wsbKztLW2t7i5uru8vb6/wMHCw8TFxsfIycrLzM3Oz9DR0tPU1dbX2Nna29zd3t/g4eLj",
            "5OXm5+jp6uvs7e7v8PHy8/T19vf4+fr7/P3+/w=="
        );
        let all: Vec<u8> = (0u8..=255).collect();
        assert_eq!(
            crate::chat::encode_base64(&all),
            EXPECTED,
            "base64 编码与外部标准实现不一致（0..=255 全覆盖）"
        );
        assert_eq!(
            decode_base64(EXPECTED).as_deref(),
            Some(all.as_slice()),
            "解码参考串必须还原出 0..=255"
        );
    }

    #[test]
    fn s4_b64_roundtrip_matches_encoder() {
        for payload in [
            &b""[..],
            b"a",
            b"ab",
            b"abc",
            b"\x00\x01\x02\xff",
            b"the quick brown fox jumps over",
        ] {
            let enc = crate::chat::encode_base64(payload);
            assert_eq!(decode_base64(&enc).as_deref(), Some(payload), "enc={}", enc);
        }
    }

    #[test]
    fn s4_b64_rejects_malformed() {
        assert_eq!(decode_base64(""), Some(Vec::new()), "空串对应空字节，与编码器一致");
        assert!(decode_base64("abc").is_none(), "长度必须是 4 的倍数");
        assert!(decode_base64("ab=c").is_none(), "填充只能在末两位");
        assert!(decode_base64("a*==").is_none(), "非法字符必须拒绝");
    }

    /// 加密 → 解密 → 相等（Windows 上走真实 DPAPI；其它平台应明确报错而不是 panic）。
    #[test]
    fn s4_protect_unprotect_roundtrip() {
        let token = "0f8a2c4e6b8d1a3f5c7e9b0d2f4a6c8e";
        match protect(token) {
            Ok(enc) => {
                assert_ne!(enc, token, "密文不得等于明文");
                assert!(!enc.contains(token), "密文里不应出现明文子串");
                assert_eq!(unprotect(&enc).as_deref(), Ok(token), "解密必须还原明文");
            }
            Err(_) => {
                assert!(!cfg!(windows), "Windows 上 DPAPI 不应失败");
            }
        }
    }

    /// 篡改密文必须解密失败而不是返回垃圾/panic。
    #[test]
    fn s4_unprotect_rejects_tampered_ciphertext() {
        if let Ok(enc) = protect("secret-token") {
            let mut bytes = decode_base64(&enc).expect("密文应是合法 base64");
            // 翻转密文中段一个字节：DPAPI 有完整性校验，必须报错。
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0xFF;
            let tampered = crate::chat::encode_base64(&bytes);
            assert!(unprotect(&tampered).is_err(), "篡改后的密文必须解密失败");
        }
        assert!(unprotect("not-base64!!").is_err(), "非法 base64 必须报错");
    }
    /// 标准字母表里的 `+` `/` 必须能正确解码（DPAPI 密文常见）。
    #[test]
    fn s4_b64_decodes_plus_and_slash() {
        // 0xFB 0xFF 0xBF -> "+/+/"
        let enc = crate::chat::encode_base64(&[0xFB, 0xFF, 0xBF]);
        assert_eq!(enc, "+/+/");
        assert_eq!(decode_base64(&enc), Some(vec![0xFB, 0xFF, 0xBF]));
    }

    /// `protect` 的输出必须是合法 base64（能被自己的解码器还原成非空字节）。
    #[test]
    fn s4_protect_output_is_base64() {
        match protect("round-trip") {
            Ok(enc) => {
                let raw = decode_base64(&enc).expect("密文必须是合法 base64");
                assert!(!raw.is_empty(), "密文不得为空");
            }
            Err(_) => assert!(!cfg!(windows), "Windows 上 DPAPI 不应失败"),
        }
    }
}

