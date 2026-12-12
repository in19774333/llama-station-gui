use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ---------- 新字段的默认值函数（配合 #[serde(default = ...)]） ----------

/// 后端类型，默认 "auto"（由 ServiceManager 按 DLL 自动判定）。
fn default_backend() -> String {
    "auto".to_string()
}

/// 默认 release tag（形态甲全自动下载，见 gpu_guide::DEFAULT_RELEASE_TAG）。
fn default_release_tag() -> String {
    crate::gpu_guide::DEFAULT_RELEASE_TAG.to_string()
}

/// 显存保护阈值（MB），默认 512，给显示输出/系统留余量。
fn default_vram_reserve() -> i64 {
    512
}

/// 是否启用自动显存降级，默认开启。
fn default_auto_guard() -> bool {
    true
}

/// 系统性能采样刷新间隔（毫秒），默认 2000（2s，主理人推荐，见架构文档 §11.7 Q2）。
fn default_sysperf_refresh() -> u64 {
    2000
}

/// 对外 API 服务：默认不启用（不注入鉴权，保持既有行为，见架构文档 §12）。
fn default_api_enabled() -> bool {
    false
}

/// 对外 API 服务：默认绑定回环地址（仅本机可访问；"0.0.0.0" = 允许局域网）。
fn default_api_bind_host() -> String {
    "127.0.0.1".to_string()
}

/// 推理模式（--reasoning）：默认 "off"，保持 v1.5.0 既有行为；可显式设 "on"。
fn default_reasoning() -> String {
    "off".to_string()
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Config {
    /// llama-server.exe 完整路径
    pub server_exe: String,
    /// 模型目录
    pub models_dir: String,
    /// 服务端口
    pub port: u16,
    /// 上下文长度
    pub n_ctx: i64,
    /// GPU 层数（-1 = 全部）
    pub n_gpu_layers: i32,
    /// 后端类型：auto / cpu / cuda / vulkan（UI 展示与 CPU 回退判定用）
    #[serde(default = "default_backend")]
    pub backend: String,
    /// CUDA 组件目录（留空 = 与 llama-server.exe 同目录）
    #[serde(default)]
    pub cuda_dir: String,
    /// 显存保护阈值（MB），默认 512
    #[serde(default = "default_vram_reserve")]
    pub vram_reserve_mb: i64,
    /// 是否启用自动显存降级，默认 true
    #[serde(default = "default_auto_guard")]
    pub auto_vram_guard: bool,
    /// 下载镜像前缀列表（形态甲全自动下载）。空 = 用内置 DOWNLOAD_MIRRORS；UI 不暴露，仅高级用户编辑 config.json 覆盖。
    #[serde(default)]
    pub download_mirrors: Vec<String>,
    /// 默认 release tag（资产名模板），默认 b12977。
    #[serde(default = "default_release_tag")]
    pub default_release_tag: String,
    /// 系统性能采样刷新间隔（毫秒）。默认 2000；UI 不暴露，仅高级用户编辑 config.json 覆盖（§11.7 Q3）。
    #[serde(default = "default_sysperf_refresh")]
    pub sysperf_refresh_ms: u64,
    /// 对外 API 服务：是否启用鉴权（默认 false = 不注入，保持既有行为）。
    /// 启用后启动服务时向 llama-server 注入 LLAMA_API_KEY 环境变量。
    #[serde(default = "default_api_enabled")]
    pub api_enabled: bool,
    /// 对外 API 服务：鉴权 token（OpenAI 兼容 /v1/chat/completions 的 apiKey）。
    ///
    /// S4-4：**落盘时这个字段会被清空**，只保留 `api_token_enc`（DPAPI 密文）。
    /// 内存里（运行时）它始终是明文，供 `Authorization: Bearer` 与 `LLAMA_API_KEY` 使用。
    /// 保留字段本身是为了兼容旧配置（旧文件里只有明文）。
    #[serde(default)]
    pub api_token: String,
    /// S4-4：`api_token` 的 DPAPI 密文（base64）。`None` = 没有 token 或旧配置尚未迁移。
    ///
    /// 加载优先级：`api_token_enc` 解密成功就用解密结果；解密失败回退 `api_token` 明文
    /// 并给用户警告（绝不 panic、绝不丢配置）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_token_enc: Option<String>,
    /// 对外 API 服务：监听地址（默认 "127.0.0.1"；"0.0.0.0" = 允许局域网）。
    #[serde(default = "default_api_bind_host")]
    pub api_bind_host: String,

    // ---------- 高级运行参数（v1.6.0，参考 llama.cpp 完整能力与 Strata 关键特性）----------
    // 约定：数值 0 / 字符串空 = 「不设置，交给 llama.cpp 默认」，保证旧配置与默认行为不变。

    /// 并发槽位（-np/--parallel，服务器可同时处理的请求数）。0 = llama.cpp 自动（默认）。
    #[serde(default)]
    pub parallel_slots: i32,
    /// 生成线程数（-t/--threads）。0 = 不设置（llama.cpp 默认 -1=自动）。
    #[serde(default)]
    pub threads: i32,
    /// 逻辑批大小（-b/--batch-size）。0 = 不设置（默认 2048）。
    #[serde(default)]
    pub batch_size: i32,
    /// 物理批大小（-ub/--ubatch-size）。0 = 不设置（默认 512）。
    #[serde(default)]
    pub ubatch_size: i32,
    /// Flash Attention（--flash-attn：on/off/auto）。空 = 不设置（默认 auto）。
    #[serde(default)]
    pub flash_attn: String,
    /// KV 缓存 K 类型（-ctk/--cache-type-k：f16/f32/q8_0/...）。空 = 不设置（默认 f16）。
    #[serde(default)]
    pub cache_type_k: String,
    /// KV 缓存 V 类型（-ctv/--cache-type-v）。空 = 不设置（默认 f16）。
    #[serde(default)]
    pub cache_type_v: String,
    /// 把全部 MoE 专家权重保留在 CPU（-cmoe/--cpu-moe）。
    #[serde(default)]
    pub cpu_moe: bool,
    /// 把前 N 层 MoE 专家权重保留在 CPU（-ncmoe/--n-cpu-moe）。0 = 不设置。
    #[serde(default)]
    pub n_cpu_moe: i32,
    /// 投机解码类型（--spec-type：none/draft-mtp/draft-simple/ngram-simple/...）。空 = none。
    #[serde(default)]
    pub spec_type: String,
    /// 投机解码草稿模型路径（--spec-draft-model）。空 = 不设置（仅 ngram 型无需模型）。
    #[serde(default)]
    pub spec_draft_model: String,
    /// 投机解码每次草稿 token 数（--spec-draft-n-max）。0 = 不设置（默认 3）。
    #[serde(default)]
    pub spec_draft_n_max: i32,
    /// 推理模式（--reasoning：off/on）。默认 "off"。
    #[serde(default = "default_reasoning")]
    pub reasoning: String,
    /// v1.7.11：多模态视觉投影器（--mmproj）。让模型具备图片识别能力的辅助 GGUF
    /// （如 `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf`）。空 = 不设置（纯文本模型，
    /// 保持既有行为）；非空时启动服务会追加 `--mmproj <path>`。
    #[serde(default)]
    pub mmproj: String,
    /// v1.7.16：「使用视觉投影器」。勾选 = 走 v1.7.14 按模型配套判定启用识图
    /// （配套的多模态模型自动附加 `--mmproj`，不配套模型自动纯文本）；取消 =
    /// 强制纯文本（任何模型都不附加 `--mmproj`），并在「模型与服务」页提示。
    #[serde(default = "default_true")]
    pub use_mmproj: bool,
}

/// serde 布尔默认值：true（旧配置缺省时按「使用视觉投影器」处理 = v1.7.14 配套判定）。
fn default_true() -> bool { true }

impl Default for Config {
    fn default() -> Self {
        Self {
            server_exe: r"D:\llama.cpp-master\build\bin\llama-server.exe".into(),
            models_dir: r"D:\llama.cpp-master\models".into(),
            port: 8080,
            n_ctx: 8192,
            n_gpu_layers: -1,
            backend: default_backend(),
            cuda_dir: String::new(),
            vram_reserve_mb: default_vram_reserve(),
            auto_vram_guard: default_auto_guard(),
            download_mirrors: Vec::new(),
            default_release_tag: default_release_tag(),
            sysperf_refresh_ms: default_sysperf_refresh(),
            api_enabled: default_api_enabled(),
            api_token: String::new(),
            api_token_enc: None,
            api_bind_host: default_api_bind_host(),
            // 高级运行参数：全部默认「不设置」（0/空/false），行为与 llama.cpp 默认一致。
            parallel_slots: 0,
            threads: 0,
            batch_size: 0,
            ubatch_size: 0,
            flash_attn: String::new(),
            cache_type_k: String::new(),
            cache_type_v: String::new(),
            cpu_moe: false,
            n_cpu_moe: 0,
            spec_type: String::new(),
            spec_draft_model: String::new(),
            spec_draft_n_max: 0,
            reasoning: default_reasoning(),
            mmproj: String::new(),
            use_mmproj: true,
        }
    }
}

/// 测试专用：把 `config_path` 暴露给单测，用来验证「保存真的落到了这个文件」。
///
/// 生产路径上不需要对外可见，所以按本仓库既有做法（见 `NetHub::pending_len`）
/// 用 `#[cfg(test)]` 而不是把 `config_path` 本身放宽成 `pub(crate)`。
#[cfg(test)]
pub(crate) fn config_path_for_test() -> PathBuf {
    config_path()
}

fn config_path() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    exe_dir.join("config.json")
}

/// 解析配置为纯函数（v1.7.0：便于单测损坏输入，隔离文件 IO）。
pub fn parse_config(s: &str) -> Result<Config, String> {
    serde_json::from_str(s).map_err(|e| format!("配置 JSON 解析失败：{}", e))
}

impl Config {
    /// 加载配置。v1.7.0（P0 修复）：
    /// - 文件不存在（首次运行）→ 静默返回默认值，不报错。
    /// - 文件存在但损坏 → **备份为 `config.json.bak` 后再回退默认值**，绝不静默覆盖，
    ///   避免用户的端口 / 模型路径 / API token 被下次保存永久抹掉。
    /// - 损坏详情通过 `load_with_warning()` 暴露给 UI；本方法保留原签名（兼容既有调用点）。
    pub fn load() -> Self {
        Self::load_with_warning().0
    }

    /// 同 `load()`，但额外返回一条可展示给用户的警告（配置损坏时非空）。
    pub fn load_with_warning() -> (Self, Option<String>) {
        let path = config_path();
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Self::default(), None),
            Err(e) => {
                return (
                    Self::default(),
                    Some(format!("读取配置失败：{}；已使用默认配置，原文件未改动", e)),
                )
            }
        };
        match parse_config(&text) {
            Ok(mut cfg) => {
                let warn = cfg.resolve_token();
                (cfg, warn)
            }
            Err(e) => {
                // 备份损坏文件，避免后续保存把原配置永久覆盖。
                let backup = path.with_extension("json.bak");
                let backup_msg = match std::fs::write(&backup, &text) {
                    Ok(_) => format!("已备份为 {}", backup.file_name().unwrap_or_default().to_string_lossy()),
                    Err(be) => format!("备份失败：{}（请手动保护原文件）", be),
                };
                (
                    Self::default(),
                    Some(format!("配置文件损坏（{}），{}；已临时使用默认配置", e, backup_msg)),
                )
            }
        }
    }

    /// 保存配置：**先加密 token 再落盘**（S4-4）。
    ///
    /// 落盘副本里 `api_token` 被清空、`api_token_enc` 为 DPAPI 密文；
    /// `self` 保持不变（内存里始终是明文，UI 还要用）。
    pub fn save(&self) -> Result<(), String> {
        let mut out = self.clone();
        out.seal_token();
        let text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        std::fs::write(config_path(), text).map_err(|e| e.to_string())
    }

    /// S4-4：把内存里的明文 token 加密成 `api_token_enc`，并清空明文位。
    ///
    /// - token 为空：清掉密文（用户主动删除了 token，不能留下旧的可用凭据）。
    /// - 加密成功：写密文 + 清空明文（**旧配置的明文迁移就在这一步自动完成**）。
    /// - 加密失败（非 Windows）：保留明文，宁可可用也不让用户丢 token；
    ///   调用方通过 [`Config::token_is_encrypted`] 判断是否真的加密了。
    pub(crate) fn seal_token(&mut self) {
        self.seal_token_with(crate::secure_store::protect);
    }

    /// [`Config::seal_token`] 的实现体，加密后端以参数注入。
    ///
    /// S5-2：拆出来**只为可测**——Windows 上 DPAPI 永远成功，「加密失败」那条
    /// 回退分支（含 P3 的「清陈旧密文」）否则一行都跑不到。
    pub(crate) fn seal_token_with<P>(&mut self, protect: P)
    where
        P: Fn(&str) -> Result<String, String>,
    {
        if self.api_token.is_empty() {
            self.api_token_enc = None;
            return;
        }
        match protect(&self.api_token) {
            Ok(enc) => {
                self.api_token_enc = Some(enc);
                self.api_token.clear();
            }
            Err(e) => {
                // 回退：保留明文（配置仍可用），仅记录一次日志。
                //
                // S5-2（QA P3）：这里**必须清掉陈旧密文**。若本次加密失败而
                // `api_token_enc` 还留着上一代密文，落盘就会同时有新明文 + 旧密文；
                // 下次加载 `resolve_token` 优先用密文，用户刚保存的新 token 被
                // **静默回退成旧 token**——安全问题（旧 token 可能已泄漏才被换掉）
                // 且极难排查。与「空 token 清密文」保持同一口径。
                self.api_token_enc = None;
                let _ = std::io::Write::write_fmt(
                    &mut std::io::stderr(),
                    format_args!("[config] token 加密不可用，回退明文保存：{}\n", e),
                );
            }
        }
    }

    /// S4-4：把 `api_token_enc` 解密回内存明文；返回需要提示给用户的警告。
    ///
    /// 三种情形：
    /// 1. 有密文且解密成功 → 用解密值覆盖 `api_token`，无警告；
    /// 2. 有密文但解密失败 → **回退明文 `api_token`**（若有），并警告"请重新保存"；
    /// 3. 没有密文（旧配置）→ 保持明文，无警告（首次保存时自动迁移）。
    pub(crate) fn resolve_token(&mut self) -> Option<String> {
        let enc = self.api_token_enc.clone()?;
        match crate::secure_store::unprotect(&enc) {
            Ok(plain) => {
                self.api_token = plain;
                None
            }
            Err(e) => {
                // 回退：明文若还在就用它，否则 token 不可用（但配置其余部分照常工作）。
                let kept_plain = !self.api_token.is_empty();
                let hint = if kept_plain {
                    "已回退为配置文件中的明文 token"
                } else {
                    "且没有可用的明文回退，对外服务鉴权将失效"
                };
                Some(format!(
                    "token 解密失败（{}），{}。请在「对外服务」重新生成并保存 token。",
                    e, hint
                ))
            }
        }
    }
}

// ---------- 单元测试（回归守卫：旧配置兼容） ----------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_config_loads_with_defaults() {
        // 旧 5 字段 config.json 应无损加载，新字段自动补默认值
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert_eq!(cfg.backend, "auto");
        assert_eq!(cfg.cuda_dir, "");
        assert_eq!(cfg.vram_reserve_mb, 512);
        assert!(cfg.auto_vram_guard);
        assert_eq!(cfg.n_gpu_layers, -1);
        // 形态甲（T6）新字段默认
        assert!(cfg.download_mirrors.is_empty(), "download_mirrors 默认应为空（=用内置）");
        assert_eq!(cfg.default_release_tag, crate::gpu_guide::DEFAULT_RELEASE_TAG);
    }

    // ---------- 以下为 QA 独立验证补充的边界用例（不修改既有测试） ----------

    /// 完整往返：旧 5 字段 -> 加载补默认 -> 序列化 -> 再加载，旧字段不丢、新字段保持默认。
    #[test]
    fn qa_config_roundtrip_preserves_old_fields() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        // 旧 5 字段无损
        assert_eq!(cfg2.server_exe, "D:\\llama.cpp-master\\build\\bin\\llama-server.exe");
        assert_eq!(cfg2.models_dir, "D:\\llama.cpp-master\\models");
        assert_eq!(cfg2.port, 8080);
        assert_eq!(cfg2.n_ctx, 8192);
        assert_eq!(cfg2.n_gpu_layers, -1);
        // 新字段有默认值
        assert_eq!(cfg2.backend, "auto");
        assert_eq!(cfg2.cuda_dir, "");
        assert_eq!(cfg2.vram_reserve_mb, 512);
        assert!(cfg2.auto_vram_guard);
    }

    /// 自定义值也能无损往返（非默认值不被默认函数覆盖）。
    #[test]
    fn qa_config_roundtrip_custom_values() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":9999,"n_ctx":4096,"n_gpu_layers":-1,"backend":"cuda","cuda_dir":"D:\\x\\cuda","vram_reserve_mb":1024,"auto_vram_guard":false}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert_eq!(cfg.backend, "cuda");
        assert_eq!(cfg.cuda_dir, "D:\\x\\cuda");
        assert_eq!(cfg.vram_reserve_mb, 1024);
        assert!(!cfg.auto_vram_guard);
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert_eq!(cfg2.backend, "cuda");
        assert_eq!(cfg2.vram_reserve_mb, 1024);
        assert!(!cfg2.auto_vram_guard);
    }

    /// 形态甲（T6）：download_mirrors 与 default_release_tag 自定义值无损往返。
    #[test]
    fn qa_config_roundtrip_download_fields() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"download_mirrors":["https://ghfast.top/","https://gh-proxy.com/"],"default_release_tag":"b4660"}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert_eq!(cfg.download_mirrors.len(), 2);
        assert_eq!(cfg.download_mirrors[0], "https://ghfast.top/");
        assert_eq!(cfg.default_release_tag, "b4660");
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert_eq!(cfg2.download_mirrors, vec!["https://ghfast.top/".to_string(), "https://gh-proxy.com/".to_string()]);
        assert_eq!(cfg2.default_release_tag, "b4660");
    }

    // ---------- §11（T11）：sysperf_refresh_ms 默认与兼容 ----------

    /// 旧 config（不含 sysperf_refresh_ms）加载时自动补默认 2000（§11.7 Q3）。
    #[test]
    fn qa_config_sysperf_refresh_defaults_to_2000() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert_eq!(cfg.sysperf_refresh_ms, 2000, "旧配置应默认 2000ms");
        // 自定义值无损往返。
        let j2 = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"sysperf_refresh_ms":1000}"#;
        let cfg2: Config = serde_json::from_str(j2).unwrap();
        assert_eq!(cfg2.sysperf_refresh_ms, 1000);
        let s = serde_json::to_string(&cfg2).unwrap();
        let cfg3: Config = serde_json::from_str(&s).unwrap();
        assert_eq!(cfg3.sysperf_refresh_ms, 1000);
    }

    // ---------- §12（T14）：对外 API 服务字段默认与兼容 ----------

    /// 旧 config（不含 api_* 3 字段）加载时自动补默认：api 关闭、token 空、绑定回环。
    #[test]
    fn qa_config_api_defaults_on_old() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert!(!cfg.api_enabled, "旧配置应默认关闭 api 鉴权");
        assert_eq!(cfg.api_token, "", "旧配置应默认空 token");
        assert_eq!(cfg.api_bind_host, "127.0.0.1", "旧配置应默认绑定回环");
    }

    /// 自定义 api_* 值无损往返（非默认值不被默认函数覆盖）。
    #[test]
    fn qa_config_api_custom_roundtrip() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"api_enabled":true,"api_token":"deadbeef0123456789abcdef","api_bind_host":"0.0.0.0"}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert!(cfg.api_enabled);
        assert_eq!(cfg.api_token, "deadbeef0123456789abcdef");
        assert_eq!(cfg.api_bind_host, "0.0.0.0");
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert!(cfg2.api_enabled);
        assert_eq!(cfg2.api_token, "deadbeef0123456789abcdef");
        assert_eq!(cfg2.api_bind_host, "0.0.0.0");
    }

    // ---------- v1.6.0：高级运行参数字段默认与兼容 ----------

    /// 旧 config（不含高级参数字段）加载时全部补默认「不设置」：数值 0、字符串空、bool false、
    /// reasoning="off"（保持 v1.5.0 行为），保证旧配置无损、命令行不变。
    #[test]
    fn qa_config_advanced_params_default_on_old() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert_eq!(cfg.parallel_slots, 0, "旧配置应默认 0（不设置 -np）");
        assert_eq!(cfg.threads, 0);
        assert_eq!(cfg.batch_size, 0);
        assert_eq!(cfg.ubatch_size, 0);
        assert_eq!(cfg.flash_attn, "");
        assert_eq!(cfg.cache_type_k, "");
        assert_eq!(cfg.cache_type_v, "");
        assert!(!cfg.cpu_moe);
        assert_eq!(cfg.n_cpu_moe, 0);
        assert_eq!(cfg.spec_type, "");
        assert_eq!(cfg.spec_draft_model, "");
        assert_eq!(cfg.spec_draft_n_max, 0);
        assert_eq!(cfg.reasoning, "off", "旧配置应默认 off，保持既有行为");
    }

    /// 自定义高级参数值无损往返（非默认值不被默认函数覆盖）。
    #[test]
    fn qa_config_advanced_params_roundtrip() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"parallel_slots":4,"threads":8,"batch_size":2048,"ubatch_size":256,"flash_attn":"on","cache_type_k":"q8_0","cache_type_v":"f16","cpu_moe":true,"n_cpu_moe":2,"spec_type":"draft-mtp","spec_draft_model":"D:\\x\\draft.gguf","spec_draft_n_max":5,"reasoning":"on"}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert_eq!(cfg.parallel_slots, 4);
        assert_eq!(cfg.threads, 8);
        assert_eq!(cfg.batch_size, 2048);
        assert_eq!(cfg.ubatch_size, 256);
        assert_eq!(cfg.flash_attn, "on");
        assert_eq!(cfg.cache_type_k, "q8_0");
        assert_eq!(cfg.cache_type_v, "f16");
        assert!(cfg.cpu_moe);
        assert_eq!(cfg.n_cpu_moe, 2);
        assert_eq!(cfg.spec_type, "draft-mtp");
        assert_eq!(cfg.spec_draft_model, "D:\\x\\draft.gguf");
        assert_eq!(cfg.spec_draft_n_max, 5);
        assert_eq!(cfg.reasoning, "on");
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert_eq!(cfg2.parallel_slots, 4);
        assert_eq!(cfg2.spec_draft_model, "D:\\x\\draft.gguf");
        assert_eq!(cfg2.reasoning, "on");
    }

    // ---------- v1.7.11：多模态视觉投影器（mmproj）默认与兼容 ----------

    /// 旧 config（不含 mmproj）加载时自动补默认空串（= 纯文本模型，行为不变）。
    #[test]
    fn qa_config_mmproj_default_on_old() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert_eq!(cfg.mmproj, "", "旧配置应默认空串（不启用多模态）");
    }

    /// 自定义 mmproj 值无损往返（非默认值不被默认函数覆盖）。
    #[test]
    fn qa_config_mmproj_custom_roundtrip() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"mmproj":"D:\\x\\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert_eq!(cfg.mmproj, "D:\\x\\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf");
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert_eq!(cfg2.mmproj, "D:\\x\\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf");
    }

    // ---------- v1.7.16：「使用视觉投影器」默认与兼容 ----------

    /// 旧 config（不含 use_mmproj）加载时自动补默认 true（= 勾选，走按模型配套判定）。
    #[test]
    fn qa_config_use_mmproj_defaults_on_for_old() {
        let old = r#"{"server_exe":"D:\\llama.cpp-master\\build\\bin\\llama-server.exe","models_dir":"D:\\llama.cpp-master\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"mmproj":"D:\\x\\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"}"#;
        let cfg: Config = serde_json::from_str(old).unwrap();
        assert!(cfg.use_mmproj, "旧配置应默认 true（使用视觉投影器）");
    }

    /// use_mmproj 自定义值无损往返。
    #[test]
    fn qa_config_use_mmproj_roundtrip() {
        let j = r#"{"server_exe":"D:\\x\\llama-server.exe","models_dir":"D:\\x\\models","port":8080,"n_ctx":8192,"n_gpu_layers":-1,"mmproj":"D:\\x\\mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf","use_mmproj":false}"#;
        let cfg: Config = serde_json::from_str(j).unwrap();
        assert!(!cfg.use_mmproj, "应读到 false");
        let s = serde_json::to_string(&cfg).unwrap();
        let cfg2: Config = serde_json::from_str(&s).unwrap();
        assert!(!cfg2.use_mmproj, "往返后仍为 false");
    }

    // ---------- v1.7.0（P0）：配置损坏容错 ----------

    #[test]
    fn parse_config_rejects_malformed() {
        assert!(parse_config("").is_err(), "空串应报错");
        assert!(parse_config("{").is_err(), "截断 JSON 应报错");
        assert!(parse_config("null").is_err(), "null 不是 Config 对象");
        assert!(parse_config(r#"{"port":"not-a-number"}"#).is_err(), "字段类型错误应报错");
    }

    #[test]
    fn parse_config_accepts_valid_and_rejects_incomplete() {
        // 缺字段必须报错（保持严格，避免无效配置静默生效）。
        assert!(parse_config("{}").is_err());
        assert!(parse_config(r#"{"server_exe":"x","models_dir":"m"}"#).is_err());
        // 从 default 序列化出的完整形状应能无损解析（覆盖所有必填字段）。
        let default_cfg = Config::default();
        let json = serde_json::to_string(&default_cfg).unwrap();
        let cfg = parse_config(&json).expect("完整配置应解析成功");
        assert_eq!(cfg.port, default_cfg.port);
        assert_eq!(cfg.server_exe, default_cfg.server_exe);
        assert_eq!(cfg.models_dir, default_cfg.models_dir);
        // 修改字段后往返正确。
        let mut full = default_cfg;
        full.port = 9999;
        full.reasoning = "on".into();
        let json2 = serde_json::to_string(&full).unwrap();
        let cfg2 = parse_config(&json2).unwrap();
        assert_eq!(cfg2.port, 9999);
        assert_eq!(cfg2.reasoning, "on");
    }
    // ---------- S4-4：token 加密存储与明文迁移 ----------

    /// 迁移：旧配置只有明文 → `seal_token()` 后明文清空、密文就位、可解回原值。
    #[test]
    fn s4_seal_token_migrates_plaintext_to_cipher() {
        let mut cfg = Config::default();
        cfg.api_token = "deadbeef0123456789abcdef".to_string();
        cfg.seal_token();
        if crate::secure_store::protect("x").is_ok() {
            assert!(cfg.api_token.is_empty(), "落盘副本不得保留明文 token");
            let enc = cfg.api_token_enc.clone().expect("必须写入密文");
            assert_eq!(
                crate::secure_store::unprotect(&enc).as_deref(),
                Ok("deadbeef0123456789abcdef")
            );
        } else {
            assert_eq!(cfg.api_token, "deadbeef0123456789abcdef", "无 DPAPI 时回退明文");
        }
    }

    /// 用户清空 token 后，必须把旧密文一起清掉（不能留下仍可用的凭据）。
    #[test]
    fn s4_seal_token_clears_cipher_when_emptied() {
        let mut cfg = Config::default();
        cfg.api_token_enc = Some("whatever".into());
        cfg.api_token.clear();
        cfg.seal_token();
        assert!(cfg.api_token_enc.is_none(), "空 token 必须清掉旧密文");
    }

    /// 落盘 JSON 里不能出现明文 token（只允许 `api_token_enc`）。
    #[test]
    fn s4_serialized_config_contains_no_plaintext_token() {
        let mut cfg = Config::default();
        cfg.api_token = "SECRET-TOKEN-VALUE-123456".to_string();
        cfg.seal_token();
        let json = serde_json::to_string(&cfg).unwrap();
        let encrypted = crate::secure_store::protect("x").is_ok();
        if encrypted {
            assert!(
                !json.contains("SECRET-TOKEN-VALUE-123456"),
                "序列化结果里不得出现明文 token：{}",
                json
            );
            assert!(json.contains("api_token_enc"), "必须写出密文字段");
        } else {
            assert!(json.contains("SECRET-TOKEN-VALUE-123456"), "无 DPAPI 时回退明文");
        }
    }

    /// 加载：有密文且能解密 → 明文回填内存，无警告。
    #[test]
    fn s4_resolve_token_decrypts_cipher() {
        let Ok(enc) = crate::secure_store::protect("tok-123") else {
            return; // 非 Windows：DPAPI 不可用，本用例不适用
        };
        let mut cfg = Config::default();
        cfg.api_token_enc = Some(enc);
        cfg.api_token.clear();
        assert!(cfg.resolve_token().is_none(), "解密成功不应产生警告");
        assert_eq!(cfg.api_token, "tok-123");
    }

    /// 加载：密文无法解密 → 回退明文 + 给出可操作警告（绝不 panic、不丢配置）。
    #[test]
    fn s4_resolve_token_falls_back_to_plaintext() {
        let mut cfg = Config::default();
        cfg.api_token_enc = Some("!!!not-base64!!!".into());
        cfg.api_token = "plain-fallback".into();
        let warn = cfg.resolve_token().expect("解密失败必须产生警告");
        assert!(warn.contains("token 解密失败"), "警告文案：{}", warn);
        assert_eq!(cfg.api_token, "plain-fallback", "必须回退到明文 token");
    }

    /// 加载：密文无法解密且没有明文回退 → 仍给出警告，配置其余部分不受影响。
    #[test]
    fn s4_resolve_token_without_plaintext_fallback_still_warns() {
        let mut cfg = Config::default();
        cfg.api_token_enc = Some("!!!bad!!!".into());
        cfg.port = 9999;
        let warn = cfg.resolve_token().expect("必须警告");
        assert!(warn.contains("鉴权将失效"), "警告文案：{}", warn);
        assert_eq!(cfg.port, 9999, "配置其余字段必须完好");
    }

    /// 旧配置（只有明文、没有密文）加载时不产生警告，首次保存才迁移。
    #[test]
    fn s4_resolve_token_legacy_plaintext_no_warning() {
        let mut cfg = Config::default();
        cfg.api_token = "legacy".into();
        assert!(cfg.api_token_enc.is_none());
        assert!(cfg.resolve_token().is_none());
        assert_eq!(cfg.api_token, "legacy");
    }
    /// 没有密文时（旧配置）序列化结果里不出现 `api_token_enc` 键（skip_serializing_if）。
    #[test]
    fn s4_config_json_omits_enc_field_when_absent() {
        let cfg = Config::default();
        assert!(cfg.api_token_enc.is_none());
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(!json.contains("api_token_enc"), "无密文时不应写该键：{}", json);
    }

    /// 重复加密：两次 seal 的密文不同（DPAPI 随机盐），但都能解回同一明文。
    #[test]
    fn s4_seal_is_repeatable_and_reversible() {
        let Ok(_) = crate::secure_store::protect("x") else {
            return; // 非 Windows：不适用
        };
        let mut a = Config::default();
        a.api_token = "tok".into();
        a.seal_token();
        let enc_a = a.api_token_enc.clone().unwrap();

        let mut b = Config::default();
        b.api_token = "tok".into();
        b.seal_token();
        let enc_b = b.api_token_enc.clone().unwrap();

        assert_eq!(
            crate::secure_store::unprotect(&enc_a).as_deref(),
            Ok("tok")
        );
        assert_eq!(
            crate::secure_store::unprotect(&enc_b).as_deref(),
            Ok("tok")
        );
        // 同一明文两次加密不必相同（随机盐），但若相同也无害——这里只断言可解。
        assert!(!enc_a.is_empty() && !enc_b.is_empty());
    }

    /// S5-2（QA P3）：加密失败时**必须清掉陈旧密文**。
    ///
    /// 反例：用户在「对外服务」换了 token（旧 token 可能已泄漏），本次 DPAPI
    /// 加密恰好失败 → 若不清旧的 `api_token_enc`，落盘会同时有新明文 + 旧密文，
    /// 下次加载 `resolve_token` 优先用密文，用户辛辛苦苦换掉的旧 token 又活了。
    #[test]
    fn s5_seal_failure_clears_stale_ciphertext() {
        let mut cfg = Config::default();
        cfg.api_token = "brand-new-token".to_string();
        // 模拟「上一代」遗留密文
        cfg.api_token_enc = Some("U1RBTEUtQ0lQSEVS".to_string());

        cfg.seal_token_with(|_| Err("模拟 DPAPI 不可用".to_string()));

        assert_eq!(cfg.api_token, "brand-new-token", "失败时必须保留明文，不能把 token 弄丢");
        assert_eq!(cfg.api_token_enc, None, "失败时必须清掉陈旧密文（P3）");

        // 落盘内容层面复核：不得残留任何密文字段
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(!json.contains("api_token_enc"), "失败后配置里不得残留 api_token_enc：{}", json);
        assert!(json.contains("brand-new-token"), "明文必须落盘，否则重启后 token 丢失");
    }

    /// 加密成功时：密文写入、明文清空、落盘不含明文（与 P3 互为反向）。
    #[test]
    fn s5_seal_success_clears_plaintext_and_persists_cipher() {
        let mut cfg = Config::default();
        cfg.api_token = "plain-secret".to_string();
        // mock 不能把明文回显进「密文」，否则下面「落盘不含明文」的断言会
        // 变成在测 mock 而不是测代码。
        cfg.seal_token_with(|_| Ok("ENCODED-BLOB".to_string()));
        assert_eq!(cfg.api_token_enc.as_deref(), Some("ENCODED-BLOB"));
        assert!(cfg.api_token.is_empty(), "成功落盘后明文位必须清空");
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(!json.contains("plain-secret"), "序列化结果不得出现明文 token");
    }
}
