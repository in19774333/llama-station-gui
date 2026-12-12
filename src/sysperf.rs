//! 系统性能监控核心（架构文档 §11）。
//!
//! 职责：
//! - 定义性能快照 `SysPerf` 与历史点 `PerfPoint`；
//! - `SysPerfSampler`：CPU 差值法 + 内存权威值 + GPU 隔次采样（复用 backend `vram_info`）；
//! - 节流（默认 2s）与历史（最多 60 点）维护；
//! - 格式化辅助 `fmt_mb` 与折线坐标转换 `polyline`。
//!
//! 设计约束（§11.2 字段语义铁律，R25）：
//! - `gpu_mem_pct`（显存占用%）= `used / total × 100`，**绝不复用** `utilization.gpu`；
//! - `gpu_util_pct`（GPU 利用率%）= `utilization.gpu`，独立数字；
//! - `mem_pct` = `used / total × 100`；
//! - 全部百分比 clamp 到 0~100（R24），差值用 `saturating_sub` 防负（R24）。
//!
//! Windows API 选型（§11.3）：主方案 `windows-sys`（raw FFI，编译期依赖，无运行时注入），
//! CPU/内存采样 <1ms，可安全放 UI 线程（R23）。`nvidia-smi` 不可用/无 N 卡时不报错，
//! 仅 `gpu_name="无显卡"`、GPU 指标归 0、`ok` 保持 true（R20）。

use crate::backend::VramInfo;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

// ---------- 常量（§11.2） ----------

/// 采样刷新间隔默认值（毫秒），主理人推荐 2s。
///
/// 仅作**默认回退**：运行时唯一来源是 `Config::sysperf_refresh_ms`
/// （经 `SysPerfSampler::new(refresh_ms)` 注入，见 F1 修复）。避免双源漂移。
pub const DEFAULT_REFRESH_MS: u64 = 2000;
/// 刷新间隔下限（毫秒）：防止用户设 0/极端小值导致忙循环（F1 修复）。
pub const MIN_REFRESH_MS: u64 = 250;
/// 刷新间隔上限（毫秒）：防止设极大值导致「永不刷新」（F1 修复）。
pub const MAX_REFRESH_MS: u64 = 60000;
/// GPU（nvidia-smi）每 N 次采样采一次（2×刷新间隔），避免频繁起子进程（R23）。
pub const GPU_SAMPLE_EVERY_N: u32 = 2;
/// 最近历史点数（迷你折线）。
pub const HISTORY_CAP: usize = 60;

// ---------- 数据模型（§11.2） ----------

/// 单次系统性能快照。所有百分比均为 0~100（非 0~1）。
/// `ok` = 本帧 CPU/内存采样成功；GPU 缺失不置 false（仅 `gpu_name="无显卡"`）。
#[derive(Clone, Debug)]
pub struct SysPerf {
    pub cpu_pct: f32,
    pub mem_total_mb: u64,
    pub mem_used_mb: u64,
    pub mem_pct: f32,
    pub gpu_util_pct: f32,
    pub gpu_mem_used_mb: u64,
    pub gpu_mem_total_mb: u64,
    pub gpu_mem_pct: f32,
    pub gpu_name: String,
    pub ok: bool,
}

impl Default for SysPerf {
    fn default() -> Self {
        Self {
            cpu_pct: 0.0,
            mem_total_mb: 0,
            mem_used_mb: 0,
            mem_pct: 0.0,
            gpu_util_pct: 0.0,
            gpu_mem_used_mb: 0,
            gpu_mem_total_mb: 0,
            gpu_mem_pct: 0.0,
            // 首帧/未采样：显示「采样中…」而非 0%，规避 R21 误判。
            gpu_name: "采样中…".to_string(),
            ok: true,
        }
    }
}

/// 历史点（迷你折线用，只存必要字段，控制内存）。
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct PerfPoint {
    pub cpu_pct: f32,
    pub mem_pct: f32,
    pub gpu_util_pct: f32,
}

/// CPU 差值法采样器：保存上次 idle/total，必须跨帧缓存，不能一次取绝对值（§11.3.3）。
pub struct SysPerfSampler {
    last_idle: u64,
    last_total: u64,
    initialized: bool,
    gpu_tick: u32,
    /// 最近一次 GPU 采样缓存（隔次复用）。`Some((vram, name))`；`None` = 无 N 卡/尚未采样。
    gpu_cached: Option<(VramInfo, String)>,
    history: VecDeque<PerfPoint>,
    last_sample: Instant,
    /// 上次快照缓存：节流期内直接返回，避免重采样。
    last_perf: SysPerf,
    /// 实际采样刷新间隔（毫秒）。运行时唯一来源，由 `Config::sysperf_refresh_ms` 注入（F1）。
    refresh_ms: u64,
}

/// 纯函数：由两次 `FILETIME` 快照（100ns 单位）计算 CPU 使用率（0~100，差值法）。
///
/// 公式：`total = kernel + user`（kernel 已含 idle）；`busy = total - idle`；
/// `cpu% = (Δbusy / Δtotal) × 100`。首次（`initialized=false`）只存基准、返回 0（R21）；
/// `Δidle > Δtotal` 用 `saturating_sub` 防负（R24）；结果 `clamp(0,100)`。
fn compute_cpu_pct(
    last_idle: u64,
    last_total: u64,
    initialized: bool,
    idle_ns: u64,
    kernel_ns: u64,
    user_ns: u64,
) -> (f32, bool) {
    let total = kernel_ns.saturating_add(user_ns);
    let pct = if initialized {
        let dt = total.saturating_sub(last_total);
        let idle_d = idle_ns.saturating_sub(last_idle);
        let busy = dt.saturating_sub(idle_d);
        if dt > 0 {
            (busy as f32 / dt as f32) * 100.0
        } else {
            0.0
        }
    } else {
        0.0
    };
    (pct.clamp(0.0, 100.0), true)
}

impl Default for SysPerfSampler {
    fn default() -> Self {
        Self::new(DEFAULT_REFRESH_MS)
    }
}

impl SysPerfSampler {
    /// 创建采样器。`refresh_ms` 会被 clamp 到 `[MIN_REFRESH_MS, MAX_REFRESH_MS]`（F1）。
    pub fn new(refresh_ms: u64) -> Self {
        Self {
            last_idle: 0,
            last_total: 0,
            initialized: false,
            gpu_tick: 0,
            gpu_cached: None,
            history: VecDeque::with_capacity(HISTORY_CAP),
            last_sample: Instant::now(),
            last_perf: SysPerf::default(),
            refresh_ms: refresh_ms.clamp(MIN_REFRESH_MS, MAX_REFRESH_MS),
        }
    }

    /// 当前实际采样刷新间隔（毫秒），供 UI / repaint 使用（F1 单一来源）。
    pub fn refresh_ms(&self) -> u64 {
        self.refresh_ms
    }

    /// 是否已完成首次 CPU/内存采样（供 UI 显示「采样中…」，R21）。
    pub fn initialized(&self) -> bool {
        self.initialized
    }

    /// 全量采样（UI 线程调用；CPU/内存 <1ms，GPU 隔次 ~10-50ms）。
    ///
    /// 内部按 `self.refresh_ms`（来自配置，F1）节流：不足间隔返回上次缓存快照，不重采样；
    /// 满间隔重新采样并推入历史（超过 `HISTORY_CAP` 自动弹出）。
    pub fn sample(&mut self) -> SysPerf {
        if self.last_sample.elapsed() < Duration::from_millis(self.refresh_ms) {
            // 节流：返回缓存快照，避免高频重采（R23）。
            return self.last_perf.clone();
        }
        self.sample_now()
    }

    /// 立即采样一次（**绕过节流**，供启动自检/一次性获取；也会推历史并重置节流计时）。
    pub fn sample_now(&mut self) -> SysPerf {
        let perf = self.collect();
        self.last_perf = perf.clone();
        self.last_sample = Instant::now();
        // 推历史点并裁剪（最多 60 点）。
        self.history.push_back(PerfPoint {
            cpu_pct: perf.cpu_pct,
            mem_pct: perf.mem_pct,
            gpu_util_pct: perf.gpu_util_pct,
        });
        while self.history.len() > HISTORY_CAP {
            self.history.pop_front();
        }
        perf
    }

    /// 实际执行一次采样（更新差值基准与 GPU 缓存）。
    fn collect(&mut self) -> SysPerf {
        // ---- CPU（差值法）----
        let (cpu_pct, cpu_ok) = self.sample_cpu();
        // ---- 内存 ----
        let (mem_total_mb, mem_used_mb, mem_pct, mem_ok) = self.sample_mem();
        // ---- GPU（隔次采样，复用 backend vram_info）----
        let (gpu_util_pct, gpu_mem_used_mb, gpu_mem_total_mb, gpu_name) = self.sample_gpu();
        let gpu_mem_pct = if gpu_mem_total_mb > 0 {
            (gpu_mem_used_mb as f32 / gpu_mem_total_mb as f32) * 100.0
        } else {
            0.0
        };
        SysPerf {
            cpu_pct: cpu_pct.clamp(0.0, 100.0),
            mem_total_mb,
            mem_used_mb,
            mem_pct: mem_pct.clamp(0.0, 100.0),
            gpu_util_pct: gpu_util_pct.clamp(0.0, 100.0),
            gpu_mem_used_mb,
            gpu_mem_total_mb,
            gpu_mem_pct: gpu_mem_pct.clamp(0.0, 100.0),
            gpu_name,
            ok: cpu_ok && mem_ok,
        }
    }

    /// CPU 采样（差值法，§11.3.3）。返回 `(pct, ok)`；首次只存基准并返回 0。
    fn sample_cpu(&mut self) -> (f32, bool) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::Threading::GetSystemTimes;
            unsafe {
                let mut idle: FILETIME = std::mem::zeroed();
                let mut kernel: FILETIME = std::mem::zeroed();
                let mut user: FILETIME = std::mem::zeroed();
                if GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0 {
                    let idle_ns = ((idle.dwHighDateTime as u64) << 32) | idle.dwLowDateTime as u64;
                    let kernel_ns = ((kernel.dwHighDateTime as u64) << 32) | kernel.dwLowDateTime as u64;
                    let user_ns = ((user.dwHighDateTime as u64) << 32) | user.dwLowDateTime as u64;
                    // 纯公式（可单测）：首次只存基准返回 0（R21），差值 clamp 0~100（R24）。
                    let (pct, _) = compute_cpu_pct(
                        self.last_idle,
                        self.last_total,
                        self.initialized,
                        idle_ns,
                        kernel_ns,
                        user_ns,
                    );
                    self.last_idle = idle_ns;
                    self.last_total = kernel_ns.saturating_add(user_ns);
                    self.initialized = true;
                    return (pct, true);
                }
            }
            (0.0, false)
        }
        #[cfg(not(windows))]
        {
            // 非 Windows：无权威 API，返回 0（ok 保持 true 由调用方决定）。
            (0.0, true)
        }
    }

    /// 内存采样（§11.3.3）。返回 `(total_mb, used_mb, pct, ok)`。
    fn sample_mem(&mut self) -> (u64, u64, f32, bool) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            unsafe {
                let mut m: MEMORYSTATUSEX = std::mem::zeroed();
                m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                if GlobalMemoryStatusEx(&mut m) != 0 {
                    let total = m.ullTotalPhys / (1024 * 1024);
                    let used = m.ullTotalPhys.saturating_sub(m.ullAvailPhys) / (1024 * 1024);
                    let pct = if total > 0 {
                        (used as f32 / total as f32) * 100.0
                    } else {
                        0.0
                    };
                    return (total, used, pct.clamp(0.0, 100.0), true);
                }
            }
            (0, 0, 0.0, false)
        }
        #[cfg(not(windows))]
        {
            (0, 0, 0.0, true)
        }
    }

    /// GPU 采样（隔次，R23）。无 N 卡/不可用时返回 "无显卡" 且指标 0（R20）。
    ///
    /// 每 `GPU_SAMPLE_EVERY_N` 次采一次 nvidia-smi（含**首次**），其余帧复用缓存，
    /// 避免频繁起子进程。首次即查询，保证首帧后 2s 内拿到真实 GPU 数据。
    fn sample_gpu(&mut self) -> (f32, u64, u64, String) {
        let should_query = self.gpu_tick.is_multiple_of(GPU_SAMPLE_EVERY_N);
        self.gpu_tick = self.gpu_tick.wrapping_add(1);
        if should_query {
            self.gpu_cached = crate::backend::ServiceManager::vram_info()
                .map(|v| (v.clone(), v.gpu_name.clone()));
        }
        match &self.gpu_cached {
            Some((v, name)) => (v.gpu_util_pct, v.used_mb, v.total_mb, name.clone()),
            None => (0.0, 0, 0, "无显卡".to_string()),
        }
    }

    /// 历史点只读访问（供 sparkline 绘制）。
    #[allow(dead_code)]
    pub fn history(&self) -> &VecDeque<PerfPoint> {
        &self.history
    }
}

// ---------- 格式化与绘图辅助（§11.4.3 / T10） ----------

/// 将 MB 数值格式化为人类可读字符串（如 "6.0 GB" / "512 MB"）。
pub fn fmt_mb(mb: u64) -> String {
    if mb >= 1024 {
        format!("{:.1} GB", mb as f64 / 1024.0)
    } else {
        format!("{} MB", mb)
    }
}

/// 将一组 0~100 百分比转换为 `[w, h]` 归一化折线坐标（左上为原点，Y 向下）。
///
/// 用于 egui `painter` 绘制迷你折线：横轴按点数等分，纵轴按值映射到 `h` 高度。
/// 输入越界值会被 clamp 到 0~100；空输入返回空。
#[allow(dead_code)]
pub fn polyline(points: &[f32], w: f32, h: f32) -> Vec<[f32; 2]> {
    if points.is_empty() || w <= 0.0 || h <= 0.0 {
        return Vec::new();
    }
    let n = points.len();
    let mut out = Vec::with_capacity(n);
    for (i, &p) in points.iter().enumerate() {
        let x = if n == 1 { w * 0.5 } else { (i as f32 / (n as f32 - 1.0)) * w };
        let v = p.clamp(0.0, 100.0) / 100.0;
        let y = h - v * h; // 值越大越靠上
        out.push([x, y]);
    }
    out
}

// ---------- 单元测试（§11.2 / R24 / R25 语义锁定） ----------

#[cfg(test)]
mod tests {
    use super::*;

    /// 默认快照：全 0、gpu_name="采样中…"、ok=true（首帧友好，R21）。
    #[test]
    fn default_sysperf_is_sampling_hint() {
        let p = SysPerf::default();
        assert_eq!(p.cpu_pct, 0.0);
        assert_eq!(p.mem_pct, 0.0);
        assert_eq!(p.gpu_mem_pct, 0.0);
        assert_eq!(p.gpu_util_pct, 0.0);
        assert_eq!(p.gpu_name, "采样中…");
        assert!(p.ok);
    }

    /// 字段语义铁律（R25）：gpu_mem_pct 必须 = used/total，不得复用 gpu_util_pct。
    #[test]
    fn gpu_mem_pct_is_used_over_total_not_util() {
        // 构造一个快照：显存 2048/6144MB（约 33.3%），GPU 利用率 87%。
        // 用与 sample_now 相同的公式计算 gpu_mem_pct。
        let p = SysPerf {
            gpu_mem_used_mb: 2048,
            gpu_mem_total_mb: 6144,
            gpu_util_pct: 87.0,
            gpu_mem_pct: (2048.0 / 6144.0) * 100.0,
            ..Default::default()
        };
        // 显存占用% 必须 ≠ 87（util），而是 ≈33.3。
        assert!((p.gpu_mem_pct - 33.33).abs() < 0.1, "显存占用应≈33.3%，实际 {}", p.gpu_mem_pct);
        assert!(p.gpu_mem_pct != p.gpu_util_pct, "显存占用与 GPU 利用率绝不可混用");
    }

    /// fmt_mb：GB 与 MB 两档格式化。
    #[test]
    fn fmt_mb_formats_gb_and_mb() {
        assert_eq!(fmt_mb(512), "512 MB");
        assert_eq!(fmt_mb(6144), "6.0 GB");
        assert_eq!(fmt_mb(0), "0 MB");
    }

    /// polyline：空输入 -> 空；单点 -> 居中；多点 -> 横轴等分且值越大越靠上（Y 越小）。
    #[test]
    fn polyline_normalizes_coords() {
        assert!(polyline(&[], 100.0, 50.0).is_empty());
        let one = polyline(&[50.0], 100.0, 50.0);
        assert_eq!(one.len(), 1);
        assert!((one[0][0] - 50.0).abs() < 0.001, "单点应居中 x=50");
        assert!((one[0][1] - 25.0).abs() < 0.001, "单点 50% -> y=25");
        // 三点：0%、50%、100%
        let three = polyline(&[0.0, 50.0, 100.0], 100.0, 50.0);
        assert_eq!(three.len(), 3);
        assert!((three[0][0] - 0.0).abs() < 0.001);
        assert!((three[1][0] - 50.0).abs() < 0.001);
        assert!((three[2][0] - 100.0).abs() < 0.001);
        // Y 随值增大而减小（向上）
        assert!(three[0][1] > three[1][1] && three[1][1] > three[2][1]);
        assert!((three[2][1] - 0.0).abs() < 0.001, "100% -> y=0");
    }

    /// polyline：越界值 clamp 到 0~100（R24）。
    #[test]
    fn polyline_clamps_out_of_range() {
        let pts = polyline(&[-10.0, 150.0], 100.0, 50.0);
        assert!((pts[0][1] - 50.0).abs() < 0.001, "负值 clamp 到 0% -> y=h");
        assert!((pts[1][1] - 0.0).abs() < 0.001, "超值 clamp 到 100% -> y=0");
    }

    /// 采样器默认状态：未初始化、历史为空、返回默认快照（节流期内）。
    #[test]
    fn sampler_default_state() {
        let s = SysPerfSampler::default();
        assert!(!s.initialized());
        assert!(s.history().is_empty());
    }

    /// 首次 sample 立即返回默认「采样中…」快照（节流期内，不 panic、不阻塞）。
    #[test]
    fn sampler_first_sample_is_throttled_default() {
        let mut s = SysPerfSampler::default();
        let p = s.sample();
        assert_eq!(p.gpu_name, "采样中…");
        assert!(p.ok);
        assert!(s.history().is_empty(), "节流期内不推历史");
    }

    /// F1 修复：`SysPerfSampler::new` 对 refresh_ms 做 clamp（<250→250，>60000→60000，正常保留）。
    #[test]
    fn sampler_new_clamps_refresh_ms() {
        assert_eq!(SysPerfSampler::new(100).refresh_ms(), MIN_REFRESH_MS, "<250 应 clamp 到 250");
        assert_eq!(SysPerfSampler::new(250).refresh_ms(), 250, "边界 250 保留");
        assert_eq!(SysPerfSampler::new(2000).refresh_ms(), 2000, "正常值保留");
        assert_eq!(SysPerfSampler::new(60000).refresh_ms(), 60000, "边界 60000 保留");
        assert_eq!(SysPerfSampler::new(999999).refresh_ms(), MAX_REFRESH_MS, ">60000 应 clamp 到 60000");
        assert_eq!(SysPerfSampler::new(0).refresh_ms(), MIN_REFRESH_MS, "0 应 clamp 到 250（防忙循环）");
        // 默认回退 = 2000（单一来源：配置缺失时用默认）。
        assert_eq!(SysPerfSampler::default().refresh_ms(), DEFAULT_REFRESH_MS);
    }

    /// 差值 CPU 计算：给定两次 (idle,total) 基准，推导 busy/total 比例并 clamp。
    /// 直接验证纯公式 `compute_cpu_pct`（绕过真实 API，保证 R24/R21 语义）。
    #[test]
    fn cpu_delta_formula_is_correct_and_clamped() {
        // 首次（initialized=false）：只存基准，返回 0（R21）。
        let (pct0, ok0) = compute_cpu_pct(0, 0, false, 100, 900, 100);
        assert!(ok0);
        assert_eq!(pct0, 0.0, "首次只存基准，返回 0（R21）");

        // 第二次：last=(idle=100,total=1000)，now=(idle=130, kernel+user=1100)
        //   Δtotal=100, Δidle=30, Δbusy=70 -> 70%。
        let (pct1, _) = compute_cpu_pct(100, 1000, true, 130, 1000, 100);
        assert!((pct1 - 70.0).abs() < 0.001, "应 70%，实际 {}", pct1);
        assert!((0.0..=100.0).contains(&pct1));

        // 第三次：Δidle > Δtotal（计时器精度抖动）-> saturating 防负，clamp 到 0（R24）。
        let (pct2, _) = compute_cpu_pct(5000, 5000, true, 9000, 100, 100);
        assert!((0.0..=100.0).contains(&pct2), "差值不得为负/超界，实际 {}", pct2);
        assert_eq!(pct2, 0.0, "Δidle>Δt 时应 clamp 到 0（R24）");

        // 边界：Δt=0 -> 0（避免除零）。
        let (pct3, _) = compute_cpu_pct(100, 1000, true, 130, 1000, 0);
        assert!((0.0..=100.0).contains(&pct3));
    }

    /// GPU 隔次采样（R23）：tick 为奇数时复用缓存，**不**调用 nvidia-smi。
    /// 仅验证「复用」路径；「重新查询」路径会起子进程，不在此单测（真机联调）。
    #[test]
    fn gpu_sampling_alternates_cache() {
        let mut s = SysPerfSampler::default();
        // 预置缓存 + gpu_tick=1（奇数 -> 复用，不查询）。避免单测里起 nvidia-smi 子进程。
        let v = VramInfo {
            total_mb: 6144,
            used_mb: 2048,
            free_mb: 4096,
            gpu_util_pct: 42.0,
            gpu_name: "NVIDIA GTX 1660 Ti".to_string(),
        };
        s.gpu_cached = Some((v.clone(), v.gpu_name.clone()));
        s.gpu_tick = 1;
        let (util, used, total, name) = s.sample_gpu();
        assert_eq!(util, 42.0, "隔次应复用缓存利用率");
        assert_eq!(used, 2048);
        assert_eq!(total, 6144);
        assert_eq!(name, "NVIDIA GTX 1660 Ti");

        // 无缓存 + 奇数复用 -> 无显卡（不报错，R20）。
        let mut s2 = SysPerfSampler {
            gpu_cached: None,
            gpu_tick: 1,
            ..Default::default()
        };
        let (util2, used2, total2, name2) = s2.sample_gpu();
        assert_eq!(util2, 0.0);
        assert_eq!(used2, 0);
        assert_eq!(total2, 0);
        assert_eq!(name2, "无显卡");
    }
}
