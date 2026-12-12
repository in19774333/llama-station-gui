//! UI 渲染层（S1 起步，S3 完成物理拆分）。
//!
//! 拆分策略（S3）：渲染函数**物理搬到本目录**，但仍以 `impl StationApp` 的形式存在，
//! 因此调用方式与借用语义和拆分前完全一致（`self.ui_dashboard(ui)` 照旧），
//! 做到"移动代码 + 拆小函数"而零行为变化。若改成"只接收 `&mut 子状态`"，每个渲染
//! 函数都要把内部的 `self.do_*()` 动作调用改成回调/Action 返回，属于大规模借用重构，
//! 风险远大于收益。
//!
//! 约束（S3 起强制，S6-2 起由测试钉住）：
//! - 本目录**不得**出现 `std::thread::spawn` / `Command::new` / `persist()` 等副作用；
//!   后台编排一律留在 `app.rs` 的 `do_*` / `spawn_*` 方法里。
//! - 需要落盘时调 `StationApp::request_save(SaveRequest)` **登记意图**，由 `tick` 在
//!   渲染之前统一写盘并回填提示。这条以前只是注释，S6-2 之后由
//!   `app::tests::s6_ui_layer_has_no_side_effects` 静态扫描本目录源码来强制。
//! - 依赖方向单向：本层可以读 `crate::state` 的字段（`pub(crate)`），但 `state` 不反向引用 UI。

pub mod snapshot;

pub mod api;
pub mod chat;
pub mod common;
pub mod ctx;
pub mod dashboard;
pub mod guide;
pub mod hf;
pub mod hf_files;
pub mod models;
pub mod settings;
pub mod shell;

/// 对外只暴露快照类型本身，调用方无需知道其所在子模块路径。
pub(crate) use self::snapshot::DashboardSnapshot;
