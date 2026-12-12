//! `state` 子模块的离线单测（S6-1 从 `state/mod.rs` 拆出，纯搬迁）。
//!
//! 按「测的是什么」一分为二，避免单文件随测试增长无限变厚：
//! - [`data`]：数据子状态与世代号过期判定（S2 的单测）
//! - [`gate`]：并发闸门 / worker 线程复用 / 状态刷新去重（S4-1 + S5-3）

use super::*;

    /// 5 个带世代号的请求种类（与 `WorkerResult` 的过期分支一一对应）。
    const GATED: [GenKind; 5] = [
        GenKind::Status,
        GenKind::HfQuery,
        GenKind::HfFiles,
        GenKind::HfDetect,
        GenKind::HfPrecheck,
    ];

    /// 取某个种类的世代号可变引用（测试用，避免每处重写一遍 match）。
    fn gen_mut(net: &mut NetHub, kind: GenKind) -> &mut u64 {
        match kind {
            GenKind::Status => &mut net.status_gen,
            GenKind::HfQuery => &mut net.hf_query_gen,
            GenKind::HfFiles => &mut net.hf_files_gen,
            GenKind::HfDetect => &mut net.hf_detect_gen,
            GenKind::HfPrecheck => &mut net.hf_precheck_gen,
        }
    }

    /// 状态机测试夹具：只装会被世代号影响的两件套（hf / net），不含 UI、网络与线程。
    struct Machine {
        hf: HfState,
        net: NetHub,
    }

    impl Machine {
        fn new() -> Self {
            Self {
                hf: HfState::new(),
                net: NetHub::new(eframe::egui::Context::default()),
            }
        }

        /// 发起一轮新请求：自增该种类的世代号并置位对应忙碌标志 / 瞬时消息。
        /// 返回本轮世代号（此前所有同种类结果从此过期）。
        fn start(&mut self, kind: GenKind) -> u64 {
            let g = gen_mut(&mut self.net, kind);
            *g = g.wrapping_add(1);
            let gen = *g;
            match kind {
                GenKind::Status => {}
                GenKind::HfQuery => {
                    self.hf.searching = true;
                    self.hf.search_msg = "正在搜索「新」…".to_string();
                }
                GenKind::HfFiles => {
                    self.hf.files_loading = true;
                    self.hf.files_err.clear();
                }
                GenKind::HfDetect => {
                    self.hf.detecting = true;
                    self.hf.search_msg = "正在检测各源…".to_string();
                }
                GenKind::HfPrecheck => {
                    self.hf.precheck_total = 3;
                    self.hf.precheck_done = 0;
                }
            }
            gen
        }

        /// 与 `handle_worker_result` 完全一致的接受判据：`true` = 结果生效。
        fn accept(&self, kind: GenKind, gen: u64) -> bool {
            !self.net.stale(kind, gen)
        }

        /// 该种类「本轮请求是否仍在途」——过期结果绝不允许复位它。
        /// （`Status` 无忙碌标志，用世代号自身是否被新请求推进表达。）
        fn in_flight(&self, kind: GenKind) -> bool {
            match kind {
                GenKind::Status => false,
                GenKind::HfQuery => self.hf.searching,
                GenKind::HfFiles => self.hf.files_loading,
                GenKind::HfDetect => self.hf.detecting,
                GenKind::HfPrecheck => self.hf.precheck_done < self.hf.precheck_total,
            }
        }
    }

    fn model(id: &str) -> hf::HfModel {
        hf::HfModel {
            id: id.to_string(),
            downloads: 1,
            likes: 0,
            last_modified: "2024-01-01".to_string(),
            task: "text-generation".to_string(),
            gated: false,
        }
    }

    fn file(path: &str) -> hf::HfFile {
        hf::HfFile {
            path: path.to_string(),
            size: 1024,
        }
    }

    /// `WorkerResult` 上是否挂世代号，以及属于哪种请求。
    ///
    /// 穷尽 match：新增变体时本函数据此编译失败，强制作者显式决定「是否参与世代判定」。
    fn gen_kind_of(r: &WorkerResult) -> Option<GenKind> {
        match r {
            WorkerResult::StatusRefreshed(..) => Some(GenKind::Status),
            WorkerResult::HfSearched(..) => Some(GenKind::HfQuery),
            WorkerResult::HfFiles(..) => Some(GenKind::HfFiles),
            WorkerResult::HfSourceDetected(..) => Some(GenKind::HfDetect),
            WorkerResult::HfPreChecked(..) => Some(GenKind::HfPrecheck),
            WorkerResult::Started(..)
            | WorkerResult::Stopped(..)
            | WorkerResult::Chat(..)
            | WorkerResult::Applied(..)
            | WorkerResult::Restarted(..)
            | WorkerResult::Rollback(..)
            | WorkerResult::AutoEnabled(..)
            | WorkerResult::ConnTested(..)
            | WorkerResult::WorkerPanicked(..)
            | WorkerResult::ImageDecoded(..) => None,
        }
    }

mod data;
mod gate;
