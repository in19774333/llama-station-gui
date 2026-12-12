// v1.7.18：把羊驼图标作为 Windows 资源嵌入 exe（替换默认图标）。
//
// 背景：winresource 定位 rc.exe 时依赖 reg.exe 查询 Windows SDK 注册表；
// 在本环境的命令安全沙箱里 reg.exe 被拦截，导致回退到错误的相对路径
// "bin\x64\rc.exe" 而编译失败。解决：显式指定 rc.exe（RC_PATH），并关闭
// SDK 头文件包含（图标 .rc 只含 ICON / VERSIONINFO，无需 windows.h）。
fn main() {
    #[cfg(target_os = "windows")]
    {
        if let Some(rc) = find_rc_exe() {
            std::env::set_var("RC_PATH", &rc);
        }
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/app_icon.ico");
        res.add_toolkit_include(false);
        if let Err(e) = res.compile() {
            panic!("winresource 编译图标失败: {e}");
        }
    }
}

/// 在 Windows Kits 里找最新 x64 的 rc.exe（10.x），返回完整路径。
fn find_rc_exe() -> Option<String> {
    let root = r"C:\Program Files (x86)\Windows Kits\10\bin";
    let mut best: Option<(String, String)> = None;
    if let Ok(rd) = std::fs::read_dir(root) {
        for e in rd.filter_map(|e| e.ok()) {
            let ver = e.file_name().to_string_lossy().to_string();
            if !ver.starts_with("10.") {
                continue;
            }
            let p = e.path().join("x64").join("rc.exe");
            if p.exists() {
                let p = p.to_string_lossy().to_string();
                if best.as_ref().map_or(true, |(v, _)| ver > *v) {
                    best = Some((ver, p));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}
