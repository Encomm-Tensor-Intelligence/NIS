// NIS desktop shell.
// Thin Tauri 2 window: the real app is the control plane sidecar
// (nis-control.exe, bundled via externalBin) serving the built React UI on
// 127.0.0.1:7331. The shell (1) starts the sidecar if not already running,
// (2) waits for /api/health, (3) opens the window at the loopback URL.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tauri::Manager;

fn control_url() -> String {
    "http://127.0.0.1:7331".to_string()
}

fn control_plane_running() -> bool {
    std::net::TcpStream::connect_timeout(
        &"127.0.0.1:7331".parse().unwrap(),
        Duration::from_millis(500),
    )
    .is_ok()
}

fn spawn_control_plane() -> Result<(), String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()));
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(d) = &exe_dir {
        // installed layout: sidecar next to the app binary (NSIS/MSI externalBin)
        candidates.push(d.join("nis-control.exe"));
        // dev fallbacks
        candidates.push(d.join("binaries").join("nis-control.exe"));
        candidates.push(d.join("../../../packaging/dist/nis-control/nis-control.exe"));
    }
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    if let Some(repo) = std::path::Path::new(manifest_dir).ancestors().nth(3) {
        let repo = repo.to_path_buf();
        candidates.push(repo.join(".venv/Scripts/pythonw.exe"));
        candidates.push(repo.join(".venv/Scripts/python.exe"));
    }
    for exe in candidates {
        if exe.is_file() {
            let name = exe.file_name().unwrap().to_string_lossy().to_string();
            let mut cmd = if name.starts_with("python") {
                let mut c = Command::new(&exe);
                c.arg("-m").arg("services.control.main");
                c.current_dir(
                    exe.ancestors()
                        .nth(3)
                        .map(|p| p.to_path_buf())
                        .unwrap_or_else(|| std::env::current_dir().unwrap()),
                );
                c
            } else {
                Command::new(&exe)
            };
            return spawn_detached(cmd);
        }
    }
    Err("nis-control sidecar not found next to the app or in the dev venv".into())
}

fn spawn_detached(mut cmd: Command) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x00000008 | 0x08000000); // DETACHED_PROCESS | CREATE_NO_WINDOW
    }
    cmd.stdout(Stdio::null()).stderr(Stdio::null());
    cmd.spawn().map_err(|e| format!("spawn failed: {e}"))?;
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            if !control_plane_running() {
                spawn_control_plane().map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            }
            let deadline = Instant::now() + Duration::from_secs(90);
            while Instant::now() < deadline {
                if control_plane_running() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.navigate(control_url().parse().unwrap());
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running NIS desktop");
}
