// NEXUS Inference Studio desktop shell.
// Thin Tauri 2 window: the real app is the FastAPI control plane on
// 127.0.0.1:7331 serving the built React UI. The shell (1) spawns the control
// plane if it is not already running, (2) waits for /api/health, (3) opens the
// window pointing at the loopback URL. No business logic lives here.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tauri::Manager;

fn control_url() -> String {
    "http://127.0.0.1:7331".to_string()
}

fn control_plane_running() -> bool {
    // cheap TCP check: control plane answers on 7331
    std::net::TcpStream::connect_timeout(
        &"127.0.0.1:7331".parse().unwrap(),
        Duration::from_millis(500),
    )
    .is_ok()
}

fn spawn_control_plane() -> Result<(), String> {
    // 1) packaged PyInstaller executable next to the app binary (release layout)
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()));
    let candidates: Vec<std::path::PathBuf> = {
        let mut v = Vec::new();
        if let Some(d) = &exe_dir {
            v.push(d.join("nis-control").join("nis-control.exe"));
            v.push(d.join("../../../nis-control/nis-control.exe"));
        }
        // 2) dev layout: repo venv python -m services.control.main
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let repo = std::path::Path::new(manifest_dir)
            .ancestors()
            .nth(3)
            .map(|p| p.to_path_buf());
        if let Some(r) = repo {
            v.push(r.join(".venv/Scripts/pythonw.exe"));
            v.push(r.join(".venv/Scripts/python.exe"));
        }
        v
    };
    for exe in candidates {
        if exe.is_file() {
            let name = exe.file_name().unwrap().to_string_lossy().to_string();
            let cmd = if name.ends_with("python.exe") || name.ends_with("pythonw.exe") {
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
            spawn_detached(cmd)?;
            return Ok(());
        }
    }
    Err("nis-control executable not found next to the app or in .venv".into())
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
        .setup(|app| {
            if !control_plane_running() {
                spawn_control_plane().map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            }
            // wait for readiness up to 90s (first scan + backend probe)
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
