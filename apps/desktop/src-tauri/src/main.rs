// NIS desktop shell.
// Thin Tauri 2 window around the control plane (nis-control.exe, bundled as a sidecar),
// which serves the built React UI on a loopback port.
//
// Lifecycle, in order:
//   1. the window opens at once on a local "starting" page;
//   2. a control plane already answering as NIS on the default port is reused, otherwise one
//      is started as a child of this process (on a free port if something else holds 7331);
//   3. once /api/health identifies itself, the window navigates to the UI;
//   4. when the app quits, a control plane this shell started is asked to stop — so the
//      engine is unloaded and state is flushed — and is terminated only if it does not.
// A control plane this shell started also watches for the shell to disappear, so a crash of
// this process cannot strand a loaded model in the graphics card's memory.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::Manager;

const DEFAULT_PORT: u16 = 7331;
/// A cold PyInstaller start under an antivirus scan can be slow; never give up before this.
const START_TIMEOUT: Duration = Duration::from_secs(120);
/// How long the control plane gets to stop on its own before it is terminated.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct Shell {
    /// The control plane this shell started. None when it attached to one that was already
    /// running (started by hand), which is then somebody else's to stop.
    child: Mutex<Option<Child>>,
    port: Mutex<Option<u16>>,
}

// ------------------------------------------------------------------ loopback HTTP
/// One HTTP/1.1 request to the loopback control plane. The shell needs nothing more, so it
/// carries no HTTP dependency.
fn http(port: u16, method: &str, path: &str) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("cannot connect to 127.0.0.1:{port}: {e}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(4))).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(Duration::from_secs(4))).map_err(|e| e.to_string())?;
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).map_err(|e| format!("cannot send the request: {e}"))?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| format!("cannot read the response: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| "malformed response from the control plane".to_string())?;
    let body = text.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    Ok((status, body))
}

/// True only when something on `port` answers as the NIS control plane. An open port alone
/// proves nothing: another program may hold it.
fn control_plane_on(port: u16) -> bool {
    match http(port, "GET", "/api/health") {
        Ok((200, body)) => serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|health| health.get("app").and_then(|app| app.as_str()).map(|app| app == "nis-control"))
            .unwrap_or(false),
        _ => false,
    }
}

fn port_in_use(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(400)).is_ok()
}

fn free_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("no free port: {e}"))?;
    listener.local_addr().map(|addr| addr.port()).map_err(|e| e.to_string())
}

// ------------------------------------------------------------------ the sidecar
fn sidecar_command() -> Result<Command, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    // A source checkout: run the control plane from the project's virtual environment — the
    // code under development. Debug builds only, so no development path is compiled into an
    // installed app. Tried first: a stale packaged sidecar can sit next to a debug build.
    #[cfg(debug_assertions)]
    if let Some(repo) = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) {
        candidates.push(repo.join(".venv").join("Scripts").join("pythonw.exe"));
        candidates.push(repo.join(".venv").join("Scripts").join("python.exe"));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())) {
        // installed layout: Tauri places the bundled sidecar next to the app executable
        candidates.push(dir.join("nis-control.exe"));
    }
    for exe in candidates {
        if !exe.is_file() {
            continue;
        }
        let name = exe.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let mut cmd = Command::new(&exe);
        if name.starts_with("python") {
            cmd.arg("-m").arg("services.control.main");
            if let Some(repo) = exe.ancestors().nth(3) {
                cmd.current_dir(repo);
            }
        }
        return Ok(cmd);
    }
    Err("the NIS control service (nis-control.exe) is missing: it should sit next to this app".into())
}

/// Everything the sidecar prints goes to a file in the data folder, so "it did not start"
/// can be diagnosed later. Without a known folder the output is dropped — never a console window.
fn sidecar_output() -> Option<(Stdio, Stdio)> {
    let dir = std::env::var_os("NIS_LOG_DIR").map(PathBuf::from)
        .or_else(|| std::env::var_os("NIS_DATA_DIR").map(|p| PathBuf::from(p).join("logs")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("NIS/data/logs")))?;
    std::fs::create_dir_all(&dir).ok()?;
    let file = std::fs::OpenOptions::new().create(true).append(true)
        .open(dir.join("control-service-output.log")).ok()?;
    let mut marker = file.try_clone().ok()?;
    let _ = writeln!(marker, "\n---- control service started ----");
    let errors = file.try_clone().ok()?;
    Some((Stdio::from(file), Stdio::from(errors)))
}

fn start(shell: &Shell) -> Result<u16, String> {
    let preferred = match std::env::var("NIS_CONTROL_PORT") {
        Ok(value) => value.parse::<u16>().map_err(|_| "invalid NIS_CONTROL_PORT".to_string())?,
        Err(_) => DEFAULT_PORT,
    };
    let (port, reused) = if preferred == 0 {
        (free_port()?, false)
    } else if control_plane_on(preferred) {
        (preferred, true)
    } else if port_in_use(preferred) {
        (free_port()?, false)                 // another program holds our port: do not fight it
    } else {
        (preferred, false)
    };
    if !reused {
        let mut cmd = sidecar_command()?;
        cmd.env("NIS_CONTROL_PORT", port.to_string())
            .env("NIS_PARENT_WATCH", "1")     // the sidecar stops itself if this shell disappears
            // Name ourselves: the sidecar's direct parent may only be a launcher process.
            .env("NIS_PARENT_PID", std::process::id().to_string())
            .stdin(Stdio::null());
        let (out, err) = sidecar_output().unwrap_or_else(|| (Stdio::null(), Stdio::null()));
        cmd.stdout(out).stderr(err);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // No console window. Deliberately NOT "detached": the service is ours to stop.
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd.spawn().map_err(|e| format!("cannot start the NIS control service: {e}"))?;
        *shell.child.lock().unwrap() = Some(child);
    }
    let deadline = Instant::now() + START_TIMEOUT;
    loop {
        if control_plane_on(port) {
            *shell.port.lock().unwrap() = Some(port);
            return Ok(port);
        }
        let mut guard = shell.child.lock().unwrap();
        if let Some(status) = guard.as_mut().and_then(|child| child.try_wait().ok().flatten()) {
            return Err(format!(
                "the NIS control service stopped during startup (exit code {}).\n\n\
                 Its output is in control-service-output.log, in the logs folder of the NIS data folder.",
                status.code().map(|c| c.to_string()).unwrap_or_else(|| "unknown".into())
            ));
        }
        if Instant::now() > deadline {
            return Err("the NIS control service did not become ready in time.".into());
        }
        drop(guard);
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Stop a control plane this shell started. It is asked first — that is the path which
/// cancels jobs, unloads the model and saves state — and terminated only if it will not go.
fn stop(shell: &Shell) {
    let mut guard = shell.child.lock().unwrap();
    let Some(child) = guard.as_mut() else { return };
    if matches!(child.try_wait(), Ok(Some(_))) { return; }
    if let Some(port) = *shell.port.lock().unwrap() {
        let _ = http(port, "POST", "/api/shutdown");
    }
    let deadline = Instant::now() + STOP_TIMEOUT;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,               // stopped on its own
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(_) => break,
        }
    }
    kill_tree(child);
}

/// End the service and anything it started. The direct child may be only a launcher (a
/// virtual environment's pythonw.exe runs the real interpreter as its own child), so ending
/// it alone can leave the service running without the shell that owns it.
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000)          // CREATE_NO_WINDOW
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn fail(app: &tauri::AppHandle, reason: &str) {
    use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
    app.dialog()
        .message(reason)
        .title("NEXUS Inference Studio could not start")
        .kind(MessageDialogKind::Error)
        .blocking_show();                        // off the UI thread: we are on our own thread here
    stop(&app.state::<Shell>());
    app.exit(1);
}

fn main() {
    tauri::Builder::default()
        // Registered first, as the plugin requires: a second launch focuses the window that
        // is already open instead of starting a second control plane.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(Shell::default())
        // The window starts hidden and appears the moment its first page is painted: the
        // starting page, never an empty frame.
        .on_page_load(|webview, payload| {
            if let tauri::webview::PageLoadEvent::Finished = payload.event() {
                let _ = webview.window().show();
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();
            let window = app.get_webview_window("main").ok_or("the main window is missing")?;
            // The window is on the local starting page; waiting happens here so the interface
            // never freezes while the control plane boots.
            std::thread::spawn(move || {
                let shell = handle.state::<Shell>();
                match start(&shell) {
                    Ok(port) => {
                        let url = tauri::Url::parse(&format!("http://127.0.0.1:{port}/ui/"))
                            .expect("loopback URL");
                        if port != DEFAULT_PORT {
                            let access = tauri::ipc::CapabilityBuilder::new("active-folder-dialog")
                                .local(false).window("main").remote(format!("http://127.0.0.1:{port}"))
                                .permission("dialog:allow-open");
                            if let Err(e) = handle.add_capability(access) {
                                fail(&handle, &format!("cannot enable the folder picker: {e}"));
                                return;
                            }
                        }
                        if let Err(e) = window.navigate(url) {
                            fail(&handle, &format!("cannot open the NIS window: {e}"));
                        }
                    }
                    Err(reason) => fail(&handle, &reason),
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building NEXUS Inference Studio")
        .run(|app, event| {
            // ExitRequested — not RunEvent::Exit — is the hook that fires on Windows: the event
            // loop there never reports its own destruction and ends with process::exit, so
            // anything tied to RunEvent::Exit would silently never run. The window is already
            // gone at this point, so waiting for the service to stop is not visible to the
            // user. It can arrive more than once; stopping a stopped service returns at once.
            if let tauri::RunEvent::ExitRequested { .. } = event {
                stop(&app.state::<Shell>());
            }
        });
}
