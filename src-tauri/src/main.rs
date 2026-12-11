// YourTradingHelp desktop shell (spec 8.5). Keychain: keyring 3 reads Windows target "<NAME>.YourTradingHelp",
// which the Python side writes (D97). It implements the sidecar contract that `engine_main.py` and
// `tests/integration/test_desktop_smoke.py` verify from the Python side:
//   1. pick a free localhost port, make a random token
//   2. read the keys from the OS keychain (service "YourTradingHelp", user = secret name)
//   3. start `yourtradinghelp-engine --mode desktop --port P --data-dir D --parent-pid <our pid>`
//      and send ONE JSON line on its stdin: {"token": "...", "keys": {...}} (never argv)
//   4. wait for /health (splash screen until then), then load the app with port and token
//   5. close: stop the sidecar by closing its stdin (it flushes, checkpoints and exits)
// Tray (Open, Run scan now, Quit), notifications, autostart, dialogs and single instance come
// from the Tauri plugins listed in Cargo.toml. No updater until releases are signed (D165).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::Write;
use std::net::TcpListener;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

const SECRET_NAMES: [&str; 15] = [
    "GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "MISTRAL_API_KEY", "HF_TOKEN", "FRED_API_KEY", "FINNHUB_API_KEY", "EIA_API_KEY",
    "ALPACA_KEY_ID", "ALPACA_SECRET", "TELEGRAM_BOT_TOKEN", "SLACK_WEBHOOK_URL", "SMTP_PASSWORD",
];

struct Sidecar {
    child: Mutex<Option<Child>>,
    stdin: Mutex<Option<ChildStdin>>,
    port: u16,
    token: String,
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn random_token() -> String {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).expect("os random");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn read_keys() -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for n in SECRET_NAMES {
        if let Ok(v) = keyring::Entry::new("YourTradingHelp", n).and_then(|e| e.get_password()) {
            m.insert(n.to_string(), serde_json::Value::String(v));
        }
    }
    serde_json::Value::Object(m)
}

fn start_sidecar(app: &tauri::AppHandle) -> Result<Sidecar, String> {
    let (port, token) = (free_port(), random_token());
    let data = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let exe = app
        .path()
        .resource_dir()
        .map_err(|e| e.to_string())?
        .join("yourtradinghelp-engine")
        .join(if cfg!(windows) { "yourtradinghelp-engine.exe" } else { "yourtradinghelp-engine" });
    let mut child = Command::new(exe)
        .args(["--mode", "desktop", "--port", &port.to_string(), "--data-dir"])
        .arg(&data)
        .args(["--parent-pid", &std::process::id().to_string()])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start the engine: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("no stdin")?;
    let hello = serde_json::json!({ "token": token, "keys": read_keys() });
    writeln!(stdin, "{hello}").map_err(|e| e.to_string())?;
    stdin.flush().ok();
    Ok(Sidecar { child: Mutex::new(Some(child)), stdin: Mutex::new(Some(stdin)), port, token })
}

fn wait_for_health(port: u16, limit: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < limit {
        if let Ok(r) = ureq::get(&format!("http://127.0.0.1:{port}/health")).call() {
            if r.status() == 200 {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

fn stop_sidecar(s: &Sidecar) {
    s.stdin.lock().unwrap().take(); // closing the pipe is the clean-shutdown signal
    if let Some(mut c) = s.child.lock().unwrap().take() {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(15) {
            if matches!(c.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = c.kill(); // only if it did not stop in time
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .setup(|app| {
            let handle = app.handle().clone();
            let splash = WebviewWindowBuilder::new(app, "splash", WebviewUrl::App("splash.html".into()))
                .title("YourTradingHelp").inner_size(420.0, 260.0).decorations(false).build()?;
            let side = start_sidecar(&handle).map_err(|e| e.to_string())?;
            let (port, token) = (side.port, side.token.clone());
            app.manage(side);
            std::thread::spawn(move || {
                if wait_for_health(port, Duration::from_secs(60)) {
                    // the app reads port and token from the fragment, as in local mode
                    let url = format!("index.html#token={token}&port={port}");
                    let _ = WebviewWindowBuilder::new(&handle, "main", WebviewUrl::App(url.into()))
                        .title("YourTradingHelp").inner_size(1400.0, 900.0).build();
                    let _ = splash.close();
                } else {
                    let _ = splash.eval("document.body.textContent='The engine did not start. See the log in the app data folder.'");
                }
            });
            let open = MenuItem::with_id(app, "open", "Open", true, None::<&str>)?;
            let scan = MenuItem::with_id(app, "scan", "Run scan now", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open, &scan, &quit])?;
            TrayIconBuilder::new().menu(&menu).on_menu_event(|app, ev| match ev.id.as_ref() {
                "open" => { if let Some(w) = app.get_webview_window("main") { let _ = w.show(); let _ = w.set_focus(); } }
                "scan" => {
                    if let Some(s) = app.try_state::<Sidecar>() {
                        let (url, auth) = (format!("http://127.0.0.1:{}/api/v1/scan", s.port), format!("Bearer {}", s.token));
                        std::thread::spawn(move || { let _ = ureq::post(&url).set("Authorization", &auth).set("Content-Type", "application/json").send_string("{}"); });
                    }
                }
                "quit" => { if let Some(s) = app.try_state::<Sidecar>() { stop_sidecar(&s); } app.exit(0); }
                _ => {}
            }).build(app)?;
            Ok(())
        })
        .on_window_event(|win, ev| {
            if let tauri::WindowEvent::CloseRequested { .. } = ev {
                if win.label() == "main" {
                    if let Some(s) = win.app_handle().try_state::<Sidecar>() { stop_sidecar(&s); }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running YourTradingHelp");
}
