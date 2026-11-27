#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{AppHandle, WebviewWindow};

#[tauri::command]
fn toggle_fullscreen(window: WebviewWindow) -> Result<bool, String> {
    let currently_fs = window.is_fullscreen().map_err(|e| e.to_string())?;
    let next = !currently_fs;
    window.set_fullscreen(next).map_err(|e| e.to_string())?;
    if !next {
        let _ = window.set_decorations(true);
        let _ = window.center();
    }
    Ok(next)
}

#[tauri::command]
fn set_fullscreen_mode(window: WebviewWindow, fullscreen: bool) -> Result<bool, String> {
    window.set_fullscreen(fullscreen).map_err(|e| e.to_string())?;
    if !fullscreen {
        let _ = window.set_decorations(true);
        let _ = window.center();
    }
    Ok(fullscreen)
}

#[tauri::command]
fn get_fullscreen_mode(window: WebviewWindow) -> Result<bool, String> {
    window.is_fullscreen().map_err(|e| e.to_string())
}

#[tauri::command]
fn quit_app(app: AppHandle) {
    app.exit(0);
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            toggle_fullscreen,
            set_fullscreen_mode,
            get_fullscreen_mode,
            quit_app
        ])
        .run(tauri::generate_context!())
        .expect("error while running Koopman-CLF-CBF Quadrotor Racing");
}
