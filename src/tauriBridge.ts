/**
 * Tauri 2 window/fullscreen bridge with clean browser fallback when running under `vite dev`.
 */

import { invoke } from "@tauri-apps/api/core";

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function toggleFullscreenWindow(): Promise<boolean> {
  if (isTauriRuntime()) {
    return await invoke<boolean>("toggle_fullscreen");
  }
  if (!document.fullscreenElement) {
    await document.documentElement.requestFullscreen?.().catch(() => {});
    return true;
  } else {
    await document.exitFullscreen?.().catch(() => {});
    return false;
  }
}

export async function setFullscreenWindow(fullscreen: boolean): Promise<boolean> {
  if (isTauriRuntime()) {
    return await invoke<boolean>("set_fullscreen_mode", { fullscreen });
  }
  if (fullscreen && !document.fullscreenElement) {
    await document.documentElement.requestFullscreen?.().catch(() => {});
  } else if (!fullscreen && document.fullscreenElement) {
    await document.exitFullscreen?.().catch(() => {});
  }
  return fullscreen;
}

export async function getFullscreenWindow(): Promise<boolean> {
  if (isTauriRuntime()) {
    return await invoke<boolean>("get_fullscreen_mode");
  }
  return Boolean(document.fullscreenElement);
}

export async function quitApplication(): Promise<void> {
  if (isTauriRuntime()) {
    await invoke<void>("quit_app");
  } else {
    window.close();
  }
}
