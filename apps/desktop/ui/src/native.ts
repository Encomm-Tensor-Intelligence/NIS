// Choosing a folder in a real window.
//
// Inside the desktop app that is the app's own dialog. In a browser a page cannot learn an
// absolute path from its own picker, so the NIS service — which runs on this computer — opens
// the ordinary Windows folder window instead and returns the path that was selected.
declare global {
  interface Window {
    __TAURI__?: any;
    __TAURI_INTERNALS__?: any;
  }
}

import { api, errMsg } from "./api";

export function isNativeShell(): boolean {
  return typeof window !== "undefined" && !!window.__TAURI__;
}

export type FolderChoice = { path: string | null; error?: string };

/**
 * Let the user pick a folder in a window. `path` is the absolute folder that was chosen, or
 * null when the window was canceled. `error` is set only when no window could be opened.
 */
export async function chooseFolder(title: string): Promise<FolderChoice> {
  const t = window.__TAURI__;
  if (t?.dialog?.open) {
    try {
      const picked = await t.dialog.open({ directory: true, multiple: false, title });
      return { path: Array.isArray(picked) ? (picked[0] ?? null) : ((picked as string) ?? null) };
    } catch (e) {
      return { path: null, error: errMsg(e) };
    }
  }
  try {
    const r = await api.pickFolder(title);
    return { path: r?.path ?? null };
  } catch (e) {
    return { path: null, error: errMsg(e) };
  }
}

export const folderWindowFailed = (error?: string) =>
  `The folder window could not be opened${error ? ` (${error})` : ""}. Type or paste the path instead.`;
