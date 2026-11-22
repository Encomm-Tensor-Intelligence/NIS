// Native folder selection: uses the Tauri dialog plugin when running inside the
// desktop shell; falls back to typed entry in browser dev mode. The picker
// callback receives an absolute path either way.
declare global {
  interface Window {
    __TAURI__?: any;
    __TAURI_INTERNALS__?: any;
  }
}

export function isNativeShell(): boolean {
  return typeof window !== "undefined" && !!window.__TAURI__;
}

export async function pickFolder(title?: string): Promise<string | null> {
  const t = window.__TAURI__;
  if (t?.dialog?.open) {
    const picked = await t.dialog.open({
      directory: true,
      multiple: false,
      title: title || "Select folder",
    });
    if (Array.isArray(picked)) return picked[0] ?? null;
    return (picked as string) ?? null;
  }
  return null; // browser mode: caller falls back to typed entry
}
