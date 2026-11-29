"""A real Windows "select a folder" window, opened by the control plane.

The interface cannot read an absolute path from a browser's own folder picker, so when NIS is
used in a browser there would be no way to choose a folder except by typing its path. The
control plane runs on the same computer, so it can open the ordinary Windows dialog instead
and hand back the absolute path that was chosen.

Standard library only (ctypes + the shell's IFileOpenDialog). Nothing is read or written:
the function only returns what the user picks.
"""
from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes

log = logging.getLogger("nis.picker")

_CLSID_FILE_OPEN_DIALOG = "{DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}"
_IID_FILE_OPEN_DIALOG = "{D57C7288-D4AD-4768-BE02-9D969532D960}"

FOS_PICKFOLDERS = 0x00000020
FOS_FORCEFILESYSTEM = 0x00000040
FOS_PATHMUSTEXIST = 0x00000800
FOS_NOCHANGEDIR = 0x00000008
SIGDN_FILESYSPATH = 0x80058000
CLSCTX_INPROC_SERVER = 0x1
COINIT_APARTMENTTHREADED = 0x2
COINIT_DISABLE_OLE1DDE = 0x4
S_OK = 0

# Method numbers in the IFileOpenDialog vtable (IUnknown, IModalWindow, IFileDialog first).
_SHOW, _SET_OPTIONS, _GET_OPTIONS = 3, 9, 10
_SET_TITLE, _SET_OK_LABEL, _GET_RESULT = 17, 18, 20
_RELEASE, _ITEM_GET_DISPLAY_NAME = 2, 5

# One dialog at a time: a second request would otherwise stack another window on top.
_lock = threading.Lock()


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def from_str(cls, text: str) -> "_GUID":
        # The first three fields of a GUID string are numbers written big-endian.
        raw = bytes.fromhex(text.strip("{}").replace("-", ""))
        return cls(int.from_bytes(raw[0:4], "big"), int.from_bytes(raw[4:6], "big"),
                   int.from_bytes(raw[6:8], "big"), (ctypes.c_ubyte * 8).from_buffer_copy(raw[8:16]))


def _call(obj: int, slot: int, *argtypes):
    """Call method number `slot` of a COM interface through its vtable; returns its HRESULT."""
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[slot])


def _release(obj: int) -> None:
    _call(obj, _RELEASE)(obj)


def pick_folder(title: str = "Select a folder") -> str | None:
    """Open the Windows folder dialog. Returns the absolute path chosen, or None if canceled.

    Call it off the event loop: it blocks until the window is closed.
    """
    if not _lock.acquire(blocking=False):
        raise RuntimeError("a folder window is already open")
    ole32 = ctypes.oledll.ole32
    dialog = ctypes.c_void_p()
    item = ctypes.c_void_p()
    name = ctypes.c_wchar_p()
    initialized = False
    try:
        # COM must be initialised on the thread that shows the window.
        try:
            ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)
            initialized = True
        except OSError:
            pass                                    # already initialised on this thread
        ole32.CoCreateInstance(ctypes.byref(_GUID.from_str(_CLSID_FILE_OPEN_DIALOG)), None,
                               CLSCTX_INPROC_SERVER, ctypes.byref(_GUID.from_str(_IID_FILE_OPEN_DIALOG)),
                               ctypes.byref(dialog))
        options = wintypes.DWORD()
        _call(dialog, _GET_OPTIONS, ctypes.POINTER(wintypes.DWORD))(dialog, ctypes.byref(options))
        _call(dialog, _SET_OPTIONS, wintypes.DWORD)(
            dialog, options.value | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR)
        _call(dialog, _SET_TITLE, wintypes.LPCWSTR)(dialog, title)
        _call(dialog, _SET_OK_LABEL, wintypes.LPCWSTR)(dialog, "Select this folder")
        shown = _call(dialog, _SHOW, wintypes.HWND)(dialog, None)
        if shown != S_OK:
            return None                             # canceled or closed
        if _call(dialog, _GET_RESULT, ctypes.POINTER(ctypes.c_void_p))(dialog, ctypes.byref(item)) != S_OK:
            return None
        if _call(item, _ITEM_GET_DISPLAY_NAME, wintypes.UINT, ctypes.POINTER(ctypes.c_wchar_p))(
                item, SIGDN_FILESYSPATH, ctypes.byref(name)) != S_OK:
            return None
        return name.value or None
    finally:
        # The lock goes first, then the releases: a failure in one release must not leave the
        # window "open" forever or hide the path that was chosen.
        _lock.release()
        try:
            if name and name.value:
                ctypes.windll.ole32.CoTaskMemFree(ctypes.cast(name, ctypes.c_void_p))
            if item:
                _release(item)
            if dialog:
                _release(dialog)
        except (ctypes.ArgumentError, OSError) as e:
            log.warning("folder window cleanup: %s", e)
        if initialized:
            try:
                ole32.CoUninitialize()
            except OSError:
                pass
