"""The FEMM processes this program started (its child processes): found and ended when a run hangs or the window
closes while FEMM does not answer – no other program's FEMM is touched. And the FEMM work files of TorqueForge
processes that have ended (the temp folder does not grow without end)."""

from __future__ import annotations

import os
import re
import sys

FEMM_EXES = ("femm_headlessw.exe", "femm_headless.exe", "femm_gui.exe", "femm.exe")


def own_femm_processes() -> list[int]:
    """Process ids of the FEMM processes whose parent is this process (Windows; elsewhere none are found)."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    out, me = [], os.getpid()
    try:
        e = Entry()
        e.dwSize = ctypes.sizeof(Entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.th32ParentProcessID == me and e.szExeFile.lower() in FEMM_EXES:
                out.append(int(e.th32ProcessID))
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return out


def end_processes(pids: list[int]) -> int:
    """End the processes ``pids`` (of :func:`own_femm_processes`); the number ended."""
    if sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    ended = 0
    for pid in pids:
        handle = k32.OpenProcess(0x0001, False, int(pid))  # PROCESS_TERMINATE
        if handle:
            try:
                ended += bool(k32.TerminateProcess(handle, 1))
            finally:
                k32.CloseHandle(handle)
    return ended


# FEMM model and solution files of a TorqueForge process in the work folder (runner.main_fem_path, its helper
# instances, the mechanics model): the process id is the first number
_WORK_FILE = re.compile(r"^torqueforge_(?:model|mech)_(\d+)(?:_[^.]*)?\.(?:fem|ans)$")


def pid_alive(pid: int) -> bool:
    """Whether a process ``pid`` runs (Windows; elsewhere by signal 0)."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: it runs (another user's process)
    try:
        code = wintypes.DWORD()
        return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def clean_work_files(workdir: str, only_pid: int | None = None) -> int:
    """Delete the FEMM model and solution files in ``workdir`` of TorqueForge processes that have ended (at the
    start: left by a crash or a stopped run), or those of ``only_pid`` (this process, when its window closes). Files
    of running processes (another TorqueForge window, a script) are kept. The number deleted."""
    try:
        names = os.listdir(workdir)
    except OSError:
        return 0
    deleted, alive = 0, {}
    for name in names:
        m = _WORK_FILE.match(name)
        if m is None:
            continue
        pid = int(m.group(1))
        if only_pid is not None:
            if pid != only_pid:
                continue
        elif pid == os.getpid() or alive.setdefault(pid, pid_alive(pid)):
            continue
        try:
            os.remove(os.path.join(workdir, name))
            deleted += 1
        except OSError:  # (in use, e.g. by a FEMM window still open)
            pass
    return deleted
