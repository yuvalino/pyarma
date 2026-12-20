"""Thin ctypes layer over the Windows calls the viewer links need.  Windows only.

Nothing here knows about the viewer: it is process spawning inside a job object, window lookup
by process id, a hidden message window on its own thread, handle duplication, shared memory
and global atoms.
"""
from __future__ import annotations

import collections
import ctypes
import subprocess
import sys
import threading
import time
from ctypes import wintypes as wt

if sys.platform != "win32":  # pragma: no cover - the package is Windows only
    raise ImportError("pyarma.buldozer._win32 needs Windows")

__all__ = ["Process", "spawn", "windows_of_pid", "MessageWindow", "Mapping", "Win32Error",
           "duplicate_into", "create_event", "create_mutex", "close_handle", "wait_handle",
           "global_atom", "post_message", "send_message_timeout", "WM_APP", "WM_CLOSE"]

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32 = ctypes.WinDLL("user32", use_last_error=True)

WM_APP = 0x8000
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_NULL = 0x0000

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
HANDLE = wt.HANDLE
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM)
ENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, LPARAM)

INFINITE = 0xFFFFFFFF
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 0x102
STILL_ACTIVE = 259
CREATE_SUSPENDED = 0x4
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
DUPLICATE_SAME_ACCESS = 0x2
PAGE_READWRITE = 0x04
FILE_MAP_ALL_ACCESS = 0xF001F
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
HWND_MESSAGE = wt.HWND(-3)
INVALID_HANDLE_VALUE = HANDLE(-1)


class Win32Error(OSError):
    pass


def _err(what: str) -> Win32Error:
    code = ctypes.get_last_error()
    return Win32Error(code, f"{what}: {ctypes.FormatError(code).strip()} (error {code})")


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
                ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD),
                ("dwFlags", wt.DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", HANDLE), ("hStdOutput", HANDLE),
                ("hStdError", HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rt", "wt", "ot")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", HANDLE),
                ("hCursor", HANDLE), ("hbrBackground", HANDLE), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR)]


def _sig(dll, name, restype, *argtypes):
    f = getattr(dll, name)
    f.restype = restype
    f.argtypes = argtypes
    return f


CreateProcessW = _sig(kernel32, "CreateProcessW", wt.BOOL, wt.LPCWSTR, wt.LPWSTR, ctypes.c_void_p,
                      ctypes.c_void_p, wt.BOOL, wt.DWORD, ctypes.c_void_p, wt.LPCWSTR,
                      ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION))
CreateJobObjectW = _sig(kernel32, "CreateJobObjectW", HANDLE, ctypes.c_void_p, wt.LPCWSTR)
SetInformationJobObject = _sig(kernel32, "SetInformationJobObject", wt.BOOL, HANDLE, ctypes.c_int,
                               ctypes.c_void_p, wt.DWORD)
AssignProcessToJobObject = _sig(kernel32, "AssignProcessToJobObject", wt.BOOL, HANDLE, HANDLE)
ResumeThread = _sig(kernel32, "ResumeThread", wt.DWORD, HANDLE)
TerminateProcess = _sig(kernel32, "TerminateProcess", wt.BOOL, HANDLE, wt.UINT)
GetExitCodeProcess = _sig(kernel32, "GetExitCodeProcess", wt.BOOL, HANDLE, ctypes.POINTER(wt.DWORD))
WaitForSingleObject = _sig(kernel32, "WaitForSingleObject", wt.DWORD, HANDLE, wt.DWORD)
CloseHandle = _sig(kernel32, "CloseHandle", wt.BOOL, HANDLE)
GetCurrentProcess = _sig(kernel32, "GetCurrentProcess", HANDLE)
DuplicateHandle = _sig(kernel32, "DuplicateHandle", wt.BOOL, HANDLE, HANDLE, HANDLE, ctypes.POINTER(HANDLE),
                       wt.DWORD, wt.BOOL, wt.DWORD)
CreateFileMappingW = _sig(kernel32, "CreateFileMappingW", HANDLE, HANDLE, ctypes.c_void_p, wt.DWORD, wt.DWORD,
                          wt.DWORD, wt.LPCWSTR)
MapViewOfFile = _sig(kernel32, "MapViewOfFile", ctypes.c_void_p, HANDLE, wt.DWORD, wt.DWORD, wt.DWORD,
                     ctypes.c_size_t)
UnmapViewOfFile = _sig(kernel32, "UnmapViewOfFile", wt.BOOL, ctypes.c_void_p)
CreateEventW = _sig(kernel32, "CreateEventW", HANDLE, ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR)
CreateMutexW = _sig(kernel32, "CreateMutexW", HANDLE, ctypes.c_void_p, wt.BOOL, wt.LPCWSTR)
GlobalAddAtomW = _sig(kernel32, "GlobalAddAtomW", wt.ATOM, wt.LPCWSTR)
GlobalAddAtomA = _sig(kernel32, "GlobalAddAtomA", wt.ATOM, ctypes.c_char_p)
GlobalDeleteAtom = _sig(kernel32, "GlobalDeleteAtom", wt.ATOM, wt.ATOM)
GetModuleHandleW = _sig(kernel32, "GetModuleHandleW", wt.HMODULE, wt.LPCWSTR)
PeekNamedPipe = _sig(kernel32, "PeekNamedPipe", wt.BOOL, HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p,
                     ctypes.POINTER(wt.DWORD), ctypes.c_void_p)
ReadFile = _sig(kernel32, "ReadFile", wt.BOOL, HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                ctypes.c_void_p)
WriteFile = _sig(kernel32, "WriteFile", wt.BOOL, HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                 ctypes.c_void_p)
GetCurrentThreadId = _sig(kernel32, "GetCurrentThreadId", wt.DWORD)

RegisterClassW = _sig(user32, "RegisterClassW", wt.ATOM, ctypes.POINTER(WNDCLASSW))
UnregisterClassW = _sig(user32, "UnregisterClassW", wt.BOOL, wt.LPCWSTR, wt.HINSTANCE)
CreateWindowExW = _sig(user32, "CreateWindowExW", wt.HWND, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, HANDLE, wt.HINSTANCE,
                       ctypes.c_void_p)
DestroyWindow = _sig(user32, "DestroyWindow", wt.BOOL, wt.HWND)
DefWindowProcW = _sig(user32, "DefWindowProcW", LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM)
GetMessageW = _sig(user32, "GetMessageW", wt.BOOL, ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT)
TranslateMessage = _sig(user32, "TranslateMessage", wt.BOOL, ctypes.POINTER(wt.MSG))
DispatchMessageW = _sig(user32, "DispatchMessageW", LRESULT, ctypes.POINTER(wt.MSG))
PostQuitMessage = _sig(user32, "PostQuitMessage", None, ctypes.c_int)
PostMessageW = _sig(user32, "PostMessageW", wt.BOOL, wt.HWND, wt.UINT, WPARAM, LPARAM)
PostThreadMessageW = _sig(user32, "PostThreadMessageW", wt.BOOL, wt.DWORD, wt.UINT, WPARAM, LPARAM)
SendMessageTimeoutW = _sig(user32, "SendMessageTimeoutW", LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM, wt.UINT,
                           wt.UINT, ctypes.POINTER(ctypes.c_size_t))
EnumWindows = _sig(user32, "EnumWindows", wt.BOOL, ENUMPROC, LPARAM)
GetWindowThreadProcessId = _sig(user32, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, ctypes.POINTER(wt.DWORD))
IsWindowVisible = _sig(user32, "IsWindowVisible", wt.BOOL, wt.HWND)
IsWindow = _sig(user32, "IsWindow", wt.BOOL, wt.HWND)
GetWindow = _sig(user32, "GetWindow", wt.HWND, wt.HWND, wt.UINT)
GetWindowTextW = _sig(user32, "GetWindowTextW", ctypes.c_int, wt.HWND, wt.LPWSTR, ctypes.c_int)
GetClassNameW = _sig(user32, "GetClassNameW", ctypes.c_int, wt.HWND, wt.LPWSTR, ctypes.c_int)
GetClientRect = _sig(user32, "GetClientRect", wt.BOOL, wt.HWND, ctypes.POINTER(wt.RECT))
GetWindowRect = _sig(user32, "GetWindowRect", wt.BOOL, wt.HWND, ctypes.POINTER(wt.RECT))
GetForegroundWindow = _sig(user32, "GetForegroundWindow", wt.HWND)
WaitForInputIdle = _sig(user32, "WaitForInputIdle", wt.DWORD, HANDLE, wt.DWORD)


def close_handle(h) -> None:
    if h:
        CloseHandle(h)


def wait_handle(h, timeout: float) -> bool:
    """True when the handle became signalled within ``timeout`` seconds."""
    return WaitForSingleObject(h, max(0, int(timeout * 1000))) == WAIT_OBJECT_0


# ------------------------------------------------------------------------------------------
# processes
# ------------------------------------------------------------------------------------------

class Process:
    """A child process owned through a job object: closing the job (or the death of this
    Python process, which closes it implicitly) kills the child."""

    def __init__(self, handle, pid: int, job, shim=None):
        self.handle, self.pid, self.job = handle, pid, job
        self.shim = shim                    # what ``before_resume`` returned (a vwin session)

    def is_alive(self) -> bool:
        if not self.handle:
            return False
        code = wt.DWORD()
        return bool(GetExitCodeProcess(self.handle, ctypes.byref(code))) and code.value == STILL_ACTIVE

    def exit_code(self) -> int | None:
        code = wt.DWORD()
        if not self.handle or not GetExitCodeProcess(self.handle, ctypes.byref(code)) or code.value == STILL_ACTIVE:
            return None
        return code.value

    def wait(self, timeout: float) -> bool:
        return not self.handle or wait_handle(self.handle, timeout)

    def wait_input_idle(self, timeout: float) -> bool:
        return WaitForInputIdle(self.handle, int(timeout * 1000)) == 0

    def kill(self) -> None:
        if self.handle and self.is_alive():
            TerminateProcess(self.handle, 1)
            wait_handle(self.handle, 5.0)

    def close(self) -> None:
        """Kill if still running and release the handles."""
        self.kill()
        if self.shim is not None:
            self.shim.close()               # keeps its last counters readable
        close_handle(self.job)
        close_handle(self.handle)
        self.job = self.handle = None

    def duplicate_into(self, handle) -> int:
        """Duplicate one of our handles into the child; returns the value valid over there."""
        return duplicate_into(self.handle, handle)


def spawn(exe, args, cwd=None, *, show: int | None = None, desktop: str | None = None,
          before_resume=None) -> Process:
    """Start ``exe`` with ``args`` suspended, put it in a kill-on-close job, then let it run.

    ``show`` is an ``SW_*`` value for the process's first window (``SW_SHOWNOACTIVATE`` = 4
    opens it without taking the keyboard focus); ``desktop`` a ``winsta\\desktop`` name.
    """
    cmd = ctypes.create_unicode_buffer(subprocess.list2cmdline([str(exe), *map(str, args)]))
    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(si)
    if show is not None:
        si.dwFlags |= 0x1                      # STARTF_USESHOWWINDOW
        si.wShowWindow = show
    if desktop:
        si.lpDesktop = desktop
    pi = PROCESS_INFORMATION()
    flags = CREATE_SUSPENDED
    if not CreateProcessW(str(exe), cmd, None, None, False, flags, None, str(cwd) if cwd else None,
                          ctypes.byref(si), ctypes.byref(pi)):
        raise _err(f"cannot start {exe}")
    job = CreateJobObjectW(None, None)
    try:
        if not job:
            raise _err("CreateJobObject")
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                       ctypes.sizeof(info)):
            raise _err("SetInformationJobObject")
        if not AssignProcessToJobObject(job, pi.hProcess):
            raise _err("AssignProcessToJobObject")
        # runs while the process is still suspended; if it raises, the process never runs
        shim = before_resume(pi.hProcess) if before_resume else None
    except Exception:
        TerminateProcess(pi.hProcess, 1)
        close_handle(pi.hThread)
        close_handle(pi.hProcess)
        close_handle(job)
        raise
    ResumeThread(pi.hThread)
    close_handle(pi.hThread)
    return Process(pi.hProcess, pi.dwProcessId, job, shim)


def duplicate_into(process_handle, handle) -> int:
    out = HANDLE()
    if not DuplicateHandle(GetCurrentProcess(), handle, process_handle, ctypes.byref(out), 0, False,
                           DUPLICATE_SAME_ACCESS):
        raise _err("DuplicateHandle")
    return out.value or 0


# ------------------------------------------------------------------------------------------
# windows
# ------------------------------------------------------------------------------------------

def window_text(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(512)
    GetWindowTextW(hwnd, buf, 512)
    return buf.value


def window_class(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    GetClassNameW(hwnd, buf, 256)
    return buf.value


def client_size(hwnd) -> tuple[int, int]:
    r = wt.RECT()
    GetClientRect(hwnd, ctypes.byref(r))
    return r.right - r.left, r.bottom - r.top


def windows_of_pid(pid: int, visible_only: bool = True) -> list[int]:
    """Top-level windows owned by a process, largest client area first."""
    found: list[int] = []

    @ENUMPROC
    def cb(hwnd, _):
        p = wt.DWORD()
        GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and (not visible_only or IsWindowVisible(hwnd)):
            found.append(hwnd)
        return True

    EnumWindows(cb, 0)
    found.sort(key=lambda h: -(client_size(h)[0] * client_size(h)[1]))
    return found


SetWindowPos = _sig(user32, "SetWindowPos", wt.BOOL, wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, wt.UINT)
SetForegroundWindow = _sig(user32, "SetForegroundWindow", wt.BOOL, wt.HWND)
AttachThreadInput = _sig(user32, "AttachThreadInput", wt.BOOL, wt.DWORD, wt.DWORD, wt.BOOL)

SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE = 0x1, 0x2, 0x4, 0x10
OFFSCREEN = (-32000, -32000)


def window_pid(hwnd) -> int:
    p = wt.DWORD()
    GetWindowThreadProcessId(hwnd, ctypes.byref(p))
    return p.value


def move_window(hwnd, x: int, y: int) -> None:
    """Move a window without activating it or changing its size or Z order."""
    SetWindowPos(hwnd, None, int(x), int(y), 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)


GetWindowLongPtrW = _sig(user32, "GetWindowLongPtrW", ctypes.c_ssize_t, wt.HWND, ctypes.c_int)
SetWindowLongPtrW = _sig(user32, "SetWindowLongPtrW", ctypes.c_ssize_t, wt.HWND, ctypes.c_int, ctypes.c_ssize_t)
SetLayeredWindowAttributes = _sig(user32, "SetLayeredWindowAttributes", wt.BOOL, wt.HWND, wt.DWORD, ctypes.c_ubyte,
                                  wt.DWORD)
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x20, 0x80, 0x80000, 0x08000000


def hide_window(hwnd) -> None:
    """Take a window out of the user's way while it keeps rendering.

    Off-screen alone is not enough: the viewer stops presenting a window that is entirely
    off-screen and not active (observed: captures turn single-coloured and the model link
    stalls).  A *layered* window keeps its surface, so the window is made layered, fully
    transparent, click-through, non-activating and absent from the task bar, and then moved
    off-screen, where it stays.  It is still an ordinary visible window as far as capture is
    concerned.
    """
    ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    want = ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
    if want != ex:
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, want)
    SetLayeredWindowAttributes(hwnd, 0, 0, 0x2)       # LWA_ALPHA, alpha 0
    move_window(hwnd, *OFFSCREEN)


GetCursorPos = _sig(user32, "GetCursorPos", wt.BOOL, ctypes.POINTER(wt.POINT))
GetClipCursor = _sig(user32, "GetClipCursor", wt.BOOL, ctypes.POINTER(wt.RECT))


def cursor_state() -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """((x, y) of the pointer, (left, top, right, bottom) of the rectangle it is confined to).

    Read only: this package never sets the pointer's position or its clip rectangle and never
    injects mouse or keyboard input.
    """
    p, r = wt.POINT(), wt.RECT()
    GetCursorPos(ctypes.byref(p))
    GetClipCursor(ctypes.byref(r))
    return (p.x, p.y), (r.left, r.top, r.right, r.bottom)


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("flags", wt.DWORD), ("hwndActive", wt.HWND), ("hwndFocus", wt.HWND),
                ("hwndCapture", wt.HWND), ("hwndMenuOwner", wt.HWND), ("hwndMoveSize", wt.HWND),
                ("hwndCaret", wt.HWND), ("rcCaret", wt.RECT)]


GetGUIThreadInfo = _sig(user32, "GetGUIThreadInfo", wt.BOOL, wt.DWORD, ctypes.POINTER(GUITHREADINFO))
user32.SetFocus.argtypes = [wt.HWND]
user32.SetFocus.restype = wt.HWND
user32.SetActiveWindow.argtypes = [wt.HWND]
user32.SetActiveWindow.restype = wt.HWND


class FocusGuard:
    """Keeps a background viewer from taking the keyboard focus, and from believing it has it.

    Observed behaviour of the viewer this is built around (docs/formats/buldozer.md):

    * it activates its windows itself, whatever show state it is started with, and now and then
      again later (after a load, after a model swap);
    * it has an "active" state that follows the keyboard focus of its own thread, independent
      of whether Windows really made it the foreground window;
    * **while active it keeps moving the mouse pointer to the middle of its window** (for a
      window parked off-screen that is a corner of the desktop);
    * while inactive it leaves the pointer alone, keeps drawing and keeps answering both links.

    The guard only ever *removes* things from the viewer: it hides its windows
    (:func:`hide_window`), hands the foreground back to the window the user had in front, and
    clears the viewer thread's focus whenever it has one, so that the viewer stays inactive
    ("asleep").  With ``allow_focus`` a link may ask for the viewer to be awake for a while
    (:meth:`wake`); the viewer will then move the pointer, and nothing here undoes that.

    The guard never writes the pointer's position or clip rectangle, never injects input, and
    never makes a window of the viewer the foreground window.
    """

    def __init__(self, pid: int, allow_focus: bool = False):
        self.pid = pid
        self.allow_focus = allow_focus
        #: (seconds after start, seconds until handed back) for every time the viewer took the foreground
        self.focus_grabs: list[tuple] = []
        #: times the pointer was seen to jump onto a desktop corner (the viewer's doing; not undone)
        self.pointer_jumps = 0
        self.pointer_clipped = 0
        self.restore_failures = 0
        self.stalls = 0
        self.refocus = 0
        self.awake_seconds = 0.0
        self.hwnd = 0                                   # the viewer's main window
        self._wake_until = 0.0
        self._awake = False
        self._recheck = 0.0
        self._previous = GetForegroundWindow()
        if self._previous and window_pid(self._previous) == pid:
            self._previous = None
        self._pointer, self._clip = cursor_state()
        self._parked: set[int] = set()
        self._next_park = 0.0
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name=f"pyarma-buldozer-focus-{pid}", daemon=True)
        self._thread.start()

    # -- awake / asleep -------------------------------------------------------------------
    def wake(self, seconds: float, exact: bool = False) -> None:
        """With ``allow_focus``: let the viewer be active until at least (``exact``: exactly)
        ``seconds`` from now.  Without it this does nothing."""
        if not self.allow_focus:
            return
        until = time.monotonic() + seconds
        if exact or until > self._wake_until:
            self._wake_until = until

    def sleep(self) -> None:
        """Make the viewer inactive as soon as possible."""
        self._wake_until = 0.0

    @property
    def awake(self) -> bool:
        return self._awake

    def _focused(self) -> bool:
        """True when the viewer's thread holds keyboard focus (its "active" state)."""
        tid = GetWindowThreadProcessId(self.hwnd, None)
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(info)
        return bool(tid and GetGUIThreadInfo(tid, ctypes.byref(info)) and info.hwndFocus)

    def _attached(self, hwnd, fn, timeout: float = 1.5) -> bool:
        """Run ``fn`` on a helper thread whose input queue is attached to the window's thread.

        Calls made that way are delivered synchronously to the viewer's thread and can wait
        for ever while the viewer is busy (and an attached queue can deadlock both sides), so
        the helper is given ``timeout`` seconds; after that its queue is detached from here,
        which releases both threads.  Returns False when that had to be done.
        """
        their = GetWindowThreadProcessId(hwnd, None)
        if not their:
            return False
        state = {"tid": 0, "done": False}
        started = threading.Event()

        def run():
            state["tid"] = GetCurrentThreadId()
            started.set()
            if AttachThreadInput(state["tid"], their, True):
                try:
                    fn()
                    state["done"] = True
                finally:
                    AttachThreadInput(state["tid"], their, False)

        t = threading.Thread(target=run, name="pyarma-buldozer-attach", daemon=True)
        t.start()
        started.wait(1.0)
        t.join(timeout)
        if t.is_alive():
            AttachThreadInput(state["tid"], their, False)
            self.stalls += 1
            return False
        return state["done"]

    def _apply(self) -> None:
        """Bring the viewer's real state (the keyboard focus of its thread) in line with what is
        wanted.  Checked continuously, because the viewer changes it behind our back."""
        now = time.monotonic()
        want = self.allow_focus and now < self._wake_until
        hwnd = self.hwnd
        if not hwnd:
            return
        self._awake = want
        if now < self._recheck:
            return
        focused = self._focused()
        if want and not focused:
            self._attached(hwnd, lambda: (user32.SetActiveWindow(wt.HWND(hwnd)), user32.SetFocus(wt.HWND(hwnd))))
            self._recheck = time.monotonic() + 0.1
        elif not want and focused:
            self._attached(hwnd, lambda: (user32.SetFocus(None), user32.SetActiveWindow(None)))
            self.refocus += 1
            self._recheck = time.monotonic() + 0.02

    # -- watching -------------------------------------------------------------------------
    def _park(self) -> None:
        now = time.monotonic()
        if now < self._next_park:
            return
        self._next_park = now + (0.005 if now - self._t0 < 10.0 else 0.25)
        for h in windows_of_pid(self.pid):
            if h not in self._parked:
                hide_window(h)
                self._parked.add(h)
                w, hgt = client_size(h)
                if not self.hwnd and w >= 320 and hgt >= 200 and window_class(h) != "#32770":
                    self.hwnd = h                    # the viewer's main window

    def _give_back(self, fg) -> bool:
        """Return the foreground to the window the user had in front."""
        prev = self._previous
        if not prev or not IsWindow(prev):
            return False
        if SetForegroundWindow(prev) and GetForegroundWindow() == prev:
            return True
        return bool(fg and self._attached(fg, lambda: SetForegroundWindow(prev)) and GetForegroundWindow() == prev)

    @staticmethod
    def _corners() -> set:
        gsm = user32.GetSystemMetrics
        x, y, w, h = gsm(76), gsm(77), gsm(78), gsm(79)       # virtual screen
        return {(x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)}

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if self._awake:
                self.awake_seconds += now - last
            last = now
            fg = GetForegroundWindow()
            pointer, clip = cursor_state()
            # statistics only: what the viewer did to the pointer (never corrected from here)
            if clip != self._clip:
                self.pointer_clipped += 1
                self._clip = clip
            if (pointer != self._pointer and pointer in self._corners()
                    and abs(pointer[0] - self._pointer[0]) + abs(pointer[1] - self._pointer[1]) > 24):
                self.pointer_jumps += 1
            self._pointer = pointer
            self._park()
            self._apply()
            if fg and window_pid(fg) == self.pid:
                if self._give_back(fg):
                    self.focus_grabs.append((round(now - self._t0, 3), round(time.monotonic() - now, 3)))
                else:
                    self.restore_failures += 1
            elif fg:
                self._previous = fg
            self._stop.wait(0.003 if now - self._t0 < 10.0 or self._awake else 0.01)

    def stop(self) -> None:
        self._stop.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(2.0)

    def report(self) -> dict:
        return {"focus_grabs": list(self.focus_grabs), "restore_failures": self.restore_failures,
                "pointer_jumps_seen": self.pointer_jumps, "pointer_clip_changes_seen": self.pointer_clipped,
                "refocus_cleared": self.refocus, "stalls": self.stalls, "awake_seconds": round(self.awake_seconds, 2)}


def post_message(hwnd, msg: int, wparam: int = 0, lparam: int = 0) -> None:
    if not PostMessageW(hwnd, msg, wparam & 0xFFFFFFFFFFFFFFFF, lparam):
        raise _err("PostMessage")


def send_message_timeout(hwnd, msg: int, wparam: int = 0, lparam: int = 0, timeout: float = 5.0) -> int | None:
    """Synchronous send that cannot hang forever; None when the window did not answer."""
    res = ctypes.c_size_t()
    ok = SendMessageTimeoutW(hwnd, msg, wparam & 0xFFFFFFFFFFFFFFFF, lparam, 0x0002, int(timeout * 1000),
                             ctypes.byref(res))
    return res.value if ok else None


class MessageWindow:
    """A hidden window with its own thread and message loop.

    ``on(msg, fn)`` installs ``fn(wparam, lparam) -> int`` as the answer to a message (used for
    synchronous sends from the viewer).  Every application message (0x8000..0xBFFF) is also
    recorded so that ``wait(msg, timeout)`` can pick up posted replies.
    """

    _counter = 0
    _counter_lock = threading.Lock()

    def __init__(self, message_only: bool = True):
        self.hwnd = 0
        self._handlers: dict[int, object] = {}
        self._seen: collections.deque = collections.deque(maxlen=4096)
        self._cond = threading.Condition()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._message_only = message_only
        with MessageWindow._counter_lock:
            MessageWindow._counter += 1
            self._class_name = f"pyarma_buldozer_{kernel32.GetCurrentProcessId()}_{MessageWindow._counter}"
        self._thread = threading.Thread(target=self._run, name=self._class_name, daemon=True)
        self._thread.start()
        self._ready.wait(10.0)
        if self._error or not self.hwnd:
            raise self._error or Win32Error("message window did not start")

    # -- thread ---------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            self._proc = WNDPROC(self._wndproc)       # keep a reference: the class points at it
            hinst = GetModuleHandleW(None)
            wc = WNDCLASSW()
            wc.lpfnWndProc = self._proc
            wc.hInstance = hinst
            wc.lpszClassName = self._class_name
            if not RegisterClassW(ctypes.byref(wc)):
                raise _err("RegisterClass")
            hwnd = CreateWindowExW(0, self._class_name, self._class_name, 0, 0, 0, 0, 0,
                                   HWND_MESSAGE if self._message_only else None, None, hinst, None)
            if not hwnd:
                raise _err("CreateWindowEx")
            self.hwnd = hwnd
        except BaseException as e:  # noqa: BLE001 - reported to the creating thread
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        msg = wt.MSG()
        while GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            TranslateMessage(ctypes.byref(msg))
            DispatchMessageW(ctypes.byref(msg))
        UnregisterClassW(self._class_name, GetModuleHandleW(None))

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_CLOSE:
            DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            self.hwnd = 0
            PostQuitMessage(0)
            return 0
        if WM_APP <= msg <= 0xBFFF:
            result = 0
            fn = self._handlers.get(msg)
            if fn is not None:
                try:
                    result = int(fn(wparam, lparam) or 0)
                except Exception:  # noqa: BLE001 - never let a callback break the window procedure
                    result = 0
            with self._cond:
                self._seen.append((msg, wparam, lparam, time.monotonic()))
                self._cond.notify_all()
            return result
        return DefWindowProcW(hwnd, msg, wparam, lparam)

    # -- API ------------------------------------------------------------------------------
    def on(self, msg: int, fn) -> None:
        if fn is None:
            self._handlers.pop(msg, None)
        else:
            self._handlers[msg] = fn

    def clear(self, msg: int | None = None) -> None:
        with self._cond:
            if msg is None:
                self._seen.clear()
            else:
                keep = [m for m in self._seen if m[0] != msg]
                self._seen.clear()
                self._seen.extend(keep)

    def wait(self, msg: int, timeout: float) -> tuple[int, int] | None:
        """(wparam, lparam) of the oldest recorded ``msg``; None when none arrives in time."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for i, m in enumerate(self._seen):
                    if m[0] == msg:
                        del self._seen[i]
                        return m[1], m[2]
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)

    def seen(self) -> list[tuple[int, int, int, float]]:
        with self._cond:
            return list(self._seen)

    def close(self) -> None:
        if self.hwnd:
            PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(2.0)


# ------------------------------------------------------------------------------------------
# shared memory, events, atoms
# ------------------------------------------------------------------------------------------

class Mapping:
    """An anonymous, page-file backed file mapping with a read/write view."""

    def __init__(self, size: int):
        self.size = size
        self.handle = CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, size >> 32, size & 0xFFFFFFFF,
                                         None)
        if not self.handle:
            raise _err("CreateFileMapping")
        self._view = MapViewOfFile(self.handle, FILE_MAP_ALL_ACCESS, 0, 0, size)
        if not self._view:
            close_handle(self.handle)
            raise _err("MapViewOfFile")

    def write(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self.size:
            raise ValueError("write outside the mapping")
        ctypes.memmove(self._view + offset, data, len(data))

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or offset + size > self.size:
            raise ValueError("read outside the mapping")
        return ctypes.string_at(self._view + offset, size)

    def close(self) -> None:
        if self._view:
            UnmapViewOfFile(self._view)
            self._view = None
        close_handle(self.handle)
        self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def create_event(manual_reset: bool = True):
    h = CreateEventW(None, manual_reset, False, None)
    if not h:
        raise _err("CreateEvent")
    return h


def create_mutex():
    h = CreateMutexW(None, False, None)
    if not h:
        raise _err("CreateMutex")
    return h


def global_atom(text: str) -> int:
    a = GlobalAddAtomW(text)
    if not a:
        raise _err("GlobalAddAtom")
    return a


# ------------------------------------------------------------------------------------------
# pipes
# ------------------------------------------------------------------------------------------

def pipe_available(handle) -> int:
    """Bytes waiting in a pipe; raises when the other end is gone."""
    n = wt.DWORD()
    if not PeekNamedPipe(handle, None, 0, None, ctypes.byref(n), None):
        raise _err("PeekNamedPipe")
    return n.value


def pipe_read(handle, size: int) -> bytes:
    buf = ctypes.create_string_buffer(size)
    n = wt.DWORD()
    if not ReadFile(handle, buf, size, ctypes.byref(n), None):
        raise _err("ReadFile")
    return buf.raw[:n.value]


def pipe_write(handle, data: bytes, timeout: float | None = None) -> None:
    """Write everything; with ``timeout``, raise ``TimeoutError`` when the reader stops reading.

    An anonymous pipe has no timed write, so the write runs on a helper thread; after a timeout
    that thread stays blocked until the pipe is closed or the reader dies - the link is then
    unusable and must be closed.
    """
    def run():
        # one WriteFile for everything: the viewer reads a record's payload with a single read,
        # and a read only returns the whole payload when one (blocking) write supplies it
        view = bytes(data)
        while view:
            n = wt.DWORD()
            if not WriteFile(handle, view, len(view), ctypes.byref(n), None):
                raise _err("WriteFile")
            view = view[n.value:]

    if timeout is None or len(data) <= 4096:
        run()                                   # small writes fit the pipe buffer unless it is full
        return
    box: list = []

    def guarded():
        try:
            run()
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            box.append(e)

    t = threading.Thread(target=guarded, name="pyarma-buldozer-pipe-write", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError("the reader stopped reading the pipe")
    if box:
        raise box[0]
