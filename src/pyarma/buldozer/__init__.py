"""Drive the engine's editor viewer ("Buldozer") from Python.  Windows only.

Two unrelated links exist (see docs/formats/buldozer.md):

* :class:`TerrainLink` - what a terrain editor uses: a byte stream over two anonymous pipes
  (load a world region, create/move/destroy objects, edit heights, read the user's edits back);
* :class:`ObjectLink` - what a model editor uses: window messages plus shared memory
  (show a model, set animation controllers, time of day and weather).

Both start their own viewer process and only ever talk to that process, so any number of
links can run side by side.

    from pyarma.buldozer import BuldozerConfig, ObjectLink
    with ObjectLink(BuldozerConfig.detect()) as link:
        link.show(r"dz\\structures\\residential\\houses\\house_1w01.p3d")
        image = link.screenshot()
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["BuldozerConfig", "BuldozerLink", "BuldozerError", "NotRunning", "Timeout", "Lost",
           "ProtocolMismatch", "Unsupported", "TerrainLink", "ObjectLink", "Environment", "capture"]


class BuldozerError(Exception):
    """Base class of everything this package raises."""


class NotRunning(BuldozerError):
    """The link has no viewer (not launched yet, or already closed)."""


class Timeout(BuldozerError):
    """The viewer did not answer in time."""


class Lost(BuldozerError):
    """The viewer process went away (closed by the user or crashed)."""


class ProtocolMismatch(BuldozerError):
    """The viewer said something this implementation does not understand."""


class Unsupported(BuldozerError):
    """The retail viewer does not honour this part of the link (see docs/formats/buldozer.md)."""


_EXE_ENV = "PYARMA_BULDOZER_EXE"
_WORKDIR_ENV = "PYARMA_DATA_ROOT"
_EXE_NAMES = ("DayZDiag_x64.exe",)


def _steam_libraries() -> list[Path]:
    """Steam library folders, read (never written) from the registry and libraryfolders.vdf."""
    roots: list[Path] = []
    try:
        import winreg
        for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for value in ("SteamPath", "InstallPath"):
                        try:
                            roots.append(Path(winreg.QueryValueEx(k, value)[0]))
                        except OSError:
                            pass
            except OSError:
                pass
    except ImportError:
        pass
    libs: list[Path] = []
    for r in roots:
        libs.append(r)
        vdf = r / "steamapps" / "libraryfolders.vdf"
        try:
            import re
            for m in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(encoding="utf-8", errors="replace")):
                libs.append(Path(m.group(1).replace("\\\\", "\\")))
        except OSError:
            pass
    seen, out = set(), []
    for p in libs:
        key = str(p).lower().rstrip("\\/")
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


@dataclass
class BuldozerConfig:
    """How to start a viewer.

    ``exe``      the diagnostic game executable; ``workdir`` its working directory (the work
    drive holding the unpacked game data, normally ``P:\\``); ``cfg`` an optional ``-cfg=`` file;
    ``profile`` the ``-profiles=`` folder (None: every link picks its own free
    ``<workdir>\\Buldozer_pyarma_<n>``); ``size`` the client size in pixels; ``position`` the
    window's top-left corner on the desktop (None: wherever Windows puts it).

    ``background`` (default on) keeps the viewer out of the user's way: its window is parked
    off-screen, never activated by this package, and the focus it takes when it starts is
    handed straight back to the window that had it.  Capture still works there.  With
    ``background=False`` the viewer is an ordinary visible window at ``position``.

    A background viewer is kept *inactive* ("asleep"): an active viewer keeps moving the
    user's mouse pointer to the middle of its own window, and this package never touches the
    pointer to undo that.  The price (observed, see docs/formats/buldozer.md): an inactive
    viewer may not swap the viewed model and may show a freshly loaded world as untextured
    boxes.  ``allow_focus=True`` lets the links wake the viewer where that was observed to be
    needed - while a world loads, and while a model is swapped plus ``settle`` seconds - at
    the price of **the viewer moving the mouse pointer during those moments**.
    ``link.disturbance()`` reports what the viewer was seen doing to the desktop.

    ``shim`` removes that trade-off with the optional ``vwin`` package: the viewer is started
    inside a virtual window environment in which it believes it is active and owns the pointer,
    while the real pointer and focus are out of its reach.  ``"auto"`` (default) uses vwin when
    it is installed and the executable is the diagnostic viewer; ``True`` requires it;
    ``False`` never uses it.  Only ``DayZDiag_x64.exe`` is ever shimmed - never the retail
    game, which is protected by anti-cheat software.
    """

    exe: Path
    workdir: Path
    cfg: Path | None = None
    profile: Path | None = None
    size: tuple[int, int] = (1280, 720)
    position: tuple[int, int] | None = None
    background: bool = True
    allow_focus: bool = False
    shim: bool | str = "auto"
    shim_flags: int | None = None           # vwin flag bits; None = the set observed to work
    settle: float = 2.5
    extra_args: list[str] = field(default_factory=list)

    @classmethod
    def detect(cls) -> "BuldozerConfig":
        """Find the viewer executable and the work drive.

        ``PYARMA_BULDOZER_EXE`` and ``PYARMA_DATA_ROOT`` override the search; otherwise the
        Steam libraries are searched for ``DayZ\\DayZDiag_x64.exe`` and ``P:\\`` is the work drive.
        Raises :class:`NotRunning` when no executable is found.
        """
        exe = None
        env = os.environ.get(_EXE_ENV)
        if env:
            exe = Path(env)
        else:
            for lib in _steam_libraries():
                for name in _EXE_NAMES:
                    cand = lib / "steamapps" / "common" / "DayZ" / name
                    if cand.is_file():
                        exe = cand
                        break
                if exe:
                    break
        if exe is None or not exe.is_file():
            raise NotRunning(f"viewer executable not found (set {_EXE_ENV})")
        workdir = Path(os.environ.get(_WORKDIR_ENV, "P:\\"))
        if not workdir.is_dir():
            raise NotRunning(f"work drive {workdir} not found (set {_WORKDIR_ENV})")
        return cls(exe=exe, workdir=workdir)


@runtime_checkable
class BuldozerLink(Protocol):
    """What both links have in common."""

    pid: int
    hwnd: int

    def launch(self) -> None: ...
    def close(self) -> None: ...
    def is_alive(self) -> bool: ...
    def wait_ready(self, timeout: float = 30.0) -> None: ...
    def screenshot(self, **kw) -> np.ndarray: ...
    def record(self, seconds: float, fps: float = 10, **kw): ...


class _ProfileLock:
    """Claims one ``Buldozer_pyarma_<n>`` folder for a link (released when the process dies)."""

    def __init__(self, workdir: Path, explicit: Path | None):
        import msvcrt
        self._fh = None
        candidates = [explicit] if explicit else [workdir / f"Buldozer_pyarma_{n}" for n in range(1, 65)]
        for path in candidates:
            path.mkdir(parents=True, exist_ok=True)
            fh = open(path / "pyarma.lock", "a+b")
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                fh.close()
                continue
            self._fh, self.path = fh, path
            return
        raise BuldozerError("no free viewer profile folder" if not explicit
                            else f"profile folder {explicit} is used by another link")

    def release(self) -> None:
        if self._fh:
            import msvcrt
            try:
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self._fh.close()
            self._fh = None


class _LinkBase:
    """Process, window and capture handling shared by the two links."""

    #: arguments every viewer gets (the link kind adds its own)
    BASE_ARGS = ("-buldozer", "-window", "-nopause", "-noAsserts", "-name=Buldozer")
    KIND_ARGS: tuple[str, ...] = ()

    def __init__(self, config: BuldozerConfig | None = None):
        if sys.platform != "win32":
            raise BuldozerError("the viewer links need Windows")
        self.config = config or BuldozerConfig.detect()
        self.pid = 0
        self.hwnd = 0
        self.profile: Path | None = None
        self.launch_time = 0.0
        self._proc = None
        self._msgwin = None
        self._profile_lock: _ProfileLock | None = None
        self._lock = threading.RLock()
        self._guard = None
        self.ready_time = 0.0

    # -- life cycle -----------------------------------------------------------------------
    def _extra_launch_args(self) -> list[str]:
        return []

    def command_line(self) -> list[str]:
        c = self.config
        args = [*self.BASE_ARGS, *self.KIND_ARGS, f"-profiles={self.profile}", f"-x={c.size[0]}", f"-y={c.size[1]}"]
        if c.cfg:
            args.append(f"-cfg={c.cfg}")
        return [*args, *self._extra_launch_args(), *c.extra_args]

    def launch(self) -> None:
        """Start the viewer and return as soon as the process exists (see :meth:`wait_ready`)."""
        from . import _win32
        with self._lock:
            if self._proc is not None:
                raise BuldozerError("already launched")
            self._profile_lock = _ProfileLock(self.config.workdir, self.config.profile)
            self.profile = self._profile_lock.path
            self._prune_logs()
            try:
                self._msgwin = _win32.MessageWindow()
                self._before_launch()
                self._proc = _win32.spawn(self.config.exe, self.command_line(), cwd=self.config.workdir,
                                          show=4 if self.config.background else None,
                                          before_resume=self._shim_hook())
                if self.config.background:
                    self._guard = _win32.FocusGuard(self._proc.pid, allow_focus=self.config.allow_focus)
            except Exception:
                self._teardown()
                raise
            self.pid = self._proc.pid
            self.launch_time = time.monotonic()

    def _before_launch(self) -> None:
        pass

    #: the only executable that is ever shimmed (the retail game runs anti-cheat software)
    SHIM_EXE = "DayZDiag_x64.exe"

    def _shim_hook(self):
        """The function that loads vwin into the suspended viewer, or None when not shimmed."""
        want = self.config.shim
        if want is False or want is None:
            return None
        exe_name = Path(self.config.exe).name
        allowed = exe_name.lower() == self.SHIM_EXE.lower()
        try:
            import vwin
            usable = vwin.dll_path().is_file()
        except ImportError:
            vwin, usable = None, False
        if want == "auto" and not (allowed and usable):
            return None
        if not allowed:
            raise BuldozerError(f"shim: only {self.SHIM_EXE} may be shimmed, not {exe_name}")
        if not usable:
            raise BuldozerError("shim: the vwin package (with its DLL) is not installed")

        def hook(process_handle):
            try:
                flags = self.config.shim_flags if self.config.shim_flags is not None else vwin.DEFAULT
                return vwin.attach(process_handle, allow=[self.SHIM_EXE], flags=flags)
            except vwin.VwinError as e:
                raise BuldozerError(f"shim: {e}") from e
        return hook

    @property
    def shimmed(self) -> bool:
        """True when the running viewer was started inside vwin."""
        return self._proc is not None and self._proc.shim is not None

    def _shim_report(self) -> dict:
        shim = self._proc.shim if self._proc is not None else None
        return {"shim": shim.stats()} if shim is not None else {}

    def _teardown(self) -> None:
        guard, self._guard = getattr(self, "_guard", None), None
        shim_report = {}
        if self._proc is not None:
            self._proc.close()
            shim_report = self._shim_report()
            self._proc = None
        if guard is not None:
            guard.stop()                  # after the viewer is gone: nothing can move the pointer again
            self._last_disturbance = {"background": True, **guard.report(), **shim_report}
        if self._msgwin is not None:
            self._msgwin.close()
            self._msgwin = None
        if self._profile_lock is not None:
            self._profile_lock.release()
            self._profile_lock = None
        self.hwnd = 0

    def _ask_quit(self) -> None:
        """Politely ask the viewer to exit (overridden per link)."""

    def close(self, timeout: float = 3.0) -> None:
        """Stop the viewer (asked first, killed if it does not go) and release everything."""
        with self._lock:
            if self._proc is not None and self._proc.is_alive():
                try:
                    if self._guard is not None:
                        self._guard.sleep()
                    self._ask_quit()
                    self._proc.wait(timeout)
                except Exception:  # noqa: BLE001 - closing must not fail
                    pass
            self._teardown()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def _check(self) -> None:
        if self._proc is None:
            raise NotRunning("the viewer has not been launched")
        if not self._proc.is_alive():
            raise Lost(f"the viewer process {self.pid} has exited (code {self._proc.exit_code()})")

    def _find_window(self, timeout: float) -> int:
        from . import _win32
        deadline = time.monotonic() + timeout
        while True:
            self._check()
            for h in _win32.windows_of_pid(self.pid):
                w, hgt = _win32.client_size(h)
                # the start-up splash is a small dialog; the viewer window is the big one
                if w >= 320 and hgt >= 200 and _win32.window_class(h) != "#32770":
                    return h
            if time.monotonic() >= deadline:
                raise Timeout(f"the viewer showed no window within {timeout:.0f} s")
            time.sleep(0.1)

    def wait_ready(self, timeout: float = 30.0) -> None:
        """Block until the viewer has a window, is drawing and answers its link."""
        from . import _win32, capture
        deadline = time.monotonic() + timeout
        self._check()
        if not self.hwnd:
            self.hwnd = self._find_window(timeout)
            if self._guard is not None:
                self._guard.hwnd = self.hwnd
            elif self.config.position is not None:
                _win32.move_window(self.hwnd, *self.config.position)
        self._wait_link(deadline)
        # drawing: a frame that is not a single colour
        while True:
            self._check()
            try:
                capture.grab(self.hwnd, max_size=320)
                break
            except capture.CaptureError:
                if time.monotonic() >= deadline:
                    raise Timeout(f"the viewer drew nothing within {timeout:.0f} s") from None
                time.sleep(0.25)
        self.ready_time = time.monotonic() - self.launch_time

    def _wake(self, seconds: float | None = None, exact: bool = False) -> None:
        """Background mode: let the viewer be active for a while (see :class:`BuldozerConfig`)."""
        if self._guard is not None:
            self._guard.hwnd = self.hwnd
            self._guard.wake(self.config.settle if seconds is None else seconds, exact)

    def disturbance(self) -> dict:
        """What the viewer was seen doing to the user's desktop so far (background mode): how often
        it took the foreground (and how long until that was handed back), how often the pointer
        was seen jumping to a desktop corner or its clip rectangle changing (neither is undone),
        and for how long the viewer was awake."""
        if self._guard is None:
            return getattr(self, "_last_disturbance", {"background": False})
        return {"background": True, **self._guard.report(), **self._shim_report()}

    def _wait_link(self, deadline: float) -> None:
        pass

    # -- capture --------------------------------------------------------------------------
    def screenshot(self, *, stable: bool = False, timeout: float = 10.0, **kw) -> np.ndarray:
        """The viewer's picture as ``H x W x 3`` uint8.  ``stable=True`` waits for it to settle."""
        from . import capture
        self._check()
        if not self.hwnd:
            raise NotRunning("the viewer has no window yet (call wait_ready)")
        try:
            if stable:
                return capture.wait_stable(self.hwnd, timeout, **kw)
            return capture.grab(self.hwnd, **kw)
        except capture.CaptureError as e:
            self._check()
            raise BuldozerError(f"capture failed: {e}") from None

    def record(self, seconds: float, fps: float = 10, **kw):
        """Record the window for ``seconds``; returns a :class:`capture.Recording`."""
        from . import capture
        self._check()
        rec = capture.Recorder(self.hwnd, fps=fps, **kw).start()
        time.sleep(seconds)
        return rec.stop()

    def recorder(self, fps: float = 10, **kw):
        """A not yet started :class:`capture.Recorder` for this window (``with link.recorder() as r:``)."""
        from . import capture
        self._check()
        return capture.Recorder(self.hwnd, fps=fps, **kw)

    # -- logs -----------------------------------------------------------------------------
    def _prune_logs(self, keep: int = 4) -> None:
        """Every run leaves report, script-log and (after a crash) dump files in the profile
        folder; keep the newest few of each kind.  Only files in a folder this link locked."""
        for pattern in ("*.RPT", "*.mdmp", "script_*.log", "error_*.log", "crash_*.log"):
            files = sorted(self.profile.glob(pattern), key=lambda f: f.stat().st_mtime)
            for f in files[:-keep]:
                try:
                    f.unlink()
                except OSError:
                    pass

    def log_tail(self, lines: int = 40) -> str:
        """The end of the viewer's newest report file in its profile folder (for diagnostics)."""
        if not self.profile:
            return ""
        rpts = sorted(self.profile.glob("*.RPT"), key=lambda p: p.stat().st_mtime)
        if not rpts:
            return ""
        text = rpts[-1].read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-lines:])

    def __enter__(self):
        if self._proc is None:
            self.launch()
            self.wait_ready(120.0)
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self._teardown()
        except Exception:  # noqa: BLE001
            pass


if sys.platform == "win32":
    from . import capture  # noqa: E402
    from .object import Environment, ObjectLink  # noqa: E402
    from .terrain import TerrainLink  # noqa: E402
else:  # the codec stays importable everywhere: ``from pyarma.buldozer import terrain``
    capture = None  # type: ignore[assignment]

    def __getattr__(name):
        if name in ("TerrainLink", "ObjectLink", "Environment"):
            raise BuldozerError("the viewer links need Windows")
        raise AttributeError(name)
