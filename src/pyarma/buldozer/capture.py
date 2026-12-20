"""Screenshots and recordings of one viewer window, as numpy RGB arrays.

Needs nothing but ctypes and numpy.  Pillow (GIF) and ffmpeg (MP4) are used when present.

Capture methods (see docs/formats/buldozer.md for which one the viewer needs):

* ``"print"``  - ``PrintWindow`` with the "render full content" flag; works while the window is
  covered by other windows and does not need the window to be in front;
* ``"screen"`` - copy of the window's client rectangle from the screen; the window must be
  visible and unobscured.

``grab`` tries them in that order and remembers per window which one produced a picture.
A capture that is a single colour counts as failed.
"""
from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
import threading
import time
import zlib
from ctypes import wintypes as wt
from pathlib import Path

import numpy as np

__all__ = ["grab", "wait_stable", "save_png", "contact_sheet", "label", "resize", "Recorder", "Recording",
           "CaptureError", "is_blank", "difference"]


class CaptureError(RuntimeError):
    pass


_METHOD: dict[int, str] = {}        # hwnd -> method that worked
_gdi_lock = threading.Lock()


def _libs():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    H = wt.HANDLE
    for dll, name, res, args in [
        (user32, "GetDC", H, [wt.HWND]), (user32, "ReleaseDC", ctypes.c_int, [wt.HWND, H]),
        (user32, "GetClientRect", wt.BOOL, [wt.HWND, ctypes.POINTER(wt.RECT)]),
        (user32, "GetWindowRect", wt.BOOL, [wt.HWND, ctypes.POINTER(wt.RECT)]),
        (user32, "ClientToScreen", wt.BOOL, [wt.HWND, ctypes.POINTER(wt.POINT)]),
        (user32, "PrintWindow", wt.BOOL, [wt.HWND, H, wt.UINT]),
        (user32, "IsWindow", wt.BOOL, [wt.HWND]), (user32, "IsIconic", wt.BOOL, [wt.HWND]),
        (user32, "DrawTextW", ctypes.c_int, [H, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(wt.RECT), wt.UINT]),
        (user32, "SetThreadDpiAwarenessContext", ctypes.c_void_p, [ctypes.c_void_p]),
        (gdi32, "CreateCompatibleDC", H, [H]), (gdi32, "DeleteDC", wt.BOOL, [H]),
        (gdi32, "CreateDIBSection", H, [H, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), H, wt.DWORD]),
        (gdi32, "SelectObject", H, [H, H]), (gdi32, "DeleteObject", wt.BOOL, [H]),
        (gdi32, "BitBlt", wt.BOOL, [H, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, H, ctypes.c_int,
                                    ctypes.c_int, wt.DWORD]),
        (gdi32, "GdiFlush", wt.BOOL, []), (gdi32, "SetTextColor", wt.DWORD, [H, wt.DWORD]),
        (gdi32, "SetBkMode", ctypes.c_int, [H, ctypes.c_int]),
        (gdi32, "CreateFontW", H, [ctypes.c_int] * 5 + [wt.DWORD] * 8 + [wt.LPCWSTR]),
    ]:
        f = getattr(dll, name)
        f.restype, f.argtypes = res, args
    return user32, gdi32


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


class _Surface:
    """A top-down 32-bit DIB section selected into a memory DC."""

    def __init__(self, user32, gdi32, w: int, h: int):
        self.gdi32, self.w, self.h = gdi32, w, h
        self.dc = gdi32.CreateCompatibleDC(None)
        bi = _BITMAPINFOHEADER(ctypes.sizeof(_BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        self.bits = ctypes.c_void_p()
        self.bmp = gdi32.CreateDIBSection(self.dc, ctypes.byref(bi), 0, ctypes.byref(self.bits), None, 0)
        if not self.bmp or not self.bits:
            gdi32.DeleteDC(self.dc)
            raise CaptureError("cannot create a capture bitmap")
        self.old = gdi32.SelectObject(self.dc, self.bmp)

    def rgb(self) -> np.ndarray:
        self.gdi32.GdiFlush()
        raw = np.ctypeslib.as_array(ctypes.cast(self.bits, ctypes.POINTER(ctypes.c_ubyte)), (self.h, self.w, 4))
        return np.ascontiguousarray(raw[:, :, 2::-1])

    def close(self) -> None:
        self.gdi32.SelectObject(self.dc, self.old)
        self.gdi32.DeleteObject(self.bmp)
        self.gdi32.DeleteDC(self.dc)


def is_blank(image: np.ndarray) -> bool:
    """True when the picture is one single colour (a failed capture)."""
    if image.size == 0:
        return True
    return bool((image == image[0, 0]).all())


def difference(a: np.ndarray, b: np.ndarray, threshold: int = 8) -> float:
    """Fraction of pixels whose colour differs by more than ``threshold`` in some channel."""
    if a.shape != b.shape:
        return 1.0
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float((d > threshold).mean())


def resize(image: np.ndarray, max_size: int | None) -> np.ndarray:
    """Shrink so that the long side is at most ``max_size`` (box filter, then nearest)."""
    h, w = image.shape[:2]
    if not max_size or max(h, w) <= max_size:
        return image
    scale = max_size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    k = max(1, min(w // nw, h // nh))
    if k > 1:
        hh, ww = h // k * k, w // k * k
        image = image[:hh, :ww].reshape(hh // k, k, ww // k, k, 3).mean(axis=(1, 3)).astype(np.uint8)
        h, w = image.shape[:2]
    ys = np.minimum((np.arange(nh) + 0.5) * h / nh, h - 1).astype(np.intp)
    xs = np.minimum((np.arange(nw) + 0.5) * w / nw, w - 1).astype(np.intp)
    return np.ascontiguousarray(image[ys][:, xs])


def _grab_once(hwnd, method: str, client_only: bool) -> np.ndarray:
    user32, gdi32 = _libs()
    if not user32.IsWindow(hwnd):
        raise CaptureError("the window is gone")
    old_ctx = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))   # per-monitor v2: real pixels
    try:
        rect = wt.RECT()
        if client_only:
            user32.GetClientRect(hwnd, ctypes.byref(rect))
        else:
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w <= 0 or h <= 0:
            raise CaptureError("the window has no area (minimised?)")
        with _gdi_lock:
            surf = _Surface(user32, gdi32, w, h)
            try:
                if method == "print":
                    PW_CLIENTONLY, PW_RENDERFULLCONTENT = 1, 2
                    flags = PW_RENDERFULLCONTENT | (PW_CLIENTONLY if client_only else 0)
                    if not user32.PrintWindow(hwnd, surf.dc, flags):
                        raise CaptureError("PrintWindow failed")
                elif method == "screen":
                    # a copy of the screen shows whatever is on top: only trust it when the
                    # window is the foreground window (otherwise we would return, and leak, a
                    # picture of some other application)
                    user32.GetForegroundWindow.restype = wt.HWND
                    if user32.GetForegroundWindow() != hwnd:
                        raise CaptureError("screen capture needs the window in front")
                    pt = wt.POINT(0, 0)
                    if client_only:
                        user32.ClientToScreen(hwnd, ctypes.byref(pt))
                    else:
                        pt = wt.POINT(rect.left, rect.top)
                    screen = user32.GetDC(None)
                    try:
                        SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000
                        if not gdi32.BitBlt(surf.dc, 0, 0, w, h, screen, pt.x, pt.y, SRCCOPY | CAPTUREBLT):
                            raise CaptureError("BitBlt from the screen failed")
                    finally:
                        user32.ReleaseDC(None, screen)
                else:
                    raise ValueError(f"unknown capture method {method!r}")
                return surf.rgb()
            finally:
                surf.close()
    finally:
        if old_ctx:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))


def grab(hwnd, *, client_only: bool = True, max_size: int | None = None, method: str | None = None) -> np.ndarray:
    """One frame of the window as ``H x W x 3`` uint8 RGB.

    ``method`` forces ``"print"`` or ``"screen"``; by default the method that last worked for
    this window is used, starting with ``"print"``.  Raises :class:`CaptureError` when every
    method returns a single-colour picture.
    """
    hwnd = int(hwnd)
    order = [method] if method else [_METHOD.get(hwnd, "print")]
    if not method:
        order += [m for m in ("print", "screen") if m not in order]
    last: Exception | None = None
    for m in order:
        try:
            img = _grab_once(hwnd, m, client_only)
        except CaptureError as e:
            last = e
            continue
        if is_blank(img):
            last = CaptureError(f"capture method {m!r} returned a single colour")
            continue
        _METHOD[hwnd] = m
        return resize(img, max_size)
    raise last or CaptureError("capture failed")


def method_for(hwnd) -> str | None:
    """The capture method ``grab`` settled on for this window."""
    return _METHOD.get(int(hwnd))


def wait_stable(hwnd, timeout: float = 10.0, tolerance: float = 0.002, *, interval: float = 0.15,
                **kw) -> np.ndarray:
    """Grab until two consecutive frames differ in less than ``tolerance`` of their pixels.

    Returns the last frame.  If the picture never settles (animated scene) the last frame is
    returned once ``timeout`` has passed; a window that cannot be captured at all raises.
    """
    deadline = time.monotonic() + timeout
    prev = None
    err: Exception | None = None
    while True:
        try:
            cur = grab(hwnd, **kw)
        except CaptureError as e:
            cur, err = None, e
        if cur is not None and prev is not None and difference(prev, cur) < tolerance:
            return cur
        if time.monotonic() >= deadline:
            if cur is None:
                raise err or CaptureError("capture failed")
            return cur
        prev = cur if cur is not None else prev
        time.sleep(interval)


# ------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------

def png_bytes(image: np.ndarray) -> bytes:
    img = np.ascontiguousarray(image, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an H x W x 3 image")
    h, w = img.shape[:2]
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = img.reshape(h, w * 3)

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))


def save_png(image: np.ndarray, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))
    return path


def _text_mask(text: str, height: int) -> np.ndarray | None:
    """Coverage mask (0..255) of one line of text, drawn with GDI; None when GDI is unavailable."""
    try:
        user32, gdi32 = _libs()
    except Exception:  # noqa: BLE001 - not on Windows
        return None
    w = max(8, int(len(text) * height * 0.75) + 8)
    with _gdi_lock:
        surf = _Surface(user32, gdi32, w, height + 4)
        try:
            font = gdi32.CreateFontW(-height, 0, 0, 0, 600, 0, 0, 0, 0, 0, 0, 4, 0, "Segoe UI")
            old = gdi32.SelectObject(surf.dc, font)
            gdi32.SetTextColor(surf.dc, 0x00FFFFFF)
            gdi32.SetBkMode(surf.dc, 1)
            rect = wt.RECT(2, 0, w, height + 4)
            user32.DrawTextW(surf.dc, text, -1, ctypes.byref(rect), 0x0020 | 0x0800)   # single line, no prefix
            mask = surf.rgb()[:, :, 0].copy()
            gdi32.SelectObject(surf.dc, old)
            gdi32.DeleteObject(font)
        finally:
            surf.close()
    cols = np.flatnonzero(mask.max(axis=0))
    return mask[:, :cols[-1] + 3] if cols.size else None


def label(image: np.ndarray, text: str, *, size: int = 16, corner: str = "tl") -> np.ndarray:
    """A copy of the picture with ``text`` on a dark strip in a corner (``tl``, ``bl``)."""
    out = image.copy()
    mask = _text_mask(text, size)
    if mask is None:
        return out
    mh, mw = min(mask.shape[0], out.shape[0]), min(mask.shape[1], out.shape[1])
    y0 = 0 if corner[0] == "t" else out.shape[0] - mh
    region = out[y0:y0 + mh, :mw].astype(np.float32) * 0.35
    a = (mask[:mh, :mw].astype(np.float32) / 255.0)[:, :, None]
    out[y0:y0 + mh, :mw] = (region * (1 - a) + 255.0 * a).astype(np.uint8)
    return out


def contact_sheet(frames, cols: int = 4, labels=None, *, cell: int | None = None, pad: int = 4) -> np.ndarray:
    """Tile pictures into one, ``cols`` per row, optionally labelled; ``cell`` caps the tile's long side."""
    frames = [resize(f, cell) for f in frames]
    if not frames:
        raise ValueError("no frames")
    if labels is not None:
        frames = [label(f, str(t)) if t else f for f, t in zip(frames, labels)]
    h = max(f.shape[0] for f in frames)
    w = max(f.shape[1] for f in frames)
    cols = max(1, min(cols, len(frames)))
    rows = -(-len(frames) // cols)
    sheet = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), 24, dtype=np.uint8)
    for i, f in enumerate(frames):
        y = pad + (i // cols) * (h + pad)
        x = pad + (i % cols) * (w + pad)
        sheet[y:y + f.shape[0], x:x + f.shape[1]] = f
    return sheet


# ------------------------------------------------------------------------------------------
# recording
# ------------------------------------------------------------------------------------------

class Recording:
    """Frames with their capture times (seconds from the start)."""

    def __init__(self, frames: list[np.ndarray], times: list[float], fps: float = 10.0):
        self.frames, self.times, self.fps = frames, times, fps

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def duration(self) -> float:
        return self.times[-1] if self.times else 0.0

    def sheet(self, n: int = 8, cols: int = 4, *, cell: int | None = None) -> np.ndarray:
        """Contact sheet of ``n`` frames spread evenly over the recording, labelled with their time."""
        if not self.frames:
            raise ValueError("empty recording")
        idx = sorted({round(i) for i in np.linspace(0, len(self.frames) - 1, min(n, len(self.frames)))})
        return contact_sheet([self.frames[i] for i in idx], cols, [f"t={self.times[i]:.1f}s" for i in idx], cell=cell)

    def save(self, path) -> Path:
        """Write the recording; the format follows what is installed.

        ``.mp4`` needs ffmpeg on PATH; without it, and for ``.gif``, a GIF is written with Pillow;
        without Pillow a folder of numbered PNG files is written.  Returns what was written.
        """
        path = Path(path)
        if not self.frames:
            raise ValueError("empty recording")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".mp4":
            ff = shutil.which("ffmpeg")
            if ff:
                h, w = self.frames[0].shape[:2]
                w2, h2 = w // 2 * 2, h // 2 * 2
                p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                      f"{w2}x{h2}", "-r", f"{self.fps:g}", "-i", "-", "-pix_fmt", "yuv420p",
                                      str(path)], stdin=subprocess.PIPE)
                for f in self.frames:
                    p.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
                p.stdin.close()
                if p.wait() == 0:
                    return path
            path = path.with_suffix(".gif")
        if path.suffix.lower() == ".gif":
            try:
                from PIL import Image
            except ImportError:
                path = path.with_suffix("")
            else:
                gaps = np.diff(self.times) if len(self.times) > 1 else np.array([1.0 / self.fps])
                durations = [max(20, int(round(g * 1000))) for g in gaps] + [max(20, int(1000 / self.fps))]
                imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=0)
                        for f in self.frames]
                imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations[:len(imgs)], loop=0,
                             optimize=False)
                return path
        path.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(self.frames):
            save_png(f, path / f"frame_{i:04d}.png")
        return path


class Recorder:
    """Grabs a window at a fixed rate on a background thread."""

    def __init__(self, hwnd, fps: float = 10, max_size: int | None = 640, **grab_kw):
        self.hwnd, self.fps, self.max_size, self._kw = int(hwnd), float(fps), max_size, grab_kw
        self.frames: list[np.ndarray] = []
        self.times: list[float] = []
        self.dropped = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "Recorder":
        if self._thread:
            raise RuntimeError("already recording")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="pyarma-buldozer-recorder", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        t0 = time.monotonic()
        n = 0
        while not self._stop.is_set():
            try:
                img = grab(self.hwnd, max_size=self.max_size, **self._kw)
            except CaptureError:
                self.dropped += 1
            else:
                self.frames.append(img)
                self.times.append(time.monotonic() - t0)
            n += 1
            delay = t0 + n / self.fps - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                n = int((time.monotonic() - t0) * self.fps)     # running late: skip slots

    def stop(self) -> Recording:
        self._stop.set()
        if self._thread:
            self._thread.join(5.0)
            self._thread = None
        return Recording(self.frames, self.times, self.fps)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
