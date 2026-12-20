"""The model editor's link: window messages plus shared memory.

Layouts and what the retail viewer does with each message are in docs/formats/buldozer.md.
The byte layouts are built by the pure ``pack_*`` / ``unpack_*`` functions so they can be
tested without a viewer.
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path

from . import BuldozerError, Lost, NotRunning, Timeout, Unsupported, _LinkBase  # noqa: F401

__all__ = ["ObjectLink", "Environment", "pack_show", "pack_material", "pack_environment", "unpack_environment",
           "pack_controller", "unpack_controller", "controllers_of"]

WM_APP = 0x8000
MSG_CLOSE = WM_APP + 1
MSG_PHASE = WM_APP + 5
MSG_SCRIPT = WM_APP + 6
MSG_TIME = WM_APP + 17
MSG_LIGHT = WM_APP + 18
MSG_MODEL = WM_APP + 20
MSG_MATERIAL = WM_APP + 21
MSG_MODEL_SHOWN = WM_APP + 22
MSG_RTM = WM_APP + 23
MSG_ENV = WM_APP + 24
MSG_CONTROLLER = WM_APP + 25

ENV_READ, ENV_WRITE, ENV_OVERCAST, ENV_FOG, ENV_EYE, ENV_ADVANCE = 0, 1, 2, 3, 4, 5

_ENV = struct.Struct("<Ii4fI3f3f")           # event, version, overcast, fog, wind, eye, time, ambient, sun
_CTRL = struct.Struct("<Ii3f")               # event, version, value, min, max


@dataclass
class Environment:
    """Weather and light as the viewer reports them."""

    overcast: float | None
    fog: float | None
    wind: float | None
    eye_accom: float | None
    time: int                                  # seconds since midnight
    ambient: tuple[float, float, float]
    sun: tuple[float, float, float]

    @property
    def clock(self) -> str:
        return f"{self.time // 3600 % 24:02d}:{self.time // 60 % 60:02d}:{self.time % 60:02d}"


# ------------------------------------------------------------------------------------------
# pure layouts
# ------------------------------------------------------------------------------------------

def pack_show(notify: int, data: bytes, name: str, phase: float = -1.0, lod_bias: float = 0.0) -> bytes:
    """Mapping contents of the "show model" message (64-bit viewer)."""
    return struct.pack("<IffI", notify & 0xFFFFFFFF, lod_bias, phase, len(data)) + bytes(data) + name.encode("mbcs" if _win() else "latin-1") + b"\0"


def pack_material(notify: int, name: str, data: bytes) -> bytes:
    """Mapping contents of the "reload material" message: data first, the name right after it."""
    return struct.pack("<IIII", notify & 0xFFFFFFFF, len(data), 0, len(data)) + bytes(data) + name.encode("latin-1") + b"\0"


def pack_environment(event: int, *, overcast=0.0, fog=0.0, wind=0.0, eye_accom=1.0, time_of_day=0) -> bytes:
    return _ENV.pack(event, 1, overcast, fog, wind, eye_accom, int(time_of_day) & 0xFFFFFFFF, 0, 0, 0, 0, 0, 0)


def unpack_environment(buf: bytes) -> Environment:
    _, _, overcast, fog, wind, eye, tod, *col = _ENV.unpack_from(buf)
    return Environment(overcast, fog, wind, eye, tod, tuple(col[:3]), tuple(col[3:]))


def pack_controller(event: int, name: str, value: float, version: int = 1) -> bytes:
    return _CTRL.pack(event, version, value, 0.0, 0.0) + name.encode("latin-1") + b"\0"


def unpack_controller(buf: bytes) -> tuple[float, float, float]:
    """(value, minimum, maximum) as left in the mapping by the viewer."""
    _, _, value, lo, hi = _CTRL.unpack_from(buf)
    return value, lo, hi


def _win() -> bool:
    import sys
    return sys.platform == "win32"


def controllers_of(model_path, workdir=None) -> dict[str, dict]:
    """Animation sources a model's ``model.cfg`` binds, with their value range.

    A binarized model carries its animations itself and they are read from its header.  For an
    editable model this looks for ``model.cfg`` beside the model and in its parent folders
    (nearest first), finds the class named like the model file in ``CfgModels`` and collects ``source`` / ``minValue`` /
    ``maxValue`` of its ``Animations`` classes (inherited ones included).  Returns
    ``{source: {"min": .., "max": .., "animations": [names]}}``; empty when the model has none.
    The link itself offers no way to list controllers.
    """
    from pyarma.core import config as cfg
    path = Path(model_path)
    if not path.is_absolute() and workdir is not None:
        path = Path(workdir) / path
    out: dict[str, dict] = {}
    try:
        from pyarma.core.p3d import read_p3d
        info = getattr(read_p3d(path), "info", None) or {}
    except Exception:  # noqa: BLE001 - unreadable model: fall through to model.cfg
        info = {}
    for a in info.get("animations") or []:
        src = a.get("source") or a.get("name")
        if not src:
            continue
        e = out.setdefault(src, {"min": float(a["min_value"]), "max": float(a["max_value"]), "animations": []})
        e["min"], e["max"] = min(e["min"], float(a["min_value"])), max(e["max"], float(a["max_value"]))
        e["animations"].append(a["name"])
    if out:
        return out
    stem = path.stem.lower()
    out: dict[str, dict] = {}
    folder = path.parent
    for _ in range(12):
        cand = folder / "model.cfg"
        if cand.is_file():
            try:
                root = cfg.load(cand)
            except Exception:  # noqa: BLE001 - a broken config in a parent folder is not our model's
                root = None
            models = root.get("CfgModels") if root is not None else None
            cls = None
            if models is not None:
                for name, value in models.items():
                    if name.lower() == stem and isinstance(value, cfg.ConfigClass):
                        cls = value
            if cls is not None:
                seen = set()
                cur = cls
                for _ in range(32):
                    if cur is None:
                        break
                    anims = cur.get("Animations")
                    if isinstance(anims, cfg.ConfigClass):
                        for aname, a in anims.items():
                            if not isinstance(a, cfg.ConfigClass) or aname.lower() in seen:
                                continue
                            seen.add(aname.lower())
                            src = a.lookup("source")
                            if not isinstance(src, str) or not src:
                                continue
                            lo, hi = a.lookup("minValue", 0.0), a.lookup("maxValue", 1.0)
                            e = out.setdefault(src, {"min": float(lo), "max": float(hi), "animations": []})
                            e["min"], e["max"] = min(e["min"], float(lo)), max(e["max"], float(hi))
                            e["animations"].append(aname)
                    cur = cur.base()
                return out
        if folder.parent == folder:
            break
        folder = folder.parent
    return out


# ------------------------------------------------------------------------------------------
# the link
# ------------------------------------------------------------------------------------------

class ObjectLink(_LinkBase):
    """Shows one model in a viewer and drives its animation and environment."""

    KIND_ARGS = ("-noLand", "-scrDef=NO_GUI_INGAME")

    def __init__(self, config=None, *, model: str | None = None):
        super().__init__(config)
        self._start_model = model
        self.model_name: str | None = None
        #: animation sources of the viewed model: ``{name: {"min", "max", "animations"}}``
        self.controllers: dict[str, dict] = {}
        self._env: dict[str, float] = {}

    def _extra_launch_args(self) -> list[str]:
        return [self._start_model] if self._start_model else []

    def _ask_quit(self) -> None:
        if self.hwnd:
            self._post(MSG_CLOSE, 0, 0)

    def _wait_link(self, deadline: float) -> None:
        # the viewer answers the time query as soon as its message loop runs (during loading too)
        while True:
            self._msgwin.clear(MSG_TIME)
            self._post(MSG_TIME, 0, self._msgwin.hwnd)
            if self._msgwin.wait(MSG_TIME, 0.5) is not None:
                return
            self._check()
            if time.monotonic() >= deadline:
                raise Timeout("the viewer does not answer the model link")

    # -- plumbing -------------------------------------------------------------------------
    def _post(self, msg: int, wparam: int, lparam: int) -> None:
        from . import _win32
        self._check()
        if not self.hwnd:
            raise NotRunning("the viewer has no window yet (call wait_ready)")
        try:
            _win32.post_message(self.hwnd, msg, wparam, lparam)
        except OSError as e:
            self._check()
            raise Lost(f"cannot post to the viewer window: {e}") from None

    def _wait(self, msg: int, timeout: float, what: str) -> tuple[int, int]:
        deadline = time.monotonic() + timeout
        while True:
            got = self._msgwin.wait(msg, min(0.25, max(0.0, deadline - time.monotonic())))
            if got is not None:
                return got
            self._check()
            if time.monotonic() >= deadline:
                raise Timeout(f"no answer to {what} within {timeout:.0f} s")

    def _share(self, content: bytes, size: int | None = None):
        """A mapping holding ``content`` and its handle duplicated into the viewer."""
        from . import _win32
        m = _win32.Mapping(max(size or 0, len(content), 16))
        m.write(0, content)
        try:
            remote = self._proc.duplicate_into(m.handle)
        except OSError as e:
            m.close()
            self._check()
            raise BuldozerError(f"cannot share memory with the viewer: {e}") from None
        return m, remote

    def _with_event(self, msg: int, wparam: int, build, size: int, timeout: float, what: str) -> bytes:
        """Post a mapping whose first field is an event; return the mapping once the viewer signals."""
        from . import _win32
        with self._lock:
            event = _win32.create_event()
            try:
                remote_event = self._proc.duplicate_into(event)
                m, remote = self._share(build(remote_event), size)
                try:
                    self._post(msg, wparam, remote)
                    deadline = time.monotonic() + timeout
                    while not _win32.wait_handle(event, 0.1):
                        self._check()
                        if time.monotonic() >= deadline:
                            raise Timeout(f"the viewer did not finish {what} within {timeout:.0f} s")
                    return m.read(0, m.size)
                finally:
                    m.close()
            finally:
                _win32.close_handle(event)

    # -- model ----------------------------------------------------------------------------
    def show(self, model, name: str | None = None, *, phase: float = -1.0, wait: bool = True,
             timeout: float = 60.0) -> float:
        """Show (replace) the viewed model.

        ``model`` is a path - absolute, or relative to the work drive like the game writes them -
        or the model file's bytes (then ``name`` is required).  ``name`` is the game path the
        viewer knows the model by; it decides which ``model.cfg`` supplies the animations.
        With ``wait`` the call returns when the viewer reports the model on screen; the
        return value is the time that took in seconds.
        """
        from . import _win32
        if isinstance(model, (bytes, bytearray, memoryview)):
            if not name:
                raise ValueError("a name is needed when the model is given as bytes")
            data = bytes(model)
            controllers = {}
        else:
            path = Path(model)
            if not path.is_absolute():
                path = self.config.workdir / path
            data = path.read_bytes()
            controllers = controllers_of(path)
            if name is None:
                try:
                    name = str(path.relative_to(self.config.workdir))
                except ValueError:
                    name = str(path)
        name = name.replace("/", "\\").lstrip("\\")
        with self._lock:
            self._check()
            t0 = time.monotonic()
            self._msgwin.clear(MSG_MODEL)
            self._msgwin.clear(MSG_MODEL_SHOWN)
            mutex = _win32.create_mutex()
            m = None
            try:
                remote_mutex = self._proc.duplicate_into(mutex)
                m, remote = self._share(pack_show(self._msgwin.hwnd, data, name, phase))
                self._wake(timeout + self.config.settle)     # an inactive viewer never swaps the model
                self._post(MSG_MODEL, remote_mutex, remote)
                self.model_name = name
                self.controllers = controllers
                if wait:
                    self._wait(MSG_MODEL, timeout, "the model data hand-over")
                    try:
                        self._wait(MSG_MODEL_SHOWN, timeout, "showing the model")
                    except Timeout:
                        if self.config.background and not self.config.allow_focus:
                            raise Timeout(
                                f"the viewer took the model but did not report it on screen within {timeout:.0f} s; "
                                "an inactive (background) viewer does not always swap models - see "
                                "BuldozerConfig.allow_focus") from None
                        raise
                    self._wake(exact=True)
            finally:
                if m is not None:
                    m.close()
                _win32.close_handle(mutex)
            return time.monotonic() - t0

    def reload_material(self, name: str, data: bytes, timeout: float = 10.0) -> bool:
        """Replace one material (``.rvmat`` text or binary) in the viewer from memory."""
        with self._lock:
            from . import _win32
            self._check()
            self._msgwin.clear(MSG_MATERIAL)
            mutex = _win32.create_mutex()
            m = None
            try:
                remote_mutex = self._proc.duplicate_into(mutex)
                m, remote = self._share(pack_material(self._msgwin.hwnd, name, data))
                self._post(MSG_MATERIAL, remote_mutex, remote)
                wparam, _ = self._wait(MSG_MATERIAL, timeout, "the material reload")
                return bool(wparam)
            finally:
                if m is not None:
                    m.close()
                _win32.close_handle(mutex)

    def set_rtm(self, path: str | None) -> None:
        """Play a skeletal animation file on the model; None clears it.

        Sent as the spec describes; not verified against the retail viewer (the vanilla data on
        the work drive has no ``.rtm`` file to try it with).
        """
        from . import _win32
        atom = _win32.global_atom(path) if path else 0
        self._post(MSG_RTM, 0, atom)

    def set_phase(self, t: float) -> None:
        """Set the model's legacy animation phase (0..1).

        The message is accepted; on the vanilla buildings tried it changes nothing visible
        (their parts are driven by controllers, see :meth:`set_controller`).
        """
        self._post(MSG_PHASE, 0, int(round(float(t) * 65536)))

    def set_controller(self, name: str, value: float, timeout: float = 5.0) -> tuple[float, float]:
        """Set an animation source of the viewed model (a door, a hatch ...).

        Returns the source's ``(min, max)``.  The retail viewer does not write the range back
        into the shared block (observed), so the range comes from the model's own animation data
        (:func:`controllers_of`); ``(0.0, 1.0)`` when that is unknown.  The viewer accepts any
        name silently: an unknown one simply moves nothing.
        """
        self._with_event(MSG_CONTROLLER, 0, lambda ev: pack_controller(ev, name, value), 24 + len(name) + 64,
                         timeout, f"controller {name!r}")
        for src, e in self.controllers.items():
            if src.lower() == name.lower():
                return e["min"], e["max"]
        return 0.0, 1.0

    # -- environment ----------------------------------------------------------------------
    #: time of day the viewer survives without a landscape (it crashes when the sun is down)
    SAFE_TIME = (5 * 3600 + 1800, 18 * 3600 + 900)

    def time_of_day(self, timeout: float = 5.0) -> int:
        """Seconds since midnight in the viewer."""
        with self._lock:
            self._msgwin.clear(MSG_TIME)
            self._post(MSG_TIME, 0, self._msgwin.hwnd)
            _, seconds = self._wait(MSG_TIME, timeout, "the time query")
        return int(seconds) % 86400

    def environment(self, timeout: float = 5.0) -> Environment:
        """Time of day and light colours from the viewer; weather as last set through this link.

        The "read everything" request is answered by the retail viewer with a block it never
        fills in (observed: left-over memory), so it is not used.  ``overcast``, ``fog``,
        ``wind`` and ``eye_accom`` are None until this link has set them.
        """
        tod = self.time_of_day(timeout)
        ambient, sun = self.light_colors(timeout)
        k = self._env
        return Environment(k.get("overcast"), k.get("fog"), k.get("wind"), k.get("eye_accom"), tod,
                           tuple(c / 255.0 for c in ambient), tuple(c / 255.0 for c in sun))

    def _check_time(self, seconds: int) -> None:
        lo, hi = self.SAFE_TIME
        if not lo <= seconds % 86400 <= hi:
            raise Unsupported(f"time of day {seconds // 3600 % 24:02d}:{seconds // 60 % 60:02d} would crash the "
                              "viewer: without a landscape it only survives 05:30 to 18:15")

    def set_environment(self, *, overcast=None, fog=None, time=None, eye_accom=None, wind=None,
                        timeout: float = 5.0) -> None:
        """Change weather and time of day; ``time`` is seconds since midnight or ``"HH:MM"``.

        Raises :class:`Unsupported` for a time outside ``SAFE_TIME`` (the model viewer has no
        landscape and crashes at night).
        """
        if isinstance(time, str):
            parts = [int(p) for p in time.split(":")]
            time = parts[0] * 3600 + (parts[1] * 60 if len(parts) > 1 else 0) + (parts[2] if len(parts) > 2 else 0)
        if time is not None:
            self._check_time(int(time))
        if wind is not None:
            # wind only exists in the "write everything" block
            k = self._env
            values = dict(overcast=float(overcast if overcast is not None else k.get("overcast") or 0.0),
                          fog=float(fog if fog is not None else k.get("fog") or 0.0), wind=float(wind),
                          eye_accom=float(eye_accom if eye_accom is not None else k.get("eye_accom") or 1.0),
                          time_of_day=int(time) if time is not None else self.time_of_day(timeout))
            self._with_event(MSG_ENV, ENV_WRITE, lambda ev: pack_environment(ev, **values), 256, timeout,
                             "the environment write")
            self._env.update(overcast=values["overcast"], fog=values["fog"], wind=values["wind"],
                             eye_accom=values["eye_accom"])
            return
        for key, ident, value in (("overcast", ENV_OVERCAST, overcast), ("fog", ENV_FOG, fog),
                                  ("eye_accom", ENV_EYE, eye_accom)):
            if value is not None:
                self._post(MSG_ENV, ident, struct.unpack("<i", struct.pack("<f", float(value)))[0])
                self._env[key] = float(value)
        if time is not None:
            delta = int(time) - self.time_of_day(timeout)
            if delta:
                self._post(MSG_ENV, ENV_ADVANCE, delta)

    def advance_time(self, seconds: int, timeout: float = 5.0) -> int:
        """Move the time of day by ``seconds`` (may be negative); returns the new time of day."""
        self._check_time(self.time_of_day(timeout) + int(seconds))
        self._post(MSG_ENV, ENV_ADVANCE, int(seconds))
        return self.time_of_day(timeout)

    def light_colors(self, timeout: float = 5.0):
        """(ambient, sun) colours as ``(r, g, b)`` 0..255 tuples, as the viewer answers.

        Observed: the retail viewer answers the same two values whatever the time of day, so do
        not read meaning into them.
        """
        with self._lock:
            self._msgwin.clear(MSG_LIGHT)
            self._post(MSG_LIGHT, 0, self._msgwin.hwnd)
            a, s = self._wait(MSG_LIGHT, timeout, "the light colour query")

        def rgb(v):
            v &= 0xFFFFFF
            return v & 0xFF, v >> 8 & 0xFF, v >> 16 & 0xFF

        return rgb(a), rgb(s)
