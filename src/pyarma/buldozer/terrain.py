"""The terrain editor's link: records over two anonymous pipes.

``encode`` / ``decode`` are pure (bytes in, bytes out) and work on any platform.
:class:`TerrainLink` needs Windows and a viewer.  Record layouts and the evidence for them are
in docs/formats/buldozer.md.
"""
from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import BuldozerError, Lost, NotRunning, ProtocolMismatch, Timeout, Unsupported, _LinkBase  # noqa: F401

__all__ = [
    "encode", "decode", "to_matrix", "from_matrix", "T_DTYPE", "S_DTYPE", "C_DTYPE", "R_DTYPE",
    "Signal", "ObjectRecord", "SelectRecord", "CellRecord", "RectRecord", "NamedRecord", "SetupRecord",
    "FileRecord", "VersionRecord", "BlockRecord", "RECORDS", "PROTOCOL_VERSION",
    "CameraMoved", "ObjectsSelected", "ObjectsMoved", "DeleteRequested", "DuplicateRequested",
    "HeightsChanged", "LandSelected", "TexturesChanged", "ViewerVersion", "TerrainLink",
]

PROTOCOL_VERSION = 5

# record ids
QUIT, SETUP, SAVE, FILE4 = 1, 2, 3, 4
CURSOR, SEL_CLEAR, SEL_OBJECT = 6, 7, 8
REG_TEXTURE, REG_OBJECT, SET_HEIGHT, SET_TEXTURE = 9, 10, 11, 12
CREATE, DESTROY, MOVE = 13, 14, 15
LOAD_BEGIN, LOAD_END = 17, 18
LAND_CLEAR, LAND_RECT = 23, 24
MOVE_MANY, SEL_MANY, LAND_MANY, HEIGHT_MANY = 25, 26, 27, 28
VERSION, BULK_HEIGHTS, BULK_TEXTURES, BULK_WATER = 29, 30, 31, 32
DUPLICATE, DELETE = 101, 201

#: structure T: object id + 4x4 row-major matrix (68 bytes)
T_DTYPE = np.dtype([("id", "<i4"), ("m", "<f4", (4, 4))])
#: structure S: T + add/remove flag (72 bytes)
S_DTYPE = np.dtype([("id", "<i4"), ("m", "<f4", (4, 4)), ("add", "u1"), ("pad", "u1", (3,))])
#: structure C: one cell (16 bytes)
C_DTYPE = np.dtype([("x", "<i4"), ("z", "<i4"), ("y", "<f4"), ("texture", "<i4")])
#: structure R: land rectangle in metres (16 bytes)
R_DTYPE = np.dtype([("xs", "<f4"), ("zs", "<f4"), ("xe", "<f4"), ("ze", "<f4")])

assert T_DTYPE.itemsize == 68 and S_DTYPE.itemsize == 72 and C_DTYPE.itemsize == 16 and R_DTYPE.itemsize == 16

#: id -> (kind, element dtype or None, name)
RECORDS: dict[int, tuple[str, object, str]] = {
    QUIT: ("signal", None, "quit"),
    SETUP: ("setup", None, "landscape set-up"),
    SAVE: ("file", None, "save landscape"),
    FILE4: ("file", None, "file name (unused)"),
    CURSOR: ("object", None, "cursor position"),
    SEL_CLEAR: ("signal", None, "clear object selection"),
    SEL_OBJECT: ("select", None, "select object"),
    REG_TEXTURE: ("named", None, "register texture"),
    REG_OBJECT: ("named", None, "register object type"),
    SET_HEIGHT: ("cell", None, "set height"),
    SET_TEXTURE: ("cell", None, "set cell texture"),
    CREATE: ("named", None, "create object"),
    DESTROY: ("object", None, "destroy object"),
    MOVE: ("object", None, "move object"),
    LOAD_BEGIN: ("cell", None, "begin bulk load"),
    LOAD_END: ("signal", None, "end bulk load"),
    LAND_CLEAR: ("signal", None, "clear land selection"),
    LAND_RECT: ("rect", None, "select land rectangle"),
    MOVE_MANY: ("block", T_DTYPE, "move objects"),
    SEL_MANY: ("block", T_DTYPE, "select objects"),
    LAND_MANY: ("block", R_DTYPE, "select land rectangles"),
    HEIGHT_MANY: ("block", C_DTYPE, "set heights"),
    VERSION: ("version", None, "protocol version"),
    BULK_HEIGHTS: ("block", np.dtype("<f4"), "bulk heights"),
    BULK_TEXTURES: ("block", np.dtype("<i4"), "bulk texture ids"),
    BULK_WATER: ("block", np.dtype("<f4"), "bulk water heights"),
    DUPLICATE: ("block", T_DTYPE, "duplicate request"),
    DELETE: ("block", T_DTYPE, "delete request"),
}

_IDENTITY = np.eye(4, dtype=np.float32)


def to_matrix(transform) -> np.ndarray:
    """Structure T's 4x4 matrix from a transform.

    Accepts what ``World.objects["transform"]`` stores - a ``(4, 3)`` array of rows
    ``[aside, up, dir, position]`` - or a bare position ``(x, y, z)`` (identity orientation), or
    a ready 4x4 / 3x4 matrix in the record's own layout (columns right, up, forward, position).
    """
    a = np.asarray(transform, dtype=np.float32)
    m = _IDENTITY.copy()
    if a.shape == (3,):
        m[:3, 3] = a
    elif a.shape == (4, 3):
        m[:3, :] = a.T
    elif a.shape in ((4, 4), (3, 4)):
        m[:3, :] = a[:3, :]
    else:
        raise ValueError(f"cannot make an object matrix from shape {a.shape}")
    return m


def from_matrix(m) -> np.ndarray:
    """The ``(4, 3)`` transform ``[aside, up, dir, position]`` of a record matrix."""
    return np.ascontiguousarray(np.asarray(m, dtype=np.float32)[:3, :].T)


# ------------------------------------------------------------------------------------------
# records
# ------------------------------------------------------------------------------------------

@dataclass
class Signal:
    id: int


@dataclass
class ObjectRecord:
    """Fixed record carrying structure T (cursor, move, destroy)."""
    id: int
    object_id: int = 0
    matrix: np.ndarray = field(default_factory=lambda: _IDENTITY.copy())


@dataclass
class SelectRecord:
    object_id: int
    matrix: np.ndarray = field(default_factory=lambda: _IDENTITY.copy())
    add: bool = True
    id: int = SEL_OBJECT


@dataclass
class CellRecord:
    id: int
    x: int = 0
    z: int = 0
    y: float = 0.0
    texture: int = 0


@dataclass
class RectRecord:
    xs: float
    zs: float
    xe: float
    ze: float
    id: int = LAND_RECT


@dataclass
class NamedRecord:
    """Variable record: structure T, an unused int and a name (create object, register texture)."""
    id: int
    object_id: int
    name: str
    matrix: np.ndarray = field(default_factory=lambda: _IDENTITY.copy())


@dataclass
class SetupRecord:
    texture_range: tuple[int, int]
    land_range: tuple[int, int]
    grid: tuple[float, float]
    name: str
    id: int = SETUP


@dataclass
class FileRecord:
    id: int
    name: str


@dataclass
class VersionRecord:
    version: int = PROTOCOL_VERSION
    id: int = VERSION


@dataclass
class BlockRecord:
    """Block record: ``data`` is an array of the record's element type (see ``RECORDS``)."""
    id: int
    data: np.ndarray


_I = struct.Struct("<i")
_C = struct.Struct("<iifi")
_R = struct.Struct("<4f")
_SETUP = struct.Struct("<4i2f")


def _name_bytes(name: str) -> bytes:
    return name.encode("latin-1", "replace")


def _t(object_id: int, matrix) -> bytes:
    return _I.pack(int(object_id)) + np.asarray(matrix, dtype="<f4").reshape(4, 4).tobytes()


def encode(msg) -> bytes:
    """One record as the bytes that go down the pipe."""
    rid = msg.id
    if rid not in RECORDS:
        raise ValueError(f"unknown record id {rid}")
    kind, dtype, _ = RECORDS[rid]
    head = _I.pack(rid)
    if kind == "signal":
        return head
    if kind == "object":
        return head + _t(msg.object_id, msg.matrix)
    if kind == "select":
        return head + _t(msg.object_id, msg.matrix) + bytes([1 if msg.add else 0, 0, 0, 0])
    if kind == "cell":
        return head + _C.pack(msg.x, msg.z, msg.y, msg.texture)
    if kind == "rect":
        return head + _R.pack(msg.xs, msg.zs, msg.xe, msg.ze)
    if kind == "version":
        return head + _I.pack(msg.version)
    if kind == "named":
        name = _name_bytes(msg.name)
        return head + _I.pack(76 + len(name)) + _t(msg.object_id, msg.matrix) + _I.pack(0) + name + b"\0\0\0\0"
    if kind == "setup":
        name = _name_bytes(msg.name)
        return (head + _I.pack(28 + len(name)) + _SETUP.pack(*msg.texture_range, *msg.land_range, *msg.grid)
                + name + b"\0\0\0\0")
    if kind == "file":
        name = _name_bytes(msg.name)
        return head + _I.pack(1 + len(name)) + name + b"\0"
    if kind == "block":
        data = np.ascontiguousarray(msg.data, dtype=dtype)
        return head + _I.pack(data.size) + data.tobytes()
    raise AssertionError(kind)


def _cstr(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("latin-1")


def decode(buf: bytes) -> tuple[list, bytes]:
    """Split a byte stream into complete records; returns ``(records, leftover bytes)``.

    An unknown record id cannot be skipped (its length is unknown) and raises
    :class:`ProtocolMismatch` carrying the bytes from that record on.
    """
    out: list = []
    pos, n = 0, len(buf)
    mv = memoryview(buf)
    while n - pos >= 4:
        rid = _I.unpack_from(buf, pos)[0]
        rec = RECORDS.get(rid)
        if rec is None:
            raise ProtocolMismatch(f"unknown record id {rid} at offset {pos}: {bytes(mv[pos:pos + 64]).hex()}")
        kind, dtype, _ = rec
        p = pos + 4
        if kind == "signal":
            out.append(Signal(rid))
        elif kind in ("object", "select"):
            size = 68 if kind == "object" else 72
            if n - p < size:
                break
            oid = _I.unpack_from(buf, p)[0]
            m = np.frombuffer(buf, dtype="<f4", count=16, offset=p + 4).reshape(4, 4).copy()
            out.append(ObjectRecord(rid, oid, m) if kind == "object" else SelectRecord(oid, m, bool(buf[p + 68]), rid))
            p += size
        elif kind == "cell":
            if n - p < 16:
                break
            out.append(CellRecord(rid, *_C.unpack_from(buf, p)))
            p += 16
        elif kind == "rect":
            if n - p < 16:
                break
            out.append(RectRecord(*_R.unpack_from(buf, p), id=rid))
            p += 16
        elif kind == "version":
            if n - p < 4:
                break
            out.append(VersionRecord(_I.unpack_from(buf, p)[0], rid))
            p += 4
        else:
            if n - p < 4:
                break
            count = _I.unpack_from(buf, p)[0]
            p += 4
            if count < 0:
                raise ProtocolMismatch(f"record {rid} with negative length {count} at offset {pos}")
            size = count * dtype.itemsize if kind == "block" else count
            if n - p < size:
                break
            body = bytes(mv[p:p + size])
            if kind == "block":
                out.append(BlockRecord(rid, np.frombuffer(body, dtype=dtype).copy()))
            elif kind == "named":
                if size < 72:
                    raise ProtocolMismatch(f"record {rid}: named payload of {size} bytes is too short")
                m = np.frombuffer(body, dtype="<f4", count=16, offset=4).reshape(4, 4).copy()
                out.append(NamedRecord(rid, _I.unpack_from(body, 0)[0], _cstr(body[72:]), m))
            elif kind == "setup":
                if size < 24:
                    raise ProtocolMismatch(f"record {rid}: set-up payload of {size} bytes is too short")
                tx, ty, lx, ly, gx, gy = _SETUP.unpack_from(body, 0)
                out.append(SetupRecord((tx, ty), (lx, ly), (gx, gy), _cstr(body[24:]), rid))
            else:
                out.append(FileRecord(rid, _cstr(body)))
            p += size
        pos = p
    return out, bytes(mv[pos:])


# ------------------------------------------------------------------------------------------
# events (viewer to editor)
# ------------------------------------------------------------------------------------------

@dataclass
class ViewerVersion:
    version: int


@dataclass
class CameraMoved:
    """The viewer's cursor/camera: ``transform`` is ``[aside, up, dir, position]``."""
    position: tuple[float, float, float]
    transform: np.ndarray


@dataclass
class ObjectsSelected:
    """Selection change: ``clear`` empties the selection, then ``ids`` are added (or removed)."""
    ids: list[int]
    add: bool = True
    clear: bool = False


@dataclass
class ObjectsMoved:
    """``items`` is a list of ``(id, transform)``."""
    items: list


@dataclass
class DeleteRequested:
    ids: list[int]


@dataclass
class DuplicateRequested:
    items: list


@dataclass
class HeightsChanged:
    """``cells`` is a list of ``(x, z, y)`` grid samples."""
    cells: list


@dataclass
class TexturesChanged:
    cells: list


@dataclass
class LandSelected:
    """``rects`` is a list of ``(xs, zs, xe, ze)`` in metres; ``clear`` empties the selection first."""
    rects: list
    clear: bool = False


def _items(data: np.ndarray) -> list:
    return [(int(r["id"]), from_matrix(r["m"])) for r in data]


def to_event(rec):
    """The event a viewer-to-editor record stands for (None for records that carry nothing)."""
    rid = rec.id
    if rid == VERSION:
        return ViewerVersion(rec.version)
    if rid == CURSOR:
        t = from_matrix(rec.matrix)
        return CameraMoved(tuple(float(v) for v in t[3]), t)
    if rid == SEL_CLEAR:
        return ObjectsSelected([], clear=True)
    if rid == SEL_OBJECT:
        return ObjectsSelected([rec.object_id], add=rec.add)
    if rid == SEL_MANY:
        return ObjectsSelected([int(i) for i in rec.data["id"]])
    if rid == MOVE:
        return ObjectsMoved([(rec.object_id, from_matrix(rec.matrix))])
    if rid == MOVE_MANY:
        return ObjectsMoved(_items(rec.data))
    if rid == DELETE:
        return DeleteRequested([int(i) for i in rec.data["id"]])
    if rid == DUPLICATE:
        return DuplicateRequested(_items(rec.data))
    if rid == SET_HEIGHT:
        return HeightsChanged([(rec.x, rec.z, rec.y)])
    if rid == HEIGHT_MANY:
        return HeightsChanged([(int(c["x"]), int(c["z"]), float(c["y"])) for c in rec.data])
    if rid == SET_TEXTURE:
        return TexturesChanged([(rec.x, rec.z, rec.texture)])
    if rid == LAND_CLEAR:
        return LandSelected([], clear=True)
    if rid == LAND_RECT:
        return LandSelected([(rec.xs, rec.zs, rec.xe, rec.ze)])
    if rid == LAND_MANY:
        return LandSelected([tuple(float(v) for v in r) for r in rec.data.tolist()])
    return None


# ------------------------------------------------------------------------------------------
# the link
# ------------------------------------------------------------------------------------------

#: private window message the viewer uses for the pipe hand-over (application base + 3803)
CONNECT_MESSAGE = 0x8000 + 3803
PIPE_BUFFER = 262144
#: heights per bulk record (what the reference editor uses)
BULK_CHUNK = 256000
CORNER_STRIP = 48       # land cells along z at x = 0 that always keep their ground material


class TerrainLink(_LinkBase):
    """A viewer driven like a terrain editor drives it."""

    KIND_ARGS = ("-scrDef=NO_GUI_INGAME",)

    def __init__(self, config=None):
        super().__init__(config)
        self._read = None            # our end of the viewer -> editor pipe
        self._write = None           # our end of the editor -> viewer pipe
        self._connected = threading.Event()
        self._events: list = []
        self._events_lock = threading.Lock()
        self._callbacks: dict[type, list] = {}
        self._reader: threading.Thread | None = None
        self._reader_error: BaseException | None = None
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self._stalled = False
        #: seconds a write may wait for the viewer to read (it reads nothing while it is busy)
        self.write_timeout = 60.0
        self.viewer_version: int | None = None
        self.camera: CameraMoved | None = None      # last cursor record received
        self.world_info: dict = {}
        self.handshake: list = []                   # (seconds since launch, wparam, lparam) of each hand-over call
        self.raw_log: list = []                     # every record received, newest last (bounded)

    # -- connecting -----------------------------------------------------------------------
    def _extra_launch_args(self) -> list[str]:
        return [f"-connect=pipe\\{self._msgwin.hwnd:x},{CONNECT_MESSAGE:x}"]

    def _before_launch(self) -> None:
        self._msgwin.on(CONNECT_MESSAGE, self._on_connect)

    def _on_connect(self, wparam: int, lparam: int) -> int:
        self.handshake.append((time.monotonic() - self.launch_time if self.launch_time else 0.0, wparam, lparam))
        if wparam == 0 and lparam == 0:
            return PIPE_BUFFER
        if self._read is not None:
            return 0                                  # a second pair: refuse, we are connected
        self._read, self._write = wparam, lparam
        self._connected.set()
        return 1

    def _wait_link(self, deadline: float) -> None:
        while not self._connected.wait(0.2):
            self._check()
            if time.monotonic() >= deadline:
                raise Timeout("the viewer never handed over its pipes "
                              f"(hand-over calls seen: {len(self.handshake)})")
        if self._reader is None:
            self._reader = threading.Thread(target=self._read_loop, name=f"pyarma-buldozer-pipe-{self.pid}",
                                            daemon=True)
            self._reader.start()

    def _teardown(self) -> None:
        self._stop.set()
        super()._teardown()
        reader, self._reader = self._reader, None
        if reader is not None and reader is not threading.current_thread():
            reader.join(2.0)
        from . import _win32
        for h in (self._read, self._write):
            if h:
                _win32.close_handle(h)
        self._read = self._write = None

    def _ask_quit(self) -> None:
        if self._write:
            self.send(Signal(QUIT))

    # -- pipe I/O -------------------------------------------------------------------------
    def _read_loop(self) -> None:
        from . import _win32
        buf = b""
        try:
            while not self._stop.is_set():
                try:
                    n = _win32.pipe_available(self._read)
                except OSError:
                    break                              # the viewer closed its end
                if n == 0:
                    self._stop.wait(0.02)
                    continue
                buf += _win32.pipe_read(self._read, n)
                records, buf = decode(buf)
                for rec in records:
                    self._dispatch(rec)
        except BaseException as e:  # noqa: BLE001 - surfaced by poll()
            self._reader_error = e

    def _dispatch(self, rec) -> None:
        self.raw_log.append(rec)
        if len(self.raw_log) > 2000:
            del self.raw_log[:1000]
        ev = to_event(rec)
        if ev is None:
            return
        if isinstance(ev, ViewerVersion):
            self.viewer_version = ev.version
        elif isinstance(ev, CameraMoved):
            self.camera = ev
        with self._events_lock:
            # a moving camera floods the pipe: keep only the newest position in a row
            if isinstance(ev, CameraMoved) and self._events and isinstance(self._events[-1], CameraMoved):
                self._events[-1] = ev
            else:
                self._events.append(ev)
        for cb in self._callbacks.get(type(ev), ()):
            try:
                cb(ev)
            except Exception:  # noqa: BLE001 - a callback must not kill the reader
                pass

    def send(self, *records) -> None:
        """Write records to the viewer (blocks while the viewer is busy and its pipe is full).

        Every record goes out in one write of its own: the viewer reads a payload with a single
        read and drops the link when that comes back short (observed with 64 KiB writes).
        """
        for r in records:
            self.send_bytes(encode(r))

    def send_bytes(self, data: bytes) -> None:
        from . import _win32
        self._check()
        if not self._write:
            raise NotRunning("the pipes are not connected yet (call wait_ready)")
        if self._stalled:
            raise Timeout("the viewer stopped reading the link earlier; close this link")
        with self._write_lock:
            try:
                _win32.pipe_write(self._write, data, self.write_timeout)
            except TimeoutError:
                self._stalled = True
                self._check()
                raise Timeout(f"the viewer did not read {len(data)} bytes within {self.write_timeout:.0f} s") from None
            except OSError as e:
                self._check()
                raise Lost(f"cannot write to the viewer: {e}") from None

    def poll(self) -> list:
        """Events received from the viewer since the last call."""
        if self._reader_error is not None:
            e, self._reader_error = self._reader_error, None
            if isinstance(e, BuldozerError):
                raise e
            raise ProtocolMismatch(f"reading from the viewer failed: {e!r}")
        with self._events_lock:
            out, self._events = self._events, []
        return out

    def on(self, event_type, callback) -> None:
        """Call ``callback(event)`` for every event of that class (on the reader thread)."""
        self._callbacks.setdefault(event_type, []).append(callback)

    def wait_event(self, event_type, timeout: float = 5.0):
        """Wait for the next event of a class; other events stay queued.  Raises :class:`Timeout`."""
        deadline = time.monotonic() + timeout
        while True:
            with self._events_lock:
                for i, ev in enumerate(self._events):
                    if isinstance(ev, event_type):
                        return self._events.pop(i)
            self._check()
            if time.monotonic() >= deadline:
                raise Timeout(f"no {event_type.__name__} from the viewer within {timeout:.0f} s")
            time.sleep(0.02)

    # -- loading a world ------------------------------------------------------------------
    #: objects sent without asking when ``region`` is None; above it a default region is cut
    AUTO_REGION_OBJECTS = 30000
    #: side of the default region in metres
    AUTO_REGION_SIZE = 1024.0

    @staticmethod
    def region_objects(world, region) -> np.ndarray:
        """Indices of the world's objects whose position lies in ``region`` = ``(x0, z0, x1, z1)`` metres."""
        if len(world.objects) == 0:
            return np.zeros(0, dtype=np.intp)
        pos = world.objects["transform"][:, 3, :]
        if region is None:
            return np.arange(len(world.objects))
        x0, z0, x1, z1 = region
        return np.flatnonzero((pos[:, 0] >= x0) & (pos[:, 0] < x1) & (pos[:, 2] >= z0) & (pos[:, 2] < z1))

    def default_region(self, world) -> tuple[float, float, float, float] | None:
        """None (everything) for small worlds, else the densest ``AUTO_REGION_SIZE`` square."""
        if len(world.objects) <= self.AUTO_REGION_OBJECTS:
            return None
        size = self.AUTO_REGION_SIZE
        pos = world.objects["transform"][:, 3, :]
        wx, wz = world.size
        nx, nz = max(1, int(wx // size)), max(1, int(wz // size))
        hist, _, _ = np.histogram2d(pos[:, 0], pos[:, 2], bins=(nx, nz), range=((0, nx * size), (0, nz * size)))
        hist[hist > self.AUTO_REGION_OBJECTS] = 0
        i, j = np.unravel_index(int(np.argmax(hist)), hist.shape)
        return (i * size, j * size, (i + 1) * size, (j + 1) * size)

    def load_world(self, world, config_name: str, *, region=None, progress=None, objects: bool = True,
                   textures: bool = True, texture_margin: float | None = 500.0, water: bool = False,
                   wait: bool = True, timeout: float = 300.0) -> dict:
        """Send a world to the viewer: the whole heightfield, and the objects inside ``region``.

        ``world`` is a :class:`pyarma.core.world.World`; ``config_name`` the ``CfgWorlds`` class
        the viewer takes lighting, clutter and so on from (``"ChernarusPlus"``).  ``region`` is
        ``(x0, z0, x1, z1)`` in metres; None sends every object of a small world and otherwise
        the square :meth:`default_region` picks.  World coordinates are never shifted: the
        whole heightfield always goes over (it is small), only objects are cropped.
        ``progress(stage, done, total)`` is called while sending.  With ``wait`` the call
        returns when the viewer has left its loading screen (it sends nothing when it is done,
        so this is read off the picture).  Returns counts and timings.

        With ``region`` only the ground materials within ``texture_margin`` metres of it are
        registered (each costs the viewer several milliseconds; a whole world takes minutes),
        plus a short strip at the map corner without which the viewer draws no ground at all;
        ground further away is drawn white.  ``texture_margin=None`` registers everything.

        Not honoured by the retail viewer (docs/formats/buldozer.md): ``water=True`` makes
        the viewer drop the link, so it raises :class:`Unsupported`.
        """
        if water:
            raise Unsupported("the viewer drops the link when sent a bulk water record")
        # Observed: the viewer must be awake while it loads and asleep afterwards - a load done
        # asleep, or a viewer kept awake after it, shows the objects as untextured boxes.
        self._wake(timeout)
        t0 = time.monotonic()
        heights = np.asarray(world.heights, dtype="<f4")
        nz, nx = heights.shape
        cell = float(world.cell_size)
        mat = world.material_index if textures else None
        if mat is not None and world.materials:
            tz, tx = mat.shape
        else:
            mat, (tz, tx) = None, (nz, nx)
        if region is None:
            region = self.default_region(world)
        idx = self.region_objects(world, region) if objects else np.zeros(0, dtype=np.intp)
        objs = world.objects[idx]
        used_models = np.unique(objs["model"]) if len(objs) else np.zeros(0, dtype=np.int32)
        if mat is not None:
            mat = np.asarray(mat, dtype="<i4").copy()
            mat[(mat < 0) | (mat >= len(world.materials))] = 0
            if region is not None and texture_margin is not None:
                # every registered ground material costs the viewer several milliseconds, so only
                # the land cells near the region get one; id 0 leaves a cell without ground
                lx, lz = cell * nx / tx, cell * nz / tz
                c0 = max(0, int((region[0] - texture_margin) // lx))
                c1 = min(tx, int(-(-(region[2] + texture_margin) // lx)))
                r0 = max(0, int((region[1] - texture_margin) // lz))
                r1 = min(tz, int(-(-(region[3] + texture_margin) // lz)))
                keep = np.zeros_like(mat, dtype=bool)
                keep[r0:r1, c0:c1] = True
                # The viewer works out the satellite tile size from the map corner: it counts how
                # far one satellite texture runs along z from cell (0, 0), twice.  With that strip
                # blank it finds no tiles and draws no ground anywhere, so the strip always keeps
                # its materials (observed: ground invisible without it, drawn with it).
                keep[:min(tz, CORNER_STRIP), 0] = True
                mat[~keep] = 0
            used_mats = np.unique(mat)
            used_mats = used_mats[used_mats > 0]
        else:
            used_mats = np.zeros(0, dtype=np.int32)

        def report(stage, done, total):
            if progress is not None:
                progress(stage, done, total)

        self.send(SetupRecord((tx, tz), (nx, nz), (cell * nx / tx, cell * nz / tz), config_name))
        self.send(CellRecord(LOAD_BEGIN, int(len(used_models)), int(len(objs)), 0.0, int(len(used_mats))))
        # 1. ground textures
        for n, mi in enumerate(used_mats):
            self.send(NamedRecord(REG_TEXTURE, int(mi), world.materials[int(mi)]))
            report("textures", n + 1, len(used_mats))
        # 2. heights, x outer / z inner
        flat = np.ascontiguousarray(heights.T).ravel()
        for start in range(0, flat.size, BULK_CHUNK):
            self.send(BlockRecord(BULK_HEIGHTS, flat[start:start + BULK_CHUNK]))
            report("heights", min(start + BULK_CHUNK, flat.size), flat.size)
        # 3. water (optional)
        if water:
            self.send(BlockRecord(BULK_WATER, np.concatenate([np.array([nx, nz, cell], dtype="<f4"),
                                                              np.zeros(nx * nz, dtype="<f4")])))
        # 4. texture ids
        if mat is not None:
            ids = np.ascontiguousarray(np.asarray(mat, dtype="<i4").T).ravel()
            for start in range(0, ids.size, BULK_CHUNK):
                self.send(BlockRecord(BULK_TEXTURES, ids[start:start + BULK_CHUNK]))
        # 5. objects
        t_obj = time.monotonic()
        if len(objs):
            names = [_name_bytes(m) for m in world.models]
            mats = np.zeros((len(objs), 4, 4), dtype="<f4")
            mats[:, :3, :] = objs["transform"].transpose(0, 2, 1)
            mats[:, 3, 3] = 1.0
            head = _I.pack(CREATE)
            for n in range(len(objs)):
                name = names[int(objs["model"][n])]
                self.send_bytes(head + _I.pack(76 + len(name)) + _I.pack(int(objs["id"][n])) + mats[n].tobytes()
                                + b"\0\0\0\0" + name + b"\0\0\0\0")
                if n % 512 == 511:
                    report("objects", n + 1, len(objs))
            report("objects", len(objs), len(objs))
        t_end = time.monotonic()
        self.send(Signal(LOAD_END))
        t_view = time.monotonic()
        if wait:
            self._wait_loaded(timeout)
        self._wake(0.5, exact=True)
        self.world_info = {
            "config": config_name, "region": region, "objects": int(len(objs)), "models": int(len(used_models)),
            "textures": int(len(used_mats)), "grid": (nx, nz), "cell_size": cell,
            "send_seconds": t_end - t0, "object_seconds": t_end - t_obj,
            "viewer_seconds": time.monotonic() - t_view if wait else None,
        }
        self._world = world
        return self.world_info

    def _wait_loaded(self, timeout: float) -> None:
        """Block until the viewer's loading screen (a nearly black picture) has come and gone."""
        from . import capture

        def loading() -> bool | None:
            try:
                img = capture.grab(self.hwnd, max_size=160)
            except capture.CaptureError:
                self._check()
                return None
            return bool((img.max(axis=2) < 24).mean() > 0.8)

        deadline = time.monotonic() + timeout
        seen = False
        appear_by = time.monotonic() + 3.0           # a small load can be over before we look
        while True:
            state = loading()
            if state:
                seen = True
            elif state is False and (seen or time.monotonic() >= appear_by):
                return
            if time.monotonic() >= deadline:
                raise Timeout(f"the viewer was still loading after {timeout:.0f} s")
            time.sleep(0.1)

    # -- editing --------------------------------------------------------------------------
    def create_object(self, id: int, model: str, transform) -> None:
        """Add an object.  ``transform`` as :func:`to_matrix` accepts it; ``id`` must be unused."""
        self.send(NamedRecord(CREATE, int(id), model, to_matrix(transform)))

    def move_objects(self, items) -> None:
        """Give objects new transforms: ``items`` is an iterable of ``(id, transform)``."""
        items = list(items)
        if not items:
            return
        if len(items) == 1:
            self.send(ObjectRecord(MOVE, int(items[0][0]), to_matrix(items[0][1])))
            return
        data = np.zeros(len(items), dtype=T_DTYPE)
        for n, (oid, tr) in enumerate(items):
            data[n]["id"] = int(oid)
            data[n]["m"] = to_matrix(tr)
        self.send(BlockRecord(MOVE_MANY, data))

    def destroy_object(self, id: int, position) -> None:
        """Remove an object; ``position`` is where it currently is (a transform or ``(x, y, z)``)."""
        self.send(ObjectRecord(DESTROY, int(id), to_matrix(position)))

    def set_heights(self, cells) -> None:
        """Change height samples: ``cells`` is an iterable of ``(x, z, y)`` (grid column, row, metres)."""
        cells = list(cells)
        if not cells:
            return
        data = np.zeros(len(cells), dtype=C_DTYPE)
        for n, (x, z, y) in enumerate(cells):
            data[n] = (int(x), int(z), float(y), 0)
        if len(cells) == 1:
            self.send(CellRecord(SET_HEIGHT, int(data[0]["x"]), int(data[0]["z"]), float(data[0]["y"]), 0))
        else:
            self.send(BlockRecord(HEIGHT_MANY, data))

    def set_texture(self, x: int, z: int, texture_id: int) -> None:
        """Give one land cell another registered ground texture."""
        self.send(CellRecord(SET_TEXTURE, int(x), int(z), 0.0, int(texture_id)))

    def set_camera(self, position, target=None) -> None:
        """Put the viewer's cursor/camera at ``position`` = ``(x, z)`` or ``(x, y, z)`` metres.

        The viewer only honours x and z: it keeps its own height above ground and its own
        orientation (see docs/formats/buldozer.md), so ``target`` cannot be honoured and raises
        :class:`Unsupported`.
        """
        if target is not None:
            raise Unsupported("the terrain link cannot aim the camera: the cursor record only carries x and z")
        p = [float(v) for v in position]
        x, y, z = (p[0], 0.0, p[1]) if len(p) == 2 else p
        self.send(ObjectRecord(CURSOR, 0, to_matrix((x, y, z))))

    def select_objects(self, ids, clear: bool = True) -> None:
        """Highlight objects as selected in the viewer."""
        ids = [int(i) for i in ids]
        recs = [Signal(SEL_CLEAR)] if clear else []
        if ids:
            data = np.zeros(len(ids), dtype=T_DTYPE)
            data["id"] = ids
            data["m"] = _IDENTITY
            recs.append(BlockRecord(SEL_MANY, data))
        if recs:
            self.send(*recs)

    def select_land(self, rects, clear: bool = True) -> None:
        """Highlight land rectangles ``(xs, zs, xe, ze)`` in metres."""
        rects = [tuple(float(v) for v in r) for r in rects]
        recs = [Signal(LAND_CLEAR)] if clear else []
        if rects:
            recs.append(BlockRecord(LAND_MANY, np.array(rects, dtype=R_DTYPE)))
        if recs:
            self.send(*recs)

    def export(self, path: str) -> None:
        """Ask the viewer to save its landscape to a file."""
        self.send(FileRecord(SAVE, str(path)))
