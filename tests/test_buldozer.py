"""Buldozer links: codec and layout tests that run anywhere, plus live tests against the viewer.

The live tests start the real viewer (a GUI program that takes the keyboard focus for a moment
and can move the mouse pointer), so they never run by default: set ``PYARMA_BULDOZER_LIVE=1``
to opt in.
"""
import os
import struct
import sys

import numpy as np
import pytest

from pyarma.buldozer import terrain as T
from pyarma.buldozer import ProtocolMismatch


# --------------------------------------------------------------------------------------------
# terrain link: records
# --------------------------------------------------------------------------------------------

def _same(a, b):
    assert type(a) is type(b)
    for k, v in vars(a).items():
        w = getattr(b, k)
        if isinstance(v, np.ndarray):
            assert v.dtype == w.dtype and v.shape == w.shape and v.tobytes() == w.tobytes(), k
        elif isinstance(v, float):
            assert v == pytest.approx(w), k
        else:
            assert v == w, k


def _matrix(seed=0):
    rng = np.random.default_rng(seed)
    m = np.eye(4, dtype=np.float32)
    m[:3, :] = rng.normal(size=(3, 4)).astype(np.float32)
    return m


def _samples():
    t = np.zeros(3, dtype=T.T_DTYPE)
    t["id"] = [5, 6, 7]
    t["m"] = [_matrix(i) for i in range(3)]
    return [
        T.Signal(T.QUIT), T.Signal(T.SEL_CLEAR), T.Signal(T.LOAD_END), T.Signal(T.LAND_CLEAR),
        T.SetupRecord((256, 256), (2048, 2048), (60.0, 60.0), "ChernarusPlus"),
        T.FileRecord(T.SAVE, r"P:\out\world.wrp"), T.FileRecord(T.FILE4, ""),
        T.ObjectRecord(T.CURSOR, 0, _matrix(1)), T.ObjectRecord(T.MOVE, 42, _matrix(2)),
        T.ObjectRecord(T.DESTROY, -3, _matrix(3)),
        T.SelectRecord(9, _matrix(4), True), T.SelectRecord(9, _matrix(4), False),
        T.NamedRecord(T.REG_TEXTURE, 7 | (2 << 24), r"dz\worlds\x\data\layers\p_000-000.rvmat"),
        T.NamedRecord(T.REG_OBJECT, 1, "a.p3d"),
        T.NamedRecord(T.CREATE, 123456, r"dz\structures\residential\houses\house_1w01.p3d", _matrix(5)),
        T.CellRecord(T.SET_HEIGHT, 10, 20, 31.5, 0), T.CellRecord(T.SET_TEXTURE, 1, 2, 0.0, 9),
        T.CellRecord(T.LOAD_BEGIN, 3, 4000, 0.0, 12),
        T.RectRecord(1.0, 2.0, 3.5, 4.5),
        T.VersionRecord(5),
        T.BlockRecord(T.MOVE_MANY, t), T.BlockRecord(T.SEL_MANY, t), T.BlockRecord(T.DUPLICATE, t),
        T.BlockRecord(T.DELETE, t[:0]),
        T.BlockRecord(T.LAND_MANY, np.array([(0, 0, 10, 10), (5, 5, 6, 6)], dtype=T.R_DTYPE)),
        T.BlockRecord(T.HEIGHT_MANY, np.array([(1, 2, 3.0, 0), (4, 5, 6.5, 0)], dtype=T.C_DTYPE)),
        T.BlockRecord(T.BULK_HEIGHTS, np.arange(7, dtype="<f4")),
        T.BlockRecord(T.BULK_TEXTURES, np.arange(5, dtype="<i4")),
        T.BlockRecord(T.BULK_WATER, np.arange(4, dtype="<f4")),
    ]


def test_structure_sizes():
    assert T.T_DTYPE.itemsize == 68 and T.S_DTYPE.itemsize == 72
    assert T.C_DTYPE.itemsize == 16 and T.R_DTYPE.itemsize == 16


def test_every_record_round_trips():
    samples = _samples()
    assert {s.id for s in samples} == set(T.RECORDS)        # every known id is exercised
    for rec in samples:
        out, rest = T.decode(T.encode(rec))
        assert rest == b"" and len(out) == 1
        _same(rec, out[0])


def test_exact_bytes_of_the_documented_layouts():
    assert T.encode(T.Signal(T.LOAD_END)) == struct.pack("<i", 18)
    assert T.encode(T.VersionRecord()) == struct.pack("<ii", 29, 5)
    assert T.encode(T.CellRecord(T.SET_HEIGHT, 3, 4, 2.5, 0)) == struct.pack("<iiifi", 11, 3, 4, 2.5, 0)
    assert T.encode(T.RectRecord(1, 2, 3, 4)) == struct.pack("<i4f", 24, 1, 2, 3, 4)
    b = T.encode(T.FileRecord(T.SAVE, "ab"))
    assert b == struct.pack("<ii", 3, 3) + b"ab\0"
    b = T.encode(T.SetupRecord((1, 2), (3, 4), (5.0, 6.0), "W"))
    assert b == struct.pack("<ii", 2, 29) + struct.pack("<4i2f", 1, 2, 3, 4, 5.0, 6.0) + b"W\0\0\0\0"
    m = _matrix(7)
    b = T.encode(T.NamedRecord(T.CREATE, 77, "x.p3d", m))
    assert struct.unpack_from("<ii", b) == (13, 76 + 5)
    assert struct.unpack_from("<i", b, 8) == (77,) and b[12:76] == m.tobytes()
    assert b[76:80] == b"\0\0\0\0" and b[80:] == b"x.p3d\0\0\0\0" and len(b) == 8 + 76 + 5
    b = T.encode(T.SelectRecord(1, m, True))
    assert len(b) == 4 + 72 and b[-4:] == b"\x01\0\0\0"
    b = T.encode(T.BlockRecord(T.BULK_HEIGHTS, [1.0, 2.0]))
    assert b == struct.pack("<iiff", 30, 2, 1.0, 2.0)


def test_stream_can_be_cut_anywhere():
    stream = b"".join(T.encode(r) for r in _samples())
    whole, rest = T.decode(stream)
    assert rest == b"" and len(whole) == len(_samples())
    for cut in list(range(0, 300)) + [len(stream) // 2, len(stream) - 1]:
        head, rest = T.decode(stream[:cut])
        tail, rest2 = T.decode(rest + stream[cut:])
        assert rest2 == b"" and len(head) + len(tail) == len(whole)
    # byte by byte, like a slow pipe
    got, buf = [], b""
    for i in range(0, len(stream), 7):
        recs, buf = T.decode(buf + stream[i:i + 7])
        got += recs
    assert buf == b"" and [r.id for r in got] == [r.id for r in whole]


def test_unknown_record_is_a_protocol_error():
    with pytest.raises(ProtocolMismatch):
        T.decode(struct.pack("<i", 999) + b"\0" * 8)
    good = T.encode(T.Signal(T.SEL_CLEAR))
    with pytest.raises(ProtocolMismatch):
        T.decode(good + struct.pack("<i", 5))                # id 5 is not a record
    with pytest.raises(ProtocolMismatch):
        T.decode(struct.pack("<ii", 30, -1))
    with pytest.raises(ValueError):
        T.encode(T.Signal(999))


def test_matrix_convention():
    tr = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [10, 20, 30]], dtype=np.float32)   # aside, up, dir, position
    m = T.to_matrix(tr)
    assert m.shape == (4, 4) and m[:3, 3].tolist() == [10, 20, 30] and m[3].tolist() == [0, 0, 0, 1]
    yaw = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0], [1, 2, 3]], dtype=np.float32)
    m = T.to_matrix(yaw)
    assert m[:3, 0].tolist() == [0, 0, -1] and m[:3, 2].tolist() == [1, 0, 0]          # columns = axes
    assert np.array_equal(T.from_matrix(m), yaw)
    assert T.to_matrix((1, 2, 3))[:3, 3].tolist() == [1, 2, 3]
    assert np.array_equal(T.to_matrix(m), m)
    with pytest.raises(ValueError):
        T.to_matrix(np.zeros((2, 2)))


def test_events():
    t = np.zeros(2, dtype=T.T_DTYPE)
    t["id"] = [3, 4]
    t["m"] = np.eye(4)
    t["m"][1, :3, 3] = (7, 8, 9)
    ev = T.to_event(T.ObjectRecord(T.CURSOR, 0, T.to_matrix((1, 2, 3))))
    assert isinstance(ev, T.CameraMoved) and ev.position == (1.0, 2.0, 3.0)
    assert T.to_event(T.Signal(T.SEL_CLEAR)) == T.ObjectsSelected([], clear=True)
    assert T.to_event(T.SelectRecord(5, add=False)) == T.ObjectsSelected([5], add=False)
    assert T.to_event(T.BlockRecord(T.SEL_MANY, t)).ids == [3, 4]
    moved = T.to_event(T.BlockRecord(T.MOVE_MANY, t))
    assert isinstance(moved, T.ObjectsMoved) and moved.items[1][0] == 4 and moved.items[1][1][3].tolist() == [7, 8, 9]
    assert T.to_event(T.BlockRecord(T.DELETE, t)) == T.DeleteRequested([3, 4])
    assert isinstance(T.to_event(T.BlockRecord(T.DUPLICATE, t)), T.DuplicateRequested)
    assert T.to_event(T.CellRecord(T.SET_HEIGHT, 1, 2, 3.0)) == T.HeightsChanged([(1, 2, 3.0)])
    cells = np.array([(1, 2, 3.0, 0)], dtype=T.C_DTYPE)
    assert T.to_event(T.BlockRecord(T.HEIGHT_MANY, cells)) == T.HeightsChanged([(1, 2, 3.0)])
    assert T.to_event(T.Signal(T.LAND_CLEAR)) == T.LandSelected([], clear=True)
    assert T.to_event(T.RectRecord(1, 2, 3, 4)) == T.LandSelected([(1.0, 2.0, 3.0, 4.0)])
    assert T.to_event(T.VersionRecord(5)) == T.ViewerVersion(5)
    assert T.to_event(T.Signal(T.QUIT)) is None


def test_region_selection():
    from pyarma.core.world import World, make_objects
    o = make_objects(4)
    o["transform"][:, 3, 0] = [10, 50, 90, 130]
    o["transform"][:, 3, 2] = [10, 50, 90, 130]
    w = World(cell_size=10.0, heights=np.zeros((16, 16), dtype=np.float32), objects=o)
    assert T.TerrainLink.region_objects(w, (40, 40, 100, 100)).tolist() == [1, 2]
    assert T.TerrainLink.region_objects(w, None).tolist() == [0, 1, 2, 3]


# --------------------------------------------------------------------------------------------
# model link: shared-memory layouts (32-bit fields, as the retail viewer reads them)
# --------------------------------------------------------------------------------------------

def test_object_link_layouts():
    from pyarma.buldozer import object as O
    b = O.pack_show(0x1234, b"ODOL....", "a\\b.p3d", phase=0.25)
    assert struct.unpack_from("<IffI", b) == (0x1234, 0.0, 0.25, 8)
    assert b[16:24] == b"ODOL...." and b[24:] == b"a\\b.p3d\0"
    assert struct.unpack_from("<f", O.pack_show(0, b"", "x"), 8)[0] == -1.0        # default: leave the phase alone
    b = O.pack_controller(0x55, "doors1", 0.5)
    assert struct.unpack_from("<Iifff", b) == (0x55, 1, 0.5, 0.0, 0.0) and b[20:] == b"doors1\0"
    assert O.unpack_controller(struct.pack("<Iifff", 1, 1, 0.5, -1.0, 2.0)) == (0.5, -1.0, 2.0)
    b = O.pack_environment(7, overcast=0.5, fog=0.25, wind=0.75, eye_accom=1.0, time_of_day=43200)
    assert len(b) == 52
    assert struct.unpack_from("<Ii4fI", b) == (7, 1, 0.5, 0.25, 0.75, 1.0, 43200)
    e = O.unpack_environment(b)
    assert (e.overcast, e.fog, e.wind, e.eye_accom, e.time, e.clock) == (0.5, 0.25, 0.75, 1.0, 43200, "12:00:00")
    b = O.pack_material(9, "a.rvmat", b"xyz")
    assert struct.unpack_from("<IIII", b) == (9, 3, 0, 3) and b[16:] == b"xyza.rvmat\0"


def test_png_and_sheets(tmp_path):
    from pyarma.buldozer import capture
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    img[:, :30] = (255, 0, 0)
    p = capture.save_png(img, tmp_path / "a.png")
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == (60, 40)
    try:
        from PIL import Image
        assert np.array_equal(np.asarray(Image.open(p)), img)
    except ImportError:
        pass
    assert capture.is_blank(np.full((4, 4, 3), 9, dtype=np.uint8)) and not capture.is_blank(img)
    assert capture.difference(img, img) == 0.0 and capture.difference(img, 255 - img) == 1.0
    assert capture.resize(img, 30).shape == (20, 30, 3) and capture.resize(img, 100) is img
    sheet = capture.contact_sheet([img] * 5, cols=3)
    assert sheet.shape[0] > 80 and sheet.shape[1] > 180
    rec = capture.Recording([img, 255 - img, img], [0.0, 0.1, 0.2], fps=10)
    assert rec.sheet(3, 3).ndim == 3 and len(rec) == 3 and rec.duration == 0.2
    out = rec.save(tmp_path / "r.mp4")                 # falls back to GIF, or to a PNG folder
    assert out.exists() and (out.suffix == ".gif" or out.is_dir() or out.suffix == ".mp4")


# --------------------------------------------------------------------------------------------
# live: the real viewer
# --------------------------------------------------------------------------------------------

def _config():
    if sys.platform != "win32" or os.environ.get("PYARMA_BULDOZER_LIVE") != "1":
        pytest.skip("live viewer tests are opt-in: set PYARMA_BULDOZER_LIVE=1")
    from pyarma.buldozer import BuldozerConfig, BuldozerError
    try:
        cfg = BuldozerConfig.detect()
    except BuldozerError as e:
        pytest.skip(str(e))
    cfg.allow_focus = os.environ.get("PYARMA_BULDOZER_ALLOW_FOCUS") == "1"
    return cfg


HOUSE = r"dz\structures\residential\houses\house_1w01.p3d"


def _undisturbed(link):
    d = link.disturbance()
    assert d["background"] and d["restore_failures"] < 50, d
    return d


@pytest.mark.data
def test_live_object_link():
    from pyarma.buldozer import ObjectLink, Unsupported, _win32
    cfg = _config()
    if not (cfg.workdir / HOUSE).exists():
        pytest.skip("vanilla model not on the work drive")
    before = _win32.cursor_state()
    with ObjectLink(cfg) as link:
        assert link.is_alive() and link.hwnd and link.pid
        took = link.show(HOUSE)
        assert took < 60 and "doors1" in link.controllers
        closed = link.screenshot(stable=True)
        assert closed.shape == (cfg.size[1], cfg.size[0], 3) and closed.std() > 10
        assert link.set_controller("doors1", 1.0) == (0.0, 1.0)
        opened = link.screenshot(stable=True)
        from pyarma.buldozer import capture
        assert capture.difference(closed, opened) > 0.0005          # the door moved
        t0 = link.time_of_day()
        assert abs(link.advance_time(3600) - (t0 + 3600)) < 30
        with pytest.raises(Unsupported):
            link.set_environment(time="23:00")
        link.set_environment(overcast=1.0)
        assert link.environment().overcast == 1.0
        _undisturbed(link)
        assert _win32.cursor_state()[1] == before[1]                # the pointer's clip rectangle is untouched
    assert not link.is_alive()


@pytest.mark.data
def test_live_terrain_link(tmp_path):
    from pyarma.buldozer import TerrainLink
    from pyarma.core.world import World, make_objects
    cfg = _config()
    if not (cfg.workdir / HOUSE).exists():
        pytest.skip("vanilla model not on the work drive")
    heights = np.full((64, 64), 20.0, dtype=np.float32)
    heights[30:34, 30:34] = 25.0
    o = make_objects(2)
    o["id"] = [1, 2]
    o["transform"][:, 3] = [(200, 24, 200), (230, 24, 200)]
    world = World(cell_size=7.5, heights=heights, models=[HOUSE], objects=o)
    with TerrainLink(cfg) as link:
        assert link.viewer_version == 5 or link.wait_event(__import__("pyarma.buldozer.terrain", fromlist=["x"]).ViewerVersion, 15)
        info = link.load_world(world, "ChernarusPlus")
        assert info["objects"] == 2 and info["grid"] == (64, 64)
        link.set_camera((215, 200))
        a = link.screenshot(stable=True)
        assert a.std() > 5
        link.create_object(3, HOUSE, (215, 30, 215))
        link.move_objects([(1, (200, 40, 200))])
        link.destroy_object(2, (230, 24, 200))
        link.set_heights([(31, 31, 33.0)])
        out = link.profile / "pyarma_test_export.wrp"
        out.unlink(missing_ok=True)
        link.export(str(out))
        import time
        deadline = time.monotonic() + 20
        while not out.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1.0)
        assert out.exists(), "the viewer wrote no landscape file"
        from pyarma.core.wrp import read_wrp
        back = read_wrp(out)
        assert back.heights.shape == (64, 64) and back.cell_size == pytest.approx(7.5)
        assert back.heights[31, 31] == pytest.approx(33.0) and back.heights[0, 0] == pytest.approx(20.0)
        assert back.heights[30, 33] == pytest.approx(25.0)
        ys = sorted(round(float(y)) for y in back.objects["transform"][:, 3, 1])
        assert len(back.objects) == 2 and ys == [30, 40]            # one created, one moved, one destroyed
        _undisturbed(link)
        out.unlink(missing_ok=True)


def test_package_never_writes_the_mouse():
    """The user's pointer belongs to the user: nothing here may move it, confine it or inject
    mouse or keyboard input, and no window may be made to follow it."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    files = list((root / "src" / "pyarma" / "buldozer").glob("*.py")) + [root / "tools" / "buldozer_demo.py"]
    assert len(files) >= 6
    forbidden = re.compile(r"\b(SetCursorPos|SetPhysicalCursorPos|mouse_event|keybd_event|SendInput|ClipCursor|"
                           r"SetCapture|BlockInput)\b")
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = forbidden.search(line.replace("GetClipCursor", ""))
            assert not m, f"{f.name}:{n}: {m.group(0)} is not allowed in pyarma.buldozer"
