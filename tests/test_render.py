"""Renderer tests.  They need a wgpu adapter and (mostly) the Capraia data; both are skipped cleanly."""
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import data_path
from pyarma.render import cache as rcache
from pyarma.render.camera import (Camera, aabbs_in_frustum, frustum_planes, look_at, spheres_in_frustum,
                                  sun_direction)

CASTLE = (5290.0, 8960.0)           # the fortress on the north-west hill of Capraia
HOUSE = "dz\\structures\\residential\\houses\\house_1w01.p3d"


# ---- pure numpy pieces (always run) -------------------------------------------------

def test_look_at_is_left_handed_engine_space():
    v = look_at([0, 0, 0], [0, 0, 10])
    np.testing.assert_allclose(v @ [1, 2, 3, 1], [1, 2, 3, 1], atol=1e-12)      # +z forward, +x right, +y up
    top = Camera.top_down(100, 200, 50, aspect=1.0)
    m = top.view_proj()
    east = m @ [150, 0, 200, 1]
    north = m @ [100, 0, 250, 1]
    np.testing.assert_allclose(east[:2] / east[3], [1, 0], atol=1e-9)           # east = right edge
    np.testing.assert_allclose(north[:2] / north[3], [0, 1], atol=1e-9)         # north = top edge


def test_frustum_culling():
    cam = Camera(position=[0, 0, 0], target=[0, 0, 1], fov=60, near=1, far=100, aspect=1.0)
    planes = frustum_planes(cam.view_proj())
    centers = np.array([[0, 0, 50], [0, 0, -50], [0, 0, 150], [200, 0, 50], [0, 0, 101.5]], float)
    assert spheres_in_frustum(planes, centers, np.ones(5)).tolist() == [True, False, False, False, False]
    assert spheres_in_frustum(planes, centers, np.full(5, 2.0)).tolist() == [True, False, False, False, True]
    lo = np.array([[-1, -1, 10], [-1, -1, -20], [500, 0, 10]], float)
    assert aabbs_in_frustum(planes, lo, lo + 2).tolist() == [True, False, False]
    x0, z0, x1, z1 = cam.ground_bounds()
    assert z0 == pytest.approx(1.0) and z1 == pytest.approx(100.0) and x1 == pytest.approx(-x0)
    assert np.linalg.norm(sun_direction(10, 20)) == pytest.approx(1.0)


def test_pack_roundtrip(tmp_path):
    arrays = {"a": np.arange(10, dtype=np.float32).reshape(2, 5), "b": np.array([1, 2, 3], np.uint8),
              "empty": np.zeros((0, 3), np.uint32)}
    rcache.write_pack(tmp_path / "x.pack", {"name": "x", "n": 3}, arrays)
    meta, out = rcache.read_pack(tmp_path / "x.pack")
    assert meta == {"name": "x", "n": 3}
    for k, v in arrays.items():
        assert out[k].dtype == v.dtype and out[k].shape == v.shape and np.array_equal(out[k], v)


def test_procedural_color():
    assert rcache.procedural_color("#(argb,8,8,3)color(0.5,0.25,1,1.0,co)") == (0.5, 0.25, 1.0, 1.0)
    assert rcache.procedural_color("a\\b_co.paa") is None


def test_satellite_bmp_and_mips(tmp_path, monkeypatch):
    """A synthetic bottom-up 24-bit BMP: regions come back south-first as RGBA, mips are box filtered."""
    import struct
    monkeypatch.setenv("PYARMA_CACHE_DIR", str(tmp_path / "cache"))
    w = h = 8
    px = np.zeros((h, w, 3), np.uint8)             # file order: bottom row first, B G R
    px[0, :, 2] = 255                               # southern row red
    px[7, :, 0] = 255                               # northern row blue
    px[:, 0, 1] = 200                               # western column has green
    bmp = tmp_path / "sat.bmp"
    bmp.write_bytes(b"BM" + struct.pack("<IHHI", 54 + px.size, 0, 0, 54)
                    + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, px.size, 0, 0, 0, 0) + px.tobytes())
    sat = rcache.Satellite(bmp, levels=3)
    full = sat.region(0, 0, 0, 8, 8)
    assert full.shape == (8, 8, 4) and (full[..., 3] == 255).all()
    assert full[0, 3].tolist() == [255, 0, 0, 255]          # row 0 = south = red
    assert full[7, 3].tolist() == [0, 0, 255, 255]
    assert full[3, 0, 1] == 200
    assert sat.region(0, 2, 0, 4, 1).shape == (1, 2, 4)
    half = sat.region(1, 0, 0, 4, 4)
    assert half.shape == (4, 4, 4)
    assert half[0, 2, 0] in (127, 128)                      # red row averaged with a black row
    assert sat.has_mips()
    assert sat.region(2, 0, 0, 2, 2).shape == (2, 2, 4)


def test_cache_keys_include_bank_identity(tmp_path, monkeypatch):
    """The same game path served by two different banks must not share a cache entry."""
    from test_pbo_vfs import build_pbo
    from pyarma.core.vfs import FileSystem
    monkeypatch.setenv("PYARMA_CACHE_DIR", str(tmp_path / "cache"))
    loose = tmp_path / "root" / "my" / "addon"
    loose.mkdir(parents=True)
    (loose / "m.p3d").write_bytes(b"loose")
    pbo = tmp_path / "addon.pbo"
    pbo.write_bytes(build_pbo({"m.p3d": (b"packed", False)}))
    fs_dir, fs_pbo = FileSystem(), FileSystem()
    fs_dir.mount_dir(tmp_path / "root")
    fs_pbo.mount(pbo)
    a = rcache.ModelStore(fs_dir)._cache_file("model", "my\\addon\\m.p3d")
    b = rcache.ModelStore(fs_pbo)._cache_file("model", "my\\addon\\m.p3d")
    assert a != b and a.parent == b.parent
    assert rcache.ModelStore(fs_pbo)._cache_file("model", "MY/ADDON/M.P3D") == b     # same entry, same key
    assert rcache.ModelStore(fs_pbo)._cache_file("model", "my\\addon\\other.p3d") is None
    # rewriting the PBO (new size/mtime) invalidates the key
    fs_pbo.close()
    pbo.write_bytes(build_pbo({"m.p3d": (b"packed again", False)}))
    fs2 = FileSystem([pbo])
    assert rcache.ModelStore(fs2)._cache_file("model", "my\\addon\\m.p3d") != b
    fs2.close()


def test_shot_list_formats(tmp_path):
    from pyarma.render.shots import load_shot_list, sun_from_time
    j = tmp_path / "s.json"
    j.write_text(json.dumps({"defaults": {"world": "W", "size": "64x64"},
                             "shots": [{"campos": [0, 1, 2], "lookat": [3, 4, 5], "out": "a.png"}]}))
    assert load_shot_list(j) == [{"world": "W", "size": "64x64", "campos": [0, 1, 2], "lookat": [3, 4, 5],
                                  "out": "a.png"}]
    c = tmp_path / "s.csv"
    c.write_text("kind,model,campos,lookat,out,lod\nobject,a\\b.p3d,1 2 3,0 0 0,b.png,1\n")
    assert load_shot_list(c) == [{"kind": "object", "model": "a\\b.p3d", "campos": "1 2 3", "lookat": "0 0 0",
                                  "out": "b.png", "lod": "1"}]
    noon, evening = sun_from_time(12), sun_from_time(18)
    assert noon[1] > 0.8 and noon[2] < 0          # high, in the south
    assert evening[0] < -0.9 and evening[1] < 0.2  # low, in the west


# ---- GPU fixtures ---------------------------------------------------------------------

@pytest.fixture(scope="session")
def session(tmp_path_factory):
    pytest.importorskip("wgpu")
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession()
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001 - no adapter on this machine
        pytest.skip(f"no usable wgpu adapter: {e}")
    yield s
    s.close()


@pytest.fixture(scope="session")
def capraia(session, capraia_dir):
    return str(capraia_dir)


def _not_blank(img):
    assert img.dtype == np.uint8
    assert img[..., :3].std() > 8.0
    assert len(np.unique(img[::7, ::7, :3].reshape(-1, 3), axis=0)) > 50


# ---- world renders -----------------------------------------------------------------------

def test_capraia_area_render(session, capraia, tmp_path):
    out = tmp_path / "area.png"
    full = session.area(capraia, CASTLE, 150.0, cam="top", size=(640, 480), out=str(out), ids=True, depth=True)
    from PIL import Image
    with Image.open(out) as im:
        assert im.size == (640, 480)
        assert np.array_equal(np.asarray(im), full.color[..., :3])
    assert full.color.shape == (480, 640, 4)
    _not_blank(full.color)
    assert full.stats["terrain_chunks"] >= 1 and full.stats["objects_drawn"] > 50

    bare = session.area(capraia, CASTLE, 150.0, cam="top", size=(640, 480), objects=False, ids=True)
    _not_blank(bare.color)
    assert (bare.ids == 0).all()
    changed = np.abs(full.color.astype(int) - bare.color.astype(int)).sum(-1) > 30
    assert 0.01 < changed.mean() < 0.9             # objects change part of the picture, not all of it
    # the object-id buffer marks exactly the pixels where objects were drawn over the terrain
    assert ((full.ids > 0) | ~changed).mean() > 0.97

    # ids are indices into world.objects, and they are objects that really are in that area
    world = session.renderer.world
    seen = full.object_ids()
    assert seen.size > 20
    pos = world.positions[seen]
    assert np.all(np.abs(pos[:, 0] - CASTLE[0]) < 260) and np.all(np.abs(pos[:, 2] - CASTLE[1]) < 220)
    names = {world.models[i].lower() for i in world.objects["model"][seen]}
    assert any("castle" in n for n in names)
    # known objects: every castle bastion within 100 m of the centre is visible from above
    bastion = [i for i, m in enumerate(world.models) if m.lower().endswith("a_castle_bastion.p3d")]
    near = np.flatnonzero((world.objects["model"] == bastion[0])
                          & (np.hypot(world.positions[:, 0] - CASTLE[0], world.positions[:, 2] - CASTLE[1]) < 100))
    assert near.size >= 4 and set(near.tolist()) <= set(seen.tolist())

    assert full.depth.shape == (480, 640)
    assert 0.0 < float(full.depth.min()) < float(full.depth.max()) <= 1.0


def test_capraia_boxes_mode_differs_from_meshes(session, capraia):
    mesh = session.area(capraia, CASTLE, 120.0, cam="top", size=(320, 240))
    boxes = session.area(capraia, CASTLE, 120.0, cam="top", size=(320, 240), boxes=True)
    _not_blank(boxes.color)
    assert np.abs(mesh.color.astype(int) - boxes.color.astype(int)).mean() > 0.5


def test_capraia_shot_is_deterministic(session, capraia, tmp_path):
    kw = dict(campos=(5100, 330, 8750), lookat=(5290, 262, 8960), size=(480, 270), max_distance=2500.0)
    a = session.terrain(capraia, out=str(tmp_path / "a.png"), **kw)
    b = session.terrain(capraia, out=str(tmp_path / "b.png"), **kw)
    assert a.color.shape == (270, 480, 4)
    _not_blank(a.color)
    assert np.array_equal(a.color, b.color)
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    # a different sun or camera gives a different picture
    c = session.terrain(capraia, time_of_day=18.5, **kw)
    assert np.abs(a.color.astype(int) - c.color.astype(int)).mean() > 1.0
    d = session.terrain(capraia, campos=(5500, 300, 9300), lookat=(5290, 262, 8960), size=(480, 270))
    assert np.abs(a.color.astype(int) - d.color.astype(int)).mean() > 5.0
    for key in ("data_load", "gpu_wait", "render", "png_write", "shot_total"):
        assert key in a.timings


def test_world_cache_matches_direct_load(capraia_dir, capraia_tb):
    cached = rcache.load_world(capraia_dir, source="tb")
    again = rcache.load_world(capraia_dir, source="tb")   # second call is served from the cache
    for w in (cached, again):
        assert len(w.objects) == len(capraia_tb.objects) == 188323
        assert w.models == capraia_tb.models
        assert np.array_equal(np.asarray(w.heights), capraia_tb.heights)
        assert np.array_equal(np.asarray(w.objects["transform"]), capraia_tb.objects["transform"])
        assert w.meta["satellite"].lower().endswith("satellite.bmp")
        assert w.meta["normals"].shape == (1024, 1024, 3)


def test_world_directory_prefers_its_wrp(session, capraia_dir, capraia_wrp):
    """A project directory is loaded from its .wrp (what the game uses); TB exports on request."""
    from pyarma.render.shots import ShotSession
    auto = rcache.load_world(capraia_dir)
    assert auto.meta["format"] in ("8WVR", "1WZD")
    assert len(auto.objects) == len(capraia_wrp.objects)
    assert np.array_equal(np.asarray(auto.objects["transform"][::997]), capraia_wrp.objects["transform"][::997])
    assert auto.meta["satellite"].lower().endswith("satellite.bmp")
    tb_world = rcache.load_world(capraia_dir, source="tb")
    assert "format" not in tb_world.meta and tb_world.meta.get("xll") == 200000.0
    assert rcache.find_wrp(capraia_dir).name.lower() == "isoladicapraia.wrp"
    assert rcache.find_wrp(capraia_dir / "source") is None
    assert "format" not in rcache.load_world(capraia_dir / "source").meta     # no .wrp there: TB exports
    with pytest.raises(FileNotFoundError):
        rcache.load_world(capraia_dir / "source", source="wrp")
    with pytest.raises(ValueError):
        rcache.load_world(capraia_dir, source="nope")
    # both sources describe the same place
    a = session.area(str(capraia_dir), CASTLE, 150.0, cam="top", size=(320, 240))
    with ShotSession(fs=session.fs, eager_gpu=False, world_source="tb") as tb_session:
        tb_session.renderer.gpu = session.renderer.gpu
        b = tb_session.area(str(capraia_dir), CASTLE, 150.0, cam="top", size=(320, 240))
        assert "format" not in tb_session.renderer.world.meta
    _not_blank(b.color)
    assert np.abs(a.color.astype(int) - b.color.astype(int)).mean() < 6.0


# ---- model renders -----------------------------------------------------------------------

def test_dayz_object_shot(session, tmp_path):
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    out = tmp_path / "house.png"
    res = session.object(HOUSE, size=(640, 480), out=str(out), ids=True)
    from PIL import Image
    with Image.open(out) as im:
        assert im.size == (640, 480)
    _not_blank(res.color)
    covered = (res.ids == 1).mean()
    assert 0.08 < covered < 0.9                       # the house is framed, on a plain background
    assert res.stats["lods"] == 3 and res.stats["triangles"] == 16432
    again = session.object(HOUSE, size=(640, 480))
    assert np.array_equal(res.color, again.color)

    # explicit camera, another LOD, wireframe and untextured variants all work and differ
    cam = dict(campos=(14, 9, -16), lookat=(0, 3, -2.5), size=(320, 240))
    base = session.object(HOUSE, **cam)
    lod2 = session.object(HOUSE, lod=2, **cam)
    wire = session.object(HOUSE, wireframe=True, **cam)
    flat = session.object(HOUSE, textures=False, **cam)
    assert lod2.stats["triangles"] < base.stats["triangles"]
    for other in (lod2, wire, flat):
        _not_blank(other.color) if other is not flat else None
        assert np.abs(base.color.astype(int) - other.color.astype(int)).mean() > 0.3


def test_object_shot_from_os_path_and_pbo(session, tmp_path):
    # raw OS path
    p = data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    res = session.object(str(p), size=(320, 240), ids=True)
    assert (res.ids == 1).mean() > 0.03
    # the same model through a mounted PBO only (no P: root)
    from conftest import A2_ROOT
    pbo = A2_ROOT / "Common" / "PLANTS_PMC.PBO"
    if not pbo.exists():
        pytest.skip("OA PBO not available")
    from pyarma.render.shots import ShotSession
    # the bush borrows its trunk texture from plants_e, so mount that bank too
    extra = A2_ROOT / "Expansion" / "Addons" / "plants_e.pbo"
    mounts = [str(pbo)] + ([str(extra)] if extra.exists() else [])
    with ShotSession(mounts=mounts, root=None, eager_gpu=False) as s2:
        s2.renderer.gpu = session.renderer.gpu
        res2 = s2.object("ca\\plants_pmc\\bush\\b_hip2s_pmc.p3d", size=(320, 240), ids=True)
        assert s2.renderer.store.errors == {}
    assert np.abs(res.color.astype(int) - res2.color.astype(int)).mean() < 1.0


def test_missing_model_raises(session):
    with pytest.raises(FileNotFoundError):
        session.object("no\\such\\model.p3d", size=(64, 64))


def test_batch_reuses_session(session, capraia, tmp_path):
    shots = [
        {"kind": "terrain", "world": capraia, "campos": [5100, 330, 8750], "lookat": [5290, 262, 8960],
         "size": "320x180", "out": "t0.png"},
        {"kind": "area", "world": capraia, "center": [5290, 8960], "radius": 100, "size": "200x200", "out": "t1.png"},
        {"kind": "object", "model": HOUSE, "size": "200x150", "out": "sub/o.png", "lod": "1"},
        {"kind": "object", "model": "missing\\thing.p3d", "out": "bad.png"},
    ]
    f = tmp_path / "shots.json"
    f.write_text(json.dumps(shots))
    recs = session.batch(str(f), out_dir=str(tmp_path / "out"))
    assert [r["ok"] for r in recs] == [True, True, True, False]
    assert "FileNotFoundError" in recs[3]["error"]
    from PIL import Image
    for name, size in (("t0.png", (320, 180)), ("t1.png", (200, 200)), ("sub/o.png", (200, 150))):
        with Image.open(tmp_path / "out" / name) as im:
            assert im.size == size
            _not_blank(np.asarray(im))
    assert not (tmp_path / "out" / "bad.png").exists()


def test_cli_shot_object_subprocess(tmp_path):
    """The real command line, in a fresh process (also covers process start-up and PNG writing)."""
    pytest.importorskip("wgpu")
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    out = tmp_path / "cli.png"
    res = subprocess.run([sys.executable, "-m", "pyarma.cli", "shot", "object", "--model", HOUSE, "--size", "320x240",
                          "--out", str(out), "--timings"], capture_output=True, text=True, timeout=300)
    if res.returncode != 0 and "adapter" in (res.stderr or "").lower():
        pytest.skip("no usable wgpu adapter")
    assert res.returncode == 0, res.stderr[-500:]
    info = json.loads(res.stdout[res.stdout.index("{"):])
    assert info["stats"]["triangles"] == 16432
    from PIL import Image
    with Image.open(out) as im:
        assert im.size == (320, 240)
        _not_blank(np.asarray(im))


def test_viewers_open_and_close(session, capraia):
    """Open each interactive viewer for a few frames (needs a desktop session)."""
    pytest.importorskip("rendercanvas")
    pytest.importorskip("glfw")
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    from pyarma.render.viewer import view_object, view_terrain
    try:
        r = view_object(session, HOUSE, size=(320, 240), frames=4)
    except Exception as e:      # noqa: BLE001 - headless CI: no window system
        pytest.skip(f"cannot open a window: {e}")
    assert r["frames"] == 4
    r = view_terrain(session, capraia, campos=(5100, 330, 8750), lookat=(5290, 262, 8960), size=(320, 240), frames=4)
    assert r["frames"] == 4
