"""Binarized worlds (OPRW): quadtree grids, synthetic v32 file, ChernarusPlus and Enoch."""
import struct

import numpy as np
import pytest

from conftest import data_path
from pyarma.core import wrp
from pyarma.core.io import BinaryReader, lzo1x_compress_literal

CHERNO = ("DZ", "worlds", "chernarusplus", "world", "ChernarusPlus.wrp")
ENOCH = ("DZ", "worlds", "enoch", "world", "enoch.wrp")
CHERNOGORSK = (6650.0, 2600.0)


# ---- quadtree ---------------------------------------------------------------------------

def test_quadtree_single_leaf():
    r = BinaryReader(b"\x00" + struct.pack("<hh", 7, 9) + b"rest")
    g = wrp.read_quadtree(r, 4, 4, "<i2", 2, 1)
    assert g.shape == (4, 4) and g[:, 0].tolist() == [7] * 4 and g[:, 1].tolist() == [9] * 4
    assert g[0].tolist() == [7, 9, 7, 9]
    assert r.peek(4) == b"rest"


def test_quadtree_node_with_nested_child():
    # 16 x 16 grid of i32 (1 x 1 tiles): two levels.  Root node: child 5 is a node, the rest leaves.
    out = bytearray(b"\x01" + struct.pack("<H", 1 << 5))
    for i in range(16):
        if i == 5:
            out += struct.pack("<H", 0)
            for k in range(16):
                out += struct.pack("<i", 1000 + k)
        else:
            out += struct.pack("<i", i)
    r = BinaryReader(bytes(out) + b"!")
    g = wrp.read_quadtree(r, 16, 16, "<i4", 1, 1)
    assert r.peek(1) == b"!"
    # child i covers columns (i % 4) * 4 .. +4 and rows (i // 4) * 4 .. +4
    assert (g[0:4, 0:4] == 0).all() and (g[0:4, 12:16] == 3).all() and (g[12:16, 0:4] == 12).all()
    assert (g[8:12, 4:8] == 9).all()
    inner = g[4:8, 4:8]
    assert inner[0].tolist() == [1000, 1001, 1002, 1003] and inner[3, 3] == 1015 and inner[1, 0] == 1004


def test_quadtree_tile_and_padding():
    # 4 x 4 grid of u8 with 2 x 2 tiles: the tree covers 8 x 8, the surplus is dropped
    out = bytearray(b"\x01" + struct.pack("<H", 0))
    for i in range(16):
        out += bytes([i, i + 100, i + 50, i + 150])
    g = wrp.read_quadtree(BinaryReader(bytes(out)), 4, 4, "u1", 2, 2)
    assert g[0, :].tolist() == [0, 100, 1, 101] and g[1, :].tolist() == [50, 150, 51, 151]
    assert g[2, :].tolist() == [4, 104, 5, 105]
    with pytest.raises(wrp.WrpError):
        wrp.read_quadtree(BinaryReader(b"\x00" + bytes(4)), 4, 4, "<i2", 1, 1)


# ---- synthetic file -----------------------------------------------------------------------

def build_oprw32(heights, objects, big: bool = False):
    th, tw = heights.shape
    land = 4
    out = bytearray(b"OPRW" + struct.pack("<I", 32) + bytes.fromhex("30464e450100000000"))
    out += struct.pack("<4If", land, land, tw, th, 10.0)
    out += b"\x00" + bytes(4)                                   # geography
    out += b"\x00" + bytes(4)                                   # sound
    out += struct.pack("<I", 1) + struct.pack("<3f", 1, 2, 3)   # one peak
    out += b"\x01" + struct.pack("<H", 0)                       # land material grid: 16 leaves of 2 x 1
    for i in range(16):
        out += struct.pack("<hh", 1, 1 + (i // 4) % 2)
    out += struct.pack("<I", 8) + b"ENFI" + bytes(4)
    raw = heights.astype("<f4").tobytes()
    out += lzo1x_compress_literal(raw) if len(raw) >= 1024 else raw
    out += struct.pack("<I", 3) + b"\0\0" + b"a\\one.rvmat\0\0" + b"a\\two.rvmat\0\0"
    out += struct.pack("<I", 2) + b"a\\tree.p3d\0" + b"a\\house.p3d\0"
    out += struct.pack("<I", 1) + b"Land_House\0a\\house.p3d\0" + struct.pack("<3fII", 5, 6, 7, 99, 0x80024800)
    recs = b"".join(struct.pack("<ii12fII", oid, model, *np.asarray(m, "<f4").ravel(), 2, 0)
                    for oid, model, m in objects)
    out += b"\x00" + struct.pack("<i", 0) + struct.pack("<i", len(recs))
    out += b"\x00" + struct.pack("<i", 0) + struct.pack("<i", 5)
    out += bytes(land * land)
    hints = bytes(tw * th)
    out += lzo1x_compress_literal(hints) if len(hints) >= 1024 else hints
    out += struct.pack("<I", 1234)
    out += struct.pack("<I", 3) + b"abc"
    out += recs + b"MAPOB"
    return bytes(out)


@pytest.mark.parametrize("size", [8, 32])                      # 32 x 32 floats cross the 1024 byte rule
def test_oprw32_synthetic(tmp_path, size):
    h = np.arange(size * size, dtype=np.float32).reshape(size, size)
    m1 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 6, 7]]
    m2 = [[0, 0, -2], [0, 2, 0], [2, 0, 0], [15, 2, 25]]
    p = tmp_path / "w.wrp"
    p.write_bytes(build_oprw32(h, [(11, 0, m1), (12, 1, m2), (13, 0, m1)]))
    w = wrp.read_wrp(p)
    assert w.meta["format"] == "OPRW" and w.meta["version"] == 32
    assert w.grid_size == (size, size) and w.size == (40.0, 40.0)
    assert w.cell_size == pytest.approx(40.0 / size)
    assert np.array_equal(w.heights, h)
    assert w.models == ["a\\tree.p3d", "a\\house.p3d"]
    assert w.materials == ["", "a\\one.rvmat", "a\\two.rvmat"]
    assert w.material_index.shape == (4, 4)
    assert w.material_index[0].tolist() == [1, 1, 1, 1] and w.material_index[1].tolist() == [1, 2, 1, 2]
    assert w.objects["id"].tolist() == [11, 12, 13] and w.objects["model"].tolist() == [0, 1, 0]
    np.testing.assert_array_equal(w.objects["transform"][1], m2)
    assert w.transform_space == "center"
    assert w.meta["trailing_bytes"] == 0 and w.meta["object_count"] == 3 and w.meta["max_object_id"] == 1234
    assert w.meta["entities"][0][:2] == ("Land_House", "a\\house.p3d")
    assert len(wrp.read_wrp(p, objects=False).objects) == 0


def test_oprw_errors(tmp_path):
    p = tmp_path / "w.wrp"
    p.write_bytes(b"OPRW" + struct.pack("<I", 99) + bytes(64))
    with pytest.raises(wrp.WrpError):
        wrp.read_wrp(p)
    good = build_oprw32(np.zeros((8, 8), np.float32), [])
    p.write_bytes(good[:120])
    with pytest.raises(wrp.WrpError):
        wrp.read_wrp(p)


# ---- real worlds --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cherno():
    return wrp.read_wrp(data_path(*CHERNO))


def test_chernarusplus(cherno):
    w = cherno
    assert (w.meta["format"], w.meta["version"]) == ("OPRW", 32)
    assert w.grid_size == (2048, 2048)
    assert w.meta["land_grid"] == (256, 256) and w.meta["land_cell_size"] == 60.0
    assert w.size == (15360.0, 15360.0) and w.cell_size == 7.5
    assert len(w.objects) == 2971218
    assert w.meta["trailing_bytes"] == 0                         # parsed to the last byte
    assert len(w.models) == 2352 and all(m.lower().endswith(".p3d") for m in w.models)
    assert int(w.objects["model"].min()) >= 0 and int(w.objects["model"].max()) < len(w.models)
    assert float(w.heights.min()) == pytest.approx(-231.8, abs=0.01)
    assert float(w.heights.max()) == pytest.approx(550.39, abs=0.01)
    assert w.material_index.shape == (256, 256)
    assert 1 <= int(w.material_index.min()) and int(w.material_index.max()) < len(w.materials)
    assert w.materials[0] == "" and w.materials[1].lower().startswith("dz\\worlds\\chernarusplus\\data\\layers\\p_")
    pos = w.positions[::101]
    assert pos[:, 0].min() >= 0 and pos[:, 0].max() <= 15360 and pos[:, 2].min() >= 0 and pos[:, 2].max() <= 15360
    # rotation rows are orthogonal (scale allowed)
    t = w.objects["transform"][::5003, :3, :].astype(np.float64)
    gram = np.einsum("nij,nkj->nik", t, t)
    off = gram - np.einsum("nii->ni", gram)[:, :, None] * np.eye(3)
    assert np.abs(off).max() < 2e-2
    assert len(w.meta["entities"]) == 18452


def test_chernarusplus_objects_sit_on_the_terrain(cherno):
    """Heightmap orientation and object heights agree: model origins lie on the ground."""
    from pyarma.core import p3d
    w = cherno
    name = "dz\\structures\\residential\\houses\\house_1w01.p3d"
    idx = next(i for i, m in enumerate(w.models) if m.lower() == name)
    sel = np.flatnonzero(w.objects["model"] == idx)
    assert sel.size > 20
    pos = w.positions[sel].astype(np.float64)
    ground = w.height_at(pos[:, 0], pos[:, 2])
    center_y = float(p3d.read_p3d(data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d"))
                     .bounding_center[1])
    # object position = bounding centre; subtracting the centre's height gives the model origin
    err = pos[:, 1] - center_y - ground
    assert abs(np.median(err)) < 1.5
    # the transposed heightmap would be far off
    wrong = np.asarray(w.heights).T[np.clip((pos[:, 2] / w.cell_size).astype(int), 0, 2047),
                                    np.clip((pos[:, 0] / w.cell_size).astype(int), 0, 2047)]
    assert np.median(np.abs(pos[:, 1] - center_y - wrong)) > 10 * max(1.0, np.median(np.abs(err)))


def test_enoch():
    w = wrp.read_wrp(data_path(*ENOCH))
    assert w.grid_size == (2048, 2048) and w.size == (12800.0, 12800.0) and w.cell_size == 6.25
    assert len(w.objects) == 2931496 and w.meta["trailing_bytes"] == 0
    assert len(w.models) == 2468
    assert 100 < float(w.heights.min()) < float(w.heights.max()) < 700


def test_land_material_names_the_satellite_segment(cherno):
    """The land material of a cell is an rvmat whose stage 0 is the satellite segment over that cell."""
    from pyarma.core import material
    from pyarma.render.shots import build_fs
    fs = build_fs()
    w = cherno
    for x, z in ((6650.0, 2600.0), (100.0, 15000.0), (12000.0, 9000.0)):
        lx, lz = int(x / 60.0), int(z / 60.0)
        mat = material.load_rvmat(w.materials[int(w.material_index[lz, lx])], fs)
        assert mat is not None and mat.stage(0).lower().endswith("_lco.paa") and fs.exists(mat.stage(0))
        gen = mat.texgen(0)
        assert gen.uv_source == material.UV_SOURCES["worldpos"]
        ux, uz, u0, vx, vz, v0 = gen.world_xz()
        u, v = x * ux + z * uz + u0, x * vx + z * vz + v0
        assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0             # this cell lies inside its segment
        assert material.texture_is_srgb(mat.stage(0))
    fs.close()


# ---- rendering ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def session():
    pytest.importorskip("wgpu")
    data_path(*CHERNO)
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession()
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001
        pytest.skip(f"no usable wgpu adapter: {e}")
    yield s
    s.close()


def test_chernogorsk_renders_with_objects(session, tmp_path):
    world = str(data_path(*CHERNO))
    out = tmp_path / "cherno.png"
    res = session.area(world, CHERNOGORSK, 150.0, cam="top", size=(480, 360), out=str(out), ids=True)
    from PIL import Image
    with Image.open(out) as im:
        assert im.size == (480, 360)
    img = res.color[..., :3]
    assert img.std() > 12 and len(np.unique(img[::5, ::5].reshape(-1, 3), axis=0)) > 200
    assert res.stats["terrain_chunks"] >= 1 and res.stats["objects_drawn"] > 200
    w = session.renderer.world
    assert len(w.objects) == 2971218
    seen = res.object_ids()
    assert seen.size > 100
    pos = np.asarray(w.positions[seen])
    assert np.all(np.abs(pos[:, 0] - CHERNOGORSK[0]) < 300) and np.all(np.abs(pos[:, 2] - CHERNOGORSK[1]) < 260)
    names = {w.models[i].lower() for i in np.asarray(w.objects["model"][seen])}
    assert sum("structures" in n for n in names) > 10          # a town: many distinct buildings
    assert (res.ids > 0).mean() > 0.2
    # terrain alone is textured by the satellite segments (not the flat fallback colours)
    bare = session.area(world, CHERNOGORSK, 150.0, cam="top", size=(480, 360), objects=False, ids=True)
    assert (bare.ids == 0).all() and bare.color[..., :3].std() > 8
    assert session.renderer._land and session.renderer.satellite is None
    assert np.abs(res.color.astype(int) - bare.color.astype(int)).mean() > 3
    # a perspective shot of the same town
    shot = session.terrain(world, (6300, 120, 2250), (6650, 20, 2600), size=(480, 270), max_distance=1500.0, ids=True)
    assert shot.color[..., :3].std() > 12 and shot.object_ids().size > 200
    assert session.renderer.store.errors == {} or len(session.renderer.store.errors) < 20


def test_world_cache_roundtrip_oprw(session):
    """The cached world (memory-mapped arrays + stored spatial index) equals a direct parse."""
    from pyarma.render import cache as rcache
    path = data_path(*CHERNO)
    direct = wrp.read_wrp(path)
    cached = rcache.load_world(path)
    assert len(cached.objects) == len(direct.objects)
    assert cached.models == direct.models and cached.materials == direct.materials
    assert np.array_equal(np.asarray(cached.heights), direct.heights)
    assert np.array_equal(np.asarray(cached.material_index), direct.material_index)
    sl = slice(None, None, 9973)
    assert np.array_equal(np.asarray(cached.objects["transform"][sl]), direct.objects["transform"][sl])
    idx = cached.meta["index"]
    assert idx is not None and len(idx) == len(direct.objects)
    box = (6500.0, 2450.0, 6800.0, 2750.0)
    got = idx.query_box(*box)
    p = direct.positions
    want = np.flatnonzero((p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 2] >= box[1]) & (p[:, 2] <= box[3]))
    assert np.array_equal(got, want)
