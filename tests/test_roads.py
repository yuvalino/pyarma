"""Road / terrain conformance harness (see benchmarks/roads_harness.py and render/diagnostics.py)."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import data_path
from pyarma.core.world import World, make_objects
from pyarma.render import diagnostics

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))


def test_road_model_names():
    assert diagnostics.is_road_model("ca\\roads2\\asf2_10 25.p3d")
    assert diagnostics.is_road_model("DZ/structures/Roads/Parts/asf1_25.p3d")
    assert not diagnostics.is_road_model("ca\\structures\\house\\broadside.p3d")
    w = World(cell_size=10.0, heights=np.zeros((4, 4), np.float32),
              models=["a\\tree.p3d", "a\\roads\\r.p3d"], objects=make_objects(3))
    w.objects["model"] = [1, 0, 1]
    assert diagnostics.road_mask(w).tolist() == [True, False, True]
    assert set(diagnostics.ROAD_SPOTS) >= {"capraia_compound", "capraia_south_road", "capraia_slope_roads",
                                           "chernogorsk_roads"}


def _slab_mlod(half=20.0, road_class=False):
    """A flat square 'road' slab of 2*half metres as an MLOD model (one untextured quad)."""
    pts = [(-half, 0, -half), (half, 0, -half), (half, 0, half), (-half, 0, half)]
    lod = bytearray(b"P3DM" + struct.pack("<6I", 0x1C, 0x100, 4, 1, 1, 0))
    for p in pts:
        lod += struct.pack("<3fI", *p, 0)
    lod += struct.pack("<3f", 0, -1, 0)
    lod += struct.pack("<I", 4)
    for k in (0, 3, 2, 1):
        lod += struct.pack("<IIff", k, 0, 0, 0)
    lod += struct.pack("<I", 0) + b"\0\0"
    lod += b"TAGG"
    if road_class:
        lod += b"\x01#Property#\0" + struct.pack("<I", 128) + b"class".ljust(64, b"\0") + b"road".ljust(64, b"\0")
    lod += b"\x01#EndOfFile#\0" + struct.pack("<I", 0) + struct.pack("<f", 1.0)
    return b"MLOD" + struct.pack("<II", 0x101, 1) + bytes(lod)


@pytest.fixture(scope="module")
def session():
    pytest.importorskip("wgpu")
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession()
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001
        pytest.skip(f"no usable wgpu adapter: {e}")
    yield s
    s.close()


def _synthetic_world(bump: float):
    """64 x 64 cells of 2.5 m; one slab 'road' at height 0.2 over the centre; optional hill under it."""
    n = 65
    h = np.zeros((n, n), np.float32)
    if bump:
        yy, xx = np.mgrid[0:n, 0:n]
        h += bump * np.exp(-(((xx - 32) / 4.0) ** 2 + ((yy - 32) / 4.0) ** 2))
    objs = make_objects(1)
    objs["transform"][0, 3] = (80.0, 0.2, 80.0)
    return World(cell_size=2.5, heights=h, models=["t\\roads\\slab.p3d"], objects=objs)


def test_metric_catches_terrain_poking_through_a_road(session, tmp_path):
    """The numeric check: 0 on flat ground, large when a hill pokes through the slab."""
    from pyarma.core.vfs import FileSystem
    from pyarma.render.shots import ShotSession
    (tmp_path / "t" / "roads").mkdir(parents=True)
    (tmp_path / "t" / "roads" / "slab.p3d").write_bytes(_slab_mlod())
    fs = FileSystem()
    fs.mount_dir(tmp_path)
    with ShotSession(fs=fs, eager_gpu=False, use_cache=False) as s:
        s.renderer.gpu = session.renderer.gpu
        flat = diagnostics.check_roads(s, _synthetic_world(0.0), (80.0, 80.0), 30.0, size=(200, 200), mask=np.ones(1, bool))
        assert flat.road_objects == 1 and flat.road_pixels > 10000
        assert flat.hidden_pixels == 0 and flat.hidden_fraction == 0.0
        assert flat.gap_median == pytest.approx(0.2, abs=0.05) and flat.floating_fraction == 0.0
        hill = diagnostics.check_roads(s, _synthetic_world(3.0), (80.0, 80.0), 30.0, size=(200, 200), mask=np.ones(1, bool))
        assert hill.road_pixels == flat.road_pixels
        assert 0.2 < hill.hidden_fraction < 0.8             # the hill's footprint, not the whole slab
        assert hill.gap_p95_abs > 1.0 and hill.gap_median < 0.2
        assert (hill.overlay[hill.overlay[..., 0] == 255][:, 1:] == 0).any()   # hidden pixels marked red
        # a slab floating 2 m up is reported as floating, not hidden
        world = _synthetic_world(0.0)
        world.objects["transform"][0, 3, 1] = 2.0
        fl = diagnostics.check_roads(s, world, (80.0, 80.0), 30.0, size=(200, 200), mask=np.ones(1, bool))
        assert fl.hidden_fraction == 0.0 and fl.floating_fraction > 0.95 and fl.gap_median == pytest.approx(2.0, abs=0.05)
    fs.close()


def test_object_mask_limits_what_is_drawn(session, capraia_dir):
    from pyarma.render.camera import Camera
    session._world(str(capraia_dir))
    r = session.renderer
    w = r.world
    mask = diagnostics.road_mask(w)
    assert 4000 < int(mask.sum()) < 6000
    by_class = r.road_mask()                         # the engine rule: class road without geometry
    assert 3000 < int(by_class.sum()) <= int(mask.sum())
    assert not by_class[~mask].any()                 # on Capraia every merged road is in a roads folder
    cam = Camera.top_down(7050.0, 6250.0, 130.0, 1.0, altitude=2000.0)
    only = r.render(cam, (256, 256), terrain=False, object_mask=mask, ids=True, fog=False, water=False)
    seen = only.object_ids()
    assert seen.size > 50 and mask[seen].all()
    others = r.render(cam, (256, 256), terrain=False, object_mask=~mask, ids=True, fog=False, water=False).object_ids()
    assert others.size > 20 and not by_class[others].any()
    everything = r.render(cam, (256, 256), terrain=False, ids=True, fog=False, water=False).object_ids()
    assert everything.size > seen.size and not mask[everything].all()


CAPRAIA_SPOTS = ["capraia_compound", "capraia_south_road", "capraia_slope_roads"]


@pytest.fixture(scope="module")
def harness_results(session, capraia_dir, tmp_path_factory):
    import roads_harness
    out = tmp_path_factory.mktemp("roads")
    res = roads_harness.run("test", 384, str(out), session=session)
    return res, out


@pytest.mark.parametrize("spot", CAPRAIA_SPOTS)
def test_harness_renders_spot(harness_results, spot):
    res, out = harness_results
    assert spot in res
    r = res[spot]
    assert r["road_objects"] >= 10 and r["road_pixels"] > 2000
    assert 0.0 <= r["hidden_fraction"] <= 1.0 and 0.0 <= r["floating_fraction"] <= 1.0
    from PIL import Image
    for suffix in ("", "_hidden"):
        with Image.open(out / f"{spot}_test{suffix}.png") as im:
            assert im.size == (384, 384)
            assert np.asarray(im).std() > 8
    assert (out / "results_test.json").exists()


def test_harness_dayz_spot(harness_results):
    res, _ = harness_results
    data_path("DZ", "worlds", "chernarusplus", "world", "ChernarusPlus.wrp")
    r = res["chernogorsk_roads"]
    assert r["road_objects"] > 100 and r["road_pixels"] > 5000


@pytest.mark.parametrize("spot", CAPRAIA_SPOTS + ["chernogorsk_roads"])
def test_roads_are_not_hidden_by_terrain(harness_results, spot):
    """The target: (almost) no road surface under the ground and none floating above it."""
    res, _ = harness_results
    if spot not in res:
        pytest.skip("world not available")
    assert res[spot]["hidden_fraction"] < 0.01
    assert res[spot]["floating_fraction"] < 0.01
    assert abs(res[spot]["gap_median"]) < 0.15 and res[spot]["gap_p95_abs"] < 0.4   # lying on the ground


# ---- merged roads: weld, split, drape (internal spec: terrain-conformance) --------------------

def test_weld_snaps_points_of_other_pieces():
    from pyarma.render.roads import weld_points
    pts = np.array([[0, 0, 0], [10, 0, 0], [10.2, 0.1, 0.1], [20, 0, 0], [10.0, 0.0, 0.5], [0.1, 0, 0]], float)
    piece = np.array([0, 0, 1, 1, 2, 0])
    out = weld_points(pts, piece)
    assert out[2].tolist() == [10, 0, 0]                 # 0.24 m from an earlier piece: snapped
    assert out[4].tolist() == [10, 0, 0.5]               # 0.5 m away: kept
    assert out[5].tolist() == [0.1, 0, 0]                # same piece: never snapped to itself
    assert out[3].tolist() == [20, 0, 0]


def _poly_area(p):
    x, z = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def test_split_polygons_fit_terrain_triangles():
    from pyarma.render.roads import split_polygons
    tri = np.array([[1.0, 2.0, 0.0], [47.0, 9.0, 1.0], [18.0, 38.0, 2.0]])      # x, z, one attribute
    parts = split_polygons([tri], 10.0)
    assert len(parts) > 20
    assert sum(_poly_area(p) for p in parts) == pytest.approx(_poly_area(tri), rel=1e-9)
    for p in parts:
        fx, fz = p[:, 0] / 10.0, p[:, 1] / 10.0
        c = p.mean(0)
        i, j = np.floor(c[0] / 10.0), np.floor(c[1] / 10.0)
        assert np.all(fx >= i - 1e-6) and np.all(fx <= i + 1 + 1e-6)             # inside one cell ...
        assert np.all(fz >= j - 1e-6) and np.all(fz <= j + 1 + 1e-6)
        s = (fx - i) + (fz - j)
        assert np.all(s <= 1 + 1e-6) or np.all(s >= 1 - 1e-6)                    # ... on one side of its diagonal
    # attributes are interpolated linearly: here the attribute is a linear function of x and z
    a, b, c0 = np.linalg.solve(np.c_[tri[:, :2], np.ones(3)], tri[:, 2])
    for p in parts:
        np.testing.assert_allclose(p[:, 2], a * p[:, 0] + b * p[:, 1] + c0, atol=1e-9)
    small = np.array([[1.0, 1.0, 0], [2.0, 1.0, 0], [1.0, 2.0, 0]])
    assert len(split_polygons([small], 10.0)) == 1


def test_drape_puts_every_vertex_on_the_drawn_surface():
    from pyarma.render.roads import ROAD_LIFT, drape_roads
    rng = np.random.default_rng(2)
    world = World(cell_size=10.0, heights=rng.uniform(0, 30, (9, 9)).astype(np.float32))

    def piece(oid, x0, z0, y):
        v = np.zeros((4, 10))
        v[:, 0] = [x0, x0 + 8, x0 + 8, x0]
        v[:, 2] = [z0, z0, z0 + 25, z0 + 25]
        v[:, 1] = y
        v[:, 4] = 1.0
        v[:, 6] = [0, 1, 1, 0]
        v[:, 7] = [0, 0, 1, 1]
        return oid, v, np.array([[0, 1, 2], [0, 2, 3]]), [("road_ca.paa", 0, 2)]

    # two consecutive flat slabs stored at slightly different heights, the second starting 0.1 m off
    pieces = [piece(7, 21.0, 12.0, 40.0), piece(9, 21.1, 37.1, 40.1)]
    for step in (1, 2):
        verts, by_tex = drape_roads(world, pieces, step)
        tris = by_tex["road_ca.paa"]
        assert set(by_tex) == {"road_ca.paa"} and tris.max() < verts.shape[0]
        np.testing.assert_allclose(verts[:, 1], world.height_at(verts[:, 0], verts[:, 2], step) + ROAD_LIFT, atol=1e-4)
        # footprint preserved: total area = the two slabs (welding moved the seam by about 0.1 m)
        p = verts[tris][:, :, [0, 2]].astype(float)
        e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
        assert area == pytest.approx(2 * 8 * 25, rel=0.02)
        # every triangle lies inside one terrain triangle: its centre is on the same plane
        mid = verts[tris][:, :, :3].mean(1)
        np.testing.assert_allclose(mid[:, 1], world.height_at(mid[:, 0], mid[:, 2], step) + ROAD_LIFT, atol=2e-3)
        ids = np.ascontiguousarray(verts[:, 8]).view(np.uint32)
        assert set(ids.tolist()) == {8, 10}                                     # object id + 1
    # the seam is welded: the second piece's near edge sits exactly on the first piece's far edge
    verts, _ = drape_roads(world, pieces, 1)
    second = verts[np.ascontiguousarray(verts[:, 8]).view(np.uint32) == 10]
    assert second[:, 2].min() == pytest.approx(37.0, abs=1e-4)
    # a rectangle keeps only the fragments inside it
    part, _ = drape_roads(world, pieces, 1, rect=(0.0, 0.0, 30.0, 30.0))
    assert 0 < part.shape[0] < verts.shape[0] and part[:, 0].max() <= 30.0 + 1e-4 and part[:, 2].max() <= 30.0 + 1e-4


def test_merged_road_classification():
    from pyarma.render.roads import is_merged_road
    assert is_merged_road({"class": "road", "geometry_faces": 0})
    assert is_merged_road({"class": "Road"})
    assert not is_merged_road({"class": "road", "geometry_faces": 356})       # a bridge stays a rigid object
    assert not is_merged_road({"class": "house", "geometry_faces": 0}) and not is_merged_road({})
    data_path("ca", "roads2", "asf2_25.p3d")
    from pyarma.render.cache import ModelStore
    from pyarma.render.shots import build_fs
    fs = build_fs()
    store = ModelStore(fs)
    assert is_merged_road(store.model_info("ca/roads2/asf2_25.p3d"))
    bridge = store.model_info("ca/roads2/bridge/bridge_asf1_25.p3d")
    assert bridge["class"] == "road" and bridge["geometry_faces"] > 0 and not is_merged_road(bridge)
    assert is_merged_road(store.model_info("dz/structures/roads/parts/asf1_25.p3d"))      # MLOD: LOD property
    wall = store.model_info("ca/structures/wall/wall_indcnc_4.p3d")
    assert wall["placement"] == "slopelandcontact" and not is_merged_road(wall)
    fs.close()


def test_class_road_slab_is_draped_over_a_hill(session, tmp_path):
    """The same slab as above, but class road: it follows the hill instead of being cut by it."""
    from pyarma.core.vfs import FileSystem
    from pyarma.render.shots import ShotSession
    (tmp_path / "t" / "roads").mkdir(parents=True)
    (tmp_path / "t" / "roads" / "slab.p3d").write_bytes(_slab_mlod(road_class=True))
    fs = FileSystem()
    fs.mount_dir(tmp_path)
    with ShotSession(fs=fs, eager_gpu=False, use_cache=False) as s:
        s.renderer.gpu = session.renderer.gpu
        res = diagnostics.check_roads(s, _synthetic_world(3.0), (80.0, 80.0), 30.0, size=(200, 200))
        assert s.renderer.road_mask().tolist() == [True]
        assert res.road_objects == 1 and res.road_pixels > 10000
        assert res.hidden_fraction == 0.0 and res.floating_fraction == 0.0
        assert abs(res.gap_median) < 0.1 and res.gap_p95_abs < 0.3
    fs.close()
