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


def _slab_mlod(half=20.0):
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
    lod += b"TAGG" + b"\x01#EndOfFile#\0" + struct.pack("<I", 0) + struct.pack("<f", 1.0)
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
        flat = diagnostics.check_roads(s, _synthetic_world(0.0), (80.0, 80.0), 30.0, size=(200, 200))
        assert flat.road_objects == 1 and flat.road_pixels > 10000
        assert flat.hidden_pixels == 0 and flat.hidden_fraction == 0.0
        assert flat.gap_median == pytest.approx(0.2, abs=0.05) and flat.floating_fraction == 0.0
        hill = diagnostics.check_roads(s, _synthetic_world(3.0), (80.0, 80.0), 30.0, size=(200, 200))
        assert hill.road_pixels == flat.road_pixels
        assert 0.2 < hill.hidden_fraction < 0.8             # the hill's footprint, not the whole slab
        assert hill.gap_p95_abs > 1.0 and hill.gap_median < 0.2
        assert (hill.overlay[hill.overlay[..., 0] == 255][:, 1:] == 0).any()   # hidden pixels marked red
        # a slab floating 2 m up is reported as floating, not hidden
        world = _synthetic_world(0.0)
        world.objects["transform"][0, 3, 1] = 2.0
        fl = diagnostics.check_roads(s, world, (80.0, 80.0), 30.0, size=(200, 200))
        assert fl.hidden_fraction == 0.0 and fl.floating_fraction > 0.95 and fl.gap_median == pytest.approx(2.0, abs=0.05)
    fs.close()


def test_object_mask_limits_what_is_drawn(session, capraia_dir):
    from pyarma.render.camera import Camera
    session._world(str(capraia_dir))
    r = session.renderer
    w = r.world
    mask = diagnostics.road_mask(w)
    assert 4000 < int(mask.sum()) < 6000
    cam = Camera.top_down(7050.0, 6250.0, 130.0, 1.0, altitude=2000.0)
    only = r.render(cam, (256, 256), terrain=False, object_mask=mask, ids=True, fog=False, water=False)
    seen = only.object_ids()
    assert seen.size > 50 and mask[seen].all()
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


@pytest.mark.xfail(reason="terrain conformance not implemented yet: roads are flat slabs cut by the ground",
                   strict=False)
@pytest.mark.parametrize("spot", CAPRAIA_SPOTS + ["chernogorsk_roads"])
def test_roads_are_not_hidden_by_terrain(harness_results, spot):
    """The target: (almost) no road surface under the ground and none floating above it."""
    res, _ = harness_results
    if spot not in res:
        pytest.skip("world not available")
    assert res[spot]["hidden_fraction"] < 0.05
    assert res[spot]["floating_fraction"] < 0.05
