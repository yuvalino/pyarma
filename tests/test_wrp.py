import struct

import numpy as np
import pytest

from pyarma.core import wrp


def build_8wvr(heights, objs, materials=("", "a\\b.rvmat"), magic=b"8WVR"):
    ny, nx = heights.shape
    out = bytearray(magic)
    extra = bytes([0, 0xEF, 0x3F, 1]) if magic == b"1WZD" else b""
    out += struct.pack("<4If", nx, ny, nx, ny, 10.0)
    out += heights.astype("<f4").tobytes()
    out += np.zeros((ny, nx), "<u2").tobytes()
    out += struct.pack("<I", len(materials))
    for m in materials:
        if m:
            out += struct.pack("<I", len(m)) + m.encode()
        out += struct.pack("<I", 0)
    for mat, oid, name in objs:
        out += np.asarray(mat, "<f4").tobytes() + struct.pack("<II", oid, len(name)) + extra + name.encode()
    out += np.zeros(12, "<f4").tobytes() + struct.pack("<II", 0, 0)
    return bytes(out)


def test_8wvr_synthetic(tmp_path):
    h = np.arange(12, dtype=np.float32).reshape(3, 4)
    m1 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 6, 7]]
    m2 = [[0, 0, -1], [0, 1, 0], [1, 0, 0], [15, 2, 25]]
    data = build_8wvr(h, [(m1, 11, "ca\\a.p3d"), (m2, 12, "ca\\b.p3d"), (m1, 13, "ca\\a.p3d")])
    p = tmp_path / "t.wrp"
    p.write_bytes(data)
    w = wrp.read_wrp(p)
    assert w.grid_size == (4, 3)
    assert w.cell_size == 10.0
    assert np.array_equal(w.heights, h)
    assert w.materials == ["", "a\\b.rvmat"]
    assert w.models == ["ca\\a.p3d", "ca\\b.p3d"]
    assert w.objects["model"].tolist() == [0, 1, 0]
    assert w.objects["id"].tolist() == [11, 12, 13]
    np.testing.assert_array_equal(w.objects["transform"][1], m2)
    np.testing.assert_array_equal(w.positions[0], [5, 6, 7])
    assert w.transform_space == "center"
    assert len(wrp.read_wrp(p, objects=False).objects) == 0


def test_1wzd_synthetic(tmp_path):
    """DayZ Terrain Builder export: same as 8WVR plus 4 bytes before each object's model path."""
    h = np.arange(12, dtype=np.float32).reshape(3, 4)
    m1 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 6, 7]]
    p = tmp_path / "t.wrp"
    p.write_bytes(build_8wvr(h, [(m1, 11, "ca/a.p3d"), (m1, 12, "ca/bb.p3d")], magic=b"1WZD"))
    w = wrp.read_wrp(p)
    assert w.meta["format"] == "1WZD"
    assert w.models == ["ca/a.p3d", "ca/bb.p3d"]
    assert w.objects["id"].tolist() == [11, 12]
    np.testing.assert_array_equal(w.positions[1], [5, 6, 7])


def test_bad_signature(tmp_path):
    p = tmp_path / "x.wrp"
    p.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(wrp.WrpError):
        wrp.read_wrp(p)


def test_height_at_bilinear():
    from pyarma.core.world import World
    w = World(cell_size=10.0, heights=np.array([[0, 10], [20, 30]], dtype=np.float32))
    assert w.height_at(0, 0) == 0
    assert w.height_at(10, 0) == 10
    assert w.height_at(5, 5) == 15
    assert w.height_at(-100, 1000) == 20  # clamped
    np.testing.assert_allclose(w.height_at(np.array([0, 10]), np.array([10, 10])), [20, 30])


# ---- real data ------------------------------------------------------------

def test_capraia_8wvr(capraia_wrp, capraia_tb):
    w = capraia_wrp
    # the file is an 8WVR when exported by the Arma 2 tools, 1WZD when exported by DayZ Terrain Builder
    assert w.meta["format"] in ("8WVR", "1WZD")
    assert w.meta["trailing_bytes"] in (56, 60)          # exactly the terminating dummy object
    assert w.grid_size == (1024, 1024)
    assert w.cell_size == 10.0
    assert float(w.heights.min()) == -50.0 and float(w.heights.max()) == 445.0
    # The TB heightfield was edited after export in one small area; the rest is identical.
    same = np.isclose(w.heights, capraia_tb.heights, atol=0.01)
    assert same.mean() > 0.99
    assert len(w.objects) >= 188323
    assert all(m.lower().endswith(".p3d") for m in w.models)
    assert w.material_index.max() < len(w.materials)
    pos = w.positions
    assert pos[:, 0].min() >= 0 and pos[:, 0].max() <= 10240
    assert pos[:, 2].min() >= 0 and pos[:, 2].max() <= 10240
    # the rotation part is (scaled) orthonormal
    t = w.objects["transform"][::997, :3, :].astype(np.float64)
    s = np.linalg.norm(t[:, 0], axis=1)
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", t, t), np.eye(3) * (s * s)[:, None, None], atol=1e-3)


def test_capraia_wrp_objects_match_tb_export(capraia_wrp, capraia_tb):
    """Sampled TB-export objects exist in the WRP at the same x/z with the same model and rotation."""
    w, p = capraia_wrp, capraia_tb
    wkey = {}
    for i, (x, z) in enumerate(w.positions[:, [0, 2]].tolist()):
        wkey[(round(x, 2), round(z, 2))] = i
    idx = np.arange(0, len(p.objects), 37)
    hits = 0
    for i in idx:
        x, _, z = p.positions[i].tolist()
        j = wkey.get((round(x, 2), round(z, 2)))
        if j is None:
            continue
        if w.models[w.objects["model"][j]].lower() != p.models[p.objects["model"][i]].lower():
            continue
        if np.allclose(w.objects["transform"][j, :3], p.objects["transform"][i, :3], atol=2e-3):
            hits += 1
    assert hits > 0.98 * len(idx)


def test_height_at_uses_terrain_triangles():
    """Each cell is two triangles split along (i+1, j)-(i, j+1); height is the triangle's plane."""
    from pyarma.core.world import World
    # one cell: y00 = 0, y10 = 0, y01 = 0, y11 = 12  (a single raised corner)
    w = World(cell_size=10.0, heights=np.array([[0, 0], [0, 12]], dtype=np.float32))
    assert w.height_at(2.0, 2.0) == 0.0                      # lower triangle is flat
    assert w.height_at(5.0, 5.0) == 0.0                      # on the diagonal
    assert w.height_at(7.5, 7.5) == pytest.approx(6.0)       # upper triangle: plane through 0, 0, 12
    assert w.height_bilinear(5.0, 5.0) == pytest.approx(3.0)   # the bilinear blend disagrees
    assert w.height_bilinear(7.5, 7.5) == pytest.approx(6.75)
    dx, dz = w.slope_at(np.array([2.0, 8.0]), np.array([2.0, 8.0]))
    np.testing.assert_allclose(dx, [0.0, 1.2])
    np.testing.assert_allclose(dz, [0.0, 1.2])
    # mesh consistency: the surface passes through every sample and is continuous across the diagonal
    rng = np.random.default_rng(3)
    big = World(cell_size=7.5, heights=rng.uniform(0, 50, (9, 9)).astype(np.float32))
    jj, ii = np.mgrid[0:9, 0:9]
    np.testing.assert_allclose(big.height_at(ii * 7.5, jj * 7.5), big.heights, atol=1e-4)
    t = np.linspace(0.01, 0.99, 25)
    np.testing.assert_allclose(big.height_at(7.5 * (2 + t) - 1e-6, 7.5 * (3 + 1 - t)),
                               big.height_at(7.5 * (2 + t) + 1e-6, 7.5 * (3 + 1 - t)), atol=1e-3)
    # decimated surface (what a renderer draws with step 4): planes through every 4th sample
    np.testing.assert_allclose(big.height_at(ii[::4, ::4] * 7.5, jj[::4, ::4] * 7.5, step=4), big.heights[::4, ::4],
                               atol=1e-4)
    mid = big.height_at(15.0, 0.0, step=4)
    assert mid == pytest.approx((big.heights[0, 0] + big.heights[0, 4]) / 2, abs=1e-4)
