import itertools
import struct

import numpy as np
import pytest

from conftest import DATA_ROOT, data_path
from pyarma.core import p3d
from pyarma.core.io import lzo1x_compress_literal


# --------------------------------------------------------------------------
# synthetic MLOD
# --------------------------------------------------------------------------

def tagg(name, payload):
    return b"\x01" + name.encode() + b"\0" + struct.pack("<I", len(payload)) + payload


def build_mlod_lod(resolution=1.0):
    """A unit quad (2 faces: one quad textured A, one triangle textured B)."""
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0)]
    normals = [(0, 0, 1)]
    out = bytearray(b"P3DM" + struct.pack("<6I", 0x1C, 0x100, len(pts), len(normals), 2, 0))
    for p in pts:
        out += struct.pack("<3fI", *p, 0)
    for n in normals:
        out += struct.pack("<3f", *n)

    def face(idx, uvs, tex, mat):
        b = struct.pack("<I", len(idx))
        for k in range(4):
            if k < len(idx):
                b += struct.pack("<IIff", idx[k], 0, *uvs[k])
            else:
                b += struct.pack("<IIff", 0, 0, 0, 0)
        return b + struct.pack("<I", 0) + tex.encode() + b"\0" + mat.encode() + b"\0"

    out += face([0, 1, 2, 3], [(0, 0), (1, 0), (1, 1), (0, 1)], "a\\quad_co.paa", "a\\quad.rvmat")
    out += face([1, 4, 2], [(0, 0), (1, 0), (0, 1)], "a\\tri_co.paa", "")
    out += b"TAGG"
    out += tagg("#Property#", b"class".ljust(64, b"\0") + b"house".ljust(64, b"\0"))
    out += tagg("corner", bytes([1, 0, 0, 0, 1]) + bytes([0, 1]))
    out += tagg("proxy:\\a\\b\\thing.001", bytes(5) + bytes(2))
    out += tagg("#UVSet#", struct.pack("<I", 0) + bytes(8 * 7))
    out += tagg("#EndOfFile#", b"")
    out += struct.pack("<f", resolution)
    return bytes(out)


def build_mlod():
    return b"MLOD" + struct.pack("<II", 0x101, 2) + build_mlod_lod(1.0) + build_mlod_lod(1.0e13)


def test_mlod_synthetic():
    m = p3d.read_p3d(build_mlod())
    assert m.format == "MLOD" and m.version == 0x101
    assert m.resolutions == [1.0, pytest.approx(1.0e13)]
    assert m.visual_lods() == [0]
    assert m.lod_indices("geometry") == [1]
    lod = m.lods[0]
    assert lod.face_count == 2 and lod.point_count == 5
    assert lod.triangle_count == 3            # the quad becomes two triangles
    assert lod.vertex_count == 7              # 4 quad corners + 3 triangle corners (different uvs)
    assert [(s.texture, s.material, s.start, s.count) for s in lod.sections] == [
        ("a\\quad_co.paa", "a\\quad.rvmat", 0, 2), ("a\\tri_co.paa", "", 2, 1)]
    assert lod.properties == {"class": "house"}
    assert lod.textures == ["a\\quad_co.paa", "a\\tri_co.paa"]
    # file normals are stored inverted; ours point out of the front face
    np.testing.assert_allclose(lod.normals, np.tile([0, 0, -1], (7, 1)))
    p = lod.positions[lod.indices]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (fn[:, 2] < 0).all()               # winding agrees with the normals
    lo, hi = lod.bbox
    np.testing.assert_allclose(lo, [0, 0, 0])
    np.testing.assert_allclose(hi, [2, 1, 0])
    # selection "corner" = points 0 and 4 -> every split vertex of those points
    sel = lod.selections["corner"]
    assert sorted(map(tuple, lod.positions[sel].tolist())) == [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    assert [(x.name, x.index) for x in lod.proxies] == [("\\a\\b\\thing", 1)]
    assert lod.diffuse_texture(lod.sections[0]) == "a\\quad_co.paa"


def test_bad_signature():
    with pytest.raises(p3d.P3dError):
        p3d.read_p3d(b"XXXX" + bytes(64))
    with pytest.raises(p3d.P3dError):
        p3d.read_p3d(b"MLOD" + struct.pack("<II", 0x101, 1) + b"NOPE" + bytes(64))


def test_lod_kind():
    assert p3d.lod_kind(1.0) == "visual"
    assert p3d.lod_kind(1.0e13) == "geometry"
    assert p3d.lod_kind(np.float32(1.0e15)) == "memory"
    assert p3d.lod_kind(1.0e4) == "shadow_volume"
    assert p3d.lod_kind(10020.0) == "shadow"
    assert p3d.lod_kind(1100.0) == "view_pilot"


# --------------------------------------------------------------------------
# synthetic ODOL v48
# --------------------------------------------------------------------------

def carray(payload: bytes) -> bytes:
    """Apply the '>= 1024 bytes is LZO packed' rule (using a literal-only LZO stream)."""
    return lzo1x_compress_literal(payload) if len(payload) >= 1024 else payload


def build_odol(version=48, grid=20, center=(1.0, 2.0, 3.0)):
    """A grid of quads, big enough that points/uvs/normals/faces cross the 1024 byte rule."""
    nv = (grid + 1) * (grid + 1)
    ii, jj = np.meshgrid(np.arange(grid + 1), np.arange(grid + 1), indexing="ij")
    pts = np.stack([ii.ravel(), np.zeros(nv), jj.ravel()], -1).astype("<f4")
    uv16 = np.stack([np.floor(ii.ravel() / grid * 65535 - 32767.5), np.floor(jj.ravel() / grid * 65535 - 32767.5)],
                    -1).astype("<i2")
    packed_up = np.full(nv, 511 << 10, "<u4")        # y = +511 -> (0, 1, 0)
    lod = bytearray()
    lod += struct.pack("<I", 1) + b"\\a\\proxy\0" + np.eye(4, 3, dtype="<f4").tobytes() + struct.pack("<IIiI", 7, 0, -1, 0)
    lod += struct.pack("<I", 0)                       # sub skeleton map
    lod += struct.pack("<I", 0)                       # bone links
    if version >= 50:
        lod += struct.pack("<I", nv)
    else:
        lod += struct.pack("<IBI", nv, 1, 0)          # point flags: default fill
    lod += struct.pack("<II", 0, 0)
    lod += struct.pack("<10f", 0, 0, 0, grid, 0, grid, 0, 0, 0, 1)
    lod += struct.pack("<I", 1) + b"a\\tex_co.paa\0"
    # one material, type 11
    mat = b"a\\mat.rvmat\0" + struct.pack("<I", 11) + bytes(96) + struct.pack("<f4I", 1.0, 102, 23, 1, 1)
    mat += b"a\\x.bisurf\0" + struct.pack("<II", 1, 0) + struct.pack("<II", 2, 1)
    mat += struct.pack("<I", 3) + b"\0" + struct.pack("<IB", 0, 0)
    mat += struct.pack("<I", 3) + b"a\\multi_co.paa\0" + struct.pack("<IB", 0, 0)
    mat += struct.pack("<I", 1) + np.eye(4, 3, dtype="<f4").tobytes()
    mat += struct.pack("<I", 3) + b"\0" + struct.pack("<IB", 0, 0)       # TI stage
    lod += struct.pack("<I", 1) + mat
    lod += struct.pack("<I", 0) + struct.pack("<I", 0)                   # edges
    faces = bytearray()
    n_faces = 0
    for i in range(grid):
        for j in range(grid):
            a = i * (grid + 1) + j
            b = a + 1
            c = a + grid + 2
            d = a + grid + 1
            if (i + j) % 7 == 0:                                         # mix in some triangles
                faces += struct.pack("<B3H", 3, a, b, c)
                faces += struct.pack("<B3H", 3, a, c, d)
                n_faces += 2
            else:
                faces += struct.pack("<B4H", 4, a, b, c, d)
                n_faces += 1
    mem = len(faces) + n_faces
    lod += struct.pack("<IIH", n_faces, mem, 0) + faces
    half = mem // 2
    # find a face boundary near the middle (memory-layout offsets)
    off = 0
    k = 0
    pos = 0
    while off < half:
        cnt = faces[pos]
        pos += 1 + 2 * cnt
        off += 2 + 2 * cnt
        k += 1
    lod += struct.pack("<I", 2)
    lod += struct.pack("<5IhIiIff", 0, off, 0, 0, 0, 0, 0x2000, 0, 2, 1.0, -1000.0)
    lod += struct.pack("<5IhIiBIff", off, mem, 0, 0, 0, -1, 0, -1, 0, 2, 1.0, -1000.0)
    sel_verts = np.arange(5, dtype="<u2")
    lod += struct.pack("<I", 1) + b"sel\0" + struct.pack("<I", 0) + struct.pack("<IB", 0, 0) + struct.pack("<I", 0)
    lod += struct.pack("<I", sel_verts.size) + sel_verts.tobytes() + struct.pack("<I", 0)
    lod += struct.pack("<I", 1) + b"Class\0House\0"
    lod += struct.pack("<I", 0)                                          # frames
    lod += struct.pack("<IIIBI", 0, 0, 0, 0, 0)
    if version >= 50:
        lod += struct.pack("<IBI", nv, 1, 0)
    lod += struct.pack("<4f", 0, 0, 2, 4) + struct.pack("<IB", nv, 0) + carray(uv16.tobytes())
    lod += struct.pack("<I", 1)
    lod += struct.pack("<I", nv) + carray(pts.tobytes())
    lod += struct.pack("<IB", nv, 0) + carray(packed_up.tobytes())
    lod += struct.pack("<III", 0, 0, 0)                                  # st coords, props, neighbour refs

    hdr = bytearray(b"ODOL" + struct.pack("<II", version, 1) + struct.pack("<f", 1.0))
    hdr += struct.pack("<I2f3I3f2If", 0, 10.0, 10.0, 0, 0, 0, 0, 0, 0, 0xFF000000, 0xFF000000, -1.0)
    hdr += struct.pack("<6f", -10, -1, -10, 10, 1, 10)
    hdr += struct.pack("<3f", *center) + bytes(24)
    hdr += b"skeleton and animation data we do not interpret\0" + bytes(37)
    start = len(hdr) + 8 + 13
    hdr += struct.pack("<II", start, start + len(lod)) + bytes(13)
    return bytes(hdr + lod), n_faces, k


@pytest.mark.parametrize("version", [48, 50])
def test_odol_synthetic(version):
    grid = 20
    data, n_faces, split = build_odol(version, grid)
    m = p3d.read_p3d(data)
    assert m.format == "ODOL" and m.version == version
    assert m.resolutions == [1.0]
    np.testing.assert_allclose(m.bounding_center, [1, 2, 3])
    np.testing.assert_allclose(m.bbox()[0], [-9, 1, -7])
    lod = m.lods[0]
    assert lod.vertex_count == 441
    assert lod.face_count == n_faces
    assert lod.triangle_count == 2 * grid * grid
    # positions are returned in model-origin space = stored + bounding centre
    np.testing.assert_allclose(lod.positions.min(0), [1, 2, 3])
    np.testing.assert_allclose(lod.positions.max(0), [21, 2, 23])
    np.testing.assert_allclose(lod.normals, np.tile([0, 1, 0], (441, 1)), atol=1e-6)
    np.testing.assert_allclose(lod.uvs.min(0), [0, 0], atol=1e-3)
    np.testing.assert_allclose(lod.uvs.max(0), [2, 4], atol=1e-3)
    assert lod.textures == ["a\\tex_co.paa"]
    assert lod.materials == ["a\\mat.rvmat"]
    assert lod.material_info[0]["stages"] == ["", "a\\multi_co.paa"]
    assert lod.material_info[0]["thermal_stage"] == "" and len(lod.material_info[0]["texgens"]) == 1
    s0, s1 = lod.sections
    assert (s0.texture, s0.material, s0.start) == ("a\\tex_co.paa", "a\\mat.rvmat", 0)
    assert (s1.texture, s1.material) == ("", "")
    assert s0.count + s1.count == lod.triangle_count and s1.start == s0.count
    assert lod.properties == {"class": "House"}
    assert lod.selections["sel"].tolist() == [0, 1, 2, 3, 4]
    assert lod.proxies[0].name == "\\a\\proxy" and lod.proxies[0].index == 7
    assert int(lod.indices.max()) == 440


def test_odol_truncated_lod_reports_p3d_error():
    data, _, _ = build_odol(48)
    # keep the header/table intact but damage the LOD body
    broken = bytearray(data)
    start = struct.unpack_from("<I", data, data.index(b"interpret\0") + 10 + 37)[0]
    broken[start:start + 4] = struct.pack("<I", 0xFFFFFFFF)
    m = p3d.read_p3d(bytes(broken))
    with pytest.raises(p3d.P3dError):
        m.lods[0]


def test_odol_unsupported_version():
    with pytest.raises(p3d.P3dError):
        p3d.read_p3d(b"ODOL" + struct.pack("<II", 7, 1) + bytes(200))


# --------------------------------------------------------------------------
# real data
# --------------------------------------------------------------------------

def _check_model(path, max_extent=400.0):
    m = p3d.read_p3d(path)
    vis = m.visual_lods()
    for i in range(len(m.resolutions)):
        lod = m.lods[i]
        assert lod.positions.shape == (lod.vertex_count, 3), path
        assert lod.normals.shape == lod.positions.shape, path
        assert lod.uvs.shape == (lod.vertex_count, 2), path
        assert lod.vertex_count < 2_000_000 and lod.triangle_count < 2_000_000, path
        if lod.triangle_count:
            assert int(lod.indices.max()) < lod.vertex_count, path
            assert sum(s.count for s in lod.sections) <= lod.triangle_count, path
        if lod.vertex_count:
            assert np.isfinite(lod.positions).all(), path
            lo, hi = lod.bbox
            assert float(np.abs(lo).max()) < max_extent and float(np.abs(hi).max()) < max_extent, path
        if i in vis and lod.vertex_count:
            ln = np.linalg.norm(lod.normals, axis=1)
            assert np.median(ln) == pytest.approx(1.0, abs=0.02), path
    return m


def _sample(root, pattern="*.p3d", step=150, limit=40):
    files = sorted(root.rglob(pattern))
    return files[::step][:limit]


def test_arma2_odol_v50_bush():
    path = data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    m = _check_model(path)
    assert (m.format, m.version) == ("ODOL", 50)
    assert len(m.resolutions) == 10
    lod = m.lods[0]
    assert (lod.vertex_count, lod.triangle_count) == (7845, 5147)
    assert len(lod.sections) == 3
    assert all(s.texture.lower().endswith(".paa") for s in lod.sections)
    lo, hi = m.bbox()
    assert np.all(hi - lo > 1.0) and np.all(hi - lo < 12.0)       # a bush of a few metres
    assert m.lods[m.visual_lods()[-1]].triangle_count < 100       # the last LOD is tiny


def test_arma2_odol_sample():
    root = data_path("ca", "structures")
    files = _sample(root)
    assert files
    versions = set()
    for f in files:
        with open(f, "rb") as fh:
            if fh.read(4) != b"ODOL":
                continue
        versions.add(_check_model(f).version)
    assert versions <= {40, 43, 47, 48, 49, 50} and versions


def test_dayz_odol_v56_house():
    path = data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    m = _check_model(path)
    assert (m.format, m.version) == ("ODOL", 56)
    lod = m.lods[0]
    assert lod.vertex_count > 5000 and lod.triangle_count > 5000
    lo, hi = m.bbox()
    assert np.all(hi - lo > 5.0) and np.all(hi - lo < 30.0)       # house sized
    # LOD boxes sit inside the header box (small slack for proxies/rounding)
    for i in m.visual_lods():
        l0, h0 = m.lods[i].bbox
        assert np.all(l0 >= lo - 0.5) and np.all(h0 <= hi + 0.5)
    assert any(lod.diffuse_texture(s).lower().endswith(".paa") for s in lod.sections)
    assert m.find_lod("geometry") is not None
    assert len(lod.proxies) > 0


def test_dayz_sample_odol_and_mlod():
    root = data_path("DZ", "structures")
    files = _sample(root, step=120, limit=45)
    kinds = set()
    for f in files:
        m = _check_model(f, max_extent=2000.0)
        kinds.add((m.format, m.version))
    assert ("ODOL", 56) in kinds


def test_dayz_mlod():
    path = data_path("DZ", "structures", "roads", "Parts", "asf1_0 2000.p3d")
    m = _check_model(path, max_extent=4000.0)
    assert m.format == "MLOD"
    lod = m.lods[m.visual_lods()[0]]
    assert lod.triangle_count > 0
    lo, hi = lod.bbox
    assert float((hi - lo).max()) > 5.0


def _compare_with_mlod(odol_path, mlod_path, tol=2e-3):
    a = p3d.read_p3d(odol_path)
    b = p3d.read_p3d(mlod_path)
    va, vb = a.visual_lods(), b.visual_lods()
    assert len(va) == len(vb)
    for ia, ib in zip(va, vb):
        la, lb = a.lods[ia], b.lods[ib]
        assert la.triangle_count == lb.triangle_count
        assert la.face_count == lb.face_count
        np.testing.assert_allclose(la.bbox[0], lb.bbox[0], atol=tol)
        np.testing.assert_allclose(la.bbox[1], lb.bbox[1], atol=tol)
        np.testing.assert_allclose(la.uvs.min(0), lb.uvs.min(0), atol=2e-3)
        np.testing.assert_allclose(la.uvs.max(0), lb.uvs.max(0), atol=2e-3)
        # same surface orientation: area-weighted mean normal agrees
        def mean_face_normal(l):
            p = l.positions[l.indices]
            return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(0)
        na, nb = mean_face_normal(la), mean_face_normal(lb)
        np.testing.assert_allclose(na, nb, atol=1e-2 + 1e-3 * np.abs(nb).max())
        assert {s.texture.lower() for s in la.sections if s.texture} == \
               {s.texture.lower() for s in lb.sections if s.texture}
    return a, b


def test_dayz_odol_matches_its_mlod_source():
    """P:\\Bandage.p3d (ODOL v54) and P:\\Bandage_mlod.p3d are the same model in both formats."""
    odol = data_path("Bandage.p3d")
    mlod = data_path("Bandage_mlod.p3d")
    a, b = _compare_with_mlod(odol, mlod)
    assert a.format == "ODOL" and b.format == "MLOD"
    la, lb = a.lods[a.visual_lods()[0]], b.lods[b.visual_lods()[0]]
    assert la.vertex_count == lb.vertex_count == 250
    # vertex for vertex: normals agree
    key = lambda l: {tuple(np.round(np.r_[p, uv], 3)): i for i, (p, uv) in enumerate(zip(l.positions, l.uvs))}
    ka, kb = key(la), key(lb)
    common = set(ka) & set(kb)
    assert len(common) > 100
    dots = [float(la.normals[ka[k]] @ lb.normals[kb[k]]) for k in common]
    assert min(dots) > 0.97


def test_mlod_second_uv_set():
    """#UVSet# 1 is the second UV set; it takes part in vertex splitting."""
    lod_bytes = bytearray(build_mlod_lod(1.0))
    # per face corner (4 for the quad, 3 for the triangle): u2, v2
    uv2 = struct.pack("<I", 1) + struct.pack("<14f", 0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.2, 0.9, 0.9, 0.8, 0.9, 0.9, 0.8)
    marker = lod_bytes.index(b"\x01#EndOfFile#")
    lod_bytes[marker:marker] = tagg("#UVSet#", uv2)
    m = p3d.read_p3d(b"MLOD" + struct.pack("<II", 0x101, 1) + bytes(lod_bytes))
    lod = m.lods[0]
    assert lod.uvs2 is not None and lod.uvs2.shape == lod.uvs.shape == (7, 2)
    quad = lod.uvs2[np.unique(lod.indices[:2])]
    assert sorted((round(float(u), 3), round(float(v), 3)) for u, v in quad) == [
        (0.1, 0.1), (0.1, 0.2), (0.2, 0.1), (0.2, 0.2)]
    tri = lod.uvs2[np.unique(lod.indices[2:])]
    assert float(tri.min()) == pytest.approx(0.8) and float(tri.max()) == pytest.approx(0.9)
    # without the tagg there is no second set
    assert p3d.read_p3d(build_mlod()).lods[0].uvs2 is None
