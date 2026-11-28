"""DayZ (ODOL v53-v56) model coverage: structural validation and MLOD cross-checks.

The regular suite validates a spread of files; set ``PYARMA_FULL=1`` to validate every .p3d
under ``P:\\DZ`` (about half a minute with ``tools/validate_models.py``, a few minutes here).
"""
import os
import struct

import numpy as np
import pytest

from conftest import DATA_ROOT, data_path
from pyarma.core import p3d
from pyarma.core.p3d.model import Lod, Section
from pyarma.core.p3d.validate import validate_lod, validate_model


def _lod(**kw):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    base = dict(resolution=1.0, positions=pos, normals=np.tile([0, 0, 1], (4, 1)).astype(np.float32),
                uvs=np.zeros((4, 2), np.float32), indices=np.array([[0, 1, 2], [1, 3, 2]], np.uint32),
                sections=[Section("t", "", 0, 2)], face_count=2)
    base.update(kw)
    return Lod(**base)


def test_validate_lod_synthetic():
    assert validate_lod(_lod()) == []
    assert "face index out of range" in validate_lod(_lod(indices=np.array([[0, 1, 9]], np.uint32), face_count=1,
                                                         sections=[Section("t", "", 0, 1)]))
    assert any("sections cover" in p for p in validate_lod(_lod(sections=[Section("t", "", 0, 1)])))
    assert any("section starts" in p for p in validate_lod(_lod(sections=[Section("t", "", 1, 1)])))
    assert any("not unit length" in p for p in validate_lod(_lod(normals=np.full((4, 3), 0.2, np.float32))))
    assert any("outside" in p for p in validate_lod(_lod(), bbox=(np.zeros(3) + 5, np.zeros(3) + 6)))
    assert any("non-finite" in p for p in validate_lod(_lod(uvs=np.full((4, 2), np.nan, np.float32))))
    warn = []
    zero = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
    zero[0] = 0
    assert validate_lod(_lod(normals=zero), warnings=warn) == [] and "zero-length" in warn[0]
    warn = []
    assert validate_lod(_lod(uvs=np.full((4, 2), 9000.0, np.float32)), warnings=warn) == [] and "uv" in warn[0]
    assert any("selection" in p for p in validate_lod(_lod(selections={"s": np.array([7], np.uint32)})))


def _dz_files():
    root = DATA_ROOT / "DZ"
    if not root.exists():
        pytest.skip(f"game data not available: {root}")
    return sorted(str(p) for p in root.rglob("*.p3d"))


def _validate_all(files):
    versions, kinds, bad = {}, {}, []
    for f in files:
        m = p3d.read_p3d(f)
        versions[(m.format, m.version)] = versions.get((m.format, m.version), 0) + 1
        rep = validate_model(m)
        for k in rep["kinds"]:
            kinds[k] = kinds.get(k, 0) + 1
        if rep["problems"]:
            bad.append((f, rep["problems"][:3]))
    return versions, kinds, bad


def test_dayz_models_validate_spread():
    """Every 25th model under P:\\DZ parses completely and passes every structural check."""
    files = _dz_files()[::25]
    assert len(files) > 250
    versions, kinds, bad = _validate_all(files)
    assert bad == []
    assert versions.get(("ODOL", 56), 0) > 250 and set(v for _, v in versions) <= {56, 257, 54, 55}
    assert "unknown" not in kinds
    for k in ("visual", "geometry", "memory", "view_geometry", "fire_geometry"):
        assert kinds.get(k, 0) > 50, k


@pytest.mark.skipif(not os.environ.get("PYARMA_FULL"), reason="set PYARMA_FULL=1 to validate every P:\\DZ model")
def test_dayz_models_validate_all():
    files = _dz_files()
    versions, kinds, bad = _validate_all(files)
    assert bad == []
    assert sum(versions.values()) == len(files) > 8000


def test_dayz_special_lods():
    path = data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    m = p3d.read_p3d(path)
    # visual LODs come first with rising resolution values
    vis = [m.resolutions[i] for i in m.lod_indices("visual")]
    assert vis == sorted(vis) and len(vis) == 3
    geo = m.find_lod("geometry")
    assert geo.triangle_count > 100 and len(geo.selections) > 10          # "componentNN" convex parts
    assert any(n.lower().startswith("component") for n in geo.selections)
    assert "class" in geo.properties or "map" in geo.properties or geo.properties
    mem = m.find_lod("memory")
    assert mem.triangle_count == 0 and mem.vertex_count > 5 and len(mem.selections) > 5
    for name, idx in mem.selections.items():
        assert idx.size == 0 or int(idx.max()) < mem.vertex_count
    lo, hi = m.bbox()
    assert np.all(mem.positions.min(0) > lo - 2) and np.all(mem.positions.max(0) < hi + 2)
    road = m.find_lod("roadway")
    assert road.triangle_count > 10 and validate_lod(road) == []


V56_PAIRS = [
    (("DZ", "gear", "medical", "Bandage.p3d"), "Bandage_mlod.p3d"),
    (("DZ", "vehicles", "water", "Boat_01", "Boat_01.p3d"), "Boat_01_mlod.p3d"),
    (("DZ", "weapons", "firearms", "ak101", "ak101.p3d"), "ak101_mlod.p3d"),
    (("DZ", "weapons", "attachments", "optics", "optic_m68_cco.p3d"), "optic_m68_cco_mlod.p3d"),
    (("DZ", "weapons", "firearms", "aug", "aug_short.p3d"), "aug_short_mlod.p3d"),
    (("DZ", "vehicles", "wheeled", "OffroadHatchback", "OffroadHatchback.p3d"), "OffroadHatchback_mlod.p3d"),
]


@pytest.mark.parametrize("odol_rel,mlod_name", V56_PAIRS, ids=[p[1][:-9] for p in V56_PAIRS])
def test_dayz_v56_matches_mlod_copy(odol_rel, mlod_name):
    """An ODOL v56 model against an editable MLOD copy of the same model (P:\\<name>_mlod.p3d)."""
    a = p3d.read_p3d(data_path(*odol_rel))
    b = p3d.read_p3d(data_path(mlod_name))
    assert (a.format, a.version, b.format) == ("ODOL", 56, "MLOD")
    va, vb = a.visual_lods(), b.visual_lods()
    assert len(va) == len(vb) >= 1
    for ia, ib in zip(va, vb):
        la, lb = a.lods[ia], b.lods[ib]
        assert la.resolution == pytest.approx(lb.resolution)
        assert la.triangle_count == lb.triangle_count
        assert la.face_count == lb.face_count
        np.testing.assert_allclose(la.bbox[0], lb.bbox[0], atol=2e-3)
        np.testing.assert_allclose(la.bbox[1], lb.bbox[1], atol=2e-3)
        np.testing.assert_allclose(la.uvs.min(0), lb.uvs.min(0), atol=3e-3)
        np.testing.assert_allclose(la.uvs.max(0), lb.uvs.max(0), atol=3e-3)
        # same surface: total area and area-weighted normal agree
        def area_vec(l):
            p = l.positions[l.indices].astype(np.float64)
            return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        na, nb = area_vec(la), area_vec(lb)
        assert np.linalg.norm(na, axis=1).sum() == pytest.approx(np.linalg.norm(nb, axis=1).sum(), rel=2e-3)
        np.testing.assert_allclose(na.sum(0), nb.sum(0), atol=1e-3 + 2e-3 * np.abs(nb).sum(0).max())
        assert {s.texture.lower() for s in la.sections if s.texture and not s.texture.startswith("#")} == \
               {s.texture.lower() for s in lb.sections if s.texture and not s.texture.startswith("#")}
        assert {s.material.lower() for s in la.sections if s.material} == \
               {s.material.lower() for s in lb.sections if s.material}
    # the geometry LOD too, when both have one
    ga, gb = a.find_lod("geometry"), b.find_lod("geometry")
    if ga is not None and gb is not None:
        assert ga.triangle_count == gb.triangle_count


def test_bone_map_stored_raw_when_large():
    """A2 character with a 256+ entry bone map: the only file where that array is 1024+ bytes."""
    path = data_path("ca", "characters2", "civil", "woman", "valentinavictim", "valentinavictim.p3d")
    m = p3d.read_p3d(path)
    assert validate_model(m)["problems"] == []


def test_dayz_models_render_sample():
    """Parsed models also draw: a spread of DayZ models each puts geometry on screen."""
    pytest.importorskip("wgpu")
    files = _dz_files()[::330]
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession(max_texture_size=256)
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001
        pytest.skip(f"no usable wgpu adapter: {e}")
    drawn = 0
    with s:
        for f in files:
            gm = s.renderer.store.model(f)
            if not gm.lods:
                continue                      # no visual LOD (pure geometry/helper model)
            res = s.object(f, size=(96, 96), ids=True)
            assert (res.ids > 0).mean() > 0.002, f
            assert np.isfinite(res.color).all() and res.color[res.ids > 0][:, :3].std() >= 0
            drawn += 1
    assert drawn >= len(files) * 0.8


def test_tga_texture_falls_back_to_paa(tmp_path):
    from pyarma.core.vfs import FileSystem
    from pyarma.render.cache import ModelStore
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x_ca.paa").write_bytes(struct.pack("<HH", 0xFF01, 0) + struct.pack("<HH", 4, 4)
                                              + (8).to_bytes(3, "little") + bytes(8) + struct.pack("<HH", 0, 0))
    fs = FileSystem()
    fs.mount_dir(tmp_path)
    store = ModelStore(fs, use_cache=False)
    assert store.texture_path("a\\x_ca.tga") == "a\\x_ca.paa"
    assert store.texture_path("a\\missing.tga") == "a\\missing.tga"
    t = store.texture("a\\x_ca.tga")
    assert t is not None and (t.width, t.height, t.format) == (4, 4, "bc1")


def test_dayz_header_is_parsed_not_guessed():
    """The full v56 header walk lands exactly on the LOD table and exposes the model info."""
    path = data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    m = p3d.read_p3d(path)
    info = m.info
    assert info["header"] == "parsed"
    assert info["class"] == "house" and info["mass"] > 1000
    assert info["skeleton"]["name"] and len(info["skeleton"]["bones"]) == 3
    assert [a["name"].lower() for a in info["animations"]] == ["doors1", "doors2", "doors3"]
    assert all(a["type"] == "rotation" for a in info["animations"])
    sp = info["special_lods"]
    from pyarma.core.p3d import lod_kind
    for name in ("memory", "geometry", "roadway", "paths"):
        assert lod_kind(m.resolutions[sp[name]]) == name
    assert len(info["permanent"]) == len(m.resolutions)
    # the structural fallback finds the same table
    from pyarma.core.p3d import odol
    data = path.read_bytes()
    assert odol._find_lod_table(data, len(m.resolutions), 100) + 8 * len(m.resolutions) <= min(
        s for s, _ in info["lod_ranges"])
    assert odol._table_ok(data, odol._find_lod_table(data, len(m.resolutions), 100), len(m.resolutions))


def test_header_parsed_for_every_sampled_file():
    files = _dz_files()[::40]
    for f in files:
        m = p3d.read_p3d(f)
        if m.format == "ODOL":
            assert m.info["header"] == "parsed", f
    a2 = data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    assert p3d.read_p3d(a2).info["header"] == "parsed"


def test_proxy_records_link_to_sections():
    m = p3d.read_p3d(data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d"))
    lod = m.lods[0]
    hidden = [i for i, s in enumerate(lod.sections) if s.flags & 0x10000000]
    assert hidden == [0]
    assert len(lod.proxies) == 19 and {p.section for p in lod.proxies} == {0}
    assert all(0 <= p.selection < len(lod.selections) for p in lod.proxies)
