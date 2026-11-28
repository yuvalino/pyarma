"""Materials and per-section texturing (multi-materials, rvmat resolution, alpha handling)."""
import struct

import numpy as np
import pytest

from conftest import data_path
from pyarma.core import config, material
from pyarma.core.p3d.model import Lod, Proxy, Section
from pyarma.render import cache as rcache

HOUSE = "dz\\structures\\residential\\houses\\house_1w01.p3d"

RVMAT_MULTI = r'''
PixelShaderID = "Multi";
VertexShaderID = "Multi";
renderFlags[] = {"NoZWrite", "AlphaTest64"};
class TexGen0 { uvSource = "tex"; class uvTransform { aside[] = {2,0,0}; up[] = {0,3,0}; dir[] = {0,0,1}; pos[] = {0.5,0.25,0}; }; };
class TexGen1 : TexGen0 {};
class TexGen2 : TexGen1 { class uvTransform : uvTransform { pos[] = {0,0,0}; }; };
class TexGen4 { uvSource = "tex1"; };
class Stage0 { texture = "a\co0_co.paa"; texGen = 0; };
class Stage1 { texture = "a\co1_co.paa"; texGen = 1; };
class Stage2 { texture = "a\co2_co.tga"; };
class Stage3 { texture = "a\co3_co.paa"; texGen = 3; };
class Stage4 { texture = "a\mask.paa"; texGen = 4; };
class Stage9 { texture = "a\macro_mc.paa"; texGen = 4; };
class Stage12 { };
class StageTI { texture = "a\ti_ca.paa"; };
'''

RVMAT_OLD_STYLE = r'''
PixelShaderID = "NormalMapSpecularDIMap";
class Stage1 { texture = "a\x_nohq.paa"; uvSource = "tex"; class uvTransform { aside[] = {4,0,0}; up[] = {0,5,0}; dir[] = {0,0,0}; pos[] = {0,0,0}; }; };
class Stage2 { texture = "a\x_smdi.paa"; uvSource = "tex1"; };
'''


def test_material_from_rvmat_text_with_inheritance():
    m = material.from_config(config.parse_text(RVMAT_MULTI), "a\\m.rvmat")
    assert m.is_multi and m.shader_name == "Multi" and not m.forces_alpha_test
    assert len(m.stages) == 10                               # up to the highest stage with a texture
    assert [m.stage(i) for i in range(5)] == ["a\\co0_co.paa", "a\\co1_co.paa", "a\\co2_co.tga", "a\\co3_co.paa",
                                              "a\\mask.paa"]
    assert m.stage(9) == "a\\macro_mc.paa" and m.stage(7) == "" and m.stage(99) == ""
    assert m.thermal_stage == "a\\ti_ca.paa"
    g = m.slot(0)
    assert g.u == (2.0, 0.0, 0.5) and g.v == (0.0, 3.0, 0.25) and not g.second_set
    assert m.slot(1).u == (2.0, 0.0, 0.5)                    # class TexGen1 : TexGen0 {}
    assert m.slot(2).u == (2.0, 0.0, 0.0) and m.slot(2).v == (0.0, 3.0, 0.0)   # nested class inherits too
    assert m.slot(3).u == (1.0, 0.0, 0.0)                    # TexGen3 not declared: identity, first UV set
    assert m.slot(4).second_set
    assert m.stage_texgen[2] == 2                            # no texGen entry: the stage's own number
    assert m.flag("NoZWrite") and m.alpha_test_flag and not m.flag("AddBlend")


def test_material_old_style_rvmat():
    m = material.from_config(config.parse_text(RVMAT_OLD_STYLE))
    assert m.shader_name == "NormalMapSpecularDIMap" and not m.is_multi
    assert m.stage(0) == "" and m.stage(1) == "a\\x_nohq.paa"
    assert m.texgen(1).u == (4.0, 0.0, 0.0) and m.texgen(1).v == (0.0, 5.0, 0.0)
    assert m.texgen(2).second_set


def test_material_from_odol_record():
    ident = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    scaled = [1.75, 0, 0, 0, 1.75, 0, 0, 0, 1, 0, 0.15, 0]
    info = {"name": "m", "pixel_shader": 103, "render_flags": 2,
            "stages": ["c0", "c1", "c2", "c3", "mask"], "stage_texgen": [0, 1, 1, 1, 2],
            "texgens": [{"uv_source": 1, "matrix": scaled}, {"uv_source": 1, "matrix": ident},
                        {"uv_source": 5, "matrix": ident}], "thermal_stage": "ti"}
    m = material.from_odol(info)
    assert m.is_multi and m.thermal_stage == "ti" and m.flag("NoZWrite")
    assert m.slot(0).u == (1.75, 0.0, 0.0) and m.slot(0).v == (0.0, 1.75, pytest.approx(0.15))
    assert m.texgen(4).second_set and not m.texgen(3).second_set       # through the stored indices
    assert m.slot(2).second_set and not m.slot(4).second_set           # by slot number
    tree = material.from_odol({"name": "t", "pixel_shader": 114, "stages": ["", "n"], "stage_texgen": [0, 0],
                               "texgens": []})
    assert tree.forces_alpha_test and tree.is_foliage and tree.shader_name == "TreeAdv"
    grass = material.from_odol({"name": "g", "pixel_shader": 59, "stages": []})
    assert not grass.forces_alpha_test and grass.shader_name == "Grass"
    assert material.from_odol({"pixel_shader": 127}).shader_name == "SuperExt"


def test_texture_colour_space_by_suffix():
    srgb = ["a\\wall_co.paa", "a\\leaf_ca.paa", "a\\macro_mc.paa", "a\\noSuffix.paa", "#(argb,8,8,3)color(1,0,0,1,co)"]
    linear = ["a\\house_mask.paa", "a\\x_nohq.paa", "a\\x_smdi.paa", "a\\x_as.paa", "a\\x_dtsmdi.paa", "a\\x_dt.paa",
              "#(argb,8,8,3)color(0.5,0.5,1,1,nohq)", "A\\X_MASK.PAA"]
    assert all(material.texture_is_srgb(t) for t in srgb)
    assert not any(material.texture_is_srgb(t) for t in linear)


def test_config_class_inheritance_lookup():
    c = config.parse_text("class A { x = 1; class In { y = 2; }; }; class B : A { z = 3; }; class C : B { x = 9; };")
    assert c["B"].lookup("x") == 1 and c["B"].lookup("z") == 3 and c["B"].get("x") is None
    assert c["C"].lookup("x") == 9 and c["C"].lookup("In")["y"] == 2
    assert c["C"].base() is c["B"] and c["A"].base() is None and c["C"].lookup("nope", 7) == 7


def _lod(sections, material_info=(), proxies=()):
    z = np.zeros((3, 3), np.float32)
    return Lod(1.0, z, z, np.zeros((3, 2), np.float32), np.zeros((40, 3), np.uint32), list(sections),
               material_info=list(material_info), proxies=list(proxies))


def test_build_sections_synthetic():
    multi = {"name": "multi.rvmat", "pixel_shader": 103, "stages": ["c0_co.paa", "c1_co.paa", "c2_co.paa",
             "c3_co.paa", "mask.paa", "", "", "", "", "mc.paa"], "stage_texgen": [3, 3, 3, 3, 3, 0, 0, 0, 0, 0],
             "texgens": [{"uv_source": 1, "matrix": [2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0]}] * 4
             + [{"uv_source": 5, "matrix": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]}]}
    leaves = {"name": "leaf.rvmat", "pixel_shader": 114, "stages": ["", "l_no.paa"], "stage_texgen": [0, 0],
              "texgens": []}
    plain = {"name": "p.rvmat", "pixel_shader": 102, "stages": ["", "p_nohq.paa", "p_alt_co.paa"],
             "stage_texgen": [0, 0, 0], "texgens": []}
    stage0 = {"name": "s0.rvmat", "pixel_shader": 0, "stages": ["base_co.paa"], "stage_texgen": [0], "texgens": []}
    decal = {"name": "decal.rvmat", "pixel_shader": 102, "stages": [""], "stage_texgen": [0], "texgens": [],
             "render_flags": 0x2 | 0x100}
    lod = _lod([Section("", "", 0, 2, 0x10002000),                       # hidden proxy faces
                Section("", "multi.rvmat", 2, 10, 0x2000),
                Section("leaf_ca.paa", "leaf.rvmat", 12, 8, 0x200),
                Section("", "p.rvmat", 20, 5),
                Section("#(argb,8,8,3)color(1,0,0,1,co)", "p.rvmat", 25, 5),
                Section("", "s0.rvmat", 30, 2),
                Section("glass_ca.paa", "p.rvmat", 32, 2, 0x100 | 0x4000),
                Section("hidden_co.paa", "p.rvmat", 34, 2, 0x400000),    # hidden face
                Section("d_ca.paa", "decal.rvmat", 36, 4, 0x100 | 0xC000)],
               [multi, leaves, plain, stage0, decal], [Proxy("x", np.zeros((4, 3), np.float32))])
    secs = rcache.build_sections(lod)
    assert [s["kind"] for s in secs] == ["multi"] + ["simple"] * 6
    m = secs[0]
    assert (m["start"], m["count"], m["alpha"]) == (6, 30, "opaque")
    assert m["co"] == ["c0_co.paa", "c1_co.paa", "c2_co.paa", "c3_co.paa"] and m["mask"] == "mask.paa"
    assert m["mc"] == "mc.paa"
    # coordinates are fixed per slot (layer k -> texgen k, mask -> texgen 4), not the stored stage indices
    assert m["xf"][0] == [2, 0, 0, 0, 2, 0] and m["xf"][4] == [1, 0, 0, 0, 1, 0]
    assert m["uvset"] == [0, 0, 0, 0, 1] and m["mask_uv2"] is True
    leaf, no_tex, proc, base, glass, dec = secs[1:]
    assert leaf["alpha"] == "test" and leaf["foliage"] and leaf["texture"] == "leaf_ca.paa"
    assert no_tex["texture"] == "" and no_tex["alpha"] == "opaque"       # stage 0 is empty: white, no name guessing
    assert proc["texture"].startswith("#(argb")
    assert base["texture"] == "base_co.paa"                              # stage 0 is the base colour
    assert glass["alpha"] == "blend" and glass["clamp"] == [True, False]
    assert dec["alpha"] == "test" and dec["no_zwrite"] and dec["clamp"] == [True, True]   # AlphaTest flag: blend -> test
    assert all(s["texture"] != "hidden_co.paa" for s in secs)
    # a LOD without flags or materials is drawn plain
    plain_lod = rcache.build_sections(_lod([Section("", "", 0, 40)]))
    assert len(plain_lod) == 1 and plain_lod[0]["alpha"] == "opaque"


def _tiny_paa(flag=None):
    tag = b""
    if flag is not None:
        tag = b"GGATGALF" + struct.pack("<II", 4, flag)
    return struct.pack("<H", 0xFF05) + tag + struct.pack("<H", 0) + struct.pack("<HH", 4, 4) \
        + (16).to_bytes(3, "little") + bytes(16) + struct.pack("<HH", 0, 0)


def test_build_sections_mlod_uses_rvmat_and_texture_flag(tmp_path):
    """MLOD: the material is read through the file system, alpha comes from the texture's FLAG tag."""
    from pyarma.core.vfs import FileSystem
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "m.rvmat").write_text(RVMAT_MULTI)
    (tmp_path / "a" / "tree.rvmat").write_text('PixelShaderID = "TreeAdv";')
    (tmp_path / "a" / "blend_ca.paa").write_bytes(_tiny_paa(1))
    (tmp_path / "a" / "test_ca.paa").write_bytes(_tiny_paa(2))
    (tmp_path / "a" / "plain_co.paa").write_bytes(_tiny_paa(None))       # DXT5 without FLAG: opaque
    fs = FileSystem()
    fs.mount_dir(tmp_path)
    lod = _lod([Section("", "a\\m.rvmat", 0, 10), Section("a\\blend_ca.paa", "", 10, 5),
                Section("a\\test_ca.tga", "", 15, 5), Section("a\\plain_co.paa", "", 20, 5),
                Section("a\\plain_co.paa", "a\\tree.rvmat", 25, 5), Section("t_co.paa", "a\\nope.rvmat", 30, 5),
                Section("#(argb,8,8,3)color(1,1,1,0.5,ca)", "", 35, 5)])
    secs = rcache.build_sections(lod, fs, binarized=False)
    assert secs[0]["kind"] == "multi" and secs[0]["mask"] == "a\\mask.paa" and secs[0]["xf"][0] == [2, 0, 0.5, 0, 3, 0.25]
    assert secs[0]["xf"][1] == [2, 0, 0.5, 0, 3, 0.25] and secs[0]["uvset"] == [0, 0, 0, 0, 1]
    assert [s["alpha"] for s in secs[1:]] == ["blend", "test", "opaque", "test", "opaque", "blend"]
    assert secs[5]["kind"] == "simple" and secs[5]["texture"] == "t_co.paa"


# ---- real data ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def house_lod():
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    from pyarma.render.shots import build_fs
    fs = build_fs()
    m = fs.read_model(HOUSE)
    yield fs, m.lods[m.visual_lods()[0]]
    fs.close()


def test_house_sections_match_model(house_lod):
    fs, lod = house_lod
    secs = rcache.build_sections(lod, fs)
    kept = [s for s in lod.sections if s.count > 0 and not s.flags & 0x10400000]
    assert len(secs) == len(kept) == len(lod.sections) - 1          # only the proxy triangles are hidden
    assert lod.sections[0].flags == 0x10002000 and lod.sections[0].count == len(lod.proxies) == 19
    for rec, s in zip(secs, kept):
        assert (rec["start"], rec["count"]) == (s.start * 3, s.count * 3)
        assert rec["material"] == s.material
        assert rec["alpha"] == ("blend" if s.flags & 0x100 else "test" if s.flags & 0x200 else "opaque") \
            or rec["kind"] == "multi"
        if rec["kind"] == "simple" and s.texture:
            assert rec["texture"] == s.texture
    by_mat = {s["material"].rsplit("\\", 1)[-1]: s for s in secs}
    walls = by_mat["housev_1i1_wood_planks_brick.rvmat"]
    assert walls["kind"] == "multi" and walls["uvset"] == [0, 0, 0, 0, 1]
    assert [t.rsplit("\\", 1)[-1] for t in walls["co"]] == [
        "bricks_broken02_dirt_co.paa", "wood_planks_green_co.paa", "wood_planks_red_co.paa",
        "roof_grey_old_wave_01_co.paa"]
    assert walls["mask"].endswith("housev_1i1_mask.paa")
    assert walls["xf"][0][0] == pytest.approx(1.75) and walls["xf"][3][0] == pytest.approx(1.0)
    assert by_mat["housev_1i1_int_multi.rvmat"]["kind"] == "multi"
    win = by_mat["housev_1i1_windows.rvmat"]
    assert win["kind"] == "simple" and win["texture"].endswith("housev_1i1_window_co.paa")
    assert by_mat["universal_metal.rvmat"]["texture"].startswith("#(argb")
    assert {s["alpha"] for s in secs} >= {"opaque"}
    from pyarma.render.renderer import section_textures
    for rec in secs:
        for t in section_textures(rec):
            assert t.startswith("#") or fs.exists(t), t
    assert lod.uvs2 is not None and lod.uvs2.shape == lod.uvs.shape
    assert 0.0 <= float(lod.uvs2.min()) and float(lod.uvs2.max()) <= 1.0
    # the embedded material and the loose rvmat describe the same thing
    emb = material.from_odol(next(m for m in lod.material_info if m["name"] == walls["material"]))
    loose = material.load_rvmat(walls["material"], fs)
    assert loose is not None and loose.is_multi
    assert [t.lower() for t in loose.stages[:5]] == [t.lower() for t in emb.stages[:5]]
    for k in range(5):
        assert loose.slot(k).u == pytest.approx(emb.slot(k).u) and loose.slot(k).v == pytest.approx(emb.slot(k).v)
        assert loose.slot(k).uv_source == emb.slot(k).uv_source
    assert len(emb.stages) == 15 and emb.thermal_stage == ""


def test_house_mask_puts_roof_texture_on_the_roof(house_lod):
    """Mask red/green/blue select colour layers 1/2/3 over layer 0: the roof must come out as layer 3."""
    fs, lod = house_lod
    sec = next(s for s in lod.sections if s.material.endswith("housev_1i1_wood_planks_brick.rvmat"))
    mi = next(m for m in lod.material_info if m["name"] == sec.material)
    img = fs.read_texture(mi["stages"][4]).rgba(0).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    vid = np.unique(lod.indices[sec.start:sec.start + sec.count])
    uv = lod.uvs2[vid]
    px = img[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
    y = lod.positions[vid, 1]
    roof = px[y > np.percentile(y, 85)]
    assert roof[:, 2].mean() > 0.6 and roof[:, 0].mean() < 0.35 and roof[:, 1].mean() < 0.2    # blue = layer 3


def _mean_chroma(rgb):
    rgb = np.asarray(rgb, dtype=np.float64).reshape(-1, 3).mean(0)
    return rgb / rgb.sum()


@pytest.fixture(scope="module")
def gpu_session():
    pytest.importorskip("wgpu")
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession(max_texture_size=1024)
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001
        pytest.skip(f"no usable wgpu adapter: {e}")
    yield s
    s.close()


def test_house_roof_pixels_are_roof_texture(gpu_session):
    """Render the house from straight above: the roof is the grey roof sheet, not the brick/plank maps."""
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    s = gpu_session
    res = s.object(HOUSE, campos=(0.0, 40.0, -2.6), lookat=(0.0, 3.0, -2.5), up=(0, 0, 1), fov=30,
                   size=(400, 400), ids=True, sun=(180.0, 89.0))
    assert s.renderer.store.errors == {}
    tex = {}
    for name in ("roof_grey_old_wave_01_co.paa", "bricks\\bricks_broken02_dirt_co.paa",
                 "wood\\wood_planks_red_co.paa", "wood\\wood_planks_green_co.paa"):
        t = s.fs.read_texture("dz\\structures\\data\\" + name)
        tex[name] = _mean_chroma(t.rgba(3)[..., :3].astype(np.float64) ** 2.2)
    ys, xs = np.nonzero(res.ids == 1)
    assert ys.size > 20000
    cy, cx = int(ys.mean()), int(xs.mean())
    half = (xs.max() - xs.min()) // 2
    patch = res.color[cy - 12:cy + 12, cx - int(half * 0.6):cx - int(half * 0.3), :3].astype(np.float64)
    assert patch.std(axis=(0, 1)).max() < 40                        # one material, not a mix of maps
    got = _mean_chroma(patch ** 2.2)
    dist = {k: float(np.abs(got - v).sum()) for k, v in tex.items()}
    assert min(dist, key=dist.get) == "roof_grey_old_wave_01_co.paa", dist
    r, g, b = patch.reshape(-1, 3).mean(0)
    assert abs(r - g) < 14 and abs(g - b) < 14                      # grey sheet metal


def test_cached_and_uncached_sections_agree(gpu_session):
    """The section records stored in the cache are the ones a fresh build produces (no stale layout)."""
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    from pyarma.render.cache import ModelStore
    fresh = ModelStore(gpu_session.fs, use_cache=False).model(HOUSE)
    cached = ModelStore(gpu_session.fs, use_cache=True).model(HOUSE)
    again = ModelStore(gpu_session.fs, use_cache=True).model(HOUSE)
    for other in (cached, again):
        assert len(other.lods) == len(fresh.lods)
        for a, b in zip(fresh.lods, other.lods):
            assert a.sections == b.sections
            assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.indices, b.indices)


def test_alpha_modes_render(gpu_session):
    """Opaque sections ignore texture alpha; tested sections cut holes; blended ones are see-through."""
    data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    s = gpu_session
    fs = s.fs
    bush = "ca\\plants_pmc\\bush\\b_hip2s_pmc.p3d"
    m = fs.read_model(bush)
    secs = rcache.build_sections(m.lods[0], fs)
    assert [x["alpha"] for x in secs] == ["test", "test", "test"]    # TreeAdv leaves, TreeAdvTrunk
    assert [x["foliage"] for x in secs] == [True, True, True]
    assert secs[0]["shader"] == "TreeAdv" and secs[2]["shader"] == "TreeAdvTrunk"
    res = s.object(bush, size=(240, 180), ids=True)
    cover = (res.ids == 1).mean()
    assert 0.02 < cover < 0.6                                        # leaves are cut out, not solid cards
    house = s.object(HOUSE, size=(240, 180), ids=True)
    assert (house.ids == 1).mean() > 0.15


# ---- foliage (internal spec: foliage) -------------------------------------------------------

BIRCH = "dz/plants/tree/t_betulapendula_1f.p3d"


def test_foliage_colorization_matrix():
    import colorsys
    from pyarma.render.renderer import FOLIAGE_TARGET_HUE, foliage_colorization_matrix
    orange = np.array([0.39, 0.28, 0.06]) ** 2.2
    m = foliage_colorization_matrix(orange)
    out = m @ orange
    assert out[1] > out[0] and out[1] > out[2]
    assert colorsys.rgb_to_hsv(*np.clip(out, 0, None))[0] * 360 == pytest.approx(FOLIAGE_TARGET_HUE, abs=3)
    grey = m @ np.array([0.3, 0.3, 0.3])
    assert grey == pytest.approx([0.255, 0.255, 0.255], abs=1e-3)       # greys stay grey (only darkened)
    assert foliage_colorization_matrix([0.1, 0.3, 0.05]) is None        # already green: untouched
    red = foliage_colorization_matrix([0.4, 0.05, 0.08])
    out = red @ np.array([0.4, 0.05, 0.08])
    assert out[1] > out[0]


def test_dayz_tree_material_parameters():
    data_path("DZ", "plants", "tree", "t_BetulaPendula_1f.p3d")
    from pyarma.render.shots import build_fs
    fs = build_fs()
    lod = fs.read_model(BIRCH).lods[0]
    secs = rcache.build_sections(lod, fs)
    leaves = next(s for s in secs if s["shader"] == "TreeAdv")
    trunk = next(s for s in secs if s["shader"] == "TreeAdvTrunk")
    assert leaves["alpha"] == "test" and leaves["foliage"]
    tree = leaves["tree"]
    assert tree["adv"] and not tree["trunk"] and trunk["tree"]["trunk"]
    assert tree["stage2"].lower().endswith(("_mca.paa", "_mc.paa")) and tree["uvset"] == 1   # second UV set
    assert tree["colorization"] == pytest.approx([-0.08, -15.0, 2.0, 0.0], abs=1e-4)
    emb = material.from_odol(next(m for m in lod.material_info if m["name"] == leaves["material"]))
    assert emb.tree_colorization == pytest.approx((-0.08, -15.0, 2.0, 0.0), abs=1e-4)
    assert emb.plant_wind == pytest.approx((0.05, 0.1, 50.95, 5.5), abs=1e-3)
    assert set(emb.colors) == {"emissive", "ambient", "diffuse", "forced_diffuse", "specular"}
    loose = material.load_rvmat(leaves["material"], fs)                  # the rvmat says the same
    assert loose.tree_colorization == pytest.approx(emb.tree_colorization, abs=1e-4)
    assert loose.plant_wind == pytest.approx(emb.plant_wind, abs=1e-3)
    assert loose.slot(2).second_set and loose.stage(2).lower() == emb.stage(2).lower()
    assert loose.colors["ambient"] == pytest.approx(emb.colors["ambient"], abs=1e-4)
    # an Arma 2 tree material has no such parameters
    a2 = fs.read_model("ca/plants_pmc/bush/b_hip2s_pmc.p3d").lods[0]
    assert all(material.from_odol(m).tree_colorization is None for m in a2.material_info)
    fs.close()


def _crown_mean(res):
    px = res.color[res.ids == 1][:, :3].astype(np.float64)
    assert px.shape[0] > 300
    return px.mean(0)


def test_birch_crown_is_green_only_with_colorization(gpu_session):
    """ChernarusPlus birch: green-dominant with the calibrated colourisation, orange without it."""
    data_path("DZ", "plants", "tree", "t_BetulaPendula_1f.p3d")
    from pyarma.render.shots import ShotSession
    lookat, campos = (0.0, 9.0, 0.0), (10.0, 11.0, -10.0)             # the crown, above the trunk
    r, g, b = _crown_mean(gpu_session.object(BIRCH, campos=campos, lookat=lookat, fov=25, size=(320, 320), ids=True))
    assert g > r * 1.1 and g > b * 1.3
    with ShotSession(fs=gpu_session.fs, eager_gpu=False, colorize_foliage=False) as raw:
        raw.renderer.gpu = gpu_session.renderer.gpu
        r2, g2, b2 = _crown_mean(raw.object(BIRCH, campos=campos, lookat=lookat, fov=25, size=(320, 320), ids=True))
    assert r2 > g2 > b2                                                # the stored texture is orange/yellow


def test_arma2_trees_keep_their_foliage(gpu_session, capraia_tb):
    """Capraia's most common Arma 2 trees still have a crown (soft-alpha leaf textures)."""
    w = capraia_tb
    counts = np.bincount(w.objects["model"], minlength=len(w.models))
    trees = [i for i in np.argsort(-counts) if "/tree/" in w.models[i].lower().replace(chr(92), "/")][:3]
    assert trees
    for i in trees:
        res = gpu_session.object(w.models[i], size=(240, 240), ids=True)
        cover = (res.ids == 1).mean()
        assert cover > 0.06, (w.models[i], cover)
        r, g, b = _crown_mean(res)
        assert g >= r * 0.8                                            # not recoloured, not washed out
    bush = gpu_session.object("ca/plants_pmc/bush/b_hip2s_pmc.p3d", size=(240, 180), ids=True)
    assert (bush.ids == 1).mean() > 0.02
