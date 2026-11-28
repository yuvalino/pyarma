"""Materials and per-section texturing (multi-materials, rvmat resolution, alpha handling)."""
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
class TexGen0 { uvSource = "tex"; class uvTransform { aside[] = {2,0,0}; up[] = {0,3,0}; dir[] = {0,0,1}; pos[] = {0.5,0.25,0}; }; };
class TexGen1 { uvSource = "tex1"; };
class Stage0 { texture = "a\co0_co.paa"; texGen = 0; };
class Stage1 { texture = "a\co1_co.paa"; texGen = 0; };
class Stage2 { texture = "a\co2_co.paa"; texGen = 0; };
class Stage3 { texture = "a\co3_co.paa"; texGen = 0; };
class Stage4 { texture = "a\mask.paa"; texGen = 1; };
class Stage9 { texture = "a\macro_mc.paa"; texGen = 1; };
'''

RVMAT_SUPER = r'''
PixelShaderID = "Super";
class Stage1 { texture = "a\x_nohq.paa"; uvSource = "tex"; class uvTransform { aside[] = {1,0,0}; up[] = {0,1,0}; dir[] = {0,0,0}; pos[] = {0,0,0}; }; };
class Stage2 { texture = "a\x_dt.paa"; uvSource = "tex"; };
'''


def test_material_from_rvmat_text():
    m = material.from_config(config.parse_text(RVMAT_MULTI), "a\\m.rvmat")
    assert m.is_multi and m.shader_name == "Multi" and not m.is_foliage
    assert [m.stage(i) for i in range(5)] == ["a\\co0_co.paa", "a\\co1_co.paa", "a\\co2_co.paa", "a\\co3_co.paa",
                                              "a\\mask.paa"]
    assert m.stage(9) == "a\\macro_mc.paa" and m.stage(7) == "" and m.stage(99) == ""
    g = m.texgen(0)
    assert g.u == (2.0, 0.0, 0.5) and g.v == (0.0, 3.0, 0.25) and not g.second_set
    assert m.texgen(4).second_set and m.texgen(4).u == (1.0, 0.0, 0.0)
    s = material.from_config(config.parse_text(RVMAT_SUPER))
    assert s.shader_name == "Super" and not s.is_multi
    assert s.stage(0) == "" and s.stage(1) == "a\\x_nohq.paa"


def test_material_from_odol_record():
    ident = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    scaled = [1.75, 0, 0, 0, 1.75, 0, 0, 0, 1, 0, 0.15, 0]
    info = {"name": "m", "pixel_shader": 103, "render_flags": 0,
            "stages": ["c0", "c1", "c2", "c3", "mask"], "stage_texgen": [0, 1, 1, 1, 2],
            "texgens": [{"uv_source": 1, "matrix": scaled}, {"uv_source": 1, "matrix": ident},
                        {"uv_source": 5, "matrix": ident}]}
    m = material.from_odol(info)
    assert m.is_multi
    assert m.texgen(0).u == (1.75, 0.0, 0.0) and m.texgen(0).v == (0.0, 1.75, pytest.approx(0.15))
    assert m.texgen(4).second_set and not m.texgen(3).second_set
    tree = material.from_odol({"name": "t", "pixel_shader": 114, "stages": ["", "n"], "stage_texgen": [0, 0],
                               "texgens": []})
    assert tree.is_foliage and tree.shader_name == "TreeAdv"


def _lod(sections, material_info=(), proxies=()):
    z = np.zeros((3, 3), np.float32)
    return Lod(1.0, z, z, np.zeros((3, 2), np.float32), np.zeros((30, 3), np.uint32), list(sections),
               material_info=list(material_info), proxies=list(proxies))


def test_build_sections_synthetic():
    multi = {"name": "multi.rvmat", "pixel_shader": 103, "stages": ["c0_co.paa", "c1_co.paa", "c2_co.paa",
             "c3_co.paa", "mask.paa", "", "", "", "", "mc.paa"], "stage_texgen": [0] * 4 + [1] + [0] * 5,
             "texgens": [{"uv_source": 1, "matrix": [2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0]},
                         {"uv_source": 5, "matrix": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]}]}
    leaves = {"name": "leaf.rvmat", "pixel_shader": 114, "stages": ["", "l_no.paa"], "stage_texgen": [0, 0],
              "texgens": []}
    plain = {"name": "p.rvmat", "pixel_shader": 102, "stages": ["", "p_nohq.paa", "p_alt_co.paa"],
             "stage_texgen": [0, 0, 0], "texgens": []}
    lod = _lod([Section("", "", 0, 2), Section("", "multi.rvmat", 2, 10), Section("leaf_ca.paa", "leaf.rvmat", 12, 8),
                Section("", "p.rvmat", 20, 5), Section("#(argb,8,8,3)color(1,0,0,1,co)", "p.rvmat", 25, 5)],
               [multi, leaves, plain], [Proxy("x", np.zeros((4, 3), np.float32))])
    secs = rcache.build_sections(lod)
    assert [s["kind"] for s in secs] == ["multi", "simple", "simple", "simple"]      # proxy triangles dropped
    m = secs[0]
    assert (m["start"], m["count"]) == (6, 30)
    assert m["co"] == ["c0_co.paa", "c1_co.paa", "c2_co.paa", "c3_co.paa"] and m["mask"] == "mask.paa"
    assert m["mc"] == "mc.paa" and m["mask_uv2"] is True
    assert m["xf"][0] == [2, 0, 0, 0, 2, 0] and m["xf"][4] == [1, 0, 0, 0, 1, 0]
    assert secs[1]["foliage"] and secs[1]["texture"] == "leaf_ca.paa"
    assert secs[2]["texture"] == "p_alt_co.paa" and not secs[2]["foliage"]           # resolved through the material
    assert secs[3]["texture"].startswith("#(argb")                                   # procedural colour kept
    # without proxies an untextured, unmaterialed section is kept (drawn plain)
    assert len(rcache.build_sections(_lod([Section("", "", 0, 30)]))) == 1


def test_build_sections_resolves_rvmat_for_mlod(tmp_path):
    """MLOD sections carry only the rvmat path; the material file is read through the file system."""
    from pyarma.core.vfs import FileSystem
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "m.rvmat").write_text(RVMAT_MULTI)
    fs = FileSystem()
    fs.mount_dir(tmp_path)
    secs = rcache.build_sections(_lod([Section("", "a\\m.rvmat", 0, 30)]), fs)
    assert secs[0]["kind"] == "multi" and secs[0]["mask"] == "a\\mask.paa" and secs[0]["xf"][0] == [2, 0, 0.5, 0, 3, 0.25]
    missing = rcache.build_sections(_lod([Section("t_co.paa", "a\\nope.rvmat", 0, 30)]), fs)
    assert missing[0]["kind"] == "simple" and missing[0]["texture"] == "t_co.paa"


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
    kept = [s for s in lod.sections if s.count > 0 and (s.texture or s.material)]
    assert len(secs) == len(kept) == len(lod.sections) - 1          # only the proxy triangles are dropped
    for rec, s in zip(secs, kept):
        assert (rec["start"], rec["count"]) == (s.start * 3, s.count * 3)
        assert rec["material"] == s.material
        if rec["kind"] == "simple" and s.texture:
            assert rec["texture"] == s.texture
    by_mat = {s["material"].rsplit("\\", 1)[-1]: s for s in secs}
    walls = by_mat["housev_1i1_wood_planks_brick.rvmat"]
    assert walls["kind"] == "multi" and walls["mask_uv2"]
    assert [t.rsplit("\\", 1)[-1] for t in walls["co"]] == [
        "bricks_broken02_dirt_co.paa", "wood_planks_green_co.paa", "wood_planks_red_co.paa",
        "roof_grey_old_wave_01_co.paa"]
    assert walls["mask"].endswith("housev_1i1_mask.paa")
    assert walls["xf"][0][0] == pytest.approx(1.75) and walls["xf"][3][0] == pytest.approx(1.0)
    assert by_mat["housev_1i1_int_multi.rvmat"]["kind"] == "multi"
    win = by_mat["housev_1i1_windows.rvmat"]
    assert win["kind"] == "simple" and win["texture"].endswith("housev_1i1_window_co.paa")
    assert by_mat["universal_metal.rvmat"]["texture"].startswith("#(argb")
    # every texture the sections name exists
    from pyarma.render.renderer import section_textures
    for rec in secs:
        for t in section_textures(rec):
            assert t.startswith("#") or fs.exists(t), t
    assert lod.uvs2 is not None and lod.uvs2.shape == lod.uvs.shape
    assert 0.0 <= float(lod.uvs2.min()) and float(lod.uvs2.max()) <= 1.0


def test_house_mask_puts_roof_texture_on_the_roof(house_lod):
    """Black/red/green/blue of the mask select colour maps 0..3: the roof must come out as map 3."""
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


def test_house_roof_pixels_are_roof_texture():
    """Render the house from straight above: the roof is the grey roof sheet, not the brick/plank maps."""
    pytest.importorskip("wgpu")
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    from pyarma.render.shots import ShotSession
    try:
        s = ShotSession(max_texture_size=1024)
        s._ensure_gpu()
    except Exception as e:      # noqa: BLE001
        pytest.skip(f"no usable wgpu adapter: {e}")
    with s:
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
    # a patch on one roof slope, away from the ridge, chimneys and the dormer
    cy, cx = int(ys.mean()), int(xs.mean())
    half = (xs.max() - xs.min()) // 2
    patch = res.color[cy - 12:cy + 12, cx - int(half * 0.6):cx - int(half * 0.3), :3].astype(np.float64)
    assert patch.std(axis=(0, 1)).max() < 40                        # one material, not a mix of maps
    got = _mean_chroma(patch ** 2.2)
    dist = {k: float(np.abs(got - v).sum()) for k, v in tex.items()}
    assert min(dist, key=dist.get) == "roof_grey_old_wave_01_co.paa", dist
    r, g, b = patch.reshape(-1, 3).mean(0)
    assert abs(r - g) < 14 and abs(g - b) < 14                      # grey sheet metal


def test_foliage_and_glass_sections():
    data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    from pyarma.render.shots import build_fs
    fs = build_fs()
    m = fs.read_model("ca\\plants_pmc\\bush\\b_hip2s_pmc.p3d")
    secs = rcache.build_sections(m.lods[0], fs)
    assert [s["foliage"] for s in secs] == [True, True, True]       # TreeAdv leaves and TreeAdvTrunk
    assert secs[0]["shader"] == "TreeAdv" and secs[2]["shader"] == "TreeAdvTrunk"
    fs.close()
