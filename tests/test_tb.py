import numpy as np
import pytest

from pyarma.core import tb

ASC = """ncols 3
nrows 2
xllcorner 100.0
yllcorner 0.0
cellsize 5.0
NODATA_value -9999
1 2 3
4 5 6
"""


def test_asc_synthetic(tmp_path):
    p = tmp_path / "h.asc"
    p.write_text(ASC)
    g = tb.read_asc(p)
    assert (g.ncols, g.nrows, g.cellsize, g.xll) == (3, 2, 5.0, 100.0)
    # the file is north-first, we store south-first
    assert g.heights.tolist() == [[4, 5, 6], [1, 2, 3]]


def test_asc_wrong_count(tmp_path):
    p = tmp_path / "h.asc"
    p.write_text(ASC + "7\n")
    with pytest.raises(ValueError):
        tb.read_asc(p)


def test_objects_synthetic(tmp_path):
    p = tmp_path / "objects.txt"
    p.write_text('"tree";105.0;5.0;90.0;0.0;0.0;2.0;1.5;0;\n"rock";100.0;0.0;0;0;0;1;0;0;\n'
                 '"tree";101;1;0;0;0;1;0;0;\n')
    o = tb.read_objects(p)
    assert o.names == ["tree", "rock"]
    assert o.name_index.tolist() == [0, 1, 0]
    assert o.x.tolist() == [105.0, 100.0, 101.0]
    assert o.scale[0] == 2.0 and o.z[0] == 1.5 and o.yaw[0] == 90.0


def test_tml_and_project_synthetic(tmp_path):
    (tmp_path / "heightfield.asc").write_text(ASC)
    (tmp_path / "objects.txt").write_text(
        '"tree";105.0;5.0;90.0;0.0;0.0;2.0;1.5;0;\n"Rock";100.0;0.0;0;0;0;1;0;0;\n')
    (tmp_path / "lib.tml").write_text(
        '<?xml version="1.0" ?><Library name="l" shape="rectangle">'
        "<Template><Name>tree</Name><File>a\\tree.p3d</File>"
        '<BoundingMin X="-1" Y="-2" Z="-3" /><BoundingMax X="1" Y="2" Z="3" />'
        '<BoundingCenter X="0" Y="0.5" Z="0" /></Template>'
        "<Template><Name>rock</Name><File>a\\rock.p3d</File></Template></Library>")
    (tmp_path / "layers.cfg").write_text(
        'class Layers { class sand { texture = "a\\s_mco.paa"; material="a\\s.rvmat"; }; };\n'
        'class Legend { picture="x.png"; class Colors { sand[] = {{255,255,0}}; }; };')
    t = tb.read_tml(tmp_path / "lib.tml")
    assert [x.name for x in t] == ["tree", "rock"]
    assert t[0].bounding_min == (-1, -2, -3) and t[0].bounding_center == (0, 0.5, 0)
    w = tb.load_project(tmp_path)
    assert w.models == ["a\\tree.p3d", "a\\rock.p3d"]
    assert w.meta["unresolved_templates"] == []
    assert w.transform_space == "center"
    assert w.meta["layers"]["layers"]["sand"]["colors"] == [(255, 255, 0)]
    tr = w.objects["transform"]
    # x is offset by xllcorner; height = terrain + relative z; (5, 5) is grid node [1][1] = 2
    np.testing.assert_allclose(tr[0, 3], [5.0, 2.0 + 1.5 + 0.5 * 2.0, 5.0])   # + BoundingCenter.y * scale
    np.testing.assert_allclose(tr[1, 3], [0.0, 4.0, 0.0])
    # yaw 90 deg clockwise: model +z (north) now points east, scaled by 2
    np.testing.assert_allclose(tr[0, 2], [2, 0, 0], atol=1e-6)
    np.testing.assert_allclose(tr[0, 0], [0, 0, -2], atol=1e-6)
    np.testing.assert_allclose(tr[1, :3], np.eye(3), atol=1e-7)


def test_euler_is_orthonormal():
    m = tb.euler_to_matrix([10, 200, -33], [5, 0, 12], [1, -7, 0])
    for a in m:
        np.testing.assert_allclose(a @ a.T, np.eye(3), atol=1e-6)
        assert np.linalg.det(a) > 0.999


# ---- real data ------------------------------------------------------------

def test_capraia_heightfield(capraia_dir):
    g = tb.read_asc(capraia_dir / "source" / "heightfield.asc")
    assert (g.ncols, g.nrows) == (1024, 1024)
    assert g.cellsize == 10.0
    assert g.xll == 200000.0
    assert g.heights.shape == (1024, 1024)
    assert float(g.heights.min()) == -50.0
    assert float(g.heights.max()) == 445.0


def test_capraia_objects(capraia_dir):
    o = tb.read_objects(capraia_dir / "source" / "objects.txt")
    assert len(o) == 188323
    assert len(o.names) == 505
    assert o.x.min() >= 200000 and o.x.max() <= 210240
    assert o.y.min() >= 0 and o.y.max() <= 10240
    libs = tb.read_template_libs(capraia_dir / "source" / "TerrainBuilder" / "TemplateLibs")
    missing = [n for n in o.names if n.lower() not in libs]
    assert missing == []
    assert all(libs[n.lower()].file.lower().endswith(".p3d") for n in o.names)


def test_capraia_project(capraia_tb):
    w = capraia_tb
    assert w.grid_size == (1024, 1024)
    assert w.size == (10240.0, 10240.0)
    assert len(w.objects) == 188323
    assert len(w.models) == 505
    assert w.meta["unresolved_templates"] == []
    pos = w.positions
    assert pos[:, 0].min() >= 0 and pos[:, 0].max() <= 10240
    assert pos[:, 1].min() > -60 and pos[:, 1].max() < 600      # bounding centres, e.g. of a tall mast
    assert set(w.meta["layers"]["layers"]) == {"sable", "herbe", "terre", "base", "roche", "roche2"}
