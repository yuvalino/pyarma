"""MCP layer: reply/image helpers, the tool wrappers and (with game data) the data tools."""
import inspect
import json
import struct
import zlib

import numpy as np
import pytest

from conftest import data_path
from pyarma.mcp import Workspace, WorkspaceError
from pyarma.mcp import tools as T
from pyarma.mcp.results import Reply, downscale, png_bytes, tile

HOUSE = r"dz\structures\residential\houses\house_1w01.p3d"


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        assert struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(tag + body) & 0xFFFFFFFF
        if tag == b"IHDR":
            size = struct.unpack(">II", body[:8])
            assert body[8:] == bytes([8, 2, 0, 0, 0])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    w, h = size
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, w * 3 + 1)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3)


def test_png_round_trip():
    img = np.random.default_rng(1).integers(0, 255, (37, 53, 3), dtype=np.uint8)
    assert np.array_equal(_decode_png(png_bytes(img)), img)
    # RGBA and grey inputs are reduced to RGB
    assert _decode_png(png_bytes(np.dstack([img, img[:, :, :1]]))).shape == (37, 53, 3)
    assert _decode_png(png_bytes(img[:, :, 0])).shape == (37, 53, 3)


def test_downscale_and_tile():
    img = np.zeros((600, 1200, 3), dtype=np.uint8)
    small = downscale(img, 300)
    assert max(small.shape[:2]) <= 300 and small.shape[1] > small.shape[0]
    assert downscale(small, 1000) is small or downscale(small, 1000).shape == small.shape
    sheet = tile([img, img, img], cols=2, cell_max=100)
    assert sheet.shape[0] == 2 * 50 + 4 and sheet.shape[1] == 2 * 100 + 4


def test_reply_keeps_full_size_file(tmp_path):
    r = Reply({"a": 1}).add_image(np.zeros((400, 2000, 3), dtype=np.uint8), tmp_path / "x.png", max_side=500)
    assert r.images[0].shape[1] == 500
    assert _decode_png((tmp_path / "x.png").read_bytes()).shape == (400, 2000, 3)
    assert r.files == [str(tmp_path / "x.png")]


def test_tools_have_docs_and_take_workspace_first():
    for name, fn in T.TOOLS.items():
        assert inspect.getdoc(fn), name
        assert next(iter(inspect.signature(fn).parameters)) == "ws", name
    # every step tool can be run without capturing, which is what buldozer_run relies on
    for name, fn in T.STEP_TOOLS.items():
        p = inspect.signature(fn).parameters
        assert "capture" in p and "buldozer" in p, name


def test_instance_lookup_errors(tmp_path):
    ws = Workspace(root=None, out_dir=tmp_path)
    with pytest.raises(WorkspaceError, match="buldozer_start"):
        ws.get()
    with pytest.raises(WorkspaceError, match="no Buldozer 'b9'"):
        ws.get("b9")
    with pytest.raises(WorkspaceError, match="unknown tool"):
        T.call(ws, "nope")
    assert ws.stop() == []


def test_server_wrapper_hides_workspace_and_reports_errors(tmp_path):
    pytest.importorskip("mcp")
    from pyarma.mcp import server

    class Img:
        def __init__(self, data, format):
            self.data, self.format = data, format

    ws = Workspace(root=None, out_dir=tmp_path)
    tool = server._wrap(T.model_info, ws, Img)
    assert list(inspect.signature(tool).parameters) == ["model"]
    out = tool(model="missing.p3d")
    assert "error" in json.loads(out[0])
    out = server._to_content(Reply({"n": np.float32(1.5)}).add_image(np.zeros((4, 4, 3), np.uint8)), Img)
    assert json.loads(out[0]) == {"n": 1.5} and out[1].format == "png"
    assert len(server.build_server(ws)._tool_manager.list_tools()) == len(T.TOOLS) \
        if hasattr(server.build_server(ws), "_tool_manager") else True


@pytest.mark.data
def test_model_tools_on_vanilla_house(tmp_path):
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    ws = Workspace(out_dir=tmp_path)
    info = T.model_info(ws, HOUSE).data
    assert info["format"] == "ODOL" and info["animated"] and info["lods"][0]["kind"] == "visual"
    assert any("furniture" in p["model"] for p in info["proxies"])
    ctl = {c["controller"]: c for c in T.model_animations(ws, HOUSE).data["controllers"]}
    assert set(ctl) == {"doors1", "doors2", "doors3"} and ctl["doors1"]["max"] == 1.0
    found = T.find_files(ws, r"dz\structures\residential\houses", "house_1w01*.p3d").data
    assert HOUSE in found["files"]
    ws.close()


@pytest.mark.data
@pytest.mark.gpu
def test_render_object_sheet(tmp_path):
    pytest.importorskip("wgpu")
    data_path("DZ", "structures", "residential", "houses", "House_1W01.p3d")
    ws = Workspace(out_dir=tmp_path)
    try:
        r = T.render_object(ws, HOUSE, view="sheet")
    finally:
        ws.close()
    img = r.images[0]
    assert img.shape[1] > img.shape[0] and img.std() > 5       # six views, not a flat colour
    assert _decode_png(open(r.files[0], "rb").read()).shape[2] == 3
