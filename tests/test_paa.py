import itertools
import struct

import numpy as np
import pytest

from conftest import data_path
from pyarma.core import paa
from pyarma.core.io import lzo1x_compress_literal, lzss_compress


def tag(name, payload):
    return b"GGAT" + name[::-1].encode() + struct.pack("<I", len(payload)) + payload


def mip(w, h, payload, lzo=False):
    return struct.pack("<HH", w | (0x8000 if lzo else 0), h) + len(payload).to_bytes(3, "little") + payload


def rgb565(r, g, b):
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def test_dxt1_synthetic():
    # block 1: solid red (c0 == c1 -> 3-colour mode, all indices 0)
    red = struct.pack("<HHI", rgb565(255, 0, 0), rgb565(255, 0, 0), 0)
    # block 2: c0 > c1, indices 0,1,2,3 repeating per texel -> white, black, 2/3 white, 1/3 white
    grad = struct.pack("<HHI", 0xFFFF, 0x0000, int("11100100" * 4, 2))
    data = struct.pack("<H", paa.PAA_DXT1) + tag("AVGC", bytes([10, 20, 30, 255])) + tag("FLAG", struct.pack("<I", 1))
    data += struct.pack("<H", 0)
    data += mip(8, 4, red + grad) + mip(4, 4, lzo1x_compress_literal(red), lzo=True) + struct.pack("<HH", 0, 0)
    p = paa.read_paa(data)
    assert p.format_name == "DXT1" and p.is_dxt
    assert (p.width, p.height) == (8, 4)
    assert [(m.width, m.height, m.lzo) for m in p.mipmaps] == [(8, 4, False), (4, 4, True)]
    assert p.average_color == pytest.approx((30 / 255, 20 / 255, 10 / 255, 1.0))
    assert p.has_alpha
    img = p.rgba(0)
    assert img.shape == (4, 8, 4)
    assert (img[:, :4] == [255, 0, 0, 255]).all()
    assert img[0, 4:].tolist() == [[255, 255, 255, 255], [0, 0, 0, 255], [170, 170, 170, 255], [85, 85, 85, 255]]
    assert p.mipmaps[1].data == red                       # LZO wrapper removed, blocks untouched
    assert (p.rgba(1) == [255, 0, 0, 255]).all()


def test_dxt1_punchthrough_alpha():
    # c0 <= c1 -> index 3 is transparent black
    blk = struct.pack("<HHI", 0x0000, 0xFFFF, 0xFFFFFFFF)
    img = paa.decode_dxt1(blk, 4, 4)
    assert (img == [0, 0, 0, 0]).all()


def test_dxt5_synthetic():
    # alpha: a0=255 > a1=0, all indices 1 -> alpha 0 ; then indices 0 -> 255
    color = struct.pack("<HHI", rgb565(0, 255, 0), rgb565(0, 255, 0), 0)
    idx_all1 = int("001" * 16, 2).to_bytes(6, "little")
    a_block0 = bytes([255, 0]) + idx_all1
    a_block1 = bytes([255, 0]) + bytes(6)
    data = struct.pack("<H", paa.PAA_DXT5) + struct.pack("<H", 0) + mip(8, 4, a_block0 + color + a_block1 + color) \
        + struct.pack("<HH", 0, 0)
    img = paa.read_paa(data).rgba()
    assert (img[:, :4] == [0, 255, 0, 0]).all()
    assert (img[:, 4:] == [0, 255, 0, 255]).all()


def test_dxt5_interpolated_alpha():
    # 8-alpha mode, index 2 -> (6*a0 + 1*a1)//7 ; 6-alpha mode (a0<=a1) index 6 -> 0, index 7 -> 255
    color = bytes(8)
    i2 = int("010" * 16, 2).to_bytes(6, "little")
    assert (paa.decode_dxt5(bytes([210, 0]) + i2 + color, 4, 4)[..., 3] == 180).all()
    i6 = int("110" * 16, 2).to_bytes(6, "little")
    i7 = int("111" * 16, 2).to_bytes(6, "little")
    assert (paa.decode_dxt5(bytes([10, 200]) + i6 + color, 4, 4)[..., 3] == 0).all()
    assert (paa.decode_dxt5(bytes([10, 200]) + i7 + color, 4, 4)[..., 3] == 255).all()


def test_argb8888_and_4444_lzss():
    px = np.zeros((2, 2, 4), np.uint8)
    px[..., 0] = 10   # B
    px[..., 1] = 20   # G
    px[..., 2] = 30   # R
    px[..., 3] = 40   # A
    comp = lzss_compress(px.tobytes())
    data = struct.pack("<H", paa.PAA_ARGB8888) + struct.pack("<H", 0) + mip(2, 2, comp) + struct.pack("<HH", 0, 0)
    assert (paa.read_paa(data).rgba() == [30, 20, 10, 40]).all()

    v = struct.pack("<H", 0xF84C) * 4                  # A=F R=8 G=4 B=C
    data = struct.pack("<H", paa.PAA_ARGB4444) + struct.pack("<H", 0) + mip(2, 2, lzss_compress(v)) \
        + struct.pack("<HH", 0, 0)
    assert (paa.read_paa(data).rgba() == [0x88, 0x44, 0xCC, 0xFF]).all()


def test_errors():
    with pytest.raises(paa.PaaError):
        paa.read_paa(b"\x00\x00\x00\x00\x00\x00")
    with pytest.raises(paa.PaaError):
        paa.read_paa(struct.pack("<HH", paa.PAA_DXT1, 0) + struct.pack("<HH", 0, 0))
    with pytest.raises(paa.PaaError):
        paa.read_paa(struct.pack("<HH", paa.PAA_DXT1, 0) + struct.pack("<HH", 4, 4) + (100).to_bytes(3, "little"))


# ---- real data ------------------------------------------------------------

def test_dayz_paa_sample():
    root = data_path("DZ", "structures")
    files = list(itertools.islice(root.rglob("*.paa"), 0, 4000, 100))
    assert files, "no PAA files found"
    seen = set()
    for f in files:
        p = paa.read_paa(f)
        seen.add(p.format_name)
        assert p.format in (paa.PAA_DXT1, paa.PAA_DXT5), f
        w, h = p.width, p.height
        assert w >= 4 and h >= 4 and w & (w - 1) == 0 and h & (h - 1) == 0, f
        # mip chain halves each step
        for a, b in zip(p.mipmaps, p.mipmaps[1:]):
            assert (b.width, b.height) == (max(1, a.width // 2), max(1, a.height // 2)), f
        block = 8 if p.format == paa.PAA_DXT1 else 16
        small = p.mipmaps[min(len(p.mipmaps) - 1, 2)]      # exercises LZO on big textures cheaply
        assert len(small.data) == max(1, small.width // 4) * max(1, small.height // 4) * block, f
        img = p.mipmaps[-1].rgba()
        assert img.shape == (p.mipmaps[-1].height, p.mipmaps[-1].width, 4)
    assert "DXT1" in seen


def test_dayz_paa_full_decode_matches_average_color():
    f = data_path("DZ", "structures", "residential", "houses", "data", "housev_1i1_int_details_co.paa")
    p = paa.read_paa(f)
    assert (p.width, p.height) == (1024, 1024)
    assert p.mipmaps[0].lzo
    img = p.rgba(0)
    assert img.shape == (1024, 1024, 4)
    avg = np.array(p.average_color[:3]) * 255
    mean = img[..., :3].reshape(-1, 3).mean(0)
    # the stored average colour is close to the decoded mean (it is not a plain linear mean)
    assert np.abs(mean - avg).max() < 25
    # a lower mip is the same picture, so its mean must agree closely
    low = p.rgba(3).astype(np.float32)
    assert np.abs(low[..., :3].reshape(-1, 3).mean(0) - mean).max() < 3
