"""PAA / PAC textures.

DXT payloads are kept raw (after undoing the optional LZO wrapper) so they can
be uploaded to the GPU as BC1/BC2/BC3 without transcoding.  A numpy software
decoder is provided for previews and for the uncompressed formats.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .io import BinaryReader, lzo1x_decompress, lzss_decompress

__all__ = ["Paa", "Mipmap", "PaaError", "read_paa", "decode_dxt1", "decode_dxt5", "decode_dxt3",
           "PAA_DXT1", "PAA_DXT2", "PAA_DXT3", "PAA_DXT4", "PAA_DXT5", "PAA_ARGB4444",
           "PAA_ARGB1555", "PAA_ARGB8888", "PAA_AI88"]

PAA_DXT1 = 0xFF01
PAA_DXT2 = 0xFF02
PAA_DXT3 = 0xFF03
PAA_DXT4 = 0xFF04
PAA_DXT5 = 0xFF05
PAA_ARGB4444 = 0x4444
PAA_ARGB1555 = 0x1555
PAA_ARGB8888 = 0x8888
PAA_AI88 = 0x8080

FORMAT_NAMES = {
    PAA_DXT1: "DXT1", PAA_DXT2: "DXT2", PAA_DXT3: "DXT3", PAA_DXT4: "DXT4", PAA_DXT5: "DXT5",
    PAA_ARGB4444: "ARGB4444", PAA_ARGB1555: "ARGB1555", PAA_ARGB8888: "ARGB8888", PAA_AI88: "AI88",
}
_DXT = {PAA_DXT1, PAA_DXT2, PAA_DXT3, PAA_DXT4, PAA_DXT5}


class PaaError(ValueError):
    pass


def _encoded_size(fmt: int, w: int, h: int) -> int:
    if fmt == PAA_DXT1:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
    if fmt in _DXT:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    if fmt == PAA_ARGB8888:
        return w * h * 4
    return w * h * 2


@dataclass
class Mipmap:
    width: int
    height: int
    offset: int          # file offset of the payload
    size: int            # payload size on disk
    lzo: bool            # payload is LZO-wrapped (DXT only)
    _paa: "Paa" = field(repr=False, default=None)
    _data: bytes | None = field(repr=False, default=None)

    @property
    def data(self) -> bytes:
        """Encoded pixel data (raw DXT blocks, or the packed 16/32-bit pixels)."""
        if self._data is None:
            p = self._paa
            raw = p._buf[self.offset:self.offset + self.size]
            want = _encoded_size(p.format, self.width, self.height)
            if p.format in _DXT:
                if self.lzo:
                    raw, _ = lzo1x_decompress(raw, 0, want)
                elif len(raw) != want:
                    raise PaaError(f"DXT mip {self.width}x{self.height}: {len(raw)} bytes, expected {want}")
            else:
                # non-DXT payloads are always LZSS packed (signed checksum)
                if len(raw) != want:
                    raw, _ = lzss_decompress(raw, 0, want, check=False)
            self._data = bytes(raw)
        return self._data

    def rgba(self) -> np.ndarray:
        """Decode to an (h, w, 4) uint8 RGBA array."""
        return decode(self._paa.format, self.width, self.height, self.data)


@dataclass
class Paa:
    format: int
    tags: dict
    mipmaps: list[Mipmap]
    palette: bytes = b""
    _buf: bytes = field(repr=False, default=b"")

    @classmethod
    def open(cls, path, fs=None) -> "Paa":
        """Open a texture by OS path, or by game path through a FileSystem."""
        from .vfs import open_texture
        return open_texture(path, fs)

    @property
    def format_name(self) -> str:
        return FORMAT_NAMES.get(self.format, hex(self.format))

    @property
    def width(self) -> int:
        return self.mipmaps[0].width if self.mipmaps else 0

    @property
    def height(self) -> int:
        return self.mipmaps[0].height if self.mipmaps else 0

    @property
    def is_dxt(self) -> bool:
        return self.format in _DXT

    @property
    def average_color(self):
        """(r, g, b, a) floats 0..1 from the AVGC tag, or None."""
        v = self.tags.get("AVGC")
        if not v or len(v) < 4:
            return None
        b, g, r, a = v[0], v[1], v[2], v[3]
        return (r / 255, g / 255, b / 255, a / 255)

    @property
    def has_alpha(self) -> bool:
        """True if the FLAG tag marks transparency (or the format is DXT2..5 with alpha in AVGC/MAXC)."""
        f = self.tags.get("FLAG")
        if f and len(f) >= 4:
            return struct.unpack_from("<I", f)[0] != 0
        return False

    def rgba(self, level: int = 0) -> np.ndarray:
        return self.mipmaps[level].rgba()


def read_paa(source) -> Paa:
    """Parse a PAA from a path or a bytes object.  Mip payloads decode lazily."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = bytes(source)
    else:
        buf = Path(source).read_bytes()
    r = BinaryReader(buf)
    if len(buf) < 4:
        raise PaaError("file too small")
    fmt = r.u16()
    if fmt not in FORMAT_NAMES:
        raise PaaError(f"unsupported PAA type 0x{fmt:04X} (palette-indexed OFP textures are not supported)")
    tags: dict[str, bytes] = {}
    while r.peek(4) == b"GGAT":
        r.skip(4)
        name = r.bytes(4)[::-1].decode("ascii", "replace")
        ln = r.u32()
        tags[name] = r.bytes(ln)
    npal = r.u16()
    palette = r.bytes(npal * 3) if npal else b""
    paa = Paa(fmt, tags, [], palette, buf)
    while r.remaining >= 4:
        w = r.u16()
        h = r.u16()
        if w == 0 or h == 0:
            break
        lzo = False
        if fmt in _DXT and w & 0x8000:
            lzo = True
            w &= 0x7FFF
        size = r.u24()
        if r.pos + size > len(buf):
            raise PaaError("mipmap payload runs past end of file")
        paa.mipmaps.append(Mipmap(w, h, r.pos, size, lzo, paa))
        r.skip(size)
    if not paa.mipmaps:
        raise PaaError("no mipmaps")
    return paa


# --------------------------------------------------------------------------
# software decoding
# --------------------------------------------------------------------------

def _color_block(blocks: np.ndarray, dxt1: bool) -> np.ndarray:
    """blocks: (N, 8) uint8 colour blocks -> (N, 16, 4) uint8 RGBA texels."""
    c0 = blocks[:, 0].astype(np.uint32) | (blocks[:, 1].astype(np.uint32) << 8)
    c1 = blocks[:, 2].astype(np.uint32) | (blocks[:, 3].astype(np.uint32) << 8)
    bits = (blocks[:, 4].astype(np.uint32) | (blocks[:, 5].astype(np.uint32) << 8)
            | (blocks[:, 6].astype(np.uint32) << 16) | (blocks[:, 7].astype(np.uint32) << 24))

    def rgb(c):
        r = (c >> 11) & 31
        g = (c >> 5) & 63
        b = c & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.int32)

    p0 = rgb(c0)
    p1 = rgb(c1)
    n = blocks.shape[0]
    pal = np.empty((n, 4, 4), dtype=np.int32)
    pal[:, 0, :3] = p0
    pal[:, 1, :3] = p1
    pal[:, :, 3] = 255
    four = (c0 > c1) if dxt1 else np.ones(n, dtype=bool)
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    pal[:, 3, 3] = np.where(four, 255, 0)
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None, :]) & 3
    return np.take_along_axis(pal, idx[:, :, None].astype(np.intp), axis=1).astype(np.uint8)


def _deblock(texels: np.ndarray, w: int, h: int) -> np.ndarray:
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    img = texels.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(img[:h, :w])


def decode_dxt1(data: bytes, w: int, h: int) -> np.ndarray:
    n = max(1, (w + 3) // 4) * max(1, (h + 3) // 4)
    blocks = np.frombuffer(data, dtype=np.uint8, count=n * 8).reshape(n, 8)
    return _deblock(_color_block(blocks, True), w, h)


def decode_dxt3(data: bytes, w: int, h: int) -> np.ndarray:
    n = max(1, (w + 3) // 4) * max(1, (h + 3) // 4)
    blocks = np.frombuffer(data, dtype=np.uint8, count=n * 16).reshape(n, 16)
    tex = _color_block(blocks[:, 8:], False)
    a = blocks[:, :8]
    nib = np.stack([a & 15, a >> 4], -1).reshape(n, 16)
    tex[:, :, 3] = nib * 17
    return _deblock(tex, w, h)


def decode_dxt5(data: bytes, w: int, h: int) -> np.ndarray:
    n = max(1, (w + 3) // 4) * max(1, (h + 3) // 4)
    blocks = np.frombuffer(data, dtype=np.uint8, count=n * 16).reshape(n, 16)
    tex = _color_block(blocks[:, 8:], False)
    a0 = blocks[:, 0].astype(np.int32)
    a1 = blocks[:, 1].astype(np.int32)
    pal = np.empty((n, 8), dtype=np.int32)
    pal[:, 0] = a0
    pal[:, 1] = a1
    eight = a0 > a1
    for i in range(1, 7):
        pal[:, i + 1] = np.where(eight, ((7 - i) * a0 + i * a1) // 7,
                                 ((5 - i) * a0 + i * a1) // 5 if i < 5 else (0 if i == 5 else 255))
    bits = np.zeros(n, dtype=np.uint64)
    for i in range(6):
        bits |= blocks[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    idx = (bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(7)
    tex[:, :, 3] = np.take_along_axis(pal, idx.astype(np.intp), axis=1).astype(np.uint8)
    return _deblock(tex, w, h)


def decode(fmt: int, w: int, h: int, data: bytes) -> np.ndarray:
    if fmt == PAA_DXT1:
        return decode_dxt1(data, w, h)
    if fmt in (PAA_DXT2, PAA_DXT3):
        return decode_dxt3(data, w, h)
    if fmt in (PAA_DXT4, PAA_DXT5):
        return decode_dxt5(data, w, h)
    if fmt == PAA_ARGB8888:
        px = np.frombuffer(data, dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
        return np.ascontiguousarray(px[:, :, [2, 1, 0, 3]])  # stored B, G, R, A
    px = np.frombuffer(data, dtype="<u2", count=w * h).reshape(h, w).astype(np.uint32)
    out = np.empty((h, w, 4), dtype=np.uint8)
    if fmt == PAA_ARGB4444:
        out[..., 3] = ((px >> 12) & 15) * 17
        out[..., 0] = ((px >> 8) & 15) * 17
        out[..., 1] = ((px >> 4) & 15) * 17
        out[..., 2] = (px & 15) * 17
    elif fmt == PAA_ARGB1555:
        out[..., 3] = ((px >> 15) & 1) * 255
        for ch, shift in ((0, 10), (1, 5), (2, 0)):
            v = (px >> shift) & 31
            out[..., ch] = (v << 3) | (v >> 2)
    elif fmt == PAA_AI88:
        out[..., 0] = out[..., 1] = out[..., 2] = px & 255
        out[..., 3] = px >> 8
    else:
        raise PaaError(f"cannot decode format 0x{fmt:04X}")
    return out
