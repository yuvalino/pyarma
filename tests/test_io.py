import os
import struct

import numpy as np
import pytest

from pyarma.core.io import (BinaryReader, DecompressError, lzo1x_compress_literal,
                            lzo1x_decompress, lzss_compress, lzss_decompress)


def test_reader_scalars():
    data = struct.pack("<BhHiIf", 7, -2, 65535, -5, 4000000000, 1.5) + b"abc\0tail" + bytes([0x85, 0x01])
    r = BinaryReader(data)
    assert r.u8() == 7
    assert r.i16() == -2
    assert r.u16() == 65535
    assert r.i32() == -5
    assert r.u32() == 4000000000
    assert r.f32() == 1.5
    assert r.asciiz() == "abc"
    assert r.bytes(4) == b"tail"
    assert r.compressed_int() == 0x85
    assert r.eof()
    with pytest.raises(EOFError):
        r.u8()


def test_reader_array_and_u24():
    r = BinaryReader(b"\x01\x02\x03" + np.arange(6, dtype="<f4").tobytes())
    assert r.u24() == 0x030201
    a = r.array("<f4", 6)
    assert a.tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(EOFError):
        r.array("<f4", 1)


# ---- LZSS ---------------------------------------------------------------

def test_lzss_known_vector():
    # flag 0b00000111: three literals "abc"; then a pointer: offset 3, length 3+3
    # -> "abcabcabc" (overlapping copy), checksum = byte sum
    out = b"abcabcabc"
    stream = bytes([0b00000111]) + b"abc" + bytes([3, 0x03]) + struct.pack("<I", sum(out))
    data, used = lzss_decompress(stream, 0, len(out))
    assert data == out
    assert used == len(stream)


def test_lzss_space_prefilled_window():
    # a pointer reaching before the start of the output reads spaces
    out = b"    "
    stream = bytes([0b00000000, 4, 0x01]) + struct.pack("<I", sum(out))
    assert lzss_decompress(stream, 0, 4)[0] == out


@pytest.mark.parametrize("payload", [
    b"",
    b"a",
    b"hello hello hello hello hello",
    bytes(range(256)) * 9,
    b"\0" * 5000,
    (b"class CfgPatches { units[] = {}; };\r\n" * 80),
])
def test_lzss_roundtrip(payload):
    comp = lzss_compress(payload)
    data, used = lzss_decompress(comp, 0, len(payload))
    assert data == payload
    assert used == len(comp)


def test_lzss_roundtrip_random():
    rng = np.random.default_rng(1)
    payload = rng.integers(0, 4, 20000, dtype=np.uint8).tobytes()
    comp = lzss_compress(payload)
    assert len(comp) < len(payload)
    assert lzss_decompress(b"xx" + comp, 2, len(payload))[0] == payload


def test_lzss_bad_checksum():
    comp = bytearray(lzss_compress(b"some payload some payload"))
    comp[-1] ^= 0xFF
    with pytest.raises(DecompressError):
        lzss_decompress(bytes(comp), 0, 25)
    assert lzss_decompress(bytes(comp), 0, 25, check=False)[0] == b"some payload some payload"


# ---- LZO ----------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 3, 4, 17, 18, 238, 239, 300, 5000])
def test_lzo_literal_stream(n):
    payload = os.urandom(n)
    comp = lzo1x_compress_literal(payload)
    data, used = lzo1x_decompress(comp + b"trailing", 0, n)
    assert data == payload
    assert used == len(comp)


def test_lzo_known_vector_with_matches():
    # Hand-assembled LZO1X stream:
    #   0x15            first byte > 17: 4 literals follow ("abcd")
    #   0x6C 0x00       M2 match: len (t>>5)+1 = 4, dist 1+((t>>2)&7)+(0<<3) = 4,
    #                   low 2 bits = 0 -> no trailing literals       => "abcdabcd"
    #   0x01 + 4 bytes  literal run of 3+1 = 4 bytes ("WXYZ")
    #   0x22, b0, b1    M3 match: len 2+2 = 4, dist = 1 + (b0>>2) + (b1<<6) = 12,
    #                   state bits (b0 & 3) = 1 -> one trailing literal "!"
    #   0x11 0x00 0x00  end of stream
    stream = bytes([0x15]) + b"abcd" + bytes([0x6C, 0x00]) + bytes([0x01]) + b"WXYZ" \
        + bytes([0x22, (11 << 2) | 1, 0x00]) + b"!" + bytes([0x11, 0x00, 0x00])
    data, used = lzo1x_decompress(stream, 0)
    assert data == b"abcdabcdWXYZabcd!"
    assert used == len(stream)


def test_lzo_overlapping_match_is_run_length():
    # 4 literals, then an M2 match with distance 1 (repeat the last byte), length 8
    stream = bytes([0x15]) + b"abcx" + bytes([0xE0, 0x00]) + bytes([0x11, 0x00, 0x00])
    assert lzo1x_decompress(stream, 0)[0] == b"abcx" + b"x" * 8


def test_lzo_truncated():
    comp = lzo1x_compress_literal(b"0123456789" * 30)
    with pytest.raises(DecompressError):
        lzo1x_decompress(comp[:50], 0)
    with pytest.raises(DecompressError):
        lzo1x_decompress(comp, 0, 5)
