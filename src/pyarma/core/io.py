"""Binary reading helpers and the two decompressors used by BI formats.

* LZSS  - the BI flavour (4 KiB window pre-filled with spaces, trailing
  additive checksum).  Used by PBO entries, old ODOL/OPRW and non-DXT PAA.
* LZO1X - standard LZO1X stream decoding.  Used by ODOL v47+, OPRW v24+ and
  DXT mipmaps in PAA.  If the optional ``python-lzo`` module is installed it
  is not needed for correctness; the pure Python decoder is always used when
  the number of *consumed* bytes must be known (python-lzo cannot report it).
"""
from __future__ import annotations

import struct

import numpy as np

__all__ = [
    "BinaryReader",
    "DecompressError",
    "lzss_decompress",
    "lzss_compress",
    "lzo1x_decompress",
    "lzo1x_compress_literal",
]


class DecompressError(ValueError):
    pass


class BinaryReader:
    """Little-endian cursor over an in-memory buffer."""

    __slots__ = ("buf", "pos", "_mv")

    def __init__(self, data, pos: int = 0):
        if not isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        self.buf = data
        self._mv = memoryview(data)
        self.pos = pos

    def __len__(self) -> int:
        return len(self.buf)

    @property
    def remaining(self) -> int:
        return len(self.buf) - self.pos

    def eof(self) -> bool:
        return self.pos >= len(self.buf)

    def seek(self, pos: int) -> None:
        self.pos = pos

    def skip(self, n: int) -> None:
        self.pos += n

    def _unpack(self, fmt: str, size: int):
        if self.pos + size > len(self.buf):
            raise EOFError(f"read of {size} bytes at {self.pos} past end ({len(self.buf)})")
        v = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return v

    def u8(self) -> int:
        return self._unpack("<B", 1)[0]

    def i8(self) -> int:
        return self._unpack("<b", 1)[0]

    def u16(self) -> int:
        return self._unpack("<H", 2)[0]

    def i16(self) -> int:
        return self._unpack("<h", 2)[0]

    def u24(self) -> int:
        b = self.bytes(3)
        return b[0] | (b[1] << 8) | (b[2] << 16)

    def u32(self) -> int:
        return self._unpack("<I", 4)[0]

    def i32(self) -> int:
        return self._unpack("<i", 4)[0]

    def f32(self) -> float:
        return self._unpack("<f", 4)[0]

    def bool(self) -> bool:
        return self.u8() != 0

    def bytes(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise EOFError(f"read of {n} bytes at {self.pos} past end ({len(self.buf)})")
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return bytes(b)

    def peek(self, n: int) -> bytes:
        return bytes(self.buf[self.pos:self.pos + n])

    def asciiz(self, encoding: str = "utf-8") -> str:
        end = self.buf.find(b"\0", self.pos)
        if end < 0:
            raise EOFError("unterminated string")
        s = self.buf[self.pos:end]
        self.pos = end + 1
        return bytes(s).decode(encoding, "replace")

    def fixed_str(self, n: int, encoding: str = "utf-8") -> str:
        b = self.bytes(n)
        return b.split(b"\0", 1)[0].decode(encoding, "replace")

    def compressed_int(self) -> int:
        """7-bit little-endian varint used by rapified configs."""
        result = 0
        shift = 0
        while True:
            b = self.u8()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def array(self, dtype, count: int) -> np.ndarray:
        dt = np.dtype(dtype)
        n = dt.itemsize * count
        if self.pos + n > len(self.buf):
            raise EOFError(f"array of {n} bytes at {self.pos} past end ({len(self.buf)})")
        a = np.frombuffer(self._mv, dtype=dt, count=count, offset=self.pos)
        self.pos += n
        return a

    def vec3(self) -> tuple[float, float, float]:
        return self._unpack("<3f", 12)


# --------------------------------------------------------------------------
# LZSS
# --------------------------------------------------------------------------

def lzss_decompress(src, pos: int, out_len: int, *, check: bool = True,
                    signed_checksum: bool = False) -> tuple[bytes, int]:
    """Decompress a BI LZSS block starting at ``src[pos]``.

    Only the expected output size is known up front.  Returns
    ``(data, consumed)`` where ``consumed`` includes the 4 byte checksum that
    follows the stream.
    """
    out = bytearray()
    ip = pos
    n = len(src)
    try:
        while len(out) < out_len:
            flags = src[ip]
            ip += 1
            for bit in range(8):
                if len(out) >= out_len:
                    break
                if flags & (1 << bit):
                    out.append(src[ip])
                    ip += 1
                else:
                    b1 = src[ip]
                    b2 = src[ip + 1]
                    ip += 2
                    rpos = len(out) - (b1 | ((b2 & 0xF0) << 4))
                    rlen = (b2 & 0x0F) + 3
                    if len(out) + rlen > out_len:
                        rlen = out_len - len(out)
                    if rpos < 0:
                        # window is pre-filled with spaces
                        k = min(-rpos, rlen)
                        out.extend(b" " * k)
                        rpos += k
                        rlen -= k
                    if rlen > 0:
                        dist = len(out) - rpos
                        if dist <= 0:
                            raise DecompressError("LZSS back-reference to the future")
                        if dist >= rlen:
                            out.extend(out[rpos:rpos + rlen])
                        else:
                            for i in range(rlen):
                                out.append(out[rpos + i])
    except IndexError:
        raise DecompressError("LZSS stream truncated") from None
    if ip + 4 > n:
        if check:
            raise DecompressError("LZSS checksum missing")
        return bytes(out), ip - pos
    stored = struct.unpack_from("<I", src, ip)[0]
    ip += 4
    if check:
        if signed_checksum:
            arr = np.frombuffer(bytes(out), dtype=np.int8).astype(np.int64)
        else:
            arr = np.frombuffer(bytes(out), dtype=np.uint8).astype(np.int64)
        if (int(arr.sum()) & 0xFFFFFFFF) != stored:
            raise DecompressError("LZSS checksum mismatch")
    return bytes(out), ip - pos


def lzss_compress(data: bytes) -> bytes:
    """Simple (greedy, slow) BI-LZSS compressor.  Mainly for tests."""
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        flag_pos = len(out)
        out.append(0)
        flags = 0
        for bit in range(8):
            if i >= n:
                break
            best_len = 0
            best_off = 0
            start = max(0, i - 4095)
            max_len = min(18, n - i)
            if max_len >= 3:
                key = data[i:i + 3]
                j = data.rfind(key, start, i + 2)
                tries = 0
                while j >= 0 and j < i and tries < 16:
                    length = 3
                    while length < max_len and data[j + length] == data[i + length]:
                        length += 1
                    if length > best_len:
                        best_len, best_off = length, i - j
                        if length == max_len:
                            break
                    if j == 0:
                        break
                    j = data.rfind(key, start, j + 2)
                    tries += 1
            if best_len >= 3:
                out.append(best_off & 0xFF)
                out.append(((best_off >> 4) & 0xF0) | (best_len - 3))
                i += best_len
            else:
                flags |= 1 << bit
                out.append(data[i])
                i += 1
        out[flag_pos] = flags
    out += struct.pack("<I", sum(data) & 0xFFFFFFFF)
    return bytes(out)


# --------------------------------------------------------------------------
# LZO1X
# --------------------------------------------------------------------------

def _copy_match(out: bytearray, dist: int, length: int) -> None:
    start = len(out) - dist
    if start < 0 or dist <= 0:
        raise DecompressError("LZO look-behind overrun")
    if dist >= length:
        out += out[start:start + length]
    else:
        chunk = bytes(out[start:])
        reps, rem = divmod(length, dist)
        out += chunk * reps
        out += chunk[:rem]


def lzo1x_decompress(src, pos: int = 0, out_len: int | None = None) -> tuple[bytes, int]:
    """Decode one LZO1X stream starting at ``src[pos]``.

    Returns ``(data, consumed)``.  The stream carries its own end marker, so
    ``out_len`` is only used as a sanity check.
    """
    out = bytearray()
    ip = pos
    try:
        t = src[ip]
        # state: 0 = start of literal/match instruction, 1 = after literal run
        #        2 = match instruction with t loaded, 3 = trailing literals t
        if t > 17:
            ip += 1
            t -= 17
            if t < 4:
                state = 3
            else:
                out += src[ip:ip + t]
                ip += t
                state = 1
        else:
            state = 0
        while True:
            if state == 0:
                t = src[ip]
                ip += 1
                if t >= 16:
                    state = 2
                    continue
                if t == 0:
                    while src[ip] == 0:
                        t += 255
                        ip += 1
                    t += 15 + src[ip]
                    ip += 1
                t += 3
                out += src[ip:ip + t]
                ip += t
                state = 1
                continue
            if state == 1:
                t = src[ip]
                ip += 1
                if t >= 16:
                    state = 2
                    continue
                dist = 1 + 0x800 + (t >> 2) + (src[ip] << 2)
                ip += 1
                _copy_match(out, dist, 3)
                t = src[ip - 2] & 3
                state = 3 if t else 0
                continue
            if state == 2:
                if t >= 64:
                    dist = 1 + ((t >> 2) & 7) + (src[ip] << 3)
                    ip += 1
                    length = (t >> 5) + 1
                elif t >= 32:
                    t &= 31
                    if t == 0:
                        while src[ip] == 0:
                            t += 255
                            ip += 1
                        t += 31 + src[ip]
                        ip += 1
                    dist = 1 + (src[ip] >> 2) + (src[ip + 1] << 6)
                    ip += 2
                    length = t + 2
                elif t >= 16:
                    dist = (t & 8) << 11
                    t &= 7
                    if t == 0:
                        while src[ip] == 0:
                            t += 255
                            ip += 1
                        t += 7 + src[ip]
                        ip += 1
                    dist += (src[ip] >> 2) + (src[ip + 1] << 6)
                    ip += 2
                    if dist == 0:
                        break  # end of stream marker
                    dist += 0x4000
                    length = t + 2
                else:
                    dist = 1 + (t >> 2) + (src[ip] << 2)
                    ip += 1
                    length = 2
                _copy_match(out, dist, length)
                t = src[ip - 2] & 3
                state = 3 if t else 0
                continue
            # state 3: copy t (1..3) literals, then next instruction is a match
            out += src[ip:ip + t]
            ip += t
            t = src[ip]
            ip += 1
            state = 2
    except IndexError:
        raise DecompressError("LZO stream truncated") from None
    if out_len is not None and len(out) != out_len:
        raise DecompressError(f"LZO produced {len(out)} bytes, expected {out_len}")
    return bytes(out), ip - pos


def lzo1x_compress_literal(data: bytes) -> bytes:
    """Encode ``data`` as a valid LZO1X stream made of one literal run.

    Not a real compressor - it exists so tests can build streams without
    external tools.
    """
    n = len(data)
    out = bytearray()
    if n == 0:
        pass
    elif n <= 238:
        out.append(n + 17)
        out += data
    else:
        # literal run instruction: 0000LLLL, length = 3 + L (L extended by zero bytes)
        t = n - 3
        if t <= 15:
            out.append(t)
        else:
            out.append(0)
            t -= 15
            while t > 255:
                out.append(0)
                t -= 255
            out.append(t)
        out += data
    out += b"\x11\x00\x00"
    return bytes(out)
