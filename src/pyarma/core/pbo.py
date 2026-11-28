"""PBO archives ("filebanks"): header, entry table, reading single entries.

Only the header and entry table are read when a PBO is opened.  Entry data is
read on demand by seeking to its offset through one shared file handle, which
:meth:`Pbo.close` releases.
"""
from __future__ import annotations

import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

from .io import lzss_decompress

__all__ = ["Pbo", "PboEntry", "PboError", "PboEncryptedError"]

_VERS = 0x56657273   # 'Vers' - header extension entry
_CPRS = 0x43707273   # 'Cprs' - LZSS packed entry
_ENCO = 0x456E6372   # 'Encr' - encrypted entry
_ENTRY_TAIL = struct.Struct("<5I")
_MAX_NAME = 1024


class PboError(ValueError):
    pass


class PboEncryptedError(PboError):
    """The PBO is DRM protected / encrypted and cannot be read."""


def _key(name: str) -> str:
    return name.replace("/", "\\").lstrip("\\").lower()


@dataclass
class PboEntry:
    name: str
    method: int
    original_size: int
    reserved: int
    timestamp: int
    data_size: int
    offset: int = 0

    @property
    def packed(self) -> bool:
        return self.method == _CPRS and self.original_size not in (0, self.data_size)

    @property
    def size(self) -> int:
        """Unpacked size."""
        return self.original_size if self.packed else self.data_size


class Pbo:
    """Read-only view of a PBO."""

    def __init__(self, path):
        self.path = Path(path)
        self.properties: dict[str, str] = {}
        self.entries: list[PboEntry] = []
        self._index: dict[str, PboEntry] = {}
        self._lock = threading.Lock()
        self._fh = None
        st = os.stat(self.path)
        self.file_size = st.st_size
        self.mtime_ns = st.st_mtime_ns
        with open(self.path, "rb") as f:
            self._read_header(f)

    # ---- header -------------------------------------------------------------
    def _asciiz(self, f) -> bytes:
        out = bytearray()
        while True:
            chunk = f.read(64)
            if not chunk:
                raise PboError(f"{self.path.name}: unexpected end of file in PBO header")
            i = chunk.find(b"\0")
            if i >= 0:
                out += chunk[:i]
                f.seek(i + 1 - len(chunk), 1)
                return bytes(out)
            out += chunk
            if len(out) > _MAX_NAME:
                raise PboError(f"{self.path.name}: not a PBO (unterminated name in header)")

    def _read_header(self, f) -> None:
        first = True
        encrypted = False
        while True:
            name = self._asciiz(f)
            tail = f.read(20)
            if len(tail) != 20:
                raise PboError(f"{self.path.name}: truncated PBO entry table")
            method, orig, reserved, stamp, size = _ENTRY_TAIL.unpack(tail)
            if first and not name and method == _VERS:
                while True:
                    key = self._asciiz(f)
                    if not key:
                        break
                    self.properties[key.decode("utf-8", "replace")] = self._asciiz(f).decode("utf-8", "replace")
                first = False
                if "hprotect" in self.properties:
                    raise PboEncryptedError(f"{self.path.name}: encrypted / protected PBO")
                continue
            first = False
            if not name:
                break
            if method == _ENCO:
                encrypted = True
            elif method not in (0, _CPRS):
                raise PboError(f"{self.path.name}: unknown packing method 0x{method:08X} (not a readable PBO)")
            self.entries.append(PboEntry(name.decode("utf-8", "replace"), method, orig, reserved, stamp, size))
        off = f.tell()
        for e in self.entries:
            e.offset = off
            off += e.data_size
            self._index[_key(e.name)] = e
        self.data_end = off
        if encrypted or "hprotect" in self.properties:
            raise PboEncryptedError(f"{self.path.name}: encrypted / protected PBO")
        if off > self.file_size:
            raise PboError(f"{self.path.name}: entry table describes {off} bytes, file has {self.file_size}")

    # ---- access -------------------------------------------------------------
    @property
    def prefix(self) -> str:
        return self.properties.get("prefix", "").strip("\\")

    def names(self) -> list[str]:
        return [e.name for e in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return _key(name) in self._index

    def entry(self, name: str) -> PboEntry:
        try:
            return self._index[_key(name)]
        except KeyError:
            raise KeyError(f"{name!r} not in {self.path.name}") from None

    def get(self, name: str) -> PboEntry | None:
        return self._index.get(_key(name))

    def read(self, name) -> bytes:
        e = self.entry(name) if isinstance(name, str) else name
        with self._lock:
            if self._fh is None:
                self._fh = open(self.path, "rb")
            self._fh.seek(e.offset)
            raw = self._fh.read(e.data_size)
        if len(raw) != e.data_size:
            raise PboError(f"{e.name}: data runs past end of file")
        if e.packed:
            raw, _ = lzss_decompress(raw, 0, e.original_size)
        return raw

    def close(self) -> None:
        """Release the file handle (it is reopened transparently if read again)."""
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
