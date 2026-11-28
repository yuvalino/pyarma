"""PBO archives: header, entry table, extraction of single files."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from .io import lzss_decompress

__all__ = ["Pbo", "PboEntry", "PboError"]

_VERS = 0x56657273   # 'Vers' - header extension entry
_CPRS = 0x43707273   # 'Cprs' - LZSS packed entry
_ENCO = 0x456E6372   # 'Encr' - encrypted (not supported)
_ENTRY_TAIL = struct.Struct("<5I")


class PboError(ValueError):
    pass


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
    """Read-only view of a PBO.  Only the header is read up front."""

    def __init__(self, path):
        self.path = Path(path)
        self.properties: dict[str, str] = {}
        self.entries: list[PboEntry] = []
        self._index: dict[str, PboEntry] = {}
        with open(self.path, "rb") as f:
            self._read_header(f)

    @staticmethod
    def _asciiz(f) -> bytes:
        out = bytearray()
        while True:
            chunk = f.read(64)
            if not chunk:
                raise PboError("unexpected end of file in PBO header")
            i = chunk.find(b"\0")
            if i >= 0:
                out += chunk[:i]
                f.seek(i + 1 - len(chunk), 1)
                return bytes(out)
            out += chunk

    def _read_header(self, f) -> None:
        first = True
        while True:
            name = self._asciiz(f)
            tail = f.read(20)
            if len(tail) != 20:
                raise PboError("truncated PBO entry table")
            method, orig, reserved, stamp, size = _ENTRY_TAIL.unpack(tail)
            if first and not name and method == _VERS:
                while True:
                    key = self._asciiz(f)
                    if not key:
                        break
                    self.properties[key.decode("utf-8", "replace")] = self._asciiz(f).decode("utf-8", "replace")
                first = False
                continue
            first = False
            if not name:
                break
            if method not in (0, _CPRS, _ENCO, _VERS):
                raise PboError(f"{self.path}: unknown packing method 0x{method:08X} (encrypted PBO?)")
            self.entries.append(PboEntry(name.decode("utf-8", "replace"), method, orig, reserved, stamp, size))
        off = f.tell()
        for e in self.entries:
            e.offset = off
            off += e.data_size
            self._index[e.name.lower().replace("/", "\\")] = e
        self.data_end = off

    @property
    def prefix(self) -> str:
        return self.properties.get("prefix", "").strip("\\")

    def names(self) -> list[str]:
        return [e.name for e in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return name.lower().replace("/", "\\").lstrip("\\") in self._index

    def entry(self, name: str) -> PboEntry:
        try:
            return self._index[name.lower().replace("/", "\\").lstrip("\\")]
        except KeyError:
            raise KeyError(f"{name!r} not in {self.path.name}") from None

    def read(self, name: str) -> bytes:
        e = self.entry(name) if isinstance(name, str) else name
        if e.method == _ENCO:
            raise PboError(f"{e.name}: encrypted entries are not supported")
        with open(self.path, "rb") as f:
            f.seek(e.offset)
            raw = f.read(e.data_size)
        if len(raw) != e.data_size:
            raise PboError(f"{e.name}: data runs past end of file")
        if e.packed:
            raw, _ = lzss_decompress(raw, 0, e.original_size)
        return raw
