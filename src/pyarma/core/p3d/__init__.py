"""P3D models: MLOD (editable) and ODOL (binarized)."""
from __future__ import annotations

from pathlib import Path

from .mlod import read_mlod
from .model import LOD_NAMES, Lod, Model, P3dError, Proxy, Section, lod_kind
from .odol import read_odol

__all__ = ["read_p3d", "read_mlod", "read_odol", "Model", "Lod", "Section", "Proxy", "P3dError",
           "lod_kind", "LOD_NAMES"]


def read_p3d(source, name: str = "") -> Model:
    """Read a model from a path or from bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        name = name or str(source)
        data = Path(source).read_bytes()
    magic = data[:4]
    if magic == b"MLOD":
        return read_mlod(data, name)
    if magic == b"ODOL":
        return read_odol(data, name)
    raise P3dError(f"{name or 'p3d'}: unknown signature {magic!r}")
