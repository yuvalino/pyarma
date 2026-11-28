"""WRP world files: ``8WVR`` (editable export) and ``OPRW`` (binarized)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .io import BinaryReader, lzo1x_decompress, lzss_decompress
from .world import OBJECT_DTYPE, World, make_objects

__all__ = ["read_wrp", "read_8wvr", "read_oprw", "WrpError"]


class WrpError(ValueError):
    pass


def read_wrp(path, *, objects: bool = True) -> World:
    data = Path(path).read_bytes()
    magic = data[:4]
    if magic == b"8WVR":
        w = read_8wvr(data, objects=objects)
    elif magic == b"OPRW":
        w = read_oprw(data, objects=objects)
    else:
        raise WrpError(f"{path}: unsupported WRP signature {magic!r}")
    w.source = str(path)
    return w


# --------------------------------------------------------------------------
# 8WVR
# --------------------------------------------------------------------------

def read_8wvr(data: bytes, *, objects: bool = True) -> World:
    r = BinaryReader(data)
    if r.bytes(4) != b"8WVR":
        raise WrpError("not an 8WVR file")
    tex_x, tex_y, ter_x, ter_y = r.u32(), r.u32(), r.u32(), r.u32()
    tex_cell = r.f32()
    heights = r.array("<f4", ter_x * ter_y).reshape(ter_y, ter_x).copy()
    mat_index = r.array("<u2", tex_x * tex_y).reshape(tex_y, tex_x).copy()
    n_mat = r.u32()
    materials = []
    for _ in range(n_mat):
        name = ""
        while True:
            ln = r.u32()
            if ln == 0:
                break
            name = name or r.bytes(ln).split(b"\0", 1)[0].decode("utf-8", "replace")
        materials.append(name)
    cell = tex_cell * tex_x / ter_x
    world = World(cell_size=cell, heights=heights, materials=materials, material_index=mat_index,
                  transform_space="center",
                  meta={"format": "8WVR", "texture_grid": (tex_x, tex_y), "texture_cell_size": tex_cell})
    if objects:
        models: list[str] = []
        lookup: dict[bytes, int] = {}
        buf = data
        pos = r.pos
        end = len(buf)
        mats = []
        ids = []
        midx = []
        unpack_tail = struct.Struct("<II").unpack_from
        while pos + 56 <= end:
            oid, ln = unpack_tail(buf, pos + 48)
            if ln == 0:
                break  # terminating dummy entry
            name = buf[pos + 56:pos + 56 + ln]
            i = lookup.get(name)
            if i is None:
                i = lookup[name] = len(models)
                models.append(name.split(b"\0", 1)[0].decode("utf-8", "replace"))
            mats.append(pos)
            ids.append(oid)
            midx.append(i)
            pos += 56 + ln
        objs = make_objects(len(mats))
        if mats:
            offs = np.asarray(mats, dtype=np.int64)
            raw = np.frombuffer(buf, dtype=np.uint8)
            gather = raw[(offs[:, None] + np.arange(48)[None, :])]
            objs["transform"] = np.ascontiguousarray(gather).view("<f4").reshape(-1, 4, 3)
            objs["id"] = np.asarray(ids, dtype=np.uint32).astype(np.int32)
            objs["model"] = np.asarray(midx, dtype=np.int32)
        world.models = models
        world.objects = objs
    return world


# --------------------------------------------------------------------------
# OPRW
# --------------------------------------------------------------------------

def read_oprw(data: bytes, *, objects: bool = True) -> World:
    raise WrpError("OPRW support not implemented yet")
