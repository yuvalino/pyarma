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


#: ``8WVR`` is the Visitor / Arma 2 Terrain Builder export.  ``1WZD`` is what the DayZ Terrain
#: Builder writes; its layout was observed to be identical (see docs/formats/wrp.md).
_EDITABLE_MAGICS = (b"8WVR", b"1WZD")


def read_wrp(path, *, objects: bool = True) -> World:
    data = Path(path).read_bytes()
    magic = data[:4]
    if magic in _EDITABLE_MAGICS:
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
    magic = r.bytes(4)
    if magic not in _EDITABLE_MAGICS:
        raise WrpError("not an 8WVR / 1WZD file")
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
                  meta={"format": magic.decode("ascii"), "texture_grid": (tex_x, tex_y), "texture_cell_size": tex_cell})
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
        name_skip = 4 if magic == b"1WZD" else 0
        while pos + 56 <= end:
            oid, ln = unpack_tail(buf, pos + 48)
            if ln == 0:
                break  # terminating dummy entry
            # 1WZD has 4 extra bytes between the length and the path
            # (observed: 00 EF 3F 01 on every object; meaning unknown)
            name = buf[pos + 56 + name_skip:pos + 56 + name_skip + ln]
            i = lookup.get(name)
            if i is None:
                i = lookup[name] = len(models)
                models.append(name.split(b"\0", 1)[0].decode("utf-8", "replace"))
            mats.append(pos)
            ids.append(oid)
            midx.append(i)
            pos += 56 + name_skip + ln
        world.meta["trailing_bytes"] = end - pos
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

_OPRW_OBJECT_V24 = np.dtype([("id", "<i4"), ("model", "<i4"), ("transform", "<f4", (4, 3)), ("remarks", "<u4")])
_OPRW_OBJECT_V32 = np.dtype([("id", "<i4"), ("model", "<i4"), ("transform", "<f4", (4, 3)), ("remarks", "<u4"),
                             ("extra", "<u4")])


def _packed(r: BinaryReader, nbytes: int, lzo: bool) -> bytes:
    """A block that is stored compressed when it is 1024 bytes or larger."""
    if nbytes < 1024:
        return r.bytes(nbytes)
    if lzo:
        out, used = lzo1x_decompress(r.buf, r.pos, nbytes)
    else:
        out, used = lzss_decompress(r.buf, r.pos, nbytes)
    r.skip(used)
    return out


def read_quadtree(r: BinaryReader, width: int, height: int, dtype, tile_w: int, tile_h: int) -> np.ndarray:
    """Read one quadtree-packed grid and return it as a dense ``(height, width)`` array.

    Every leaf is 4 bytes holding a ``tile_h x tile_w`` tile of cells that repeats over the
    leaf's rectangle; nodes have 4 x 4 children selected by a 16-bit mask.  The tree may cover
    more than the grid; the surplus is dropped.
    """
    dt = np.dtype(dtype)
    if dt.itemsize * tile_w * tile_h != 4:
        raise WrpError("quadtree tile does not fill a 4 byte leaf")
    a, c = tile_w.bit_length() - 1, tile_h.bit_length() - 1
    bits_x, bits_z = max(width - 1, 0).bit_length(), max(height - 1, 0).bit_length()
    levels = max(-(-(bits_x - a) // 2), -(-(bits_z - c) // 2), 0)
    cover_w, cover_h = 1 << (2 * levels + a), 1 << (2 * levels + c)
    out = np.zeros((height, width), dtype=dt)
    buf = r.buf

    def leaf(pos: int, x0: int, z0: int, w: int, h: int) -> None:
        if x0 >= width or z0 >= height:
            return
        tile = np.frombuffer(buf, dtype=dt, count=tile_w * tile_h, offset=pos).reshape(tile_h, tile_w)
        x1, z1 = min(x0 + w, width), min(z0 + h, height)
        if tile_w == 1 and tile_h == 1 or (tile == tile.flat[0]).all():
            out[z0:z1, x0:x1] = tile.flat[0]
        else:
            # leaf rectangles start on multiples of the tile size, so tiling from the corner is aligned
            reps = (-(-(z1 - z0) // tile_h), -(-(x1 - x0) // tile_w))
            out[z0:z1, x0:x1] = np.tile(tile, reps)[:z1 - z0, :x1 - x0]

    def node(x0: int, z0: int, w: int, h: int, depth: int) -> None:
        if depth > 16:
            raise WrpError("quadtree too deep")
        mask = r.u16()
        cw, ch = w // 4, h // 4
        for i in range(16):
            cx, cz = x0 + (i % 4) * cw, z0 + (i // 4) * ch
            if mask >> i & 1:
                node(cx, cz, cw, ch, depth + 1)
            else:
                leaf(r.pos, cx, cz, cw, ch)
                r.skip(4)

    if r.u8() == 0:
        leaf(r.pos, 0, 0, cover_w, cover_h)
        r.skip(4)
    else:
        node(0, 0, cover_w, cover_h, 0)
    return out


def read_oprw(data: bytes, *, objects: bool = True) -> World:
    """Binarized world.  Version 32 (DayZ) is verified on real files; versions 15..25 follow the
    same documented layout but have not been tried on real data."""
    r = BinaryReader(data)
    if r.bytes(4) != b"OPRW":
        raise WrpError("not an OPRW file")
    version = r.u32()
    if not (15 <= version <= 25 or version == 32):
        raise WrpError(f"unsupported OPRW version {version}")
    v32 = version >= 26
    lzo = version >= 23
    meta: dict = {"format": "OPRW", "version": version}
    if v32:
        meta["prefix_bytes"] = r.bytes(9).hex()
    land_w, land_h, ter_w, ter_h = r.u32(), r.u32(), r.u32(), r.u32()
    land_cell = r.f32()
    if not (0 < land_w <= 8192 and 0 < land_h <= 8192 and 0 < ter_w <= 32768 and 0 < ter_h <= 32768):
        raise WrpError("implausible OPRW grid sizes")
    try:
        read_quadtree(r, land_w, land_h, "<u2", 2, 1)                 # geography flags
        read_quadtree(r, land_w, land_h, "u1", 2, 2)                  # sound environment
        r.skip(12 * r.u32())                                          # mountain peaks
        mat_index = read_quadtree(r, land_w, land_h, "<i2", 2, 1)
        if version < 21:
            _packed(r, land_w * land_h * 2, lzo)                      # random texture grid
        if not v32:
            if version >= 18:
                _packed(r, ter_w * ter_h, lzo)                        # grass approximation
            if version >= 22:
                _packed(r, ter_w * ter_h, lzo)                        # primary texture
        else:
            meta["blob_head"] = _packed(r, r.u32(), lzo)[:4].decode("latin-1")
        heights = np.frombuffer(_packed(r, ter_w * ter_h * 4, lzo), dtype="<f4").reshape(ter_h, ter_w).copy()
        materials = []
        for _ in range(r.u32()):
            materials.append(r.asciiz())
            if version >= 17:
                r.u8()
        models = [r.asciiz() for _ in range(r.u32())]
        entities = []
        for _ in range(r.u32()):
            cls, model = r.asciiz(), r.asciiz()
            pos = r.vec3()
            eid = r.u32()
            if v32:
                r.u32()
            entities.append((cls, model, pos, eid))
        read_quadtree(r, land_w, land_h, "<i4", 1, 1)                 # object slot offsets
        objects_size = r.i32()
        read_quadtree(r, land_w, land_h, "<i4", 1, 1)                 # map-object slot offsets
        map_objects_size = r.i32()
        _packed(r, land_w * land_h, lzo)                              # persistence
        _packed(r, ter_w * ter_h, lzo)                                # subdivision hints
        meta["max_object_id"] = r.u32()
        r.skip(r.u32())                                               # road network
    except (EOFError, struct.error, IndexError, ValueError) as e:
        if isinstance(e, WrpError):
            raise
        raise WrpError(f"OPRW v{version}: truncated or unexpected layout ({e})") from None
    dt = _OPRW_OBJECT_V32 if v32 else _OPRW_OBJECT_V24
    if objects_size < 0 or objects_size % dt.itemsize or r.pos + objects_size > len(data):
        raise WrpError(f"OPRW v{version}: object block of {objects_size} bytes does not fit")
    meta.update(land_grid=(land_w, land_h), land_cell_size=land_cell, object_count=objects_size // dt.itemsize,
                map_objects_size=map_objects_size, entity_count=len(entities),
                trailing_bytes=len(data) - (r.pos + objects_size + max(map_objects_size, 0)))
    world_size = land_w * land_cell
    world = World(cell_size=world_size / ter_w, heights=heights, models=models, materials=materials,
                  material_index=mat_index, transform_space="center", meta=meta)
    world.meta["entities"] = entities
    if objects:
        raw = np.frombuffer(data, dtype=dt, count=objects_size // dt.itemsize, offset=r.pos)
        objs = np.empty(raw.size, dtype=OBJECT_DTYPE)
        objs["model"] = raw["model"]
        objs["id"] = raw["id"]
        objs["transform"] = raw["transform"]
        world.objects = objs
    return world
