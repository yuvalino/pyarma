"""ODOL (binarized) P3D reader.

Supported: v40..v50 (Arma / Arma 2 / Arrowhead) and v53..v56 as used by DayZ.
See docs/formats/p3d.md for where each fact comes from.  The reader only
decodes what a renderer or a content tool needs: LOD geometry, sections,
textures/materials, named selections, properties and proxies.  The skeleton
and animation blocks of the header are skipped (the LOD offset table is
located structurally, see ``_find_lod_table``).
"""
from __future__ import annotations

import struct

import numpy as np

from ..io import BinaryReader, DecompressError, lzo1x_decompress, lzss_decompress
from .model import Lod, Model, P3dError, Proxy, Section, _LazyLods

__all__ = ["read_odol", "OdolContext"]


class OdolContext:
    """Version dependent switches, in one place."""

    def __init__(self, version: int):
        self.version = version
        self.lzo = version >= 44
        self.dayz = 53 <= version <= 57          # DayZ flavour of the v5x family
        # v64+ (Arma 3) flags every array with a "compressed" byte instead of the 1024 rule
        self.flagged_compression = version >= 64

    # -- arrays ---------------------------------------------------------------
    def compressed(self, r: BinaryReader, nbytes: int) -> bytes:
        """Read ``nbytes`` of payload that is packed when it is >= 1024 bytes."""
        if nbytes == 0:
            return b""
        if self.flagged_compression:
            flag = r.u8()
            if flag == 0:
                return r.bytes(nbytes)
        elif nbytes < 1024:
            return r.bytes(nbytes)
        try:
            if self.lzo:
                data, used = lzo1x_decompress(r.buf, r.pos, nbytes)
            else:
                data, used = lzss_decompress(r.buf, r.pos, nbytes)
        except DecompressError as e:
            raise P3dError(f"bad compressed block at {r.pos}: {e}") from None
        r.skip(used)
        return data

    def array(self, r: BinaryReader, dtype, count: int | None = None) -> np.ndarray:
        """``ulong count`` + possibly-compressed elements."""
        if count is None:
            count = r.u32()
        dt = np.dtype(dtype)
        if count > 50_000_000:
            raise P3dError(f"implausible array count {count} at {r.pos - 4}")
        return np.frombuffer(self.compressed(r, count * dt.itemsize), dtype=dt, count=count)

    def condensed(self, r: BinaryReader, dtype) -> np.ndarray:
        """``ulong count; bool fill;`` then one element (fill) or a compressed array."""
        count = r.u32()
        dt = np.dtype(dtype)
        if count > 50_000_000:
            raise P3dError(f"implausible array count {count} at {r.pos - 4}")
        if r.u8():
            one = np.frombuffer(r.bytes(dt.itemsize), dtype=dt, count=1)
            return np.repeat(one, count)
        return np.frombuffer(self.compressed(r, count * dt.itemsize), dtype=dt, count=count)


# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------

def _find_lod_table(buf: bytes, n: int, start: int) -> int:
    """Locate ``ulong StartAddressOfLods[n]; ulong EndAddressOfLods[n]``.

    The header between the fixed-size ModelInfo prefix and this table holds a
    skeleton and animation classes of variable size.  Instead of decoding
    those, find the unique place where 2n integers describe n non-overlapping
    byte ranges that tile the rest of the file exactly.
    """
    size = len(buf)
    need = 8 * n
    limit = min(size - need, start + 4_000_000)
    pos = start
    unpack = struct.Struct(f"<{2 * n}I").unpack_from
    while pos <= limit:
        v = unpack(buf, pos)
        s0 = v[0]
        if pos + need < s0 < size:
            starts = v[:n]
            ends = v[n:]
            if max(ends) == size:
                ok = True
                for s, e in zip(starts, ends):
                    if not (pos + need <= s < e <= size):
                        ok = False
                        break
                if ok:
                    pairs = sorted(zip(starts, ends))
                    if all(pairs[i][1] == pairs[i + 1][0] for i in range(n - 1)):
                        return pos
        pos += 1
    raise P3dError("LOD offset table not found")


_ANIM_TYPES = ["rotation", "rotationX", "rotationY", "rotationZ", "translation", "translationX",
               "translationY", "translationZ", "direct", "hide"]
_SPECIAL_LODS = ["memory", "geometry", "fire_geometry", "view_geometry", "view_pilot_geometry",
                 "view_gunner_geometry", "view_commander", "view_cargo_geometry", "land_contact", "roadway",
                 "paths", "hitpoints", "special_13"]


def _read_model_info_tail(r: BinaryReader, version: int, n: int, info: dict) -> int:
    """Walk the rest of the header (after the centre of mass) up to the LOD offset table.

    Fills ``info`` (skeleton, mass, class/damage, special LOD indices, animations) and returns
    the offset of the table.  Layout: internal spec "odol" (header) / wiki ``P3D_Model_Info``.
    """
    ctx = OdolContext(version)
    info["inverse_inertia"] = [float(x) for x in r.array("<f4", 9)]
    info["auto_center"], info["lock_auto_center"] = bool(r.u8()), bool(r.u8())
    info["can_occlude"], info["can_be_occluded"] = bool(r.u8()), bool(r.u8())
    if version >= 53:
        r.u8()
        r.f32()
    if version >= 56:
        r.u32()
    if version >= 42:
        info["thermal"] = [float(x) for x in r.array("<f4", 6 if version >= 43 else 4)]
    if version >= 33:
        info["force_not_alpha"] = bool(r.u8())
    if version >= 37:
        info["shadow_source"] = r.u32()
        info["prefer_shadow_volume"] = bool(r.u8())
    if version >= 48:
        r.f32()                 # shadow offset
    info["animated"] = bool(r.u8())
    skeleton = {"name": r.asciiz(), "bones": []}
    if skeleton["name"]:
        skeleton["discrete"] = bool(r.u8())
        for _ in range(_count(r, 4096, "bone")):
            bone = r.asciiz()
            skeleton["bones"].append((bone, r.asciiz()))
        if version > 40:
            r.asciiz()          # obsolete pivots name
    info["skeleton"] = skeleton
    info["map_type"] = r.u8()
    ctx.array(r, "<f4")         # per-point masses
    info["mass"], info["inverse_mass"], info["armor"], info["inverse_armor"] = (float(x) for x in r.array("<f4", 4))
    idx = r.array("i1", 13 if version >= 54 else 12)
    # v54+ has a 13th entry.  Observed on all of P:\DZ: it sits at position 2 and points at the
    # 2e13 "buoyancy" LOD when a model has one; the remaining entries keep their order.
    names = _SPECIAL_LODS[:12] if version < 54 else _SPECIAL_LODS[:2] + ["buoyancy"] + _SPECIAL_LODS[2:12]
    info["special_lods"] = {name: int(i) for name, i in zip(names, idx) if i >= 0}
    info["min_shadow"] = r.u32()
    if version >= 38:
        info["can_blend"] = bool(r.u8())
    info["class"] = r.asciiz()
    info["damage"] = r.asciiz()
    info["frequent"] = bool(r.u8())
    if version >= 31:
        info["unused_selections"] = [r.asciiz() for _ in range(_count(r, 4096, "unused selection"))]
    if version >= 56:
        r.u8()
    animations = []
    if r.u8():
        for _ in range(_count(r, 8192, "animation")):
            kind = r.u32()
            anim = {"type": _ANIM_TYPES[kind] if kind < len(_ANIM_TYPES) else str(kind), "name": r.asciiz(),
                    "source": r.asciiz()}
            anim["min_phase"], anim["max_phase"], anim["min_value"], anim["max_value"] = (
                float(x) for x in r.array("<f4", 4))
            anim["source_address"] = r.u32()
            if kind <= 7:
                anim["range"] = [r.f32(), r.f32()]
            elif kind == 8:
                r.skip(32)
            elif kind == 9:
                anim["hide_value"] = r.f32()
            else:
                raise P3dError(f"unknown animation type {kind} at {r.pos}")
            animations.append(anim)
        m = r.u32()
        if m > 4096:
            raise P3dError("implausible animation LOD count")
        for _ in range(m):
            for _ in range(_count(r, 4096, "anim bone")):
                r.skip(4 * _count(r, 8192, "anim index"))
        kinds = [_ANIM_TYPES.index(a["type"]) if a["type"] in _ANIM_TYPES else 99 for a in animations]
        for _ in range(m):
            for k in kinds:
                if r.i32() != -1 and k <= 7:
                    r.skip(24)
    info["animations"] = animations
    return r.pos


def _table_ok(buf: bytes, pos: int, n: int) -> bool:
    size = len(buf)
    if pos + 8 * n > size:
        return False
    v = struct.unpack_from(f"<{2 * n}I", buf, pos)
    pairs = sorted(zip(v[:n], v[n:]))
    if pairs[0][0] < pos + 8 * n or pairs[-1][1] != size:
        return False
    return all(s < e for s, e in pairs) and all(pairs[i][1] == pairs[i + 1][0] for i in range(n - 1))


SUPPORTED_VERSIONS = tuple(range(40, 53)) + (53, 54, 56)


def _read_header(buf: bytes):
    r = BinaryReader(buf)
    if r.bytes(4) != b"ODOL":
        raise P3dError("not an ODOL file")
    version = r.u32()
    if version not in SUPPORTED_VERSIONS:
        raise P3dError(f"unsupported ODOL version {version}")
    n = r.u32()
    if not 0 < n <= 64:
        raise P3dError(f"implausible LOD count {n}")
    info: dict = {}
    resolutions = [float(x) for x in r.array("<f4", n)]
    info["special"] = r.u32()
    info["bounding_sphere"] = r.f32()
    info["geometry_sphere"] = r.f32()
    info["remarks"], info["and_hints"], info["or_hints"] = r.u32(), r.u32(), r.u32()
    info["aiming_center"] = r.vec3()
    info["map_icon_color"], info["map_selected_color"] = r.u32(), r.u32()
    info["view_density"] = r.f32()
    bbox_min = np.array(r.vec3(), dtype=np.float32)
    bbox_max = np.array(r.vec3(), dtype=np.float32)
    if version >= 52:
        info["bbox_visual_min"] = r.vec3()
        info["bbox_visual_max"] = r.vec3()
    center = np.array(r.vec3(), dtype=np.float32)
    info["geometry_center"] = r.vec3()
    info["center_of_mass"] = r.vec3()
    fixed_end = r.pos
    # Primary: walk the documented header.  Fallback: locate the table structurally (the
    # only thing a renderer needs), which also covers files whose header deviates.
    table = None
    try:
        pos = _read_model_info_tail(r, version, n, info)
        if _table_ok(buf, pos, n):
            table = pos
            info["header"] = "parsed"
    except (P3dError, EOFError, struct.error, IndexError, UnicodeDecodeError):
        pass
    if table is None:
        table = _find_lod_table(buf, n, fixed_end)
        info["header"] = "located"
        for key in ("skeleton", "animations", "class", "damage", "special_lods", "mass"):
            info.pop(key, None)
    r.seek(table)
    starts = [r.u32() for _ in range(n)]
    ends = [r.u32() for _ in range(n)]
    info["permanent"] = [bool(b) for b in r.array("u1", n)] if r.pos + n <= len(buf) else []
    return version, resolutions, bbox_min, bbox_max, center, info, starts, ends


# --------------------------------------------------------------------------
# LOD pieces
# --------------------------------------------------------------------------

def _read_stage(r: BinaryReader, mtype: int) -> tuple:
    """Returns (texture, texgen index)."""
    if mtype >= 5:
        r.u32()                 # texture filter
    tex = r.asciiz()
    texgen = r.u32() if mtype >= 8 else 0
    if mtype >= 11:
        r.u8()                  # use world environment map
    return tex, texgen


def _read_material(r: BinaryReader, ctx: OdolContext) -> dict:
    name = r.asciiz()
    mtype = r.u32()
    cols = r.array("<f4", 24).reshape(6, 4)
    colors = {k: [float(x) for x in cols[i]] for i, k in enumerate(
        ("emissive", "ambient", "diffuse", "forced_diffuse", "specular", "slot6"))}
    # DayZ material versions carry an extension block here: 56 bytes in version 16, 104 in version 20
    extension = b""
    if mtype == 16:
        extension = r.bytes(56)
    elif mtype == 20:
        extension = r.bytes(104)
    elif mtype > 11:
        raise P3dError(f"unknown embedded material version {mtype} at {r.pos}")
    dayz = {}
    if mtype == 20:
        # the sixth colour slot holds the rvmat's treeColorization[]; the block starts with plantWind[]
        dayz = {"tree_colorization": colors["slot6"],
                "plant_wind": [float(x) for x in np.frombuffer(extension, "<f4", 4)]}
    r.f32()                     # specular power
    pixel_shader = r.u32()
    vertex_shader = r.u32()
    r.u32()                     # main light
    r.u32()                     # fog mode
    if mtype == 3:
        r.u8()
    surface = r.asciiz() if mtype >= 6 else ""
    render_flags = 0
    if mtype >= 4:
        nflags = r.u32()
        if nflags > 16:
            raise P3dError(f"implausible render flag count {nflags} at {r.pos - 4}")
        for i in range(nflags):
            v = r.u32()
            if i == 0:
                render_flags = v
    n_stages = r.u32() if mtype > 6 else 0
    n_texgen = r.u32() if mtype > 8 else 0
    if n_stages > 64 or n_texgen > 64:
        raise P3dError(f"implausible stage count {n_stages}/{n_texgen} at {r.pos - 8}")
    stage_recs = [_read_stage(r, mtype) for _ in range(n_stages)]
    texgens = []
    for _ in range(n_texgen):   # ulong uvSource + float[12] (rows aside, up, dir, pos)
        src = r.u32()
        texgens.append({"uv_source": src, "matrix": [float(x) for x in r.array("<f4", 12)]})
    thermal = _read_stage(r, mtype)[0] if mtype >= 10 else ""   # the thermal stage is not a numbered stage
    return {"name": name, "type": mtype, "pixel_shader": pixel_shader, "vertex_shader": vertex_shader,
            "surface": surface, "render_flags": render_flags, "stages": [t for t, _ in stage_recs],
            "stage_texgen": [g for _, g in stage_recs], "texgens": texgens, "thermal_stage": thermal,
            "colors": colors, **dayz}


def _read_section(r: BinaryReader, ctx: OdolContext, n_materials: int = 1 << 30) -> dict:
    face_lo, face_hi = r.u32(), r.u32()
    mat_lo, mat_hi = r.u32(), r.u32()
    r.u32()                      # common point user value
    tex = r.i16()
    flags = r.u32()
    mat = r.i32()
    mat_name = ""
    if not 0 <= mat < n_materials:
        # an index outside the LOD's material list is followed by a material *name*
        # (normally empty: one zero byte)
        mat_name = r.asciiz()
        mat = -1
    if ctx.version >= 36:
        n = r.u32()
        if n > 16:
            raise P3dError(f"implausible section stage count {n} at {r.pos - 4}")
        r.skip(4 * n)            # area-over-texel values per stage
    return {"face_lo": face_lo, "face_hi": face_hi, "texture": tex, "material": mat, "flags": flags,
            "mat_lo": mat_lo, "mat_hi": mat_hi, "material_name": mat_name}


def _decode_normals(packed: np.ndarray) -> np.ndarray:
    """3 x 10-bit signed fields, value / 511.

    The public documentation scales by -1/511; that yields inward pointing
    normals compared with the MLOD source of the same model (checked on
    Bandage.p3d vs its MLOD), so the sign is dropped here to give outward
    normals, consistent with the MLOD reader.
    """
    p = packed.astype(np.int64)
    out = np.empty((p.size, 3), dtype=np.float32)
    for i in range(3):
        c = (p >> (10 * i)) & 0x3FF
        c = np.where(c > 511, c - 1024, c)
        out[:, i] = c * (1.0 / 511.0)
    return out


def _read_uvset(r: BinaryReader, ctx: OdolContext) -> np.ndarray:
    if ctx.version >= 45:
        min_u, min_v, max_u, max_v = r.f32(), r.f32(), r.f32(), r.f32()
        raw = ctx.condensed(r, np.dtype([("u", "<i2"), ("v", "<i2")]))
        uv = np.empty((raw.size, 2), dtype=np.float32)
        scale = 1.0 / 65534.0
        uv[:, 0] = (raw["u"].astype(np.float32) + 32767.0) * scale * (max_u - min_u) + min_u
        uv[:, 1] = (raw["v"].astype(np.float32) + 32767.0) * scale * (max_v - min_v) + min_v
        return uv
    return ctx.condensed(r, np.dtype(("<f4", 2))).astype(np.float32)


def _read_lod(buf: bytes, start: int, end: int, ctx: OdolContext, resolution: float,
              center: np.ndarray) -> Lod:
    r = BinaryReader(buf, start)
    v = ctx.version
    # ---- proxies ------------------------------------------------------------
    proxies = []
    for _ in range(_count(r, 4096, "proxy")):
        name = r.asciiz()
        tm = r.array("<f4", 12).reshape(4, 3).copy()
        seq = r.u32()
        sel = r.u32()           # named selection index
        bone = r.i32()          # bone index
        sec = r.u32() if v >= 40 else -1    # section holding the placeholder triangle
        proxies.append(Proxy(name, tm, seq, selection=sel, bone=bone, section=sec))
    # sub-skeleton -> skeleton bone map.  Documented as "potentially compressed", but the one
    # file that has a map of 1024+ bytes (a character with 256+ entries) stores it raw.
    mark = r.pos
    try:
        ctx.array(r, "<u4")
    except P3dError:
        r.seek(mark)
        r.skip(4 * _count(r, 1 << 20, "bone map"))
    for _ in range(_count(r, 4096, "bone link")):
        r.skip(4 * _count(r, 64, "bone link item"))
    point_flags = None
    if v >= 50:
        r.u32()                 # vertex count
    else:
        point_flags = ctx.condensed(r, "<u4")
    if v >= 51:
        r.f32()                 # face area
    r.u32()                     # or-hints
    r.u32()                     # and-hints
    bmin = np.array(r.vec3(), dtype=np.float32)
    bmax = np.array(r.vec3(), dtype=np.float32)
    r.vec3()                    # LOD bounding centre
    r.f32()                     # LOD bounding radius
    textures = [r.asciiz() for _ in range(_count(r, 4096, "texture"))]
    materials = [_read_material(r, ctx) for _ in range(_count(r, 4096, "material"))]
    # ---- edges --------------------------------------------------------------
    ctx.array(r, "<u2")                         # point -> vertex map
    vertex_to_point = ctx.array(r, "<u2")       # vertex -> editor point map (often empty)
    # ---- faces --------------------------------------------------------------
    n_faces = r.u32()
    r.u32()                     # allocation size
    r.u16()
    face_start = r.pos
    fbuf = r.buf
    pos = face_start
    tris = []
    face_offsets = np.empty(n_faces + 1, dtype=np.int64)   # offset in "memory layout" units
    face_first_tri = np.empty(n_faces + 1, dtype=np.int64)
    mem = 0
    ntri = 0
    for i in range(n_faces):
        k = fbuf[pos]
        face_offsets[i] = mem
        face_first_tri[i] = ntri
        if k == 3:
            a, b, c = struct.unpack_from("<3H", fbuf, pos + 1)
            tris.append((a, b, c))
            pos += 7
            mem += 8
            ntri += 1
        elif k == 4:
            a, b, c, d = struct.unpack_from("<4H", fbuf, pos + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
            pos += 9
            mem += 10
            ntri += 2
        else:
            raise P3dError(f"bad face vertex count {k} at {pos}")
    face_offsets[n_faces] = mem
    face_first_tri[n_faces] = ntri
    r.seek(pos)
    indices = np.asarray(tris, dtype=np.uint32).reshape(-1, 3)
    # ---- sections -----------------------------------------------------------
    raw_sections = [_read_section(r, ctx, len(materials)) for _ in range(_count(r, 65536, "section"))]
    sections = []
    for s in raw_sections:
        lo = int(np.searchsorted(face_offsets, s["face_lo"]))
        hi = int(np.searchsorted(face_offsets, s["face_hi"]))
        lo, hi = min(lo, n_faces), min(hi, n_faces)
        t0, t1 = int(face_first_tri[lo]), int(face_first_tri[hi])
        tex = textures[s["texture"]] if 0 <= s["texture"] < len(textures) else ""
        mat = materials[s["material"]]["name"] if 0 <= s["material"] < len(materials) else s["material_name"]
        sections.append(Section(tex, mat, t0, max(0, t1 - t0), s["flags"]))
    # ---- named selections -----------------------------------------------------
    selections: dict[str, np.ndarray] = {}
    for _ in range(_count(r, 65536, "named selection")):
        name = r.asciiz()
        ctx.array(r, "<u2")                 # faces
        r.u32()                             # always 0
        r.u8()                              # is sectional
        ctx.array(r, "<u4")                 # sections
        verts = ctx.array(r, "<u2")
        ctx.array(r, "u1")                  # vertex weights
        selections[name] = verts.astype(np.uint32)
    properties = {}
    for _ in range(_count(r, 4096, "property")):
        key = r.asciiz()
        properties[key.lower()] = r.asciiz()
    for _ in range(_count(r, 100000, "frame")):
        r.f32()
        r.skip(12 * _count(r, 1 << 24, "frame bone"))
    r.u32()                     # icon colour
    r.u32()                     # selected colour
    r.u32()                     # special flags
    r.u8()                      # vertexBoneRef is simple
    r.u32()                     # size of the vertex table
    if v >= 50:
        point_flags = ctx.condensed(r, "<u4")
    # ---- vertex table ---------------------------------------------------------
    uvs = _read_uvset(r, ctx)
    n_uv = r.u32()
    uvs2 = None
    for k in range(max(0, n_uv - 1)):
        extra = _read_uvset(r, ctx)
        if k == 0:
            uvs2 = extra
    pts = ctx.array(r, np.dtype(("<f4", 3)))
    if v >= 45:
        normals = _decode_normals(ctx.condensed(r, "<u4"))
        if v == 45:
            normals = -normals      # version 45 stored the opposite sign
    else:
        normals = -ctx.condensed(r, np.dtype(("<f4", 3))).astype(np.float32)
    positions = (pts + center).astype(np.float32) if pts.size else np.zeros((0, 3), np.float32)
    nv = positions.shape[0]
    if uvs.shape[0] != nv:
        uvs = np.zeros((nv, 2), np.float32) if uvs.shape[0] == 0 else np.resize(uvs, (nv, 2))
    if normals.shape[0] != nv:
        normals = np.zeros((nv, 3), np.float32) if normals.shape[0] == 0 else np.resize(normals, (nv, 3))
    if indices.size and nv and int(indices.max()) >= nv:
        raise P3dError(f"face index {int(indices.max())} out of range ({nv} vertices)")
    return Lod(resolution, positions, normals, uvs, indices, sections, properties, selections, proxies,
               textures, [m["name"] for m in materials], materials, face_count=n_faces, point_count=nv,
               uvs2=uvs2 if uvs2 is not None and uvs2.shape[0] == nv else None,
               vertex_to_point=vertex_to_point if vertex_to_point.size == nv else None)


def _count(r: BinaryReader, limit: int, what: str) -> int:
    n = r.u32()
    if n > limit:
        raise P3dError(f"implausible {what} count {n} at {r.pos - 4}")
    return n


def read_odol(data: bytes, source: str = "") -> Model:
    version, resolutions, bbox_min, bbox_max, center, info, starts, ends = _read_header(data)
    ctx = OdolContext(version)

    def load(i: int) -> Lod:
        try:
            return _read_lod(data, starts[i], ends[i], ctx, resolutions[i], center)
        except (EOFError, struct.error, IndexError) as e:
            raise P3dError(f"{source or 'ODOL'}: LOD {i} (v{version}) could not be parsed: {e}") from None

    info["lod_ranges"] = list(zip(starts, ends))
    return Model("ODOL", version, resolutions, _LazyLods(len(resolutions), load), center,
                 bbox_min, bbox_max, info, source)
