"""Persistent on-disk cache of GPU-ready data.

Everything expensive to parse (worlds, models, textures, satellite mips) is
stored once under the cache directory and loaded back with a single read or
a memory map.  Entries are keyed by the identity of their source: for a file
inside a PBO that is *pbo path + mtime + size + entry*, for a loose file its
path + mtime + size (see ``FileSystem.stamp``), so hits stay correct across
different mounts.

Cache directory: ``PYARMA_CACHE_DIR`` or ``%LOCALAPPDATA%\\pyarma\\cache``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["cache_dir", "write_pack", "read_pack", "Satellite", "load_world", "ModelStore",
           "GpuModel", "GpuLod", "TextureData", "CACHE_VERSION"]

CACHE_VERSION = 6
_MAGIC = b"PYARMA1\0"


def cache_dir() -> Path:
    d = os.environ.get("PYARMA_CACHE_DIR")
    if not d:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "pyarma", "cache")
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


_CODE_STAMP = None


def _code_stamp() -> str:
    """Hash of the parser/build sources: cache entries die with the code that produced them."""
    global _CODE_STAMP
    if _CODE_STAMP is None:
        h = hashlib.sha1()
        core = Path(__file__).resolve().parent.parent / "core"
        files = sorted((core / "p3d").glob("*.py")) + [core / "paa.py", core / "material.py", core / "config.py",
                                                       core / "io.py", Path(__file__).resolve()]
        for f in files:
            try:
                h.update(f.read_bytes())
            except OSError:
                pass
        _CODE_STAMP = h.hexdigest()[:12]
    return _CODE_STAMP


_WORLD_STAMP = None


def _world_code_stamp() -> str:
    """Hash of the world readers, so cached worlds are rebuilt when their parsing changes."""
    global _WORLD_STAMP
    if _WORLD_STAMP is None:
        h = hashlib.sha1()
        core = Path(__file__).resolve().parent.parent / "core"
        for name in ("tb.py", "wrp.py", "world.py", "spatial.py", "io.py"):
            try:
                h.update((core / name).read_bytes())
            except OSError:
                pass
        _WORLD_STAMP = h.hexdigest()[:12]
    return _WORLD_STAMP


def _key(kind: str, stamp) -> str:
    code = _code_stamp() if kind in ("model", "texture") else _world_code_stamp() if kind == "world" else ""
    h = hashlib.sha1(repr((CACHE_VERSION, code, kind, stamp)).encode("utf-8")).hexdigest()
    return h[:24]


def _file_stamp(path) -> tuple:
    st = os.stat(path)
    return (str(path).lower(), st.st_mtime_ns, st.st_size)


# --------------------------------------------------------------------------
# pack files: json header + raw arrays, one read to load
# --------------------------------------------------------------------------

def write_pack(path, meta: dict, arrays: dict) -> None:
    index = {}
    blobs = []
    off = 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        raw = a.tobytes()
        index[name] = [a.dtype.str, list(a.shape), off, len(raw)]
        blobs.append(raw)
        pad = (-len(raw)) % 8
        if pad:
            blobs.append(b"\0" * pad)
        off += len(raw) + pad
    head = json.dumps({"meta": meta, "arrays": index}, separators=(",", ":")).encode("utf-8")
    head += b" " * ((-len(head)) % 8)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(_MAGIC + struct.pack("<Q", len(head)) + head)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def read_pack(path, select=None):
    """Return ``(meta, arrays)``; arrays are read-only views into one buffer.

    ``select(meta)`` may return the set of array names wanted; the others are not read from
    disk (used to skip the largest mip levels of big textures).
    """
    with open(path, "rb") as f:
        head_raw = f.read(16)
        if head_raw[:8] != _MAGIC:
            raise ValueError(f"{path}: not a pyarma pack")
        n = struct.unpack_from("<Q", head_raw, 8)[0]
        head = json.loads(f.read(n))
        index = head["arrays"]
        want = set(select(head["meta"])) if select is not None else None
        names = [k for k in index if want is None or k in want]
        if not names:
            return head["meta"], {}
        lo = min(index[k][2] for k in names)
        hi = max(index[k][2] + index[k][3] for k in names)
        f.seek(16 + n + lo)
        buf = f.read(hi - lo)
    arrays = {}
    for name in names:
        dt, shape, off, size = index[name]
        dtype = np.dtype(dt)
        count = size // dtype.itemsize if dtype.itemsize else 0
        arrays[name] = np.frombuffer(buf, dtype=dtype, count=count, offset=off - lo).reshape(shape)
    return head["meta"], arrays


# --------------------------------------------------------------------------
# world
# --------------------------------------------------------------------------

def find_wrp(directory: Path):
    """The world file of a terrain project directory, if it has one (``<dir>\\<name>.wrp``)."""
    cands = sorted(directory.glob("*.wrp"))
    if not cands:
        return None
    named = [c for c in cands if c.stem.lower() == directory.name.lower()]
    return named[0] if named else cands[0]


def _world_sources(path: Path, source: str = "auto") -> list[Path]:
    if path.is_file():
        return [path]
    if source != "tb":
        wrp = find_wrp(path)
        if wrp is not None:
            return [wrp]
        if source == "wrp":
            return []
    d = path
    if not (d / "heightfield.asc").exists() and (d / "source" / "heightfield.asc").exists():
        d = d / "source"
    files = [p for p in (d / "heightfield.asc", d / "objects.txt", d / "layers.cfg") if p.exists()]
    for sub in (d / "TerrainBuilder" / "TemplateLibs", d / "TemplateLibs"):
        if sub.is_dir():
            files += sorted(sub.glob("*.tml"))
    return files


def find_satellite(world_path) -> str | None:
    """Look for ``satellite.bmp`` next to a WRP or inside a Terrain Builder project."""
    p = Path(world_path)
    base = p.parent if p.is_file() else p
    for cand in (base / "satellite.bmp", base / "source" / "satellite.bmp", base.parent / "satellite.bmp"):
        if cand.exists():
            return str(cand)
    return None


def compute_normals(heights: np.ndarray, cell: float) -> np.ndarray:
    """(ny, nx, 3) int8 terrain normals (x, y, z) * 127."""
    h = np.asarray(heights, dtype=np.float32)
    gx = np.empty_like(h)
    gz = np.empty_like(h)
    gx[:, 1:-1] = (h[:, 2:] - h[:, :-2]) / (2 * cell)
    gx[:, 0] = (h[:, 1] - h[:, 0]) / cell
    gx[:, -1] = (h[:, -1] - h[:, -2]) / cell
    gz[1:-1] = (h[2:] - h[:-2]) / (2 * cell)
    gz[0] = (h[1] - h[0]) / cell
    gz[-1] = (h[-1] - h[-2]) / cell
    n = np.stack([-gx, np.ones_like(h), -gz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.round(n * 127).astype(np.int8)


INDEX_CELL = 128.0


def _save_index(d: Path, world) -> None:
    from ..core.spatial import GridIndex
    pos = np.asarray(world.positions)
    sx, sz = world.size
    g = GridIndex(pos[:, 0], pos[:, 2], cell=INDEX_CELL, bounds=(0.0, 0.0, sx, sz))
    np.save(d / "index_x.npy", pos[:, 0].astype(np.float32))
    np.save(d / "index_z.npy", pos[:, 2].astype(np.float32))
    np.save(d / "index_order.npy", g.order.astype(np.int32))
    np.save(d / "index_starts.npy", g.starts.astype(np.int64))


def _load_index(d: Path, world):
    from ..core.spatial import GridIndex
    try:
        sx, sz = world.size
        return GridIndex.from_arrays(np.load(d / "index_x.npy", mmap_mode="r"), np.load(d / "index_z.npy", mmap_mode="r"),
                                     INDEX_CELL, (0.0, 0.0, sx, sz), np.load(d / "index_order.npy", mmap_mode="r"),
                                     np.load(d / "index_starts.npy", mmap_mode="r"))
    except (OSError, ValueError):
        return None


def load_world(path, *, use_cache: bool = True, source: str = "auto"):
    """Load a WRP or Terrain Builder project as a ``World``, through the cache.

    For a directory, ``source`` chooses what is read: ``"auto"`` (default) uses the directory's
    ``.wrp`` when there is one - that is what the game loads - and the Terrain Builder exports
    (heightfield.asc, objects.txt, template libraries) otherwise; ``"tb"`` forces the Terrain
    Builder exports; ``"wrp"`` requires a world file.

    Warm loads memory-map the heightfield, normals and object table instead of
    re-parsing the sources.  ``world.meta["normals"]`` holds int8 normals and
    ``world.meta["satellite"]`` the satellite image path when one was found.
    """
    from ..core.world import OBJECT_DTYPE, World

    path = Path(path)
    if source not in ("auto", "wrp", "tb"):
        raise ValueError(f"unknown world source {source!r}")
    sources = _world_sources(path, source)
    if not sources:
        raise FileNotFoundError(f"no world found at {path}")
    world_file = sources[0] if len(sources) == 1 and sources[0].suffix.lower() == ".wrp" else None
    key = _key("world", [_file_stamp(s) for s in sources])
    d = cache_dir() / f"world_{key}"
    meta_file = d / "meta.json"
    if use_cache and meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        heights = np.load(d / "heights.npy", mmap_mode="r")
        normals = np.load(d / "normals.npy", mmap_mode="r")
        objects = np.load(d / "objects.npy", mmap_mode="r")
        world = World(cell_size=meta["cell_size"], heights=heights, models=meta["models"], objects=objects,
                      transform_space=meta["transform_space"], source=str(path), meta=meta["meta"],
                      materials=meta.get("materials", []))
        if (d / "material_index.npy").exists():
            world.material_index = np.load(d / "material_index.npy", mmap_mode="r")
        world.meta["index"] = _load_index(d, world)
    else:
        if world_file is not None:
            from ..core import wrp
            world = wrp.read_wrp(world_file)
        else:
            from ..core import tb
            world = tb.load_project(path)
        normals = compute_normals(world.heights, world.cell_size)
        keep = {k: v for k, v in world.meta.items()
                if isinstance(v, (str, int, float, list, tuple)) and k not in ("template_names", "entities")}
        tpl = world.meta.get("templates")
        if tpl:
            keep["template_bounds"] = {t.file.lower(): [list(t.bounding_min), list(t.bounding_max)]
                                       for t in tpl.values() if t.bounding_min and t.file}
        sat = keep.get("satellite") or find_satellite(path)
        if sat:
            keep["satellite"] = sat
        world.meta = keep
        if use_cache:
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "heights.npy", np.ascontiguousarray(world.heights, dtype=np.float32))
            np.save(d / "normals.npy", normals)
            np.save(d / "objects.npy", np.ascontiguousarray(world.objects, dtype=OBJECT_DTYPE))
            if world.material_index is not None:
                np.save(d / "material_index.npy", np.ascontiguousarray(world.material_index))
            _save_index(d, world)
            meta_file.write_text(json.dumps({"cell_size": world.cell_size, "models": world.models,
                                             "transform_space": world.transform_space, "meta": keep,
                                             "materials": world.materials}),
                                 encoding="utf-8")
            world.meta["index"] = _load_index(d, world)
    world.meta["normals"] = normals
    return world


# --------------------------------------------------------------------------
# satellite image
# --------------------------------------------------------------------------

class Satellite:
    """Random access to a huge uncompressed BMP plus cached mip levels.

    The BMP is memory-mapped (never read whole); lower mips are built once
    into the cache as ``.npy`` files and memory-mapped as well.  Level arrays
    are indexed ``[row, col]`` with **row 0 = south**, matching heightfields.
    """

    def __init__(self, bmp_path, levels: int = 6):
        self.path = Path(bmp_path)
        with open(self.path, "rb") as f:
            head = f.read(54)
        if head[:2] != b"BM":
            raise ValueError(f"{bmp_path}: not a BMP")
        data_off = struct.unpack_from("<I", head, 10)[0]
        width, height = struct.unpack_from("<ii", head, 18)
        bpp = struct.unpack_from("<H", head, 28)[0]
        compression = struct.unpack_from("<I", head, 30)[0]
        if bpp not in (24, 32) or compression not in (0, 3):
            raise ValueError(f"{bmp_path}: only uncompressed 24/32-bit BMPs are supported")
        self.width, self.height = width, abs(height)
        self.channels = bpp // 8
        stride = (width * self.channels + 3) & ~3
        mm = np.memmap(self.path, dtype=np.uint8, mode="r", offset=data_off, shape=(self.height, stride))
        self._bottom_up = height > 0
        self._base = mm
        self._key = _key("sat", _file_stamp(self.path))
        self._levels: dict[int, np.ndarray] = {}
        self.num_levels = levels

    def _level_path(self, level: int) -> Path:
        return cache_dir() / f"sat_{self._key}_L{level}.npy"

    def has_mips(self) -> bool:
        return all(self._level_path(l).exists() for l in range(1, self.num_levels))

    def build_mips(self) -> None:
        """Box-filter mip chain (levels 1..n-1), processed in strips to bound memory."""
        prev = None
        for level in range(1, self.num_levels):
            path = self._level_path(level)
            h, w = self.height >> level, self.width >> level
            if path.exists():
                prev = np.load(path, mmap_mode="r")
                continue
            tmp = f"{path}.{os.getpid()}.tmp.npy"
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(h, w, 3))
            strip = 512
            for r0 in range(0, h, strip):
                r1 = min(h, r0 + strip)
                src = self._rows(level - 1, 2 * r0, 2 * r1, prev)[:, :2 * w].astype(np.uint16)
                out[r0:r1] = ((src[0::2, 0::2] + src[0::2, 1::2] + src[1::2, 0::2] + src[1::2, 1::2] + 2) >> 2)
            out.flush()
            del out
            os.replace(tmp, path)
            prev = np.load(path, mmap_mode="r")

    def _rows(self, level: int, r0: int, r1: int, arr=None) -> np.ndarray:
        """Rows r0:r1 (south-first) of a level as (rows, width, 3) RGB."""
        if level == 0:
            if self._bottom_up:
                block = self._base[r0:r1]
            else:
                block = self._base[self.height - r1:self.height - r0][::-1]
            px = block[:, :self.width * self.channels].reshape(r1 - r0, self.width, self.channels)
            return px[:, :, 2::-1]                      # BGR(A) -> RGB
        if arr is None:
            arr = self.level(level)
        return arr[r0:r1]

    def level(self, level: int) -> np.ndarray:
        a = self._levels.get(level)
        if a is None:
            p = self._level_path(level)
            if not p.exists():
                self.build_mips()
            a = self._levels[level] = np.load(p, mmap_mode="r")
        return a

    def region(self, level: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """RGBA uint8 pixels of ``[y0:y1, x0:x1]`` at a mip level (row 0 = south)."""
        level = max(0, min(level, self.num_levels - 1))
        if level == 0:
            if self._bottom_up:
                block = self._base[y0:y1, x0 * self.channels:x1 * self.channels]
            else:
                block = self._base[self.height - y1:self.height - y0, x0 * self.channels:x1 * self.channels][::-1]
            rgb = block.reshape(y1 - y0, x1 - x0, self.channels)[:, :, 2::-1]
        else:
            rgb = self.level(level)[y0:y1, x0:x1]
        out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = 255
        return out


# --------------------------------------------------------------------------
# models and textures
# --------------------------------------------------------------------------

@dataclass
class TextureData:
    """A texture ready for upload: ``format`` is 'bc1', 'bc3' or 'rgba8'."""
    format: str
    width: int
    height: int
    mips: list            # list of (width, height, bytes-like)
    alpha: bool = False   # the texture declares transparency (PAA FLAG tag, or procedural alpha < 1)
    avg: tuple = (0.5, 0.5, 0.5, 1.0)     # AVGC tag, sRGB-encoded 0..1
    max: tuple = (1.0, 1.0, 1.0, 1.0)     # MAXC tag, sRGB-encoded 0..1
    flag: int = 0                         # PAA FLAG tag: bit 0 = alpha blended, bit 1 = alpha tested


@dataclass
class GpuLod:
    resolution: float
    vertices: np.ndarray          # (N, 8) float32: position, normal, uv
    indices: np.ndarray           # (M,) uint32
    sections: list                # dicts, see build_sections()


@dataclass
class GpuModel:
    path: str
    center: np.ndarray            # bounding centre (model-origin space)
    radius: float                 # bounding sphere radius around the centre
    bbox: np.ndarray              # (2, 3) in model-origin space
    lods: list = field(default_factory=list)
    missing: bool = False
    info: dict = field(default_factory=dict)


_COLOR_RE = re.compile(r"#\(\s*(?:argb|rgb|ai|a|i)\s*,[^)]*\)\s*color\(\s*([^)]*)\)", re.I)


def procedural_color(path: str):
    """Parse ``#(argb,8,8,3)color(r,g,b,a,co)`` -> (r, g, b, a) or None."""
    m = _COLOR_RE.match(path.strip())
    if not m:
        return None
    vals = []
    for part in m.group(1).split(","):
        try:
            vals.append(float(part))
        except ValueError:
            break
    if len(vals) < 3:
        return None
    while len(vals) < 4:
        vals.append(1.0)
    return tuple(vals[:4])


HIDDEN_SECTION_FLAGS = 0x400000 | 0x10000000      # hidden face, hidden proxy face
_FLAG_BLEND, _FLAG_TEST, _FLAG_CLAMP_U, _FLAG_CLAMP_V = 0x100, 0x200, 0x4000, 0x8000


def _texture_flag(path: str, fs) -> int:
    """PAA ``FLAG`` value of a texture (bit 0 blend, bit 1 test); procedural colours blend when a < 1."""
    col = procedural_color(path)
    if col is not None:
        return 1 if col[3] < 1.0 else 0
    if not path or path.startswith("#") or fs is None:
        return 0
    try:
        from ..core import paa
        low = path.lower()
        if low.endswith((".tga", ".png")) and not fs.exists(path):
            path = path[:-4] + ".paa"
        f = paa.read_paa(fs.read(path)).tags.get("FLAG")
        return struct.unpack_from("<I", f)[0] if f and len(f) >= 4 else 0
    except Exception:       # noqa: BLE001 - unknown texture: treat as opaque
        return 0


def build_sections(lod, fs=None, binarized: bool | None = None) -> list:
    """Per-section draw records for a LOD: which triangles, which textures, which shading path.

    * ``kind``: ``"simple"`` (one base colour texture) or ``"multi"`` (four colour layers by mask);
    * ``texture``: the section's texture, else stage 0 of its material, else "" (white);
    * ``alpha``: ``"opaque"``, ``"test"`` or ``"blend"``.  Binarized models carry the decision in
      their section flags; for MLOD it is derived from the shader and the texture's FLAG tag;
    * hidden sections (hidden faces, proxy placeholder triangles) are left out.

    Materials come from the ODOL-embedded records, or from the .rvmat (through ``fs``).
    """
    from ..core import material as _mat
    if binarized is None:
        binarized = bool(lod.material_info) or any(s.flags for s in lod.sections)
    embedded = {m["name"]: m for m in lod.material_info}
    cache: dict = {}

    def material_of(name: str):
        if not name:
            return None
        if name not in cache:
            if name in embedded:
                cache[name] = _mat.from_odol(embedded[name])
            else:
                cache[name] = _mat.load_rvmat(name, fs) if fs is not None else None
        return cache[name]

    secs = []
    for s in lod.sections:
        if s.count <= 0 or s.flags & HIDDEN_SECTION_FLAGS:
            continue
        mat = material_of(s.material)
        multi = mat is not None and mat.is_multi
        texture = s.texture or (mat.stage(0) if mat is not None else "")
        if binarized:
            alpha = "blend" if s.flags & _FLAG_BLEND else "test" if s.flags & _FLAG_TEST else "opaque"
        else:
            flag = _texture_flag(s.texture, fs)
            alpha = "blend" if flag & 1 else "test" if flag & 2 else "opaque"
        if mat is not None:
            if mat.forces_alpha_test or (alpha == "blend" and mat.alpha_test_flag):
                alpha = "test"
        if multi:
            alpha = "opaque"
        rec = {"start": int(s.start) * 3, "count": int(s.count) * 3, "texture": texture, "flags": int(s.flags),
               "kind": "simple", "alpha": alpha, "foliage": bool(mat and mat.is_foliage),
               "clamp": [bool(s.flags & _FLAG_CLAMP_U), bool(s.flags & _FLAG_CLAMP_V)],
               "no_zwrite": bool(mat and mat.flag("NoZWrite")), "additive": bool(mat and mat.flag("AddBlend")),
               "material": s.material, "shader": mat.shader_name if mat else ""}
        if mat is not None and mat.is_foliage and not multi:
            # tree shaders: stage 2 is a colour-multiplier + ambient-occlusion map on texgen 2
            g2 = mat.slot(2)
            rec["tree"] = {"stage2": mat.stage(2), "xf": g2.row(), "uvset": 1 if g2.second_set else 0,
                           "adv": mat.pixel_shader in _mat.TREE_ADV_SHADERS,
                           "trunk": mat.pixel_shader in _mat.TREE_TRUNK_SHADERS,
                           "colorization": list(mat.tree_colorization) if mat.tree_colorization else None}
        if multi:
            gens = [mat.slot(k) for k in range(5)]       # layer k -> texgen k, mask/macro -> texgen 4
            rec.update(kind="multi", co=[mat.stage(i) for i in range(4)], mask=mat.stage(4), mc=mat.stage(9),
                       xf=[g.row() for g in gens], uvset=[1 if g.second_set else 0 for g in gens],
                       mask_uv2=bool(gens[4].second_set))
        secs.append(rec)
    if not secs and lod.indices.size and not any(s.flags & HIDDEN_SECTION_FLAGS for s in lod.sections):
        secs = [{"start": 0, "count": int(lod.indices.size), "texture": "", "flags": 0, "kind": "simple",
                 "alpha": "opaque", "foliage": False, "clamp": [False, False], "no_zwrite": False,
                 "additive": False, "material": "", "shader": ""}]
    return secs


def _ground_info(model, arrays: dict) -> dict:
    """How the model relates to the ground: class, geometry LOD, placement, land flags.

    ``class`` is the geometry LOD's class property (also in the ODOL header); a class ``road``
    model without geometry faces is a merged road.  (internal spec: terrain-conformance)
    """
    from ..core import p3d
    info = model.info or {}
    out = {"class": str(info.get("class", "") or ""), "geometry_faces": 0, "placement": "",
           "or_hints": int(info.get("or_hints", 0) or 0), "and_hints": int(info.get("and_hints", 0) or 0),
           "animated": bool(info.get("animated", False))}
    try:
        geo = model.find_lod("geometry")
    except p3d.P3dError:
        geo = None
    props = {}
    if geo is not None:
        out["geometry_faces"] = int(geo.triangle_count)
        props = geo.properties
    if not out["class"]:
        # MLOD has no header copy: take the geometry LOD's property, else the first visual LOD's
        cls = props.get("class", "")
        if not cls:
            vis = model.visual_lods()
            try:
                cls = model.lods[vis[0]].properties.get("class", "") if vis else ""
            except p3d.P3dError:
                cls = ""
        out["class"] = str(cls)
    out["class"] = out["class"].lower()
    out["placement"] = str(props.get("placement", "")).lower()
    try:
        lc = model.find_lod("land_contact")
    except p3d.P3dError:
        lc = None
    if lc is not None and 0 < lc.vertex_count <= 16:
        arrays["land_contact"] = np.asarray(lc.positions, dtype=np.float32)
    return out


def _build_model(data: bytes, name: str, fs=None) -> tuple[dict, dict]:
    from ..core import p3d
    model = p3d.read_p3d(data, name=name)
    arrays = {}
    lods_meta = []
    vis = model.visual_lods()
    hi = None
    for n, i in enumerate(vis):
        try:
            lod = model.lods[i]
        except p3d.P3dError:
            continue
        if lod.triangle_count == 0:
            continue
        uv2 = lod.uvs2 if lod.uvs2 is not None else lod.uvs
        v = np.concatenate([lod.positions, lod.normals, lod.uvs, uv2], axis=1).astype(np.float32)
        secs = build_sections(lod, fs, binarized=model.format == "ODOL")
        arrays[f"v{n}"] = v
        arrays[f"i{n}"] = lod.indices.reshape(-1).astype(np.uint32)
        lods_meta.append({"key": n, "resolution": float(lod.resolution), "sections": secs})
        if hi is None:
            hi = lod
    if hi is not None:
        lo, hi_ = hi.bbox
    else:
        lo, hi_ = model.bbox()
    lo = np.asarray(lo, dtype=np.float32)
    hi_ = np.asarray(hi_, dtype=np.float32)
    if model.format == "ODOL":
        center = np.asarray(model.bounding_center, dtype=np.float32)
    else:
        center = (lo + hi_) * 0.5
    radius = float(np.linalg.norm(np.maximum(np.abs(lo - center), np.abs(hi_ - center))))
    meta = {"path": name, "format": model.format, "version": model.version, "lods": lods_meta,
            "radius": radius, "all_resolutions": [float(r) for r in model.resolutions]}
    meta.update(_ground_info(model, arrays))
    arrays["center"] = center
    arrays["bbox"] = np.stack([lo, hi_])
    return meta, arrays


def _build_texture(data: bytes) -> tuple[dict, dict]:
    from ..core import paa
    p = paa.read_paa(data)
    fmt = {paa.PAA_DXT1: "bc1", paa.PAA_DXT2: "bc2", paa.PAA_DXT3: "bc2",
           paa.PAA_DXT4: "bc3", paa.PAA_DXT5: "bc3"}.get(p.format, "rgba8")
    arrays = {}
    mips = []
    for n, m in enumerate(p.mipmaps):
        if fmt != "rgba8" and (m.width < 4 or m.height < 4):
            break
        raw = m.data if fmt != "rgba8" else m.rgba().tobytes()
        arrays[f"m{n}"] = np.frombuffer(raw, dtype=np.uint8)
        mips.append([m.width, m.height])
    def colour(tag, default):
        v = p.tags.get(tag)
        return [v[2] / 255, v[1] / 255, v[0] / 255, v[3] / 255] if v and len(v) >= 4 else default

    f = p.tags.get("FLAG")
    flag = struct.unpack_from("<I", f)[0] if f and len(f) >= 4 else 0
    return {"format": fmt, "mips": mips, "alpha": bool(flag), "flag": int(flag),
            "avg": colour("AVGC", [0.5, 0.5, 0.5, 1.0]), "max": colour("MAXC", [1.0, 1.0, 1.0, 1.0])}, arrays


def _run_workers(jobs, spec, workers: int, progress=None):
    """Build cache entries in ``workers`` subprocesses.  Returns [(path, error or None)]."""
    import subprocess
    import sys
    # big files first, dealt round-robin, so the workers finish at about the same time
    chunks = [jobs[i::workers] for i in range(workers)]
    procs = []
    for chunk in chunks:
        if not chunk:
            continue
        p = subprocess.Popen([sys.executable, "-m", "pyarma.render.cache_worker"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p.stdin.write(json.dumps({"spec": spec, "jobs": [list(j[:3]) for j in chunk]}).encode("utf-8"))
        p.stdin.close()
        procs.append((p, chunk))
    results = []
    done = 0
    for p, chunk in procs:
        raw = p.stdout.read()
        p.wait()
        try:
            res = [tuple(r) for r in json.loads(raw)]
        except ValueError:
            res = [(j[1], "cache worker failed") for j in chunk]
        results += res
        done += len(chunk)
        if progress:
            progress(done, len(jobs))
    return results


class ModelStore:
    """Loads GPU-ready models and textures through the cache."""

    def __init__(self, fs, *, use_cache: bool = True, workers: int | None = None):
        self.fs = fs
        self.use_cache = use_cache
        self.workers = workers if workers is not None else min(8, os.cpu_count() or 1)
        self.models: dict[str, GpuModel] = {}
        self.textures: dict[str, TextureData | None] = {}
        self.errors: dict[str, str] = {}
        self.stats = {"model_hits": 0, "model_misses": 0, "texture_hits": 0, "texture_misses": 0}
        self._dir = cache_dir()
        self._files: dict = {}
        self._infos: dict = {}
        #: textures larger than this are not read past (set by the renderer; None = read everything)
        self.max_texture_size: int | None = None

    # ---- paths ----------------------------------------------------------------
    def _cache_file(self, kind: str, path: str):
        memo = (kind, path.lower())
        hit = self._files.get(memo, 0)
        if hit != 0:
            return hit
        stamp = self.fs.stamp(path)
        hit = None if stamp is None else self._dir / f"{kind}_{_key(kind, stamp)}.pack"
        if hit is not None:
            self._files[memo] = hit         # misses are not remembered: the file may appear later
        return hit

    def prewarm(self, model_paths=(), texture_paths=(), progress=None) -> dict:
        """Build missing cache entries, in parallel processes when there are many."""
        jobs = []
        spec = self.fs.spec()
        seen = set()
        for kind, paths in (("model", model_paths), ("texture", texture_paths)):
            for p in paths:
                k = (kind, p.lower())
                if k in seen or not p or (kind == "texture" and procedural_color(p)):
                    continue
                seen.add(k)
                if kind == "texture":
                    p = self.texture_path(p)
                f = self._cache_file(kind, p)
                if f is None:
                    self.errors[p] = "not found"
                elif not f.exists():
                    jobs.append((kind, p, str(f), spec))
        built = 0
        if jobs:
            if len(jobs) >= 6 and self.workers > 1:
                for p, err in _run_workers(jobs, spec, min(self.workers, len(jobs)), progress):
                    if err:
                        self.errors[p] = err
                    built += err is None
            else:
                for done, job in enumerate(jobs):
                    p, err = _worker_build_local(job, self.fs)
                    if err:
                        self.errors[p] = err
                    built += err is None
                    if progress:
                        progress(done + 1, len(jobs))
        return {"jobs": len(jobs), "built": built}

    # ---- models ---------------------------------------------------------------
    def model(self, path: str) -> GpuModel:
        key = path.lower()
        m = self.models.get(key)
        if m is not None:
            return m
        m = self._load_model(path)
        self.models[key] = m
        return m

    def _load_model(self, path: str) -> GpuModel:
        f = self._cache_file("model", path) if self.use_cache else None
        try:
            if f is not None and f.exists():
                meta, arrays = read_pack(f)
                self.stats["model_hits"] += 1
            else:
                data = self.fs.read(path)
                meta, arrays = _build_model(data, path, self.fs)
                self.stats["model_misses"] += 1
                if f is not None:
                    write_pack(f, meta, arrays)
        except Exception as e:  # noqa: BLE001 - a broken model must not kill a render
            self.errors[path] = f"{type(e).__name__}: {e}"
            return GpuModel(path, np.zeros(3, np.float32), 1.0, np.array([[-1, 0, -1], [1, 2, 1]], np.float32),
                            missing=True)
        lods = [GpuLod(l["resolution"], arrays[f"v{l['key']}"], arrays[f"i{l['key']}"], l["sections"])
                for l in meta["lods"]]
        if "land_contact" in arrays:
            meta = dict(meta, land_contact=arrays["land_contact"])
        return GpuModel(path, arrays["center"], float(meta["radius"]), arrays["bbox"], lods,
                        missing=not lods, info=meta)

    def model_info(self, path: str) -> dict:
        """The model's metadata (class, placement, ...) without loading its geometry."""
        key = path.lower()
        m = self.models.get(key)
        if m is not None:
            return m.info
        info = self._infos.get(key)
        if info is None:
            f = self._cache_file("model", path) if self.use_cache else None
            if f is not None and f.exists():
                try:
                    info, _ = read_pack(f, lambda meta: set())
                except (OSError, ValueError):
                    info = None
            if info is None:
                info = self.model(path).info
            self._infos[key] = info
        return info

    # ---- textures -------------------------------------------------------------
    def texture_path(self, path: str) -> str:
        """Unbinarized models name source images (.tga/.png); the game ships the .paa next to them."""
        low = path.lower()
        if low.endswith((".tga", ".png")) and not self.fs.exists(path):
            alt = path[:-4] + ".paa"
            if self.fs.exists(alt):
                return alt
        return path

    def texture(self, path: str) -> TextureData | None:
        key = path.lower()
        if key in self.textures:
            return self.textures[key]
        t = self._load_texture(path)
        self.textures[key] = t
        return t

    def _wanted_mips(self, meta: dict) -> set:
        limit = self.max_texture_size
        mips = meta["mips"]
        if not limit:
            return {f"m{n}" for n in range(len(mips))}
        first = 0
        while first < len(mips) - 1 and max(mips[first]) > limit:
            first += 1
        return {f"m{n}" for n in range(first, len(mips))}

    def _load_texture(self, path: str) -> TextureData | None:
        col = procedural_color(path)
        if col is not None:
            px = (np.clip(np.array(col), 0, 1) * 255 + 0.5).astype(np.uint8)
            c4 = tuple(float(x) for x in np.clip(np.array(col), 0, 1))
            return TextureData("rgba8", 1, 1, [(1, 1, px.tobytes())], alpha=col[3] < 1.0, avg=c4, max=c4,
                               flag=1 if col[3] < 1.0 else 0)
        if not path or path.startswith("#"):
            return None
        path = self.texture_path(path)
        f = self._cache_file("texture", path) if self.use_cache else None
        try:
            if f is not None and f.exists():
                meta, arrays = read_pack(f, self._wanted_mips)
                self.stats["texture_hits"] += 1
            else:
                data = self.fs.read(path)
                meta, arrays = _build_texture(data)
                self.stats["texture_misses"] += 1
                if f is not None:
                    write_pack(f, meta, arrays)
        except Exception as e:  # noqa: BLE001
            self.errors[path] = f"{type(e).__name__}: {e}"
            return None
        mips = [(w, h, arrays[f"m{n}"]) for n, (w, h) in enumerate(meta["mips"]) if f"m{n}" in arrays]
        if not mips:
            return None
        return TextureData(meta["format"], mips[0][0], mips[0][1], mips, meta["alpha"],
                           tuple(meta.get("avg", (0.5, 0.5, 0.5, 1.0))), tuple(meta.get("max", (1.0, 1.0, 1.0, 1.0))),
                           int(meta.get("flag", 0)))


def _worker_build_local(job, fs):
    kind, game_path, out_file, _ = job
    try:
        data = fs.read(game_path)
        meta, arrays = _build_model(data, game_path, fs) if kind == "model" else _build_texture(data)
        write_pack(out_file, meta, arrays)
        return game_path, None
    except Exception as e:      # noqa: BLE001
        return game_path, f"{type(e).__name__}: {e}"
