"""Terrain Builder project sources: heightfield .asc, objects.txt, .tml, layers.cfg.

:func:`load_project` assembles them into the same :class:`~pyarma.core.world.World`
shape that :mod:`pyarma.core.wrp` produces.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as _config
from .world import World, make_objects

__all__ = [
    "AscGrid", "read_asc", "TbObjects", "read_objects", "Template",
    "read_tml", "read_template_libs", "read_layers_cfg", "load_project",
    "euler_to_matrix",
]


# --------------------------------------------------------------------------
# ESRI ASCII grid
# --------------------------------------------------------------------------

@dataclass
class AscGrid:
    ncols: int
    nrows: int
    xll: float
    yll: float
    cellsize: float
    nodata: float | None
    #: heights[row, col] with row 0 = SOUTH edge (the file stores north first)
    heights: np.ndarray


def read_asc(path) -> AscGrid:
    path = Path(path)
    hdr: dict[str, float] = {}
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            parts = line.split()
            if len(parts) == 2 and parts[0][:1].isalpha():
                hdr[parts[0].decode("ascii").lower()] = float(parts[1])
            else:
                f.seek(pos)
                break
        body = f.read()
    try:
        ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    except KeyError as e:
        raise ValueError(f"{path}: missing ASC header field {e}") from None
    data = np.array(body.split(), dtype=np.float32)
    if data.size != ncols * nrows:
        raise ValueError(f"{path}: expected {ncols * nrows} samples, found {data.size}")
    heights = np.ascontiguousarray(data.reshape(nrows, ncols)[::-1])
    cell = hdr.get("cellsize", 1.0)
    xll = hdr.get("xllcorner", hdr.get("xllcenter", 0.0))
    yll = hdr.get("yllcorner", hdr.get("yllcenter", 0.0))
    return AscGrid(ncols, nrows, xll, yll, cell, hdr.get("nodata_value"), heights)


# --------------------------------------------------------------------------
# objects.txt
# --------------------------------------------------------------------------

@dataclass
class TbObjects:
    """Columns of a Terrain Builder object export.

    ``name_index`` indexes ``names`` (distinct template names, first-seen order).
    Angles are degrees; ``x``/``y`` are easting/northing as written in the file
    (i.e. still including the map-frame easting offset); ``z`` is the height
    relative to the terrain surface.
    """
    names: list[str]
    name_index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    scale: np.ndarray
    z: np.ndarray

    def __len__(self) -> int:
        return self.name_index.size


def read_objects(path) -> TbObjects:
    """Parse ``"name";x;y;yaw;pitch;roll;scale;z;`` lines."""
    raw = Path(path).read_bytes()
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    n = len(lines)
    names: list[str] = []
    lookup: dict[bytes, int] = {}
    name_index = np.empty(n, dtype=np.int32)
    nums: list[bytes] = []
    for i, ln in enumerate(lines):
        name, _, rest = ln.partition(b";")
        idx = lookup.get(name)
        if idx is None:
            idx = lookup[name] = len(names)
            names.append(name.strip().strip(b'"').decode("utf-8", "replace"))
        name_index[i] = idx
        nums.append(rest)
    vals = np.array(b"".join(nums).replace(b";", b" ").split(), dtype=np.float64)
    if n and vals.size % n:
        raise ValueError(f"{path}: ragged object rows")
    vals = vals.reshape(n, -1) if n else vals.reshape(0, 8)
    if vals.shape[1] < 7:
        raise ValueError(f"{path}: expected at least 7 numeric columns, found {vals.shape[1]}")
    return TbObjects(names, name_index, vals[:, 0].copy(), vals[:, 1].copy(), vals[:, 2].copy(),
                     vals[:, 3].copy(), vals[:, 4].copy(), vals[:, 5].copy(), vals[:, 6].copy())


# --------------------------------------------------------------------------
# template libraries
# --------------------------------------------------------------------------

@dataclass
class Template:
    name: str
    file: str
    library: str = ""
    bounding_min: tuple[float, float, float] | None = None
    bounding_max: tuple[float, float, float] | None = None
    bounding_center: tuple[float, float, float] | None = None
    extra: dict = field(default_factory=dict)


_TEMPLATE_RE = re.compile(r"<Template>(.*?)</Template>", re.S)
_FIELD_RE = re.compile(r"<(\w+)>([^<]*)</\1>")
_VEC_RE = re.compile(r'<(Bounding\w+)\s+X="([^"]*)"\s+Y="([^"]*)"\s+Z="([^"]*)"\s*/>')


def _unescape(s: str) -> str:
    return (s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
             .replace("&apos;", "'").replace("&amp;", "&"))


def read_tml(path) -> list[Template]:
    """Read one Terrain Builder template library (XML).

    Parsed with regular expressions on purpose: real-world .tml files are not
    always well-formed XML (unescaped characters in names).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r'<Library\s+name="([^"]*)"', text)
    lib = m.group(1) if m else Path(path).stem
    out = []
    for body in _TEMPLATE_RE.findall(text):
        fields = {k: _unescape(v.strip()) for k, v in _FIELD_RE.findall(body)}
        vecs = {k: (float(x), float(y), float(z)) for k, x, y, z in _VEC_RE.findall(body)}
        if "Name" not in fields:
            continue
        out.append(Template(fields["Name"], fields.get("File", ""), lib,
                            vecs.get("BoundingMin"), vecs.get("BoundingMax"),
                            vecs.get("BoundingCenter"), fields))
    return out


def read_template_libs(directory) -> dict[str, Template]:
    """All templates of all ``*.tml`` files in a directory, keyed by lower-case name."""
    out: dict[str, Template] = {}
    for p in sorted(Path(directory).glob("*.tml")):
        for t in read_tml(p):
            out.setdefault(t.name.lower(), t)
    return out


# --------------------------------------------------------------------------
# layers.cfg
# --------------------------------------------------------------------------

def read_layers_cfg(path) -> dict:
    """Return ``{"layers": {name: {"texture", "material", "colors"}}, "legend": picture}``."""
    cfg = _config.load(path)
    layers = {}
    for name, cls in (cfg.get("Layers") or {}).items():
        if isinstance(cls, dict):
            layers[name] = {"texture": cls.get("texture", ""), "material": cls.get("material", ""),
                            "colors": []}
    legend = cfg.get("Legend") or {}
    for name, cols in (legend.get("Colors") or {}).items():
        key = next((k for k in layers if k.lower() == name.lower()), None)
        if key is not None:
            layers[key]["colors"] = [tuple(int(v) for v in c) for c in cols]
    return {"layers": layers, "legend": legend.get("picture", "") if legend else ""}


# --------------------------------------------------------------------------
# assembling a World
# --------------------------------------------------------------------------

def euler_to_matrix(yaw, pitch, roll, scale=1.0) -> np.ndarray:
    """Terrain Builder yaw/pitch/roll (degrees) -> (N, 3, 3) rows [aside, up, dir].

    ``M = Rz(-roll) @ Rx(pitch) @ Ry(yaw)`` acting on column vectors: yaw turns
    clockwise seen from above (0 = model +z facing north) and is applied first,
    roll is then applied about the *world* z axis.  Yaw and roll were checked
    against the matrices of the binarized Capraia WRP; the pitch sign and its
    place in the product are unverified (no object in that data has pitch).
    """
    yaw = np.radians(np.atleast_1d(np.asarray(yaw, dtype=np.float64)))
    pitch = np.radians(np.atleast_1d(np.asarray(pitch, dtype=np.float64)))
    roll = np.radians(np.atleast_1d(np.asarray(roll, dtype=np.float64)))
    n = yaw.size
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    zero = np.zeros(n)
    one = np.ones(n)
    # column-vector rotation matrices acting on (x, y, z)
    ry = np.stack([np.stack([cy, zero, sy], -1), np.stack([zero, one, zero], -1),
                   np.stack([-sy, zero, cy], -1)], -2)
    rx = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, cp, -sp], -1),
                   np.stack([zero, sp, cp], -1)], -2)
    rz = np.stack([np.stack([cr, sr, zero], -1), np.stack([-sr, cr, zero], -1),
                   np.stack([zero, zero, one], -1)], -2)
    m = rz @ rx @ ry
    m = m * np.atleast_1d(np.asarray(scale, dtype=np.float64)).reshape(-1, 1, 1)
    # columns of m are the images of the model axes -> rows [aside, up, dir]
    return np.transpose(m, (0, 2, 1)).astype(np.float32)


def load_project(directory, *, objects: bool = True) -> World:
    """Build a :class:`World` from a Terrain Builder ``source`` directory.

    Accepts either the ``source`` directory itself or its parent.
    """
    d = Path(directory)
    if not (d / "heightfield.asc").exists() and (d / "source" / "heightfield.asc").exists():
        d = d / "source"
    asc_path = d / "heightfield.asc"
    if not asc_path.exists():
        cands = sorted(d.glob("*.asc"))
        if not cands:
            raise FileNotFoundError(f"no heightfield .asc in {d}")
        asc_path = cands[0]
    asc = read_asc(asc_path)
    world = World(cell_size=asc.cellsize, heights=asc.heights, transform_space="center",
                  source=str(d), meta={"xll": asc.xll, "yll": asc.yll})
    sat = d / "satellite.bmp"
    if sat.exists():
        world.meta["satellite"] = str(sat)
    if (d / "layers.cfg").exists():
        try:
            world.meta["layers"] = read_layers_cfg(d / "layers.cfg")
        except Exception as e:  # layers are optional decoration
            world.meta["layers_error"] = str(e)
    obj_path = d / "objects.txt"
    if objects and obj_path.exists():
        tb = read_objects(obj_path)
        templates: dict[str, Template] = {}
        for sub in (d / "TerrainBuilder" / "TemplateLibs", d / "TemplateLibs", d):
            if sub.is_dir():
                templates.update(read_template_libs(sub))
        models = []
        unresolved = []
        for name in tb.names:
            t = templates.get(name.lower())
            if t is None or not t.file:
                unresolved.append(name)
                models.append(name)
            else:
                models.append(t.file)
        objs = make_objects(len(tb))
        objs["model"] = tb.name_index
        objs["id"] = np.arange(len(tb), dtype=np.int32)
        x = tb.x - asc.xll
        z = tb.y - asc.yll
        objs["transform"][:, :3, :] = euler_to_matrix(tb.yaw, tb.pitch, tb.roll, tb.scale)
        objs["transform"][:, 3, 0] = x
        objs["transform"][:, 3, 2] = z
        # Terrain Builder positions are the x/z of the model's bounding centre, and the relative
        # height is the height of the model's ORIGIN above the ground under that origin (exact
        # against the original Capraia release and against exported WRPs, see docs/formats/tb.md).
        # Templates with AutoCenter 0 are placed by the origin itself.
        def centre(n):
            t = templates.get(n.lower())
            if t is None or t.bounding_center is None or t.extra.get("AutoCenter") == "0" or t.bounding_center[0] == -999:
                return (0.0, 0.0, 0.0)
            return t.bounding_center
        c = np.array([centre(n) for n in tb.names], dtype=np.float64).reshape(-1, 3)[tb.name_index]
        d = np.einsum("nj,njk->nk", c, objs["transform"][:, :3, :].astype(np.float64))
        objs["transform"][:, 3, 1] = world.height_at(x - d[:, 0], z - d[:, 2]) + tb.z + d[:, 1]
        world.models = models
        world.objects = objs
        world.meta["template_names"] = tb.names
        world.meta["unresolved_templates"] = unresolved
        world.meta["templates"] = templates
    return world
