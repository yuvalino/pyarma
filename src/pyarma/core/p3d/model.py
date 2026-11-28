"""Format-independent model containers shared by the MLOD and ODOL readers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["Model", "Lod", "Section", "Proxy", "P3dError", "lod_kind", "LOD_NAMES"]


class P3dError(ValueError):
    pass


#: Special (non-visual) LOD resolution values.
LOD_NAMES = {
    1.0e3: "view_gunner", 1.1e3: "view_pilot", 1.2e3: "view_cargo",
    1.0e4: "shadow_volume", 1.001e4: "shadow_volume_2", 1.1e4: "stencil_shadow", 1.101e4: "stencil_shadow_2",
    1.0e13: "geometry", 2.0e13: "geometry_simple", 4.0e13: "geometry_physx",
    1.0e15: "memory", 2.0e15: "land_contact", 3.0e15: "roadway", 4.0e15: "paths",
    5.0e15: "hitpoints", 6.0e15: "view_geometry", 7.0e15: "fire_geometry",
    8.0e15: "view_cargo_geometry", 9.0e15: "view_cargo_fire_geometry", 1.0e16: "view_commander",
    1.1e16: "view_commander_geometry", 1.2e16: "view_commander_fire_geometry",
    1.3e16: "view_pilot_geometry", 1.4e16: "view_pilot_fire_geometry",
    1.5e16: "view_gunner_geometry", 1.6e16: "view_gunner_fire_geometry", 1.7e16: "sub_parts",
    1.8e16: "shadow_volume_view_cargo", 1.9e16: "shadow_volume_view_pilot",
    2.0e16: "shadow_volume_view_gunner", 2.1e16: "wreck",
}


def lod_kind(resolution: float) -> str:
    """``"visual"``, ``"shadow"`` or the name of a special LOD."""
    r = float(resolution)
    if r < 900.0:
        return "visual"
    for value, name in LOD_NAMES.items():
        if abs(r - value) <= value * 1e-4:
            return name
    if 1.0e4 <= r < 2.0e4:
        return "shadow"
    if 2.0e4 <= r < 1.0e12:
        return "edit"
    return "unknown"


@dataclass
class Section:
    """A run of triangles sharing one texture/material."""
    texture: str
    material: str
    start: int          # first triangle
    count: int          # number of triangles
    flags: int = 0


@dataclass
class Proxy:
    name: str
    transform: np.ndarray     # (4, 3) rows [aside, up, dir, position]
    index: int = 0
    selection: int = -1       # ODOL: index of the proxy's named selection
    bone: int = -1            # ODOL: bone the proxy is attached to (-1 = none)
    section: int = -1         # ODOL: section holding its placeholder triangle


@dataclass
class Lod:
    resolution: float
    positions: np.ndarray                       # (N, 3) float32, model-origin space
    normals: np.ndarray                         # (N, 3) float32
    uvs: np.ndarray                             # (N, 2) float32, v down
    indices: np.ndarray                         # (M, 3) uint32 triangles
    sections: list[Section] = field(default_factory=list)
    properties: dict = field(default_factory=dict)
    selections: dict = field(default_factory=dict)   # name -> vertex index array
    proxies: list[Proxy] = field(default_factory=list)
    textures: list[str] = field(default_factory=list)
    materials: list[str] = field(default_factory=list)
    #: ODOL only: embedded material records ({"name", "type", "stages": [texture, ...], ...})
    material_info: list[dict] = field(default_factory=list)
    uvs2: np.ndarray | None = None               # second UV set (multi-material masks), if present
    vertex_to_point: np.ndarray | None = None    # ODOL: vertex -> editor point index, when stored
    face_count: int = 0                          # polygons in the file (quads count once)
    point_count: int = 0                         # points in the file before vertex splitting

    def diffuse_texture(self, section: "Section") -> str:
        """Base colour texture of a section: its own texture, else stage 0 of its material, else ""."""
        if section.texture:
            return section.texture
        for m in self.material_info:
            if m["name"] == section.material:
                return m["stages"][0] if m["stages"] else ""
        return ""

    @property
    def kind(self) -> str:
        return lod_kind(self.resolution)

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        if self.positions.shape[0] == 0:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        return self.positions.min(0), self.positions.max(0)


class _LazyLods:
    """Sequence of LODs parsed on first access."""

    def __init__(self, n: int, loader: Callable[[int], Lod]):
        self._n = n
        self._loader = loader
        self._cache: dict[int, Lod] = {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        lod = self._cache.get(i)
        if lod is None:
            lod = self._cache[i] = self._loader(i)
        return lod

    def __iter__(self):
        return (self[i] for i in range(self._n))


@dataclass
class Model:
    """A P3D model.

    Vertex positions of every LOD are in *model-origin* space (the space of
    the editable MLOD).  For ODOL files the stored, centre-relative points
    have ``bounding_center`` added back; subtract it to get the space that
    binarized WRP object matrices expect.
    """
    format: str                 # "MLOD" or "ODOL"
    version: int
    resolutions: list[float]
    lods: object                # sequence of Lod (lazy for ODOL)
    bounding_center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bbox_min: np.ndarray | None = None      # as stored in the ODOL header (centre-relative)
    bbox_max: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    source: str = ""

    @classmethod
    def open(cls, path, fs=None) -> "Model":
        """Open a model by OS path, or by game path through a FileSystem."""
        from ..vfs import open_model
        return open_model(path, fs)

    def lod_indices(self, kind: str = "visual") -> list[int]:
        return [i for i, r in enumerate(self.resolutions) if lod_kind(r) == kind]

    def visual_lods(self) -> list[int]:
        """Indices of visual LODs sorted from most to least detailed."""
        return sorted(self.lod_indices("visual"), key=lambda i: self.resolutions[i])

    def find_lod(self, kind: str) -> Lod | None:
        idx = self.lod_indices(kind)
        return self.lods[idx[0]] if idx else None

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """Bounding box in model-origin space (header box for ODOL, else from visual LOD 0)."""
        if self.bbox_min is not None:
            return self.bbox_min + self.bounding_center, self.bbox_max + self.bounding_center
        vis = self.visual_lods()
        if not vis:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        return self.lods[vis[0]].bbox
