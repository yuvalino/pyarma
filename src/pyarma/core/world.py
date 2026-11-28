"""The common in-memory shape of a terrain, whatever file it came from."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["World", "OBJECT_DTYPE", "make_objects"]

#: Structured dtype of ``World.objects``.
#:
#: ``transform`` is the engine's 4x3 matrix stored as rows
#: ``[aside, up, dir, position]`` (world = aside*x + up*y + dir*z + position).
#: World axes: x = east, y = up, z = north.
OBJECT_DTYPE = np.dtype([
    ("model", "<i4"),
    ("id", "<i4"),
    ("transform", "<f4", (4, 3)),
])


def make_objects(n: int) -> np.ndarray:
    a = np.zeros(n, dtype=OBJECT_DTYPE)
    a["transform"][:, 0, 0] = 1
    a["transform"][:, 1, 1] = 1
    a["transform"][:, 2, 2] = 1
    return a


@dataclass
class World:
    """Heightfield + object placements.

    heights[row, col]: row 0 is the southern edge (z = 0), col 0 the western
    edge (x = 0); sample ``[r, c]`` sits at ``(c * cell_size, r * cell_size)``.

    ``transform_space`` says what the object matrices transform:

    * ``"center"`` - model space relative to the model's bounding centre
      (what binarized WRPs store);
    * ``"origin"`` - the model's own origin (Terrain Builder exports).
    """

    cell_size: float
    heights: np.ndarray
    models: list[str] = field(default_factory=list)
    objects: np.ndarray = field(default_factory=lambda: make_objects(0))
    transform_space: str = "center"
    materials: list[str] = field(default_factory=list)
    material_index: np.ndarray | None = None
    source: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def grid_size(self) -> tuple[int, int]:
        """(columns, rows)."""
        return self.heights.shape[1], self.heights.shape[0]

    @property
    def size(self) -> tuple[float, float]:
        """World extent in metres (x, z)."""
        return (self.heights.shape[1] * self.cell_size,
                self.heights.shape[0] * self.cell_size)

    @property
    def positions(self) -> np.ndarray:
        """(N, 3) object positions (x, y, z)."""
        return self.objects["transform"][:, 3, :]

    def height_at(self, x, z) -> np.ndarray:
        """Bilinear terrain height at world coordinates (vectorised)."""
        h = self.heights
        ny, nx = h.shape
        fx = np.clip(np.asarray(x, dtype=np.float64) / self.cell_size, 0, nx - 1)
        fz = np.clip(np.asarray(z, dtype=np.float64) / self.cell_size, 0, ny - 1)
        x0 = np.minimum(np.floor(fx).astype(np.int64), nx - 2) if nx > 1 else np.zeros_like(fx, dtype=np.int64)
        z0 = np.minimum(np.floor(fz).astype(np.int64), ny - 2) if ny > 1 else np.zeros_like(fz, dtype=np.int64)
        x1 = np.minimum(x0 + 1, nx - 1)
        z1 = np.minimum(z0 + 1, ny - 1)
        tx = fx - x0
        tz = fz - z0
        h00 = h[z0, x0]
        h10 = h[z0, x1]
        h01 = h[z1, x0]
        h11 = h[z1, x1]
        return (h00 * (1 - tx) * (1 - tz) + h10 * tx * (1 - tz)
                + h01 * (1 - tx) * tz + h11 * tx * tz)

    def model_name(self, index: int) -> str:
        return self.models[index]
