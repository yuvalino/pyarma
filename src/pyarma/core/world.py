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

    def _cell(self, x, z, step: int = 1):
        """Corner heights and in-cell fractions for world coordinates, on a grid of ``step`` samples.

        Outside the grid the nearest edge sample is used.  With ``step`` > 1 the grid is the
        decimated one a renderer draws for distant terrain (samples at multiples of ``step``).
        """
        h = self.heights
        ny, nx = h.shape
        size = self.cell_size * step
        fx = np.asarray(x, dtype=np.float64) / size
        fz = np.asarray(z, dtype=np.float64) / size
        max_i = max((nx - 1) // step, 1) if step > 1 else max(nx - 1, 1)
        max_j = max((ny - 1) // step, 1) if step > 1 else max(ny - 1, 1)
        if step > 1:
            # a decimated grid covers the whole world: its last cell ends at the edge sample
            max_i, max_j = -(-(nx - 1) // step), -(-(ny - 1) // step)
        fx = np.clip(fx, 0.0, max_i)
        fz = np.clip(fz, 0.0, max_j)
        i0 = np.minimum(np.floor(fx).astype(np.int64), max(max_i - 1, 0))
        j0 = np.minimum(np.floor(fz).astype(np.int64), max(max_j - 1, 0))
        tx, tz = fx - i0, fz - j0
        c0, c1 = np.minimum(i0 * step, nx - 1), np.minimum((i0 + 1) * step, nx - 1)
        r0, r1 = np.minimum(j0 * step, ny - 1), np.minimum((j0 + 1) * step, ny - 1)
        return h[r0, c0], h[r0, c1], h[r1, c0], h[r1, c1], tx, tz, size

    def height_at(self, x, z, step: int = 1) -> np.ndarray:
        """Terrain surface height at world coordinates (vectorised).

        The surface is the engine's: every cell is two triangles split along the diagonal from
        (i+1, j) to (i, j+1), and the height is the plane of the triangle under the point - not a
        bilinear blend.
        """
        y00, y10, y01, y11, tx, tz, _ = self._cell(x, z, step)
        lower = y00 + (y10 - y00) * tx + (y01 - y00) * tz
        upper = y01 + y10 - y11 + (y11 - y01) * tx + (y11 - y10) * tz
        return np.where(tx + tz <= 1.0, lower, upper)

    def slope_at(self, x, z, step: int = 1):
        """Surface slope ``(dy/dx, dy/dz)`` of the terrain triangle under each point."""
        y00, y10, y01, y11, tx, tz, size = self._cell(x, z, step)
        first = tx + tz <= 1.0
        return (np.where(first, y10 - y00, y11 - y01) / size, np.where(first, y01 - y00, y11 - y10) / size)

    def height_bilinear(self, x, z) -> np.ndarray:
        """Bilinear blend of the four corner samples (not the engine surface; kept for comparison)."""
        y00, y10, y01, y11, tx, tz, _ = self._cell(x, z, 1)
        return y00 * (1 - tx) * (1 - tz) + y10 * tx * (1 - tz) + y01 * (1 - tx) * tz + y11 * tx * tz

    def model_name(self, index: int) -> str:
        return self.models[index]
