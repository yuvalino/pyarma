"""Uniform grid index over 2D points for fast "objects in box" queries."""
from __future__ import annotations

import numpy as np

__all__ = ["GridIndex"]


class GridIndex:
    """Bucket points (x, z) into square cells; CSR layout, no Python objects.

    ``order`` holds point indices sorted by cell, ``starts[c]:starts[c+1]``
    is the slice of ``order`` belonging to cell ``c = cz * nx + cx``.
    """

    def __init__(self, x, z, cell: float = 100.0, bounds=None):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.z = np.ascontiguousarray(z, dtype=np.float64)
        if self.x.shape != self.z.shape or self.x.ndim != 1:
            raise ValueError("x and z must be 1D arrays of equal length")
        self.cell = float(cell)
        n = self.x.size
        if bounds is None:
            if n:
                bounds = (self.x.min(), self.z.min(), self.x.max(), self.z.max())
            else:
                bounds = (0.0, 0.0, 0.0, 0.0)
        self.x0, self.z0 = float(bounds[0]), float(bounds[1])
        self.nx = max(1, int(np.floor((bounds[2] - self.x0) / self.cell)) + 1)
        self.nz = max(1, int(np.floor((bounds[3] - self.z0) / self.cell)) + 1)
        cx = np.clip(((self.x - self.x0) / self.cell).astype(np.int64), 0, self.nx - 1)
        cz = np.clip(((self.z - self.z0) / self.cell).astype(np.int64), 0, self.nz - 1)
        cid = cz * self.nx + cx
        self.order = np.argsort(cid, kind="stable").astype(np.int64)
        counts = np.bincount(cid, minlength=self.nx * self.nz)
        self.starts = np.zeros(self.nx * self.nz + 1, dtype=np.int64)
        np.cumsum(counts, out=self.starts[1:])

    @classmethod
    def from_arrays(cls, x, z, cell: float, bounds, order, starts) -> "GridIndex":
        """Rebuild an index from arrays saved earlier (``x``/``z`` may be memory maps)."""
        g = cls.__new__(cls)
        g.x, g.z = x, z
        g.cell = float(cell)
        g.x0, g.z0 = float(bounds[0]), float(bounds[1])
        g.nx = max(1, int(np.floor((bounds[2] - g.x0) / g.cell)) + 1)
        g.nz = max(1, int(np.floor((bounds[3] - g.z0) / g.cell)) + 1)
        g.order, g.starts = order, starts
        if g.starts.size != g.nx * g.nz + 1:
            raise ValueError("stored grid index does not match its bounds")
        return g

    def __len__(self) -> int:
        return self.x.size

    def query_box(self, xmin: float, zmin: float, xmax: float, zmax: float) -> np.ndarray:
        """Indices of points with xmin <= x <= xmax and zmin <= z <= zmax (sorted)."""
        if self.x.size == 0 or xmax < xmin or zmax < zmin:
            return np.zeros(0, dtype=np.int64)
        cx0 = int(np.floor((xmin - self.x0) / self.cell))
        cx1 = int(np.floor((xmax - self.x0) / self.cell))
        cz0 = int(np.floor((zmin - self.z0) / self.cell))
        cz1 = int(np.floor((zmax - self.z0) / self.cell))
        # out-of-range points were clamped into border cells, so clamp the query too
        cx0 = min(max(cx0, 0), self.nx - 1)
        cx1 = min(max(cx1, 0), self.nx - 1)
        cz0 = min(max(cz0, 0), self.nz - 1)
        cz1 = min(max(cz1, 0), self.nz - 1)
        parts = []
        for cz in range(cz0, cz1 + 1):
            a = self.starts[cz * self.nx + cx0]
            b = self.starts[cz * self.nx + cx1 + 1]
            if b > a:
                parts.append(self.order[a:b])
        if not parts:
            return np.zeros(0, dtype=np.int64)
        idx = np.sort(np.concatenate(parts))
        px = np.asarray(self.x[idx])
        pz = np.asarray(self.z[idx])
        keep = (px >= xmin) & (px <= xmax) & (pz >= zmin) & (pz <= zmax)
        return idx[keep]

    def query_radius(self, x: float, z: float, r: float) -> np.ndarray:
        idx = self.query_box(x - r, z - r, x + r, z + r)
        d2 = (self.x[idx] - x) ** 2 + (self.z[idx] - z) ** 2
        return idx[d2 <= r * r]
