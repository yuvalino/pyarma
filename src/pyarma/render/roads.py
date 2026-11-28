"""Merged roads: weld road pieces, split them along the terrain grid and drape them on the ground.

Road pieces are stored flat in world files.  They are not drawn as objects: the vertices of
neighbouring pieces are welded, every polygon is split along the cell edges and the cell
diagonal of the terrain grid *that is being drawn* (so each fragment lies inside one terrain
triangle), and every vertex is dropped onto the terrain surface plus one centimetre.  Only the
x/z footprint, UVs and normals of the model survive.  (internal spec: terrain-conformance)

Everything here is numpy/python and independent of the GPU.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["weld_points", "split_polygons", "drape_roads", "ROAD_LIFT", "WELD_DISTANCE", "is_merged_road"]

ROAD_LIFT = 0.01            # metres above the terrain surface
WELD_DISTANCE = math.sqrt(0.1)   # ~0.32 m: vertices of different pieces closer than this are snapped
_EPS = 1e-6

# attribute columns of a polygon vertex: x, z, then whatever is interpolated along (y, normal, uv ...)
_X, _Z = 0, 1


def is_merged_road(info: dict) -> bool:
    """Class ``road`` and no (non-empty) geometry LOD: merged into the terrain instead of drawn rigid."""
    return str(info.get("class", "")).lower() == "road" and not info.get("geometry_faces", 0)


def weld_points(points: np.ndarray, piece: np.ndarray, distance: float = WELD_DISTANCE) -> np.ndarray:
    """Snap each point to the first earlier point of *another piece* within ``distance`` (3-D).

    ``points`` is (N, 3) in merge order, ``piece`` the piece number of every point.  Returns the
    snapped positions.
    """
    out = np.array(points, dtype=np.float64, copy=True)
    cell = distance
    grid: dict = {}
    d2max = distance * distance
    keys = np.floor(out / cell).astype(np.int64)
    for i in range(out.shape[0]):
        kx, ky, kz = (int(v) for v in keys[i])
        p = out[i]
        best = None
        best_d = d2max
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((kx + dx, ky + dy, kz + dz), ()):
                        if piece[j] == piece[i]:
                            continue
                        q = out[j]
                        d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
                        if d < best_d:
                            best, best_d = j, d
        if best is not None:
            out[i] = out[best]
        grid.setdefault((kx, ky, kz), []).append(i)
    return out


def _clip(poly: np.ndarray, f: np.ndarray, t: float):
    """Split a convex polygon by the line f = t.  Returns (part with f <= t, part with f >= t)."""
    below, above = [], []
    n = poly.shape[0]
    for a in range(n):
        b = (a + 1) % n
        fa, fb = f[a] - t, f[b] - t
        pa = poly[a]
        if fa <= _EPS:
            below.append(pa)
        if fa >= -_EPS:
            above.append(pa)
        if (fa < -_EPS and fb > _EPS) or (fa > _EPS and fb < -_EPS):
            k = fa / (fa - fb)
            m = pa + (poly[b] - pa) * k
            below.append(m)
            above.append(m)
    lo = np.array(below) if len(below) >= 3 else None
    hi = np.array(above) if len(above) >= 3 else None
    return lo, hi


def _split_family(polys: list, coef, size: float) -> list:
    """Split polygons by the parallel lines ``coef[0]*x + coef[1]*z = k*size`` for all integers k."""
    out = []
    cx, cz = coef
    for poly in polys:
        f = poly[:, _X] * cx + poly[:, _Z] * cz
        lo = math.floor(float(f.min()) / size + 1e-7)
        hi = math.ceil(float(f.max()) / size - 1e-7)
        if hi - lo <= 1:
            out.append(poly)
            continue
        rest, frest = poly, f
        for k in range(lo + 1, hi):
            part, rest = _clip(rest, frest, k * size)
            if part is not None:
                out.append(part)
            if rest is None:
                break
            frest = rest[:, _X] * cx + rest[:, _Z] * cz
        if rest is not None:
            out.append(rest)
    return out


def split_polygons(polys: list, size: float) -> list:
    """Split convex polygons so each lies inside one terrain triangle of a grid with ``size`` cells.

    Cuts along x = i*size, z = j*size and the cell diagonals x + z = k*size (the diagonal from
    (i+1, j) to (i, j+1)).  Polygons are (K, A) arrays whose first two columns are x and z.
    """
    polys = _split_family(polys, (1.0, 0.0), size)
    polys = _split_family(polys, (0.0, 1.0), size)
    return _split_family(polys, (1.0, 1.0), size)


def drape_roads(world, pieces, step: int = 1, rect=None, lift: float = ROAD_LIFT):
    """Merge road pieces into one draped mesh.

    ``pieces``: iterable of ``(object_id, vertices (N, 10) in world space [pos, normal, uv, uv2],
    triangles (M, 3), [(texture, first_triangle, triangle_count), ...])`` in merge order.
    ``step``: decimation step of the terrain grid that is drawn under the roads.
    ``rect``: optional (x0, z0, x1, z1); only fragments whose centre lies inside are kept.

    Returns ``(vertices (V, 10) float32, {texture: triangle index array (T, 3)})``; ``uv2.x`` of
    every vertex carries ``object_id + 1`` as raw uint32 bits (for id buffers).
    """
    pieces = list(pieces)
    if not pieces:
        return np.zeros((0, 10), np.float32), {}
    # --- weld across pieces ---
    all_pos = np.concatenate([p[1][:, :3] for p in pieces]).astype(np.float64)
    owner = np.concatenate([np.full(p[1].shape[0], n) for n, p in enumerate(pieces)])
    snapped = weld_points(all_pos, owner)
    size = world.cell_size * step
    out_v: list = []
    out_t: dict = {}
    base = 0
    off = 0
    for n, (oid, verts, tris, sections) in enumerate(pieces):
        nv = verts.shape[0]
        pos = snapped[off:off + nv]
        off += nv
        # polygon vertex rows: x, z, y(ignored later), normal(3), uv(2)
        attr = np.empty((nv, 8), np.float64)
        attr[:, 0], attr[:, 1], attr[:, 2] = pos[:, 0], pos[:, 2], pos[:, 1]
        attr[:, 3:8] = verts[:, 3:8]
        idbits = np.array([int(oid) + 1], dtype=np.uint32).view(np.float32)[0]
        for texture, first, count in sections:
            polys = [attr[t] for t in tris[first:first + count]]
            # drop degenerate triangles (welding can collapse them)
            polys = [p for p in polys if abs(_area2(p)) > 1e-8]
            for poly in split_polygons(polys, size):
                if rect is not None:
                    cx, cz = float(poly[:, 0].mean()), float(poly[:, 1].mean())
                    if not (rect[0] <= cx < rect[2] and rect[1] <= cz < rect[3]):
                        continue
                k = poly.shape[0]
                v = np.zeros((k, 10), np.float32)
                v[:, 0], v[:, 2] = poly[:, 0], poly[:, 1]
                v[:, 3:8] = poly[:, 3:8]
                v[:, 8] = idbits
                out_v.append(v)
                fan = [(base, base + a, base + a + 1) for a in range(1, k - 1)]
                out_t.setdefault(texture, []).extend(fan)
                base += k
    if not out_v:
        return np.zeros((0, 10), np.float32), {}
    vertices = np.concatenate(out_v)
    # --- drop onto the surface that is drawn ---
    vertices[:, 1] = world.height_at(vertices[:, 0].astype(np.float64), vertices[:, 2].astype(np.float64),
                                     step) + lift
    return vertices, {t: np.asarray(v, dtype=np.uint32).reshape(-1, 3) for t, v in out_t.items()}


def _area2(poly: np.ndarray) -> float:
    a, b, c = poly[0], poly[1], poly[2]
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
