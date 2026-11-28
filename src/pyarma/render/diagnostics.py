"""Render diagnostics: numeric checks on how objects sit on the terrain.

The road check renders the same top-down view three ways - roads alone, terrain alone,
terrain + roads - and reports how much of the road surface the terrain hides and how far
the road surface is from the ground.  It is the regression harness for terrain conformance
(roads must follow the ground instead of being flat slabs cut by it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera

__all__ = ["RoadCheck", "is_road_model", "road_mask", "check_roads", "ROAD_SPOTS"]

#: Fixed problem spots: name -> (world, centre x, centre z, radius).  ``world`` is a key of the
#: paths the caller supplies ("capraia" / "chernarusplus").
ROAD_SPOTS = {
    "capraia_compound": ("capraia", 7050.0, 6250.0, 130.0),
    "capraia_south_road": ("capraia", 7060.0, 6140.0, 70.0),
    "capraia_slope_roads": ("capraia", 5716.0, 9494.0, 100.0),
    "chernogorsk_roads": ("chernarusplus", 6650.0, 2600.0, 120.0),
}


def is_road_model(path: str) -> bool:
    """Road pieces live in ``...\\roads...`` directories (``ca\\roads2``, ``dz\\structures\\roads\\parts``)."""
    return "\\roads" in path.lower().replace("/", "\\")


def road_mask(world, store=None) -> np.ndarray:
    """Boolean array over ``world.objects``: True for road pieces.

    With a :class:`~pyarma.render.cache.ModelStore` the engine's rule is used: class ``road``
    models without geometry (bridges stay ordinary objects).  Without one, the path-name guess.
    """
    if store is not None:
        from .roads import is_merged_road
        models = np.array([is_merged_road(store.model_info(m)) for m in world.models], dtype=bool)
    else:
        models = np.array([is_road_model(m) for m in world.models], dtype=bool)
    if models.size == 0:
        return np.zeros(len(world.objects), dtype=bool)
    return models[np.asarray(world.objects["model"])]


@dataclass
class RoadCheck:
    spot: str
    road_pixels: int                 # pixels the roads cover when drawn alone
    hidden_pixels: int               # of those, pixels where the terrain is in front of the road
    hidden_fraction: float
    gap_median: float                # metres: road surface above (+) / below (-) the terrain, median
    gap_p95_abs: float               # metres: 95th percentile of |gap|
    floating_fraction: float         # share of road pixels more than 0.5 m above the terrain
    road_objects: int
    image: np.ndarray | None = field(default=None, repr=False)        # full render (terrain + all objects)
    overlay: np.ndarray | None = field(default=None, repr=False)      # same, hidden road pixels marked red

    def summary(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()
                if k not in ("image", "overlay")}


def check_roads(session, world_path, center, radius: float, *, size=(512, 512), spot: str = "",
                tolerance: float = 0.0, mask=None) -> RoadCheck:
    """Measure road/terrain conflicts in the square of ``radius`` around ``center`` (x, z).

    Uses an orthographic camera looking straight down, so depth differences are heights.
    "Hidden" is measured on what is actually drawn: a road pixel visible without terrain that
    is no longer a road pixel once the terrain is drawn.  ``tolerance`` is unused (kept for
    callers).  ``mask`` selects the objects to check (default: the world's merged roads).
    """
    renderer = session.renderer
    if hasattr(world_path, "heights"):          # a World object instead of a path
        renderer.set_world(world_path, satellite=None)
        session._world_path = None
    else:
        session._world(world_path)
    world = renderer.world
    session._ensure_gpu()
    w, h = int(size[0]), int(size[1])
    top = float(np.max(world.heights)) + 1500.0
    cam = Camera.top_down(float(center[0]), float(center[1]), float(radius), w / h, altitude=top)
    mask = renderer.road_mask() if mask is None else np.asarray(mask, dtype=bool)
    kw = dict(fog=False, water=False, max_distance=None)
    # roads alone, as drawn (ids of what would be visible without any terrain) ...
    roads = renderer.render(cam, (w, h), terrain=False, objects=True, object_mask=mask, ids=True, **kw)
    # ... the same on top of the terrain: road pixels that disappear are hidden by the ground
    both = renderer.render(cam, (w, h), terrain=True, objects=True, object_mask=mask, ids=True, **kw)
    # heights: roads forced to write depth (they are normally blended decals without depth)
    solid = renderer.render(cam, (w, h), terrain=False, objects=True, object_mask=mask, ids=True, depth=True,
                            opaque_objects=True, **kw)
    ground = renderer.render(cam, (w, h), terrain=True, objects=False, depth=True, **kw)
    full = renderer.render(cam, (w, h), terrain=True, objects=True, **kw)
    on_road = roads.ids > 0
    hidden = on_road & (both.ids == 0)
    span = cam.far - cam.near                       # orthographic depth is linear in distance
    gap = (ground.depth.astype(np.float64) - solid.depth.astype(np.float64)) * span   # + = road above ground
    gap = np.where(solid.ids > 0, gap, 0.0)
    _ = tolerance
    n = int(on_road.sum())
    g = gap[on_road & (solid.ids > 0)]
    n_gap = int(g.size)
    overlay = full.color[..., :3].copy()
    overlay[hidden] = (255, 0, 0)
    return RoadCheck(
        spot=spot, road_pixels=n, hidden_pixels=int(hidden.sum()),
        hidden_fraction=float(hidden.sum() / n) if n else 0.0,
        gap_median=float(np.median(g)) if n_gap else 0.0,
        gap_p95_abs=float(np.percentile(np.abs(g), 95)) if n_gap else 0.0,
        floating_fraction=float((g > 0.5).mean()) if n_gap else 0.0,
        road_objects=int(np.unique(roads.ids[on_road]).size),
        image=full.color[..., :3].copy(), overlay=overlay)
