"""Regression harness for roads on terrain: renders fixed problem spots and measures conflicts.

    python benchmarks/roads_harness.py [--tag before] [--size 768] [--out benchmarks/roads]

For every spot in ``pyarma.render.diagnostics.ROAD_SPOTS`` it writes
``<out>/<spot>_<tag>.png`` (the render) and ``<out>/<spot>_<tag>_hidden.png`` (road pixels hidden
by the terrain marked red), and prints / stores the numbers (``<out>/results_<tag>.json``):
share of road pixels hidden by terrain, road-to-ground gap, share floating above the ground.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

WORLDS = {
    "capraia": os.path.join(os.environ.get("PYARMA_DATA_ROOT", "P:\\"), "ngs", "isoladicapraia"),
    "chernarusplus": os.path.join(os.environ.get("PYARMA_DATA_ROOT", "P:\\"), "DZ", "worlds", "chernarusplus",
                                  "world", "ChernarusPlus.wrp"),
}


def run(tag: str = "current", size: int = 768, out: str | None = None, spots=None, session=None) -> dict:
    from PIL import Image
    from pyarma.render.diagnostics import ROAD_SPOTS, check_roads
    from pyarma.render.shots import ShotSession
    own = session is None
    session = session or ShotSession()
    results = {}
    try:
        for name, (world, x, z, radius) in ROAD_SPOTS.items():
            if spots and name not in spots:
                continue
            path = WORLDS[world]
            if not os.path.exists(path):
                print(f"{name}: skipped, {path} not available")
                continue
            res = check_roads(session, path, (x, z), radius, size=(size, size), spot=name)
            results[name] = res.summary()
            if out:
                os.makedirs(out, exist_ok=True)
                Image.fromarray(res.image).save(os.path.join(out, f"{name}_{tag}.png"), optimize=True)
                Image.fromarray(res.overlay).save(os.path.join(out, f"{name}_{tag}_hidden.png"), optimize=True)
            s = res.summary()
            print(f"{name}: {s['road_objects']} road pieces, {s['road_pixels']} road px, "
                  f"hidden by terrain {s['hidden_fraction']:.1%}, floating >0.5 m {s['floating_fraction']:.1%}, "
                  f"gap median {s['gap_median']:+.2f} m, |gap| p95 {s['gap_p95_abs']:.2f} m")
    finally:
        if own:
            session.close()
    if out:
        with open(os.path.join(out, f"results_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="current")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "roads"))
    ap.add_argument("--spot", action="append")
    a = ap.parse_args()
    run(a.tag, a.size, a.out, a.spot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
