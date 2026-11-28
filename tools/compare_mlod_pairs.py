"""Cross-check ODOL parses against MLOD copies of the same model.

    python tools/compare_mlod_pairs.py P:\\ --search P:\\DZ

For every ``<name>_mlod.p3d`` in the first directory it compares, LOD by LOD (visual LODs):
the ODOL ``<name>.p3d`` next to it, and every ``<name>.p3d`` found below ``--search``
(which may be a newer build of the model).  Reports triangle counts, bounding boxes, UV
ranges and texture sets.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def compare(odol_path, mlod_path):
    from pyarma.core import p3d
    a, b = p3d.read_p3d(odol_path), p3d.read_p3d(mlod_path)
    va, vb = a.visual_lods(), b.visual_lods()
    out = {"version": a.version, "lods": (len(va), len(vb)), "tri_equal": 0, "compared": 0,
           "bbox": 0.0, "uv": 0.0, "tex_equal": 0, "normal_dot": 1.0}
    for ia, ib in zip(va, vb):
        la, lb = a.lods[ia], b.lods[ib]
        if abs(la.resolution - lb.resolution) > 1e-3 * max(1.0, lb.resolution):
            continue
        out["compared"] += 1
        same = la.triangle_count == lb.triangle_count
        out["tri_equal"] += same
        if la.vertex_count and lb.vertex_count:
            out["bbox"] = max(out["bbox"], float(np.abs(la.bbox[0] - lb.bbox[0]).max()),
                              float(np.abs(la.bbox[1] - lb.bbox[1]).max()))
            if same:
                out["uv"] = max(out["uv"], float(np.abs(la.uvs.min(0) - lb.uvs.min(0)).max()),
                                float(np.abs(la.uvs.max(0) - lb.uvs.max(0)).max()))
                def mean_normal(l):
                    p = l.positions[l.indices]
                    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                    v = l.normals[l.indices].mean(1)
                    return float(np.sign((n * v).sum(1)).mean())
                out["normal_dot"] = min(out["normal_dot"], mean_normal(la) * mean_normal(lb))
        ta = {s.texture.lower() for s in la.sections if s.texture and not s.texture.startswith("#")}
        tb = {s.texture.lower() for s in lb.sections if s.texture and not s.texture.startswith("#")}
        out["tex_equal"] += ta == tb
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--search", action="append", default=[])
    a = ap.parse_args()
    index: dict[str, list[str]] = {}
    for root in a.search:
        for d, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(".p3d"):
                    index.setdefault(f.lower(), []).append(os.path.join(d, f))
    rows = []
    for f in sorted(os.listdir(a.directory)):
        if not f.lower().endswith("_mlod.p3d"):
            continue
        base = f[:-9]
        mlod = os.path.join(a.directory, f)
        cands = []
        near = os.path.join(a.directory, base + ".p3d")
        if os.path.exists(near):
            cands.append(near)
        cands += index.get((base + ".p3d").lower(), [])
        for c in cands:
            try:
                with open(c, "rb") as fh:
                    if fh.read(4) != b"ODOL":
                        continue
                r = compare(c, mlod)
            except Exception as e:      # noqa: BLE001
                print(f"{c}: FAILED {type(e).__name__}: {e}")
                continue
            rows.append((c, r))
            print(f"v{r['version']} {c}: LODs {r['lods'][0]}/{r['lods'][1]}, compared {r['compared']}, "
                  f"same triangle count {r['tri_equal']}, same textures {r['tex_equal']}, "
                  f"max bbox diff {r['bbox']:.4f}, max uv-range diff {r['uv']:.4f}, orientation {r['normal_dot']:+.2f}")
    for ver in sorted({r["version"] for _, r in rows}):
        sel = [r for _, r in rows if r["version"] == ver]
        comp = sum(r["compared"] for r in sel)
        print(f"== v{ver}: {len(sel)} model pairs, {comp} visual LODs compared, "
              f"{sum(r['tri_equal'] for r in sel)} with identical triangle counts, "
              f"{sum(r['tex_equal'] for r in sel)} with identical texture sets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
