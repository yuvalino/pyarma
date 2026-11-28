"""Structural validation of parsed models (used by tests and ``tools/validate_models.py``)."""
from __future__ import annotations

import numpy as np

from .model import Model, lod_kind

__all__ = ["validate_lod", "validate_model"]


def validate_lod(lod, bbox=None, slack: float = 0.75, warnings: list | None = None) -> list[str]:
    """Return a list of problems found in one LOD (empty = fine).

    Oddities that are genuinely in the data rather than signs of a misparse (zero-length
    normals, extreme UV values) are appended to ``warnings`` instead.
    """
    out = []
    warn = warnings if warnings is not None else []
    nv, nt = lod.vertex_count, lod.triangle_count
    if lod.positions.shape != (nv, 3) or lod.normals.shape != (nv, 3) or lod.uvs.shape != (nv, 2):
        out.append("array shapes disagree")
        return out
    if lod.uvs2 is not None and lod.uvs2.shape != (nv, 2):
        out.append("second uv set has the wrong length")
    if nv and not np.isfinite(lod.positions).all():
        out.append("non-finite positions")
    if nv and not np.isfinite(lod.uvs).all():
        out.append("non-finite uvs")
    elif nv and float(np.abs(lod.uvs).max()) > 4096.0:
        warn.append(f"extreme uv value ({float(np.abs(lod.uvs).max()):.0f})")
    if nt:
        if int(lod.indices.max()) >= nv:
            out.append("face index out of range")
            return out
        used = np.unique(lod.indices)
        ln = np.linalg.norm(lod.normals[used], axis=1)
        if lod_kind(lod.resolution) == "visual":
            zero = ln < 1e-6
            if zero.any():
                warn.append(f"{int(zero.sum())} zero-length normals")
            bad = float(np.mean(np.abs(ln[~zero] - 1.0) > 0.06)) if (~zero).any() else 0.0
            if bad > 0.01:
                out.append(f"{bad:.0%} of used normals are not unit length")
        # sections: in order, no overlap, covering every triangle exactly once
        pos = 0
        for s in lod.sections:
            if s.start != pos or s.count < 0:
                out.append(f"section starts at {s.start}, expected {pos}")
                break
            pos += s.count
        else:
            if pos != nt:
                out.append(f"sections cover {pos} of {nt} triangles")
    elif lod.sections and any(s.count for s in lod.sections):
        out.append("sections without faces")
    if lod.face_count > nt or (nt and lod.face_count * 2 < nt):
        out.append(f"{lod.face_count} faces vs {nt} triangles")
    if bbox is not None and nv:
        lo, hi = bbox
        plo, phi = lod.bbox
        if np.any(plo < lo - slack) or np.any(phi > hi + slack):
            out.append("points outside the model bounding box")
    for name, idx in lod.selections.items():
        if idx.size and int(idx.max()) >= max(nv, 1):
            out.append(f"selection {name!r} index out of range")
            break
    return out


def validate_model(model: Model) -> dict:
    """Parse every LOD and check it.

    Returns ``{"problems": [...], "warnings": [...], "lods": n, "kinds": [...], ...}``.
    """
    problems = []
    warnings: list = []
    res = [float(r) for r in model.resolutions]
    kinds = [lod_kind(r) for r in res]
    if len(set(res)) != len(res):
        warnings.append("duplicate LOD resolutions")
    if any(not np.isfinite(r) or r < 0 for r in res):
        problems.append("bad LOD resolution value")
    for k, r in zip(kinds, res):
        if k == "unknown":
            problems.append(f"unknown LOD resolution {r:g}")
    bbox = model.bbox() if model.bbox_min is not None else None
    stats = {"vertices": 0, "triangles": 0}
    for i in range(len(res)):
        try:
            lod = model.lods[i]
        except Exception as e:      # noqa: BLE001 - reported, not raised
            problems.append(f"LOD {i} ({kinds[i]}): {type(e).__name__}: {e}")
            continue
        # special LODs (memory points, paths, ...) may legitimately leave the visual box
        check_box = bbox if kinds[i] == "visual" else None
        w: list = []
        for p in validate_lod(lod, check_box, warnings=w):
            problems.append(f"LOD {i} ({kinds[i]}): {p}")
        warnings += [f"LOD {i} ({kinds[i]}): {x}" for x in w]
        if kinds[i] == "visual":
            stats["vertices"] += lod.vertex_count
            stats["triangles"] += lod.triangle_count
    return {"problems": problems, "warnings": warnings, "lods": len(res), "kinds": kinds, **stats}
