"""MLOD (editable, unbinarized) P3D reader - P3DM and SP3X LODs."""
from __future__ import annotations

import numpy as np

from ..io import BinaryReader
from .model import Lod, Model, P3dError, Proxy, Section

__all__ = ["read_mlod"]

_FACE_DTYPE = np.dtype([("point", "<u4"), ("normal", "<u4"), ("u", "<f4"), ("v", "<f4")])
_CORNER_DTYPE = np.dtype([("point", "<u4"), ("normal", "<u4"), ("u", "<f4"), ("v", "<f4"),
                          ("u2", "<f4"), ("v2", "<f4")])


def _triangulate(face_verts: list[np.ndarray], face_types: np.ndarray):
    """Expand per-face corner records to per-triangle corner records.

    face_verts: (F, 4) structured corners.  Returns (T*3,) corners and the
    originating face index of every triangle.
    """
    fv = np.asarray(face_verts)
    tri_mask = face_types == 3
    quad_mask = face_types == 4
    parts = []
    owners = []
    f_idx = np.arange(len(face_types))
    # Corner order is reversed so that triangles come out with the same
    # winding as ODOL faces (see docs/formats/p3d.md).
    if tri_mask.any():
        parts.append(fv[tri_mask][:, [0, 2, 1]].reshape(-1))
        owners.append(f_idx[tri_mask])
    if quad_mask.any():
        q = fv[quad_mask]
        parts.append(q[:, [0, 2, 1, 0, 3, 2]].reshape(-1))
        owners.append(np.repeat(f_idx[quad_mask], 2))
    if not parts:
        return np.zeros(0, dtype=_CORNER_DTYPE), np.zeros(0, dtype=np.int64)
    return np.concatenate(parts), np.concatenate(owners)


def _read_lod(r: BinaryReader) -> Lod:
    sig = r.bytes(4)
    if sig not in (b"P3DM", b"SP3X"):
        raise P3dError(f"unsupported MLOD LOD signature {sig!r} at {r.pos - 4}")
    r.u32()  # major version (0x1C)
    r.u32()  # minor version (0x100 P3DM, 0x99 SP3X)
    n_points, n_normals, n_faces = r.u32(), r.u32(), r.u32()
    r.u32()  # model flags
    pts = r.array(np.dtype([("pos", "<f4", 3), ("flags", "<u4")]), n_points)
    file_normals = r.array("<f4", n_normals * 3).reshape(-1, 3)
    corners = np.zeros((n_faces, 4), dtype=_FACE_DTYPE)
    face_types = np.zeros(n_faces, dtype=np.int32)
    face_flags = np.zeros(n_faces, dtype=np.uint32)
    face_key: list[tuple[str, str]] = []
    if sig == b"P3DM":
        for i in range(n_faces):
            face_types[i] = r.u32()
            corners[i] = r.array(_FACE_DTYPE, 4)
            face_flags[i] = r.u32()
            face_key.append((r.asciiz(), r.asciiz()))
    else:
        for i in range(n_faces):
            tex = r.fixed_str(32)
            face_types[i] = r.u32()
            corners[i] = r.array(_FACE_DTYPE, 4)
            face_flags[i] = r.u32()
            face_key.append((tex, ""))
    if r.bytes(4) != b"TAGG":
        raise P3dError(f"TAGG marker expected at {r.pos - 4}")
    properties: dict[str, str] = {}
    uv2_corners = None
    selections: dict[str, np.ndarray] = {}
    sel_faces: dict[str, np.ndarray] = {}
    while True:
        if sig == b"P3DM":
            r.u8()  # active
            name = r.asciiz()
        else:
            name = r.fixed_str(64)
        size = r.u32()
        end = r.pos + size
        if name == "#EndOfFile#":
            break
        if name == "#UVSet#" and size >= 4:
            set_id = r.u32()
            want = int(face_types.sum()) * 8
            if set_id == 1 and size - 4 == want:
                flat = r.array("<f4", want // 4).reshape(-1, 2)
                uv2_corners = np.zeros((n_faces, 4, 2), np.float32)
                k = 0
                for i in range(n_faces):
                    c = int(face_types[i])
                    uv2_corners[i, :c] = flat[k:k + c]
                    k += c
        elif name == "#Property#" and size >= 128:
            key = r.fixed_str(64)
            properties[key.lower()] = r.fixed_str(64)
        elif not name.startswith("#") and size == n_points + n_faces:
            w = r.array("u1", n_points)
            selections[name] = np.flatnonzero(w).astype(np.uint32)
            sel_faces[name] = np.flatnonzero(r.array("u1", n_faces)).astype(np.uint32)
        r.seek(end)
    resolution = r.f32()

    # ---- build render-ready arrays -----------------------------------------
    full = np.zeros((n_faces, 4), dtype=_CORNER_DTYPE)
    for f in ("point", "normal", "u", "v"):
        full[f] = corners[f]
    if uv2_corners is not None:
        full["u2"], full["v2"] = uv2_corners[..., 0], uv2_corners[..., 1]
    tri_corners, owner = _triangulate(full, face_types)
    # group triangles into sections by (texture, material), keeping first-seen order
    keys: dict[tuple[str, str], int] = {}
    face_sec = np.zeros(n_faces, dtype=np.int64)
    for i, k in enumerate(face_key):
        face_sec[i] = keys.setdefault(k, len(keys))
    tri_sec = face_sec[owner] if owner.size else owner
    order = np.argsort(tri_sec, kind="stable")
    tri_corners = tri_corners.reshape(-1, 3)[order].reshape(-1)
    tri_sec = tri_sec[order]
    if tri_corners.size:
        uniq, inverse = np.unique(tri_corners, return_inverse=True)
        pi = np.minimum(uniq["point"], max(n_points - 1, 0))
        ni = np.minimum(uniq["normal"], max(n_normals - 1, 0))
        positions = pts["pos"][pi].astype(np.float32) if n_points else np.zeros((0, 3), np.float32)
        normals = (-file_normals[ni]).astype(np.float32) if n_normals else np.zeros((len(uniq), 3), np.float32)
        uvs = np.stack([uniq["u"], uniq["v"]], -1).astype(np.float32)
        uvs2 = np.stack([uniq["u2"], uniq["v2"]], -1).astype(np.float32) if uv2_corners is not None else None
        indices = inverse.reshape(-1, 3).astype(np.uint32)
        point_of_vertex = pi
    else:
        # no faces (memory LODs and the like): expose the raw points
        positions = pts["pos"].astype(np.float32)
        normals = np.zeros_like(positions)
        uvs = np.zeros((n_points, 2), np.float32)
        uvs2 = None
        indices = np.zeros((0, 3), np.uint32)
        point_of_vertex = np.arange(n_points)
    sections = []
    counts = np.bincount(tri_sec, minlength=len(keys)) if tri_sec.size else np.zeros(len(keys), dtype=np.int64)
    start = 0
    for (tex, mat), si in keys.items():
        c = int(counts[si])
        if c:
            sections.append(Section(tex, mat, start, c))
        start += c
    # selections refer to points; remap them to the split vertices
    if selections and point_of_vertex.size:
        for name, pidx in list(selections.items()):
            mask = np.zeros(max(n_points, 1), dtype=bool)
            mask[pidx] = True
            selections[name] = np.flatnonzero(mask[point_of_vertex]).astype(np.uint32)
    proxies = []
    for name in selections:
        if name.lower().startswith("proxy:"):
            body = name[6:]
            path, _, num = body.rpartition(".")
            proxies.append(Proxy(path or body, np.zeros((4, 3), np.float32), int(num) if num.isdigit() else 0))
    textures = sorted({k[0] for k in keys if k[0]})
    materials = sorted({k[1] for k in keys if k[1]})
    return Lod(resolution, positions, normals, uvs, indices, sections, properties, selections, proxies,
               textures, materials, face_count=n_faces, point_count=n_points, uvs2=uvs2)


def read_mlod(data: bytes, source: str = "") -> Model:
    r = BinaryReader(data)
    if r.bytes(4) != b"MLOD":
        raise P3dError("not an MLOD file")
    version = r.u32()
    n = r.u32()
    lods = [_read_lod(r) for _ in range(n)]
    return Model("MLOD", version, [l.resolution for l in lods], lods, source=source)
