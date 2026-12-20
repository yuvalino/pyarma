"""The tools, as plain functions ``fn(ws, **arguments) -> Reply``.

Nothing here knows about MCP: ``server.py`` wraps these, and scripts or tests can call them
directly.  Image tools write the full-size PNG to ``ws.out_dir`` and return a reduced copy.
"""
from __future__ import annotations

import fnmatch
import math
import time

import numpy as np

from .results import Reply, tile
from .workspace import Workspace, WorkspaceError

__all__ = ["TOOLS", "call"]

VIEWS = {            # direction from the model towards the camera (x east, y up, z north)
    "front": (0, 0.15, -1), "back": (0, 0.15, 1), "left": (-1, 0.15, 0), "right": (1, 0.15, 0),
    "top": (0, 1, 0.001), "iso": (-0.7, 0.55, -0.7), "iso_back": (0.7, 0.55, 0.7),
}


def _size(size):
    if isinstance(size, str):
        w, _, h = size.lower().partition("x")
        return int(w), int(h)
    return int(size[0]), int(size[1])


def _round(v, n=2):
    if isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim):
        return [_round(x, n) for x in v]
    return round(float(v), n)


# =============================================================================================
# data
# =============================================================================================
def mount(ws: Workspace, path: str) -> Reply:
    """Add a PBO, a folder of loose files or a folder of PBOs to the file system."""
    n = ws.mount(path)
    return Reply({"mounted": path, "banks_added": n, "banks_total": len(ws.fs.banks)})


def find_files(ws: Workspace, folder: str, pattern: str = "*.p3d", limit: int = 50) -> Reply:
    """List game files below ``folder`` whose name matches ``pattern`` (shell wildcards)."""
    names = [n for n in ws.fs.list(folder) if fnmatch.fnmatch(n.rpartition("\\")[2], pattern.lower())]
    return Reply({"folder": folder, "pattern": pattern, "count": len(names), "files": names[:limit],
                  "truncated": len(names) > limit})


def model_info(ws: Workspace, model: str) -> Reply:
    """Structure of a P3D: LODs, sizes, textures, materials, named selections, proxies."""
    from ..core.p3d import lod_kind
    m = ws.fs.read_model(model)
    lods = []
    for i, r in enumerate(m.resolutions):
        lod = m.lods[i]
        lods.append({"index": i, "resolution": float(r), "kind": lod_kind(r), "vertices": int(lod.vertex_count),
                     "triangles": int(lod.triangle_count), "sections": len(lod.sections)})
    vis = m.visual_lods()
    first = m.lods[vis[0]] if vis else None
    data = {"model": model, "format": m.format, "version": m.version, "lods": lods,
            "class": m.info.get("class"), "mass": m.info.get("mass")}
    if first is not None and len(first.positions):
        lo, hi = first.positions.min(axis=0), first.positions.max(axis=0)
        data["size_m"] = _round(hi - lo)
        data["bbox_min"], data["bbox_max"] = _round(lo), _round(hi)
        data["textures"] = sorted({s.texture for s in first.sections if s.texture})
        data["materials"] = sorted({s.material for s in first.sections if s.material})
        data["selections"] = sorted(n for n in first.selections if not n.startswith("proxy:"))
        px: dict = {}
        for p in first.proxies:
            px[p.name] = px.get(p.name, 0) + 1
        data["proxies"] = [{"model": k.lstrip("\\"), "count": v} for k, v in sorted(px.items())]
    sk = m.info.get("skeleton")
    if sk:
        data["skeleton"] = {"name": sk.get("name"), "bones": [b[0] for b in sk.get("bones", [])]}
    data["animated"] = bool(_animations(ws, model, m))
    return Reply(data)


def _animations(ws: Workspace, model: str, m=None) -> list[dict]:
    """Animations of a model: from a binarized model's own block, else from the nearest model.cfg."""
    m = m or ws.fs.read_model(model)
    out = []
    for a in m.info.get("animations") or []:
        out.append({"name": a.get("name"), "type": a.get("type"), "source": a.get("source"),
                    "min_value": a.get("min_value"), "max_value": a.get("max_value"),
                    "range": a.get("range"), "selection": a.get("selection")})
    if out:
        return out
    # editable model: look for model.cfg beside it or in a parent folder
    path = model.replace("/", "\\").strip("\\")
    stem = path.rpartition("\\")[2].rpartition(".")[0]
    folder = path.rpartition("\\")[0]
    while True:
        cfg_path = (folder + "\\model.cfg") if folder else "model.cfg"
        if ws.fs.exists(cfg_path):
            cfg = ws.fs.read_config(cfg_path)
            cls = cfg.path("CfgModels", stem)
            if cls is not None:
                anims = cls.lookup("Animations")
                for name, a in (anims.classes() if anims is not None else []):
                    out.append({"name": name, "type": a.lookup("type"), "source": a.lookup("source", name),
                                "min_value": a.lookup("minValue", 0.0), "max_value": a.lookup("maxValue", 1.0),
                                "range": [a.lookup("angle0", a.lookup("offset0")), a.lookup("angle1", a.lookup("offset1"))],
                                "selection": a.lookup("selection")})
                return out
        if not folder:
            return out
        folder = folder.rpartition("\\")[0]


def model_animations(ws: Workspace, model: str) -> Reply:
    """Animations of a model and the controllers ("sources") that drive them, with value ranges."""
    anims = _animations(ws, model)
    ctl: dict = {}
    for a in anims:
        c = ctl.setdefault(a["source"], {"controller": a["source"], "min": a["min_value"], "max": a["max_value"],
                                         "animations": []})
        c["min"] = min(c["min"], a["min_value"])
        c["max"] = max(c["max"], a["max_value"])
        c["animations"].append(a["name"])
    return Reply({"model": model, "animations": anims, "controllers": list(ctl.values())})


def world_info(ws: Workspace, world: str) -> Reply:
    """Size, grid, height range and object counts of a terrain (.wrp file or world folder)."""
    w = ws.world(world)
    counts = np.bincount(w.objects["model"], minlength=len(w.models))
    top = np.argsort(counts)[::-1][:15]
    return Reply({"world": world, "format": w.meta.get("format"), "grid": list(w.grid_size),
                  "cell_size_m": float(w.cell_size), "size_m": _round(w.size),
                  "height_min": _round(w.heights.min()), "height_max": _round(w.heights.max()),
                  "objects": int(len(w.objects)), "models": len(w.models),
                  "ground_materials": len(w.materials),
                  "most_used_models": [{"model": w.models[i], "count": int(counts[i])} for i in top if counts[i]]})


def height_at(ws: Workspace, world: str, x: float, z: float) -> Reply:
    """Terrain surface height at a point (metres; x east, z north)."""
    w = ws.world(world)
    return Reply({"x": x, "z": z, "height": _round(w.height_at(x, z), 3)})


def objects_in_area(ws: Workspace, world: str, x: float, z: float, radius: float = 100.0,
                    model_filter: str | None = None, limit: int = 50) -> Reply:
    """Objects within ``radius`` metres of a point, nearest first, with a count per model."""
    w, idx = ws.world_index(world)
    hits = np.asarray(idx.query_radius(x, z, radius), dtype=np.int64)
    if model_filter:
        pat = model_filter.lower()
        keep = np.array([fnmatch.fnmatch(w.models[m].lower(), pat) or pat in w.models[m].lower()
                         for m in w.objects["model"][hits]], dtype=bool)
        hits = hits[keep] if len(hits) else hits
    pos = w.positions[hits]
    d = np.hypot(pos[:, 0] - x, pos[:, 2] - z) if len(hits) else np.zeros(0)
    order = np.argsort(d)
    per_model: dict = {}
    for mi in w.objects["model"][hits]:
        per_model[w.models[mi]] = per_model.get(w.models[mi], 0) + 1
    rows = [{"index": int(hits[i]), "id": int(w.objects["id"][hits[i]]), "model": w.models[w.objects["model"][hits[i]]],
             "position": _round(pos[i]), "distance": _round(d[i], 1)} for i in order[:limit]]
    return Reply({"center": [x, z], "radius": radius, "count": int(len(hits)), "objects": rows,
                  "truncated": len(hits) > limit,
                  "by_model": dict(sorted(per_model.items(), key=lambda kv: -kv[1])[:25])})


# =============================================================================================
# pyarma's own renderer ("fast" backend)
# =============================================================================================
def _stats(res, t0) -> dict:
    return {"seconds": round(time.perf_counter() - t0, 3),
            "stats": {k: v for k, v in res.stats.items() if isinstance(v, (int, float, str))}}


def render_area(ws: Workspace, world: str, x: float, z: float, radius: float = 200.0, view: str = "top",
                azimuth: float = 215.0, elevation: float = 35.0, size="1280x720",
                time_of_day: float | None = None, list_objects: bool = False) -> Reply:
    """Picture of the terrain around a point: ``view`` is "top" (map-like) or "oblique" (bird's eye)."""
    t0 = time.perf_counter()
    out = ws.out_path(f"area_{int(x)}_{int(z)}_{view}")
    kw = {"azimuth": azimuth, "elevation": elevation} if view != "top" else {}
    res = ws.render(lambda s: s.area(world, (x, z), radius, cam=view, size=_size(size), out=None,
                                     time_of_day=time_of_day, ids=list_objects, **kw))
    r = Reply({"world": world, "center": [x, z], "radius": radius, "view": view, "backend": "fast", **_stats(res, t0)})
    if list_objects:
        w = ws.world(world)
        vis = res.object_ids()
        per: dict = {}
        for mi in w.objects["model"][vis]:
            per[w.models[mi]] = per.get(w.models[mi], 0) + 1
        r.data["visible_objects"] = int(len(vis))
        r.data["visible_by_model"] = dict(sorted(per.items(), key=lambda kv: -kv[1])[:25])
    return r.add_image(res.color, out, ws.inline_max)


def render_view(ws: Workspace, world: str, campos, lookat, fov: float = 60.0, size="1280x720",
                time_of_day: float | None = None, max_distance: float = 3000.0) -> Reply:
    """Picture of the terrain from a free camera position looking at a point."""
    t0 = time.perf_counter()
    out = ws.out_path("view")
    res = ws.render(lambda s: s.terrain(world, campos, lookat, fov=fov, size=_size(size),
                                        time_of_day=time_of_day, max_distance=max_distance))
    return Reply({"world": world, "campos": _round(campos), "lookat": _round(lookat), "backend": "fast",
                  **_stats(res, t0)}).add_image(res.color, out, ws.inline_max)


def _model_camera(ws: Workspace, model: str, view: str, fov: float):
    """Camera position/target for a named view of a model, from its visible bounds."""
    m = ws.fs.read_model(model)
    vis = m.visual_lods()
    lod = m.lods[vis[0]]
    lo, hi = lod.positions.min(axis=0), lod.positions.max(axis=0)
    center = (lo + hi) * 0.5
    radius = float(np.linalg.norm(hi - lo)) * 0.5
    d = np.asarray(VIEWS[view], dtype=np.float64)
    d /= np.linalg.norm(d)
    dist = radius / math.tan(math.radians(fov) * 0.5) * 1.15
    return (center + d * dist).tolist(), center.tolist()


def render_object(ws: Workspace, model: str, view: str = "auto", lod: int = 0, wireframe: bool = False,
                  size="1024x768", backend: str = "fast") -> Reply:
    """Picture of one model.  ``view``: auto, front, back, left, right, top, iso, iso_back, or "sheet"
    for all six in one image.  ``backend`` "engine" shows it in Buldozer instead (needs a running one)."""
    if backend == "engine":
        return buldozer_show_model(ws, model)
    t0 = time.perf_counter()
    fov = 40.0
    if view == "sheet":
        names = ["front", "right", "back", "left", "top", "iso"]

        def job(s):
            frames = []
            for v in names:
                cam, tgt = _model_camera(ws, model, v, fov)
                frames.append(s.object(model, cam, tgt, fov=fov, size=(640, 480), lod=lod, wireframe=wireframe).color)
            return frames
        frames = ws.render(job)
        sheet = tile(frames, cols=3, labels=names, cell_max=640)
        return Reply({"model": model, "view": "sheet", "views": names, "backend": "fast",
                      "seconds": round(time.perf_counter() - t0, 3)}
                     ).add_image(sheet, ws.out_path("object_sheet"), max(ws.inline_max, 1536))
    if view not in ("auto", *VIEWS):
        raise WorkspaceError(f"view must be one of auto, sheet, {', '.join(VIEWS)}")
    cam = tgt = None
    if view != "auto":
        cam, tgt = _model_camera(ws, model, view, fov)
    res = ws.render(lambda s: s.object(model, cam, tgt, fov=fov, size=_size(size), lod=lod, wireframe=wireframe))
    return Reply({"model": model, "view": view, "lod": lod, "backend": "fast", **_stats(res, t0)}
                 ).add_image(res.color, ws.out_path("object"), ws.inline_max)


def render_placed_object(ws: Workspace, world: str, index: int, margin: float = 3.0, view: str = "oblique",
                         azimuth: float = 215.0, elevation: float = 30.0, size="1280x720") -> Reply:
    """Picture of one placed object (``index`` from objects_in_area) in its surroundings."""
    w = ws.world(world)
    if not 0 <= index < len(w.objects):
        raise WorkspaceError(f"index {index} out of range (world has {len(w.objects)} objects)")
    o = w.objects[index]
    pos = o["transform"][3]
    model = w.models[o["model"]]
    try:
        m = ws.fs.read_model(model)
        radius = float(m.info.get("bounding_sphere") or 10.0)
    except Exception:       # noqa: BLE001 - a missing model must not stop the shot
        radius = 10.0
    r = render_area(ws, world, float(pos[0]), float(pos[2]), radius=max(radius * margin, 12.0), view=view,
                    azimuth=azimuth, elevation=elevation, size=size)
    r.data.update({"object_index": index, "object_id": int(o["id"]), "model": model, "position": _round(pos)})
    return r


# =============================================================================================
# Buldozer ("engine" backend)
# =============================================================================================
def _shot(ws: Workspace, inst, name: str, reply: Reply | None = None, settle: bool = True) -> Reply:
    """Capture the instance's window into the reply, with its status line."""
    from ..buldozer import capture
    img = capture.wait_stable(inst.link.hwnd) if settle else inst.link.screenshot()
    reply = reply or Reply()
    reply.data.update(inst.status())
    return reply.add_image(img, ws.out_path(f"{inst.id}_{name}"), ws.inline_max)


def buldozer_start(ws: Workspace, mode: str = "object", size="1280x720", allow_focus: bool = False) -> Reply:
    """Start a Buldozer (the real engine viewer) in the background.  mode "object" shows single models and
    plays their animations; mode "terrain" shows a piece of a world that can be edited live.  Returns its id.
    The viewer is kept inactive so it cannot move the user's mouse pointer; an inactive viewer may draw
    models untextured.  allow_focus=true lets it be active during loads (correct pictures) but the engine
    then moves the user's pointer: only use it when the user has agreed."""
    t0 = time.perf_counter()
    inst = ws.start(mode, _size(size), allow_focus=bool(allow_focus))
    inst.link.wait_ready()
    inst.state["allow_focus"] = bool(allow_focus)
    return Reply({**inst.status(), "startup_seconds": round(time.perf_counter() - t0, 1),
                  "running": list(ws.instances), "desktop": _disturbance(inst)})


def _disturbance(inst) -> dict:
    """What the viewer was seen doing to the user's desktop (focus grabs, pointer jumps), compactly."""
    try:
        d = inst.link.disturbance()
    except Exception:       # noqa: BLE001 - reporting only
        return {}
    grabs = d.get("focus_grabs") or []
    out = {"focus_grabs": len(grabs), "pointer_jumps": d.get("pointer_jumps_seen", 0),
           "pointer_clipped": d.get("pointer_clip_changes_seen", 0)}
    shim = d.get("shim")
    if shim:        # vwin: what the viewer tried and was kept from doing
        out["shim"] = {"pointer_moves_blocked": shim.get("set_pos_blocked", 0),
                       "confines_blocked": shim.get("clip_blocked", 0),
                       "focus_takes_blocked": shim.get("focus_blocked", 0),
                       "deactivations_hidden": shim.get("deactivations_swallowed", 0)}
    return out


def buldozer_stop(ws: Workspace, buldozer: str | None = None) -> Reply:
    """Close one Buldozer, or all of them when no id is given."""
    return Reply({"stopped": ws.stop(buldozer), "running": list(ws.instances)})


def buldozer_list(ws: Workspace) -> Reply:
    """Running Buldozer instances and what each one shows."""
    ws.reap()
    return Reply({"instances": [{**i.status(), "desktop": _disturbance(i)} for i in ws.instances.values()],
                  "limit": ws.max_instances})


def buldozer_show_model(ws: Workspace, model: str, buldozer: str | None = None, capture: bool = True) -> Reply:
    """Show a model in an object-mode Buldozer and return a screenshot once it is on screen."""
    inst = ws.get(buldozer, "object")
    t0 = time.perf_counter()
    with inst.lock:
        inst.link.show(ws.fs.read(model), name=model, wait=True)
        inst.model, inst.state = model, {}
        r = Reply({"seconds": round(time.perf_counter() - t0, 2), "backend": "engine"})
        return _shot(ws, inst, "model", r) if capture else Reply({**r.data, **inst.status()})


def buldozer_set_controller(ws: Workspace, controller: str, value: float, buldozer: str | None = None,
                            capture: bool = True) -> Reply:
    """Set one animation controller of the shown model (names from model_animations)."""
    inst = ws.get(buldozer, "object")
    with inst.lock:
        lo, hi = inst.link.set_controller(controller, float(value))
        inst.state.setdefault("controllers", {})[controller] = float(value)
        r = Reply({"controller": controller, "value": value, "range": [lo, hi]})
        return _shot(ws, inst, f"ctl_{controller}", r) if capture else Reply({**r.data, **inst.status()})


def buldozer_set_rtm(ws: Workspace, rtm: str | None, phase: float | None = None, buldozer: str | None = None,
                     capture: bool = True) -> Reply:
    """Play a skeletal animation file (.rtm) on the shown model; ``phase`` 0..1 freezes it at one pose."""
    inst = ws.get(buldozer, "object")
    with inst.lock:
        inst.link.set_rtm(rtm)
        if phase is not None:
            inst.link.set_phase(float(phase))
        inst.state["rtm"] = rtm
        r = Reply({"rtm": rtm, "phase": phase})
        return _shot(ws, inst, "rtm", r) if capture else Reply({**r.data, **inst.status()})


def buldozer_environment(ws: Workspace, time_of_day: float | None = None, overcast: float | None = None,
                         fog: float | None = None, buldozer: str | None = None, capture: bool = True) -> Reply:
    """Read the environment, or change it: time of day in hours, overcast and fog 0..1."""
    inst = ws.get(buldozer)
    with inst.lock:
        link = inst.link
        if not hasattr(link, "set_environment"):
            raise WorkspaceError(f"environment control is not available in {inst.mode} mode")
        changed = any(v is not None for v in (time_of_day, overcast, fog))
        if changed:
            link.set_environment(overcast=overcast, fog=fog,
                                 time=None if time_of_day is None else int(float(time_of_day) * 3600))
        env = link.environment()
        data = {k: (_round(v, 3) if isinstance(v, (float, tuple, list)) else v) for k, v in vars(env).items()}
        if "time" in data:
            data["time_of_day"] = round(data["time"] / 3600.0, 2)
        r = Reply({"environment": data})
        return _shot(ws, inst, "env", r) if (capture and changed) else Reply({**r.data, **inst.status()})


def buldozer_load_world(ws: Workspace, world: str, x: float, z: float, radius: float = 300.0,
                        config_name: str | None = None, buldozer: str | None = None, capture: bool = True) -> Reply:
    """Send a square piece of a world (centre x, z; half-size radius, metres) to a terrain-mode Buldozer."""
    inst = ws.get(buldozer, "terrain")
    w = ws.world(world)
    t0 = time.perf_counter()
    region = (x - radius, z - radius, x + radius, z + radius)
    with inst.lock:
        info = inst.link.load_world(w, config_name or _world_class(world), region=region)
        inst.world, inst.region = world, tuple(_round(v, 1) for v in region)
        inst.link.set_camera((x, float(w.height_at(x, z)), z))
        r = Reply({"seconds": round(time.perf_counter() - t0, 1), "backend": "engine"})
        if isinstance(info, dict):
            r.data.update(info)
        return _shot(ws, inst, "world", r) if capture else Reply({**r.data, **inst.status()})


def _world_class(world: str) -> str:
    name = world.replace("/", "\\").rstrip("\\").rpartition("\\")[2]
    return name.rpartition(".")[0] if name.lower().endswith(".wrp") else name


def buldozer_camera(ws: Workspace, position, target=None, buldozer: str | None = None, capture: bool = True) -> Reply:
    """Move a terrain-mode Buldozer's camera to a world position, optionally looking at ``target``."""
    inst = ws.get(buldozer, "terrain")
    with inst.lock:
        inst.link.set_camera(tuple(position), None if target is None else tuple(target))
        inst.state["camera"] = _round(position, 1)
        r = Reply({"position": _round(position), "target": None if target is None else _round(target)})
        return _shot(ws, inst, "camera", r) if capture else Reply({**r.data, **inst.status()})


def buldozer_edit_objects(ws: Workspace, operations: list, buldozer: str | None = None, capture: bool = True) -> Reply:
    """Apply object edits to a terrain-mode Buldozer.  Each operation is one of
    {"op":"create","id":N,"model":"path.p3d","position":[x,y,z],"yaw":deg},
    {"op":"move","id":N,"position":[x,y,z],"yaw":deg}, {"op":"destroy","id":N,"position":[x,y,z]}."""
    inst = ws.get(buldozer, "terrain")
    done = []
    with inst.lock:
        for op in operations:
            kind = op.get("op")
            if kind == "create":
                inst.link.create_object(int(op["id"]), op["model"], _transform(op["position"], op.get("yaw", 0.0)))
            elif kind == "move":
                inst.link.move_objects([(int(op["id"]), _transform(op["position"], op.get("yaw", 0.0)))])
            elif kind == "destroy":
                inst.link.destroy_object(int(op["id"]), tuple(op["position"]))
            else:
                raise WorkspaceError(f"unknown op {kind!r} (create, move, destroy)")
            done.append(kind)
        r = Reply({"applied": done})
        return _shot(ws, inst, "edit", r) if capture else Reply({**r.data, **inst.status()})


def _transform(position, yaw_deg: float = 0.0) -> np.ndarray:
    """4x3 rows [aside, up, dir, position] for an upright object turned ``yaw`` degrees clockwise from north."""
    a = math.radians(float(yaw_deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c], [float(position[0]), float(position[1]), float(position[2])]],
                    dtype=np.float32)


def buldozer_screenshot(ws: Workspace, buldozer: str | None = None) -> Reply:
    """Screenshot of a Buldozer window as it is now."""
    inst = ws.get(buldozer)
    with inst.lock:
        return _shot(ws, inst, "shot", settle=False)


def buldozer_record(ws: Workspace, seconds: float = 3.0, fps: float = 5.0, output: str = "sheet", frames: int = 8,
                    buldozer: str | None = None) -> Reply:
    """Record a Buldozer window.  output "sheet" returns evenly spaced frames tiled into one image
    (cheapest to read); "gif" also writes an animated file and returns its path."""
    inst = ws.get(buldozer)
    with inst.lock:
        rec = inst.link.record(float(seconds), fps=float(fps))
    n = len(rec.frames)
    pick = np.linspace(0, n - 1, min(frames, n)).round().astype(int) if n else []
    labels = [f"{rec.times[i] - rec.times[0]:.1f}s" for i in pick]
    r = Reply({**inst.status(), "frames_recorded": n, "seconds": seconds})
    if output == "gif":
        path = ws.out_path(f"{inst.id}_record", ".gif")
        rec.save(path)
        r.data["file"] = path
    return r.add_image(tile([rec.frames[i] for i in pick], cols=4, labels=labels),
                       ws.out_path(f"{inst.id}_record_sheet"), max(ws.inline_max, 1536))


STEP_TOOLS = {}     # filled below: the tools usable as steps of buldozer_run


def buldozer_run(ws: Workspace, steps: list, buldozer: str | None = None, capture: str = "last") -> Reply:
    """Run several Buldozer steps in one call.  Each step is {"tool": "<name without buldozer_ prefix>", ...args},
    e.g. {"tool":"set_controller","controller":"doors1","value":1}.  capture: "last" returns one screenshot
    after the final step, "each" returns one labelled sheet with a frame per step, "none" returns none."""
    inst = ws.get(buldozer)
    frames, labels, log = [], [], []
    from ..buldozer import capture as cap
    with inst.lock:
        for i, step in enumerate(steps):
            step = dict(step)
            name = step.pop("tool")
            fn = STEP_TOOLS.get(name) or STEP_TOOLS.get(name.removeprefix("buldozer_"))
            if fn is None:
                raise WorkspaceError(f"step {i}: unknown tool {name!r} ({', '.join(STEP_TOOLS)})")
            out = fn(ws, buldozer=inst.id, capture=False, **step)
            log.append({"step": i, "tool": name, **{k: v for k, v in out.data.items()
                                                    if k not in ("buldozer", "mode", "alive")}})
            if capture == "each":
                frames.append(cap.wait_stable(inst.link.hwnd))
                labels.append(f"{i}: {name} " + " ".join(f"{k}={v}" for k, v in step.items())[:40])
        r = Reply({"steps": log})
        if capture == "each" and frames:
            if inst.mode == "object":
                frames = _autocrop(frames)
            r.data.update(inst.status())
            return r.add_image(tile(frames, cols=min(4, len(frames)), labels=labels),
                               ws.out_path(f"{inst.id}_run_sheet"), max(ws.inline_max, 1536))
        if capture == "last":
            return _shot(ws, inst, "run", r)
        r.data.update(inst.status())
        return r


def _autocrop(frames, margin: float = 0.12):
    """Crop a set of same-sized frames to what stands out from the backdrop in any of them.

    The viewer draws a model against a sky that only changes from row to row, so a pixel belongs to
    the subject when it differs from its row's median colour.  Returns the frames unchanged when
    nothing (or nearly everything) stands out.
    """
    stack = np.stack([np.asarray(f, dtype=np.int16) for f in frames])
    row = np.median(stack, axis=2, keepdims=True)
    mask = (np.abs(stack - row).sum(axis=3) > 60).any(axis=0)
    h, w = mask.shape
    # a row or column counts only when a real share of it stands out, so small overlays
    # (the viewer's frame counter in a corner) do not stretch the crop
    ys = np.flatnonzero(mask.sum(axis=1) >= max(3, 0.02 * w))
    xs = np.flatnonzero(mask.sum(axis=0) >= max(3, 0.02 * h))
    if len(ys) < 8 or len(xs) < 8 or mask.mean() > 0.6:
        return list(frames)
    my, mx = int((ys[-1] - ys[0]) * margin) + 8, int((xs[-1] - xs[0]) * margin) + 8
    y0, y1 = max(0, ys[0] - my), min(h, ys[-1] + my + 1)
    x0, x1 = max(0, xs[0] - mx), min(w, xs[-1] + mx + 1)
    return [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in frames]


def check_animation(ws: Workspace, model: str, controller: str | None = None, steps: int = 5,
                    buldozer: str | None = None, crop: bool = True) -> Reply:
    """Show a model in Buldozer and sweep an animation controller across its range, returning one labelled
    sheet.  Without ``controller`` every controller of the model is swept (one row each).  ``crop`` trims
    the frames to the model, since the viewer's camera cannot be moved in object mode."""
    info = model_animations(ws, model).data
    ctls = [c for c in info["controllers"] if controller is None or c["controller"].lower() == controller.lower()]
    if not ctls:
        raise WorkspaceError(f"{model} has no controller {controller!r}; it has: "
                             f"{[c['controller'] for c in info['controllers']] or 'none'}")
    inst = ws.get(buldozer, "object")
    from ..buldozer import capture as cap
    frames, labels, ranges = [], [], {}
    t0 = time.perf_counter()
    with inst.lock:
        if inst.model != model:
            inst.link.show(ws.fs.read(model), name=model, wait=True)
            inst.model, inst.state = model, {}
        for c in ctls:
            for v in np.linspace(c["min"], c["max"], max(2, int(steps))):
                lo, hi = inst.link.set_controller(c["controller"], float(v))
                frames.append(cap.wait_stable(inst.link.hwnd))
                labels.append(f"{c['controller']} = {v:.2f}")
            ranges[c["controller"]] = [lo, hi]
            inst.link.set_controller(c["controller"], float(c["min"]))      # leave it at rest
    if crop:
        frames = _autocrop(frames)
    r = Reply({**inst.status(), "controllers": [c["controller"] for c in ctls], "reported_ranges": ranges,
               "frames": len(frames), "seconds": round(time.perf_counter() - t0, 1)})
    return r.add_image(tile(frames, cols=max(2, int(steps)), labels=labels),
                       ws.out_path("check_animation"), max(ws.inline_max, 1792))


def check_rtm(ws: Workspace, model: str, rtm: str, steps: int = 6, buldozer: str | None = None) -> Reply:
    """Show a model in Buldozer with a skeletal animation file and return its poses across the animation."""
    inst = ws.get(buldozer, "object")
    from ..buldozer import capture as cap
    frames, labels = [], []
    with inst.lock:
        if inst.model != model:
            inst.link.show(ws.fs.read(model), name=model, wait=True)
            inst.model, inst.state = model, {}
        inst.link.set_rtm(rtm)
        for p in np.linspace(0.0, 1.0, max(2, int(steps))):
            inst.link.set_phase(float(p))
            frames.append(cap.wait_stable(inst.link.hwnd))
            labels.append(f"phase {p:.2f}")
        inst.state["rtm"] = rtm
    return Reply({**inst.status(), "frames": len(frames)}).add_image(
        tile(frames, cols=min(6, len(frames)), labels=labels), ws.out_path("check_rtm"), max(ws.inline_max, 1792))


def compare(ws: Workspace, instances: list | None = None, steps: list | None = None) -> Reply:
    """Run the same steps on several Buldozers at once and return their windows side by side, labelled.
    Without steps it just captures them.  Use it for before/after or object-next-to-terrain views."""
    from concurrent.futures import ThreadPoolExecutor
    from ..buldozer import capture as cap
    insts = [ws.get(i) for i in (instances or list(ws.instances))]
    if not insts:
        raise WorkspaceError("no Buldozer is running")

    def one(inst):
        if steps:
            buldozer_run(ws, steps, buldozer=inst.id, capture="none")
        with inst.lock:
            return cap.wait_stable(inst.link.hwnd)
    with ThreadPoolExecutor(max_workers=len(insts)) as ex:
        frames = list(ex.map(one, insts))
    labels = [f"{i.id}: {i.model or i.world or i.mode}" for i in insts]
    return Reply({"instances": [i.status() for i in insts]}).add_image(
        tile(frames, cols=len(frames), labels=labels, cell_max=960), ws.out_path("compare"), max(ws.inline_max, 1920))


STEP_TOOLS.update({
    "show_model": buldozer_show_model, "set_controller": buldozer_set_controller, "set_rtm": buldozer_set_rtm,
    "environment": buldozer_environment, "load_world": buldozer_load_world, "camera": buldozer_camera,
    "edit_objects": buldozer_edit_objects,
})

#: name -> function, in the order the server lists them
TOOLS = {f.__name__: f for f in (
    mount, find_files, model_info, model_animations, world_info, height_at, objects_in_area,
    render_area, render_view, render_object, render_placed_object,
    buldozer_start, buldozer_stop, buldozer_list, buldozer_show_model, buldozer_set_controller, buldozer_set_rtm,
    buldozer_environment, buldozer_load_world, buldozer_camera, buldozer_edit_objects, buldozer_screenshot,
    buldozer_record, buldozer_run, check_animation, check_rtm, compare,
)}


def call(ws: Workspace, name: str, **arguments) -> Reply:
    """Run a tool by name."""
    try:
        fn = TOOLS[name]
    except KeyError:
        raise WorkspaceError(f"unknown tool {name!r}") from None
    return fn(ws, **arguments)
