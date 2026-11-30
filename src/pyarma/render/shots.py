"""Headless screenshots: one-off shots and batches that reuse the GPU device.

Python API::

    from pyarma.render.shots import ShotSession
    with ShotSession(mounts=[r"D:\\...\\Addons"]) as s:
        s.terrain(r"P:\\ngs\\isoladicapraia", campos=(5200, 380, 8700), lookat=(5290, 262, 8960), out="a.png")
        s.object(r"dz\\structures\\residential\\houses\\house_1w01.p3d", out="b.png")
        s.batch([{"kind": "terrain", ...}, {"kind": "object", ...}])

Starting a session kicks off GPU initialisation on a background thread, so
the world/model data loads while the device is being created.
"""
from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from .camera import Camera, sun_direction

__all__ = ["ShotSession", "build_fs", "sun_from_time", "load_shot_list"]


def build_fs(mounts=(), mount_dirs=(), root="auto"):
    """File system for the tools: data root first, then ``mounts`` in order (later wins).

    ``mounts`` entries are PBO files or raw directories; ``mount_dirs`` are
    folders whose PBOs are all mounted.  ``root`` is the virtual P: drive
    (``"auto"`` = ``PYARMA_DATA_ROOT`` or ``P:\\`` if it exists; ``None`` = none).
    """
    from ..core.vfs import FileSystem
    fs = FileSystem()
    for d in filter(None, os.environ.get("PYARMA_PBO_DIRS", "").split(os.pathsep)):
        if os.path.isdir(d):
            fs.mount_pbo_dir(d, priority=-1)
    if root == "auto":
        root = os.environ.get("PYARMA_DATA_ROOT", "P:\\")
    if root and os.path.isdir(root):
        fs.mount_dir(root)
    for d in mount_dirs:
        fs.mount_pbo_dir(d)
    for m in mounts:
        if os.path.isdir(m):
            fs.mount_dir(m)
        else:
            fs.mount_pbo(m)
    return fs


def sun_from_time(hour: float) -> np.ndarray:
    """Rough sun direction for a time of day (6 = sunrise in the east, 12 = high in the south)."""
    t = (float(hour) - 6.0) / 12.0
    elevation = max(4.0, 62.0 * math.sin(math.pi * min(max(t, 0.0), 1.0)))
    return sun_direction(azimuth_deg=90.0 + 180.0 * t, elevation_deg=elevation)


def _parse_size(size):
    if isinstance(size, str):
        w, _, h = size.lower().partition("x")
        return int(w), int(h)
    return int(size[0]), int(size[1])


def _vec(v, n=3):
    if v is None:
        return None
    if isinstance(v, str):
        v = v.replace(",", " ").split()
    out = [float(x) for x in v]
    if len(out) != n:
        raise ValueError(f"expected {n} numbers, got {v!r}")
    return out


def load_shot_list(path) -> list[dict]:
    """Read a batch file: JSON (list of shots, or ``{"defaults": {...}, "shots": [...]}``) or CSV.

    CSV columns: ``kind,world,model,campos,lookat,fov,up,size,out,lod,time,...`` where vectors
    are written as ``"x y z"``.
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8-sig") as f:
            rows = [{k.strip(): v.strip() for k, v in row.items() if k and v not in (None, "")}
                    for row in csv.DictReader(f)]
        return rows
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        defaults = data.get("defaults", {})
        return [{**defaults, **s} for s in data.get("shots", [])]
    return list(data)


class ShotSession:
    """Holds one GPU device, one file system and the loaded data across many shots."""

    def __init__(self, fs=None, *, mounts=(), mount_dirs=(), root="auto", use_cache: bool = True,
                 max_texture_size: int = 1024, eager_gpu: bool = True, colorize_foliage: bool = True,
                 world_source: str = "auto"):
        from .renderer import Renderer
        self.t_start = time.perf_counter()
        self._gpu = None
        self._gpu_error = None
        self._gpu_thread = None
        self.timings: dict = {}
        if eager_gpu:
            self._gpu_thread = threading.Thread(target=self._init_gpu, daemon=True)
            self._gpu_thread.start()
        self._own_fs = fs is None
        self.fs = fs if fs is not None else build_fs(mounts, mount_dirs, root)
        self.renderer = Renderer(self.fs, gpu=None, use_cache=use_cache, max_texture_size=max_texture_size,
                                 colorize_foliage=colorize_foliage)
        self._world_path = None
        #: which files a world *directory* is loaded from: "auto" (its .wrp if present), "tb", "wrp"
        self.world_source = world_source

    def _init_gpu(self):
        try:
            from . import _device
            from .renderer import Gpu
            t = time.perf_counter()
            self._gpu = Gpu(request=_device.take_pending())
            self.timings["gpu_init"] = max(time.perf_counter() - t, self._gpu.init_seconds)
        except Exception as e:      # noqa: BLE001 - re-raised on the calling thread
            self._gpu_error = e

    def _ensure_gpu(self):
        if self.renderer.gpu is None:
            if self._gpu_thread is None:
                self._init_gpu()
            else:
                self._gpu_thread.join()
            if self._gpu_error is not None:
                raise self._gpu_error
            self.renderer.gpu = self._gpu
        self.renderer.ensure_gpu()

    def close(self):
        if self._own_fs:
            self.fs.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- shots ------------------------------------------------------------------
    def _world(self, world):
        key = (os.path.normcase(os.path.abspath(str(world))), self.world_source)
        if key != self._world_path:
            t = time.perf_counter()
            self.renderer.load_world(world, source=self.world_source)
            self.timings["world_load"] = time.perf_counter() - t
            self._world_path = key

    def terrain(self, world, campos=None, lookat=None, *, fov: float = 60.0, up=(0.0, 1.0, 0.0),
                size=(1920, 1080), out=None, sun=None, time_of_day: float | None = None,
                max_distance: float = 3000.0, camera: Camera | None = None, ids: bool = False,
                depth: bool = False, **render_kw):
        """Screenshot of a world from ``campos`` looking at ``lookat`` (or an explicit ``camera``)."""
        t0 = time.perf_counter()
        size = _parse_size(size)
        self._world(world)
        t1 = time.perf_counter()
        self._ensure_gpu()
        t2 = time.perf_counter()
        if camera is None:
            campos, lookat = _vec(campos), _vec(lookat)
            dist = float(np.linalg.norm(np.subtract(lookat, campos)))
            camera = Camera(position=campos, target=lookat, up=_vec(up), fov=float(fov),
                            near=0.5, far=max(float(max_distance), dist * 1.2))
        if time_of_day is not None:
            sun = sun_from_time(float(time_of_day))
        elif sun is not None and len(sun) == 2:
            sun = sun_direction(float(sun[0]), float(sun[1]))
        res = self.renderer.render(camera, size, sun=sun, max_distance=None if camera.is_ortho else max_distance,
                                   ids=ids, depth=depth, **render_kw)
        t3 = time.perf_counter()
        if out:
            res.save(out)
        t4 = time.perf_counter()
        res.timings.update(data_load=t1 - t0, gpu_wait=t2 - t1, render=t3 - t2, png_write=t4 - t3, shot_total=t4 - t0)
        return res

    def area(self, world, center, radius: float, *, cam: str = "top", size=(1920, 1080), out=None, **kw):
        """Render the area around ``center`` (x, z): ``cam`` is ``"top"`` or ``"oblique"``."""
        size = _parse_size(size)
        self._world(world)
        cx, cz = float(center[0]), float(center[1])
        aspect = size[0] / size[1]
        w = self.renderer.world
        if cam == "top":
            top = float(np.max(w.heights)) + 1500.0
            camera = Camera.top_down(cx, cz, float(radius), aspect, altitude=top)
        else:
            ground = float(w.height_at(cx, cz))
            camera = Camera.oblique([cx, ground, cz], float(radius), aspect,
                                    azimuth_deg=kw.pop("azimuth", 215.0), elevation_deg=kw.pop("elevation", 35.0))
        kw.setdefault("max_distance", camera.far)
        return self.terrain(world, camera=camera, size=size, out=out, **kw)

    def object(self, model, campos=None, lookat=None, *, fov: float = 40.0, up=(0.0, 1.0, 0.0),
               size=(1280, 960), out=None, lod: int = 0, wireframe: bool = False, textures: bool = True,
               sun=None, time_of_day: float | None = None, ids: bool = False, depth: bool = False):
        """Screenshot of one model.  Without ``campos``/``lookat`` the camera frames the whole model."""
        from .renderer import section_textures
        t0 = time.perf_counter()
        size = _parse_size(size)
        gm = self.renderer.store.model(str(model))
        if gm.missing and str(model) in self.renderer.store.errors:
            raise FileNotFoundError(f"{model}: {self.renderer.store.errors[str(model)]}")
        # touch the textures while the GPU is still initialising
        if gm.lods:
            for sec in gm.lods[max(0, min(int(lod), len(gm.lods) - 1))].sections:
                if textures:
                    for t in section_textures(sec):
                        self.renderer.store.texture(t)
        t1 = time.perf_counter()
        self._ensure_gpu()
        t2 = time.perf_counter()
        camera = None
        if campos is not None and lookat is not None:
            campos, lookat = _vec(campos), _vec(lookat)
            dist = float(np.linalg.norm(np.subtract(lookat, campos)))
            camera = Camera(position=campos, target=lookat, up=_vec(up), fov=float(fov),
                            near=max(0.005, dist * 0.002), far=dist + gm.radius * 4 + 10.0)
        if time_of_day is not None:
            sun = sun_from_time(float(time_of_day))
        elif sun is not None and len(sun) == 2:
            sun = sun_direction(float(sun[0]), float(sun[1]))
        res = self.renderer.render_model(str(model), camera, size, lod=int(lod), wireframe=wireframe,
                                         textures=textures, sun=sun, ids=ids, depth=depth)
        t3 = time.perf_counter()
        if out:
            res.save(out)
        t4 = time.perf_counter()
        res.timings.update(data_load=t1 - t0, gpu_wait=t2 - t1, render=t3 - t2, png_write=t4 - t3, shot_total=t4 - t0)
        return res

    def shot(self, spec: dict, out_dir=None):
        """Run one shot described by a dict (the batch/JSON form)."""
        s = dict(spec)
        kind = s.pop("kind", None) or ("object" if "model" in s else "terrain")
        out = s.pop("out", None)
        if out and out_dir and not os.path.isabs(out):
            out = os.path.join(out_dir, out)
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        for k in ("fov", "max_distance", "time_of_day", "radius"):
            if k in s:
                s[k] = float(s[k])
        if "time" in s:
            s["time_of_day"] = float(s.pop("time"))
        for k in ("lod",):
            if k in s:
                s[k] = int(s[k])
        for k in ("wireframe", "textures", "ids", "depth", "boxes", "objects", "terrain"):
            if k in s and isinstance(s[k], str):
                s[k] = s[k].lower() in ("1", "true", "yes", "on")
        if "sun" in s:
            parts = s["sun"].replace(",", " ").split() if isinstance(s["sun"], str) else list(s["sun"])
            s["sun"] = [float(x) for x in parts]
        if kind == "object":
            return self.object(s.pop("model"), s.pop("campos", None), s.pop("lookat", None), out=out, **s)
        if kind == "area":
            return self.area(s.pop("world"), _vec(s.pop("center"), 2), s.pop("radius"), out=out, **s)
        return self.terrain(s.pop("world"), s.pop("campos"), s.pop("lookat"), out=out, **s)

    def batch(self, shots, out_dir=None, progress=None) -> list[dict]:
        """Run many shots in this process.  Returns one record per shot (timings, stats, error)."""
        if isinstance(shots, (str, os.PathLike)):
            shots = load_shot_list(shots)
        records = []
        for i, spec in enumerate(shots):
            t = time.perf_counter()
            rec = {"index": i, "out": spec.get("out")}
            try:
                res = self.shot(spec, out_dir)
                rec.update(ok=True, seconds=time.perf_counter() - t, timings=res.timings, stats=res.stats)
            except Exception as e:      # noqa: BLE001 - one bad shot must not stop the batch
                rec.update(ok=False, seconds=time.perf_counter() - t, error=f"{type(e).__name__}: {e}")
            records.append(rec)
            if progress:
                progress(rec)
        return records
