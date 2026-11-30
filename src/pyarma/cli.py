"""``pyarma`` command line.  Heavy modules are imported only by the command that needs them."""
from __future__ import annotations

import argparse
import json
import sys
import time

_T0 = time.perf_counter()


def _add_fs_args(p):
    p.add_argument("--mount", action="append", default=[], metavar="PBO_OR_DIR",
                   help="mount a PBO file or a raw directory (repeatable; later mounts override earlier ones)")
    p.add_argument("--mount-dir", action="append", default=[], metavar="FOLDER",
                   help="mount every PBO in a folder, e.g. an Addons directory (repeatable)")
    p.add_argument("--root", default="auto",
                   help="directory mounted as the virtual P: root (default: PYARMA_DATA_ROOT or P:\\; 'none' to disable)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the on-disk cache")
    p.add_argument("--max-texture", type=int, default=None, metavar="PIXELS",
                   help="largest texture size uploaded (default 1024 for worlds, 4096 for single models); "
                        "smaller is faster on dense scenes")
    p.add_argument("--timings", action="store_true", help="print a timing breakdown")
    p.add_argument("--world-source", choices=["auto", "wrp", "tb"], default="auto",
                   help="for a world directory: 'auto' uses its .wrp when present (what the game loads), "
                        "'tb' the Terrain Builder exports (heightfield.asc, objects.txt)")
    p.add_argument("--no-foliage-colorize", action="store_true",
                   help="show DayZ tree crowns with their stored (orange/brown) textures instead of the "
                        "calibrated green approximation")


def _session(args, **kw):
    from .render.shots import ShotSession
    root = None if str(args.root).lower() == "none" else args.root
    if getattr(args, "world_source", "auto") != "auto":
        kw["world_source"] = args.world_source
    if getattr(args, "no_foliage_colorize", False):
        kw["colorize_foliage"] = False
    if getattr(args, "max_texture", None):
        kw["max_texture_size"] = args.max_texture
    return ShotSession(mounts=args.mount, mount_dirs=args.mount_dir, root=root, use_cache=not args.no_cache, **kw)


def _report(args, session, res, out):
    if args.timings:
        t = dict(res.timings)
        t["gpu_init"] = session.timings.get("gpu_init")
        t["world_load"] = session.timings.get("world_load")
        t["wall_since_import"] = time.perf_counter() - _T0
        print(json.dumps({"out": out, "timings": {k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in t.items()}, "stats": res.stats}, indent=1))
    else:
        print(out)
    errs = session.renderer.store.errors
    if errs:
        print(f"{len(errs)} asset(s) could not be loaded, e.g. {next(iter(errs.items()))}", file=sys.stderr)


def cmd_render_area(args):
    with _session(args) as s:
        res = s.area(args.world, args.center, args.radius, cam=args.cam, size=args.size, out=args.out,
                     boxes=args.boxes, objects=not args.no_objects, ids=bool(args.ids), depth=bool(args.depth))
        if args.ids:
            import numpy as np
            np.save(args.ids, res.ids)
        if args.depth:
            import numpy as np
            np.save(args.depth, res.depth)
        _report(args, s, res, args.out)
    return 0


def cmd_shot_terrain(args):
    with _session(args) as s:
        res = s.terrain(args.world, args.campos, args.lookat, fov=args.fov, up=args.up, size=args.size,
                        out=args.out, sun=args.sun, time_of_day=args.time, max_distance=args.max_distance,
                        boxes=args.boxes, objects=not args.no_objects)
        _report(args, s, res, args.out)
    return 0


def cmd_shot_object(args):
    with _session(args, max_texture_size=4096) as s:
        res = s.object(args.model, args.campos, args.lookat, fov=args.fov, up=args.up, size=args.size,
                       out=args.out, lod=args.lod, wireframe=args.wireframe, textures=not args.no_textures,
                       sun=args.sun, time_of_day=args.time)
        _report(args, s, res, args.out)
    return 0


def cmd_shot_batch(args):
    with _session(args) as s:
        if args.shots == "-":
            # server mode: one JSON shot per input line, one JSON record per output line
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = s.batch([json.loads(line)], out_dir=args.out_dir)[0]
                except ValueError as e:
                    rec = {"ok": False, "error": f"bad JSON: {e}"}
                print(json.dumps(rec, default=float), flush=True)
            return 0
        t = time.perf_counter()
        records = s.batch(args.shots, out_dir=args.out_dir,
                          progress=(lambda r: print(f"[{r['index']}] {r.get('out')} "
                                                    f"{'ok' if r['ok'] else r.get('error')} {r['seconds']:.3f}s"))
                          if not args.quiet else None)
        total = time.perf_counter() - t
        ok = sum(r["ok"] for r in records)
        print(f"{ok}/{len(records)} shots in {total:.2f}s ({total / max(1, len(records)):.3f}s per shot)")
        if args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=1, default=float)
        return 0 if ok == len(records) else 1


def cmd_view_terrain(args):
    from .render.viewer import view_terrain
    with _session(args, eager_gpu=False) as s:
        view_terrain(s, args.world, campos=args.campos, lookat=args.lookat, size=args.size, frames=args.frames)
    return 0


def cmd_view_object(args):
    from .render.viewer import view_object
    with _session(args, eager_gpu=False, max_texture_size=4096) as s:
        view_object(s, args.model, size=args.size, frames=args.frames)
    return 0


def cmd_cache_build(args):
    from .render import cache
    with _session(args, eager_gpu=False) as s:
        t = time.perf_counter()
        world = cache.load_world(args.world, source=args.world_source)
        print(f"world: {len(world.objects)} objects, {len(world.models)} models ({time.perf_counter() - t:.1f}s)")
        sat = world.meta.get("satellite")
        if sat:
            t = time.perf_counter()
            cache.Satellite(sat).build_mips()
            print(f"satellite mips: {sat} ({time.perf_counter() - t:.1f}s)")
        store = s.renderer.store
        t = time.perf_counter()
        r = store.prewarm(model_paths=world.models)
        print(f"models: built {r['built']} of {r['jobs']} missing ({time.perf_counter() - t:.1f}s)")
        t = time.perf_counter()
        from .render.renderer import section_textures
        textures = set()
        for m in world.models:
            gm = store.model(m)
            for lod in gm.lods:
                for sec in lod.sections:
                    textures.update(section_textures(sec))
        r = store.prewarm(texture_paths=sorted(textures))
        print(f"textures: built {r['built']} of {r['jobs']} missing ({time.perf_counter() - t:.1f}s)")
        if store.errors:
            print(f"{len(store.errors)} asset(s) failed:")
            for k, v in list(store.errors.items())[:20]:
                print(f"  {k}: {v}")
    return 0


def cmd_cache_info(args):
    from .render import cache
    d = cache.cache_dir()
    files = [p for p in d.rglob("*") if p.is_file()]
    print(f"{d}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
    if args.clear:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        print("cleared")
    return 0


def cmd_info(args):
    from .render.shots import build_fs
    root = None if str(args.root).lower() == "none" else args.root
    fs = build_fs(args.mount, args.mount_dir, root)
    path = args.path
    low = path.lower()
    if low.endswith(".pbo"):
        from .core.pbo import Pbo
        b = Pbo(path)
        print(f"prefix={b.prefix!r} entries={len(b)} properties={b.properties}")
        for e in b.entries[:args.limit]:
            print(f"  {e.size:>10} {'packed ' if e.packed else '       '}{e.name}")
    elif low.endswith(".p3d"):
        m = fs.read_model(path)
        from .core.p3d import lod_kind
        print(f"{m.format} v{m.version}, {len(m.resolutions)} LODs, centre {m.bounding_center.tolist()}")
        for i, r in enumerate(m.resolutions):
            lod = m.lods[i]
            print(f"  [{i}] {r:<12g} {lod_kind(r):<16} verts={lod.vertex_count:<6} tris={lod.triangle_count:<6} "
                  f"sections={len(lod.sections)}")
    elif low.endswith((".paa", ".pac")):
        t = fs.read_texture(path)
        print(f"{t.format_name} {t.width}x{t.height}, {len(t.mipmaps)} mips, tags={sorted(t.tags)}")
    elif low.endswith(".wrp"):
        from .core import wrp
        w = wrp.read_wrp(fs.os_path(path) or path)
        print(f"{w.meta.get('format')} grid={w.grid_size} cell={w.cell_size} objects={len(w.objects)} "
              f"models={len(w.models)} heights={float(w.heights.min())}..{float(w.heights.max())}")
    else:
        c = fs.read_config(path)
        print(json.dumps(c.to_dict(), indent=1)[:args.limit * 200])
    fs.close()
    return 0


def _vec3(p, name, required=True, **kw):
    p.add_argument(name, nargs=3, type=float, metavar=("X", "Y", "Z"), required=required, **kw)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pyarma", description="Real Virtuality file formats and headless renders")
    sub = ap.add_subparsers(dest="cmd", required=True)

    render = sub.add_parser("render", help="render map areas").add_subparsers(dest="what", required=True)
    p = render.add_parser("area", help="render the area around a point")
    p.add_argument("--world", required=True, help="WRP file or Terrain Builder project directory")
    p.add_argument("--center", nargs=2, type=float, required=True, metavar=("X", "Z"))
    p.add_argument("--radius", type=float, default=300.0)
    p.add_argument("--cam", choices=["top", "oblique"], default="top")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--out", required=True)
    p.add_argument("--boxes", action="store_true", help="draw objects as bounding boxes")
    p.add_argument("--no-objects", action="store_true")
    p.add_argument("--ids", metavar="NPY", help="also save the object-id buffer")
    p.add_argument("--depth", metavar="NPY", help="also save the depth buffer")
    _add_fs_args(p)
    p.set_defaults(func=cmd_render_area)

    shot = sub.add_parser("shot", help="headless screenshots").add_subparsers(dest="what", required=True)
    p = shot.add_parser("terrain", help="screenshot of a world")
    p.add_argument("--world", required=True)
    _vec3(p, "--campos")
    _vec3(p, "--lookat")
    p.add_argument("--fov", type=float, default=60.0)
    _vec3(p, "--up", required=False, default=[0.0, 1.0, 0.0])
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--time", type=float, help="time of day in hours (sets the sun)")
    p.add_argument("--sun", nargs=2, type=float, metavar=("AZIMUTH", "ELEVATION"))
    p.add_argument("--max-distance", type=float, default=3000.0)
    p.add_argument("--boxes", action="store_true")
    p.add_argument("--no-objects", action="store_true")
    p.add_argument("--out", required=True)
    _add_fs_args(p)
    p.set_defaults(func=cmd_shot_terrain)

    p = shot.add_parser("object", help="screenshot of one model")
    p.add_argument("--model", required=True, help="game path, OS path, or path inside a mounted PBO")
    _vec3(p, "--campos", required=False)
    _vec3(p, "--lookat", required=False)
    p.add_argument("--fov", type=float, default=40.0)
    _vec3(p, "--up", required=False, default=[0.0, 1.0, 0.0])
    p.add_argument("--size", default="1280x960")
    p.add_argument("--lod", type=int, default=0)
    p.add_argument("--wireframe", action="store_true")
    p.add_argument("--no-textures", action="store_true")
    p.add_argument("--time", type=float)
    p.add_argument("--sun", nargs=2, type=float, metavar=("AZIMUTH", "ELEVATION"))
    p.add_argument("--out", required=True)
    _add_fs_args(p)
    p.set_defaults(func=cmd_shot_object)

    p = shot.add_parser("batch", help="many shots in one process from a JSON or CSV list")
    p.add_argument("shots", help="JSON or CSV file")
    p.add_argument("--out-dir", help="directory for relative 'out' paths")
    p.add_argument("--report", help="write per-shot timings/stats as JSON")
    p.add_argument("--quiet", action="store_true")
    _add_fs_args(p)
    p.set_defaults(func=cmd_shot_batch)

    view = sub.add_parser("view", help="interactive viewers").add_subparsers(dest="what", required=True)
    p = view.add_parser("terrain", help="free-fly over a world")
    p.add_argument("--world", required=True)
    _vec3(p, "--campos", required=False)
    _vec3(p, "--lookat", required=False)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)
    _add_fs_args(p)
    p.set_defaults(func=cmd_view_terrain)
    p = view.add_parser("object", help="orbit around a model")
    p.add_argument("--model", required=True)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--frames", type=int, default=0, help=argparse.SUPPRESS)
    _add_fs_args(p)
    p.set_defaults(func=cmd_view_object)

    cache = sub.add_parser("cache", help="manage the on-disk cache").add_subparsers(dest="what", required=True)
    p = cache.add_parser("build", help="prewarm the cache for a world (models, textures, satellite mips)")
    p.add_argument("--world", required=True)
    _add_fs_args(p)
    p.set_defaults(func=cmd_cache_build)
    p = cache.add_parser("info", help="show (or clear) the cache directory")
    p.add_argument("--clear", action="store_true")
    p.set_defaults(func=cmd_cache_info)

    p = sub.add_parser("info", help="describe a .p3d / .paa / .pbo / .wrp / config file")
    p.add_argument("path")
    p.add_argument("--limit", type=int, default=40)
    _add_fs_args(p)
    p.set_defaults(func=cmd_info)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd in ("shot", "render"):
        # start creating the GPU device before the heavy imports and the data load
        from .render import _device
        _device.start_async()
    code = int(args.func(args) or 0)
    if argv is None and args.cmd in ("shot", "render"):
        # One-shot commands: everything is written and closed by now.  Skipping the interpreter
        # and GPU-driver teardown saves a noticeable slice of a ~1 s process.
        import os
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
