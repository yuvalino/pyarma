"""Timing benchmark for headless shots (not a test: prints and records numbers).

    python benchmarks/shots.py [--world P:\\ngs\\isoladicapraia] [--model dz\\...\\house_1w01.p3d]
                               [--skip-cold] [--write benchmarks/RESULTS.md]

Measures, each in a *fresh process* (total wall time as a user would see it):

* object shot and terrain shot with a cold cache (temporary, empty cache directory);
* the same with a warm cache (median of several runs);
* batch mode: many shots in one process, cost per shot.

The breakdown (GPU init, data load, render, PNG write) comes from ``--timings``; "start-up" is
whatever is left of the wall time: interpreter start, imports and process exit.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time


def run_cli(args, env=None):
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-m", "pyarma.cli", *args], capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t
    if res.returncode != 0:
        raise SystemExit(f"command failed: {args}\n{res.stderr[-2000:]}")
    return wall, res.stdout


def shot(kind_args, out, env=None):
    wall, stdout = run_cli(["shot", *kind_args, "--out", out, "--timings"], env)
    info = json.loads(stdout[stdout.index("{"):])
    t = info["timings"]
    row = {
        "wall": wall,
        "gpu_init": t.get("gpu_init") or 0.0,
        "data_load": t.get("data_load") or 0.0,
        "render": t.get("render") or 0.0,
        "png_write": t.get("png_write") or 0.0,
    }
    # GPU init runs on a background thread, overlapping the data load
    in_shot = t.get("shot_total") or 0.0
    row["startup_imports_exit"] = max(0.0, wall - in_shot)
    row["stats"] = info["stats"]
    return row


def median_rows(rows):
    keys = [k for k in rows[0] if k != "stats"]
    return {k: statistics.median(r[k] for r in rows) for k in keys}


def fmt(row):
    return (f"{row['wall']:.2f} s wall  (start-up/imports/exit {row['startup_imports_exit']:.2f}, "
            f"GPU init {row['gpu_init']:.2f}, data load {row['data_load']:.2f}, render {row['render']:.2f}, "
            f"PNG {row['png_write']:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default=r"P:\ngs\isoladicapraia")
    ap.add_argument("--model", default=r"dz\structures\residential\houses\house_1w01.p3d")
    ap.add_argument("--campos", nargs=3, default=["5100", "330", "8750"])
    ap.add_argument("--lookat", nargs=3, default=["5290", "262", "8960"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--skip-cold", action="store_true")
    ap.add_argument("--write", help="write a Markdown report here")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="pyarma_bench_")
    obj = ["object", "--model", a.model]
    ter = ["terrain", "--world", a.world, "--campos", *a.campos, "--lookat", *a.lookat]
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    gpu = ""
    try:
        import wgpu
        os.environ.setdefault("WGPU_BACKEND_TYPE", "Vulkan" if sys.platform == "win32" else "")
        if not os.environ["WGPU_BACKEND_TYPE"]:
            del os.environ["WGPU_BACKEND_TYPE"]
        info = wgpu.gpu.request_adapter_sync(power_preference="high-performance").info
        gpu = f"{info['device']} ({info['backend_type']})"
    except Exception as e:      # noqa: BLE001
        gpu = f"unknown ({e})"
    say("# pyarma shot timings")
    say()
    say(f"- date: {time.strftime('%Y-%m-%d')}, Python {platform.python_version()}, {platform.platform()}")
    say(f"- GPU: {gpu}")
    say(f"- object: `{a.model}` at 1280x960; terrain: `{a.world}` at 1920x1080, "
        f"camera {' '.join(a.campos)} -> {' '.join(a.lookat)}, view distance 3000 m")
    say()

    if not a.skip_cold:
        cold_env = dict(os.environ, PYARMA_CACHE_DIR=os.path.join(tmp, "cold_cache"))
        say("## Cold cache (empty cache directory, one run)")
        say()
        r = shot(obj, os.path.join(tmp, "cold_obj.png"), cold_env)
        say(f"- object shot: {fmt(r)}")
        r = shot(ter, os.path.join(tmp, "cold_ter.png"), cold_env)
        say(f"- terrain shot: {fmt(r)} - {r['stats'].get('object_models')} models, "
            f"{r['stats'].get('objects_drawn')} objects; includes building the satellite mip pyramid")
        say()

    say(f"## Warm cache (median of {a.runs} fresh processes)")
    say()
    shot(obj, os.path.join(tmp, "w.png"))
    shot(ter, os.path.join(tmp, "w.png"))
    r_obj = median_rows([shot(obj, os.path.join(tmp, "w.png")) for _ in range(a.runs)])
    r_ter_rows = [shot(ter, os.path.join(tmp, "w.png")) for _ in range(a.runs)]
    r_ter = median_rows(r_ter_rows)
    st = r_ter_rows[0]["stats"]
    say(f"- object shot: {fmt(r_obj)}  - target < 1 s: {'met' if r_obj['wall'] < 1.0 else 'NOT met'}")
    say(f"- terrain shot: {fmt(r_ter)}  - target < 2 s: {'met' if r_ter['wall'] < 2.0 else 'NOT met'}")
    say(f"  ({st.get('objects_drawn')} objects of {st.get('object_models')} models, "
        f"{st.get('object_triangles')} object triangles, {st.get('terrain_chunks')} terrain chunks)")
    say()

    say(f"## Batch mode ({a.batch} terrain + {a.batch} object shots in one process)")
    say()
    import math
    shots = []
    cx, cy, cz = (float(v) for v in a.lookat)
    for i in range(a.batch):
        ang = 2 * math.pi * i / a.batch
        shots.append({"kind": "terrain", "world": a.world, "out": f"t{i:02d}.png",
                      "campos": [cx + 320 * math.sin(ang), cy + 90, cz + 320 * math.cos(ang)],
                      "lookat": [cx, cy, cz]})
    for i in range(a.batch):
        ang = 2 * math.pi * i / a.batch
        shots.append({"kind": "object", "model": a.model, "out": f"o{i:02d}.png",
                      "campos": [22 * math.sin(ang), 9, -2.5 + 22 * math.cos(ang)], "lookat": [0, 3, -2.5]})
    spec = os.path.join(tmp, "shots.json")
    with open(spec, "w", encoding="utf-8") as f:
        json.dump(shots, f)
    report = os.path.join(tmp, "report.json")
    wall, _ = run_cli(["shot", "batch", spec, "--out-dir", os.path.join(tmp, "batch"), "--report", report, "--quiet"])
    with open(report, encoding="utf-8") as f:
        recs = json.load(f)
    ok = [r for r in recs if r["ok"]]
    t_ter = [r["seconds"] for r in ok[:a.batch]]
    t_obj = [r["seconds"] for r in ok[a.batch:]]
    say(f"- whole process: {wall:.2f} s for {len(ok)}/{len(recs)} shots = {wall / len(recs):.3f} s per shot overall")
    say(f"- terrain shots (1920x1080): first {t_ter[0]:.3f} s, median of the rest {statistics.median(t_ter[1:]):.3f} s")
    say(f"- object shots (1280x960): first {t_obj[0]:.3f} s, median of the rest {statistics.median(t_obj[1:]):.3f} s")
    med = statistics.median(t_ter[1:] + t_obj[1:])
    say(f"- target well under 0.5 s per shot: {'met' if med < 0.25 else 'NOT met'}")
    say()
    if a.write:
        with open(a.write, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {a.write}")


if __name__ == "__main__":
    main()
