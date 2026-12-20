"""Regenerate the Buldozer showcase in ``examples/buldozer/``.

Drives the real viewer through both links (``pyarma.buldozer``) using vanilla data only and
writes PNG pictures (long side <= 1280 px), one GIF and ``manifest.json`` (title, caption, API
calls and timings per picture).  The viewers run in the background: nothing appears on screen.

Running this starts the real viewer (twice at one point).  The viewer takes the keyboard focus
for a moment when it starts, and with ``--allow-focus`` it also moves the mouse pointer while it
loads; without that flag some steps can time out or show untextured models (see
docs/formats/buldozer.md, "Background mode").

    .venv\\Scripts\\python tools\\buldozer_demo.py [--out examples/buldozer] [--only model|terrain]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from pyarma.buldozer import BuldozerConfig, ObjectLink, TerrainLink, capture
from pyarma.core.wrp import read_wrp

HOUSE = r"dz\structures\residential\houses\house_1w01.p3d"
GARAGE = r"dz\structures\industrial\garages\garage_row_big.p3d"
GALLERY = [HOUSE, r"dz\structures\residential\houses\house_2w01.p3d", GARAGE,
           r"dz\structures\specific\churches\church2_1.p3d", r"dz\structures\wrecks\vehicles\wreck_bmp1.p3d",
           r"dz\structures\military\houses\mil_barracks1.p3d"]
WORLD = r"DZ\worlds\chernarusplus\world\ChernarusPlus.wrp"
WORLD_CLASS = "ChernarusPlus"
CENTRE = (6100.0, 7700.0)            # Stary Sobor


class Showcase:
    def __init__(self, out: Path):
        self.out = out
        self.entries: list[dict] = []
        out.mkdir(parents=True, exist_ok=True)

    def add(self, name: str, image, title: str, caption: str, calls: list[str], seconds: float, **extra) -> None:
        if isinstance(image, np.ndarray):
            capture.save_png(capture.resize(image, 1280), self.out / name)
        self.entries.append({"file": name, "title": title, "caption": caption, "api": calls,
                             "seconds": round(seconds, 2), **extra})
        print(f"  {name}: {title} ({seconds:.1f} s)", flush=True)

    def write(self, **meta) -> None:
        (self.out / "manifest.json").write_text(json.dumps({**meta, "images": self.entries}, indent=2), encoding="utf-8")


def crop(img, frac=0.62):
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y, x = (h - ch) // 2, (w - cw) // 2
    return img[y:y + ch, x:x + cw]


def model_part(show: Showcase, cfg: BuldozerConfig, timings: dict) -> None:
    t0 = time.monotonic()
    link = ObjectLink(cfg)
    link.launch()
    try:
        link.wait_ready(120)
        timings["model_link_ready_seconds"] = round(link.ready_time, 2)
        first = link.show(HOUSE)
        img = link.screenshot(stable=True)
        timings["first_model_seconds"] = round(first, 2)
        show.add("01_model_first_frame.png", img, "A vanilla model in the viewer",
                 "The viewer was started in model mode in the background and sent house_1w01.p3d through shared "
                 "memory; this is its window captured with PrintWindow while invisible and off the task bar.",
                 ["ObjectLink(cfg).launch()", "wait_ready()", f"show({HOUSE!r})", "screenshot(stable=True)"],
                 time.monotonic() - t0, capture_method=capture.method_for(link.hwnd))

        t = time.monotonic()
        frames, labels, each = [], [], []
        for m in GALLERY:
            if not (cfg.workdir / m).exists():
                continue
            each.append(link.show(m))
            frames.append(link.screenshot(stable=True))
            labels.append(Path(m).stem)
        timings["model_swap_seconds"] = [round(v, 2) for v in each]
        show.add("02_model_gallery.png", capture.contact_sheet(frames, 3, labels, cell=640),
                 "Swapping models", "Six vanilla models shown one after another in the same viewer; each swap "
                 "returns when the viewer reports the model on screen.",
                 ["show(path) for each model", "screenshot(stable=True)", "capture.contact_sheet(frames, 3, labels)"],
                 time.monotonic() - t)

        t = time.monotonic()
        link.show(GARAGE)
        names = sorted(link.controllers)
        frames, labels = [], []
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            for n in names:
                link.set_controller(n, v)
            time.sleep(0.3)
            frames.append(crop(link.screenshot(stable=True)))
            labels.append(f"all doors = {v:.2f}")
        show.add("03_controller_sweep.png", capture.contact_sheet(frames, 5, labels, cell=512),
                 "Animation controllers", "The garage's door controllers, read from the binarized model's own "
                 f"animation table ({', '.join(names)}), swept from closed to open.",
                 ["link.controllers", "set_controller(name, value)", "screenshot(stable=True)"],
                 time.monotonic() - t, controllers=link.controllers)

        t = time.monotonic()
        link.show(HOUSE)
        frames, labels = [], []
        for hour in (6, 8, 10, 12, 14, 16, 18):
            link.set_environment(time=f"{hour:02d}:00")
            time.sleep(0.4)
            frames.append(crop(link.screenshot(stable=True)))
            labels.append(f"{link.environment().clock[:5]}")
        show.add("04_time_of_day.png", capture.contact_sheet(frames, 7, labels, cell=400),
                 "Time of day", "The same house from 06:00 to 18:00; the labels are the time the viewer reports "
                 "back.  Night is refused: without a landscape the viewer crashes when the sun is down.",
                 ["set_environment(time='HH:00')", "environment().clock"], time.monotonic() - t)

        t = time.monotonic()
        link.set_environment(time="12:00")
        frames, labels = [], []
        for label, kw in (("clear", dict(overcast=0.0, fog=0.0, eye_accom=1.0)), ("overcast 1.0", dict(overcast=1.0)),
                          ("fog 0.9", dict(overcast=0.0, fog=0.9)), ("exposure 0.3", dict(fog=0.0, eye_accom=0.3))):
            link.set_environment(**kw)
            time.sleep(1.5)
            frames.append(link.screenshot(stable=True))
            labels.append(label)
        link.set_environment(overcast=0.0, fog=0.0, eye_accom=1.0)
        show.add("05_weather.png", capture.contact_sheet(frames, 4, labels, cell=640),
                 "Weather and exposure", "Overcast, fog and eye accommodation set one at a time at noon.",
                 ["set_environment(overcast=, fog=, eye_accom=)"], time.monotonic() - t)

        t = time.monotonic()
        link.show(GARAGE)
        for n in names:
            link.set_controller(n, 0.0)
        time.sleep(0.5)
        rec = link.recorder(fps=10, max_size=640).start()
        for i in range(21):
            for n in names:
                link.set_controller(n, i / 20)
            time.sleep(0.1)
        time.sleep(0.3)
        recording = rec.stop()
        written = recording.save(show.out / "06_recording_doors.gif")
        show.add(written.name, None, "A short recording",
                 f"{len(recording)} frames over {recording.duration:.1f} s while the garage doors open, written as "
                 "a GIF (ffmpeg is not installed; an MP4 is written when it is).",
                 ["rec = link.recorder(fps=10, max_size=640).start()", "set_controller(...)", "rec.stop().save(path)"],
                 time.monotonic() - t, frames=len(recording))
        show.add("07_recording_sheet.png", recording.sheet(8, 4), "The recording as a frame sheet",
                 "Eight frames spread over the recording, labelled with their capture time.",
                 ["Recording.sheet(8, 4)"], 0.0)
        timings["model_link_disturbance"] = link.disturbance()
    finally:
        link.close()
    timings["model_part_seconds"] = round(time.monotonic() - t0, 1)


def terrain_part(show: Showcase, cfg: BuldozerConfig, timings: dict, second_viewer: bool = True) -> None:
    t0 = time.monotonic()
    t = time.monotonic()
    world = read_wrp(cfg.workdir / WORLD)
    timings["read_world_seconds"] = round(time.monotonic() - t, 2)
    cx, cz = CENTRE
    region = (cx - 256, cz - 256, cx + 256, cz + 256)
    link = TerrainLink(cfg)
    link.launch()
    other = None
    try:
        link.wait_ready(120)
        timings["terrain_link_ready_seconds"] = round(link.ready_time, 2)
        timings["pipe_handshake_seconds"] = round(link.handshake[-1][0], 2) if link.handshake else None
        t = time.monotonic()
        info = link.load_world(world, WORLD_CLASS, region=region, textures=False)
        timings["load_world"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}
        link.set_camera((cx, cz))
        time.sleep(1.0)
        img = link.screenshot(stable=True)
        show.add("08_terrain_region.png", img, "A region of ChernarusPlus over the pipe link",
                 f"The whole 2048 x 2048 heightfield and the {info['objects']} objects of a 512 m square around Stary "
                 "Sobor, sent as records over the viewer's pipes.  Objects stand at their real heights; the ground "
                 "surface itself is not drawn by the retail viewer over this link, so they appear to float.",
                 ["TerrainLink(cfg).launch()", "wait_ready()", "load_world(world, 'ChernarusPlus', region=...)",
                  "set_camera((6100, 7700))", "screenshot(stable=True)"], time.monotonic() - t, **timings["load_world"])

        t = time.monotonic()
        frames, labels = [], []
        for dx, dz in ((-150, -150), (0, -100), (150, 0), (0, 150)):
            link.set_camera((cx + dx, cz + dz))
            time.sleep(1.0)
            frames.append(link.screenshot(stable=True))
            labels.append(f"camera at ({cx + dx:.0f}, {cz + dz:.0f})")
        show.add("09_terrain_camera.png", capture.contact_sheet(frames, 2, labels, cell=640),
                 "Moving the camera", "Four cursor positions inside the loaded region.  Only x and z can be set: "
                 "the viewer keeps its own height above ground and its own orientation.",
                 ["set_camera((x, z))"], time.monotonic() - t)

        t = time.monotonic()
        gy = float(world.height_at(cx, cz))
        link.set_camera((cx, cz))
        time.sleep(1.0)
        frames = [link.screenshot(stable=True)]
        labels = ["before"]
        link.create_object(900000001, HOUSE, (cx, gy + 15.0, cz))
        time.sleep(1.0)
        frames.append(link.screenshot(stable=True))
        labels.append("create_object: house 15 m up")
        link.move_objects([(900000001, (cx + 25, gy + 30.0, cz + 10))])
        time.sleep(1.0)
        frames.append(link.screenshot(stable=True))
        labels.append("move_objects: +25 m east, 30 m up")
        link.destroy_object(900000001, (cx + 25, gy + 30.0, cz + 10))
        link.set_camera((cx, cz))
        time.sleep(1.0)
        frames.append(link.screenshot(stable=True))
        labels.append("destroy_object, camera back")
        show.add("10_object_edits.png", capture.contact_sheet(frames, 2, labels, cell=640),
                 "Creating, moving and destroying an object", "A house is created above the village, moved and "
                 "removed again.  The viewer's cursor jumps to an object that is created or moved (it is not the "
                 "foreground window), which is why the view changes with each edit.",
                 ["create_object(id, model, (x, y, z))", "move_objects([(id, transform)])",
                  "destroy_object(id, position)"], time.monotonic() - t)

        t = time.monotonic()
        ix, iz = int(cx // world.cell_size), int((cz + 40) // world.cell_size)
        cells = [(x, z) for x in range(ix - 12, ix + 13) for z in range(iz - 12, iz + 13)]
        link.set_camera((cx, cz + 40))
        time.sleep(1.0)
        before = link.screenshot(stable=True)
        link.set_heights([(x, z, -30.0) for x, z in cells])
        link.set_camera((cx, cz + 40))
        time.sleep(1.5)
        after = link.screenshot(stable=True)
        out = link.profile / "pyarma_demo_export.wrp"
        out.unlink(missing_ok=True)
        link.export(str(out))
        deadline = time.monotonic() + 30
        while not out.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1.5)
        check = {}
        if out.exists():
            back = read_wrp(out)
            check = {"exported_bytes": out.stat().st_size, "exported_grid": list(back.heights.shape),
                     "exported_objects": int(len(back.objects)),
                     "edited_height_read_back": float(back.heights[iz, ix]),
                     "untouched_height_matches": bool(abs(float(back.heights[10, 10]) - float(world.heights[10, 10])) < 1e-3)}
            out.unlink(missing_ok=True)
        link.set_heights([(x, z, float(world.heights[z, x])) for x, z in cells])
        show.add("11_height_edit.png", capture.contact_sheet([before, after], 2, ["before", "625 samples set to -30 m"],
                                                             cell=640),
                 "Editing heights", "A 180 m square of height samples is pushed 30 m below sea level; the cursor, "
                 "which rides on the ground, ends up under water.  The landscape was then saved by the viewer "
                 "and read back with pyarma to confirm the edit (see the numbers in this entry).",
                 ["set_heights([(x, z, y), ...])", "export(path)", "pyarma.core.wrp.read_wrp(path)"],
                 time.monotonic() - t, **check)
        events = link.poll()
        timings["viewer_events_seen"] = sorted({type(e).__name__ for e in events} | {"ViewerVersion"})
        timings["viewer_version"] = link.viewer_version

        if second_viewer:
            t = time.monotonic()
            other = ObjectLink(cfg)
            other.launch()
            other.wait_ready(120)
            other.show(HOUSE)
            link.set_camera((cx - 100, cz + 60))
            time.sleep(1.0)
            a, b = link.screenshot(stable=True), other.screenshot(stable=True)
            show.add("12_two_viewers.png", capture.contact_sheet([a, b], 2, [f"terrain link, pid {link.pid}",
                                                                           f"model link, pid {other.pid}"], cell=640),
                     "Two viewers at once", "A second viewer was started while the first was still running; each "
                     "link has its own process, profile folder, message window and lock.",
                     ["TerrainLink(cfg)", "ObjectLink(cfg)"], time.monotonic() - t,
                     profiles=[str(link.profile), str(other.profile)])
            timings["second_viewer_ready_seconds"] = round(other.ready_time, 2)
            timings["second_viewer_disturbance"] = other.disturbance()
        timings["terrain_link_disturbance"] = link.disturbance()
    finally:
        if other is not None:
            other.close()
        link.close()
    timings["terrain_part_seconds"] = round(time.monotonic() - t0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "examples" / "buldozer"))
    ap.add_argument("--only", choices=("model", "terrain"))
    ap.add_argument("--visible", action="store_true", help="ordinary visible viewer windows instead of background mode")
    ap.add_argument("--allow-focus", action="store_true",
                    help="let background viewers be active while they load a world or swap a model; "
                         "WARNING: an active viewer moves the mouse pointer")
    a = ap.parse_args(argv)
    cfg = BuldozerConfig.detect()
    cfg.background = not a.visible
    cfg.allow_focus = a.allow_focus
    show = Showcase(Path(a.out))
    timings: dict = {}
    t0 = time.monotonic()
    if a.only != "terrain":
        print("model link", flush=True)
        model_part(show, cfg, timings)
    if a.only != "model":
        print("terrain link", flush=True)
        terrain_part(show, cfg, timings)
    show.write(generated=time.strftime("%Y-%m-%d %H:%M:%S"), viewer=str(cfg.exe), background=cfg.background,
               allow_focus=cfg.allow_focus,
               total_seconds=round(time.monotonic() - t0, 1), timings=timings)
    print(f"{len(show.entries)} entries in {show.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
