"""Run a scripted tour of the pyarma MCP server and save what a client receives.

    python tools/mcp_gallery.py [--out out/gallery] [--only inspect,fast,object,terrain,multi]

The tour talks to a real server process over stdio (the same way an AI client does), so every
entry in ``manifest.json`` is an actual request and the reply it got: the JSON text block and
the inline image.  ``tools/gallery_page.py`` turns the result into a web page.

Vanilla DayZ data only: ChernarusPlus and models under ``dz\\``.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

WORLD = r"P:\DZ\worlds\chernarusplus\world\ChernarusPlus.wrp"
HOUSE = r"dz\structures\residential\houses\house_1w01.p3d"
CHERNO = (6650.0, 2600.0)           # Chernogorsk centre
VILLAGE = (6786.0, 2752.0)          # a house_1w11 on the edge of town


def tour(only):
    """Yield (section, title, note, tool, arguments).  ``note`` says why an agent would make the call."""
    x, z = CHERNO
    if "inspect" in only:
        s = "inspect"
        yield s, "What is in this model?", "Text only, a few milliseconds. The agent learns the LODs, the " \
            "textures, the furniture proxies and that the model is animated before spending anything on pixels.", \
            "model_info", {"model": HOUSE}
        yield s, "Which parts can move?", "Animation controllers and their ranges, read straight from the " \
            "binarized model. These names are what the Buldozer tools accept.", "model_animations", {"model": HOUSE}
        yield s, "How big is the world?", "Grid, cell size, height range and the most used models of vanilla " \
            "ChernarusPlus (2.97 million objects).", "world_info", {"world": WORLD}
        yield s, "What stands near this point?", "A spatial query: nearest objects first, plus a count per model.", \
            "objects_in_area", {"world": WORLD, "x": x, "z": z, "radius": 60, "limit": 6}
    if "fast" in only:
        s = "fast"
        yield s, "One model, six views, one image", "pyarma's own renderer, no window. A contact sheet costs one " \
            "image instead of six.", "render_object", {"model": HOUSE, "view": "sheet"}
        yield s, "Wireframe", "The same model as wireframe, to judge mesh density.", \
            "render_object", {"model": HOUSE, "view": "iso", "wireframe": True}
        yield s, "Area from above", "A 500 m square of Chernogorsk as a map-like top view. list_objects also " \
            "returns which models are actually visible in the picture.", \
            "render_area", {"world": WORLD, "x": x, "z": z, "radius": 250, "view": "top", "list_objects": True}
        yield s, "Same area, bird's eye", "Oblique view of the same square.", \
            "render_area", {"world": WORLD, "x": x, "z": z, "radius": 250, "view": "oblique"}
        yield s, "Free camera", "Any camera position and target, here looking across the town at dusk.", \
            "render_view", {"world": WORLD, "campos": [6300, 120, 2250], "lookat": [6650, 20, 2600], "time_of_day": 18.5}
        yield s, "One placed object in context", "Frames a single object by its index (from objects_in_area) " \
            "with its surroundings.", "render_placed_object", {"world": WORLD, "index": "@house_index", "margin": 3.0}
    if "object" in only:
        s = "object"
        yield s, "Start the engine viewer", "Launches the real game executable in viewer mode. Slow once, then it " \
            "stays warm for the rest of the session.", "buldozer_start", {"mode": "object"}
        yield s, "Show a model in the engine", "The model's bytes go to the viewer through shared memory; the " \
            "reply comes when the engine reports it is on screen.", "buldozer_show_model", {"model": HOUSE}
        yield s, "Check an animation", "Sweeps one door controller across its range and returns every step in a " \
            "single labelled sheet.", "check_animation", {"model": HOUSE, "controller": "doors1", "steps": 4}
        yield s, "Several steps, one call", "buldozer_run applies a list of actions and captures after each: " \
            "all three doors open, then the time of day changes.", "buldozer_run", {"capture": "each", "steps": [
                {"tool": "set_controller", "controller": "doors1", "value": 1},
                {"tool": "set_controller", "controller": "doors2", "value": 1},
                {"tool": "set_controller", "controller": "doors3", "value": 1},
                {"tool": "environment", "time_of_day": 17.5}]}
        yield s, "Recording as a frame sheet", "A short recording returned as evenly spaced frames in one image, " \
            "which a model reads far better than a video.", "buldozer_record", {"seconds": 2.0, "fps": 4, "frames": 4}
    if "terrain" in only:
        s = "terrain"
        yield s, "Start a second viewer for terrain", "A second engine instance in terrain mode, connected over " \
            "pipes the way the terrain editor connects.", "buldozer_start", {"mode": "terrain"}
        yield s, "Send a piece of Chernarus", "Heights and objects of a square around a point are streamed to the " \
            "engine, which builds real terrain from them.", \
            "buldozer_load_world", {"world": WORLD, "x": VILLAGE[0], "z": VILLAGE[1], "radius": 150}
        yield s, "Move the camera", "Camera placed by world coordinates. The link carries x and z only: the viewer keeps its own height and direction.", \
            "buldozer_camera", {"position": [VILLAGE[0] - 40, 30, VILLAGE[1] - 40]}
        yield s, "Edit the scene live", "A vanilla house is created in the running engine; no reload.", \
            "buldozer_edit_objects", {"operations": [
                {"op": "create", "id": 900001, "model": HOUSE, "position": [VILLAGE[0] - 20, "@ground", VILLAGE[1] - 20],
                 "yaw": 30}]}
    if "multi" in only:
        s = "multi"
        yield s, "Two engines side by side", "One call captures every running viewer into one labelled image: " \
            "the model viewer next to the terrain viewer.", "compare", {}
        yield s, "Which viewers are running?", "Each instance has an id; tools take it as an optional argument.", \
            "buldozer_list", {}
    if only & {"object", "terrain", "multi"}:
        yield "multi", "Shut down", "Closes every viewer this session started.", "buldozer_stop", {}


async def run(out: Path, only: set, max_buldozers: int):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    out.mkdir(parents=True, exist_ok=True)
    params = StdioServerParameters(command=sys.executable, args=[
        "-m", "pyarma.mcp", "--out", str(out / "full"), "--max-buldozers", str(max_buldozers)])
    entries, ctx = [], {}
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listing = await session.list_tools()
            tools = [{"name": t.name, "description": t.description,
                      "arguments": list((t.input_schema or {}).get("properties", {}))} for t in listing.tools]

            async def call(tool, args):
                t = time.perf_counter()
                res = await session.call_tool(tool, args)
                text = next((c.text for c in res.content if c.type == "text"), "{}")
                images = [base64.b64decode(c.data) for c in res.content if c.type == "image"]
                return json.loads(text), images, time.perf_counter() - t

            # values the tour refers to with "@name"
            if "fast" in only:
                near, _, _ = await call("objects_in_area", {"world": WORLD, "x": CHERNO[0], "z": CHERNO[1],
                                                           "radius": 400, "model_filter": "*house_1w*", "limit": 1})
                ctx["house_index"] = near["objects"][0]["index"]
            if "terrain" in only:
                h, _, _ = await call("height_at", {"world": WORLD, "x": VILLAGE[0] - 20, "z": VILLAGE[1] - 20})
                ctx["ground"] = h["height"]

            def fill(v):
                if isinstance(v, str) and v.startswith("@"):
                    return ctx[v[1:]]
                if isinstance(v, list):
                    return [fill(x) for x in v]
                if isinstance(v, dict):
                    return {k: fill(x) for k, x in v.items()}
                return v

            for n, (section, title, note, tool, args) in enumerate(tour(only), 1):
                args = fill(args)
                reply, images, seconds = await call(tool, args)
                entry = {"n": n, "section": section, "title": title, "note": note, "tool": tool, "arguments": args,
                         "reply": reply, "seconds": round(seconds, 2), "images": []}
                for i, png in enumerate(images):
                    name = f"{n:02d}_{tool}{'' if i == 0 else f'_{i}'}.png"
                    (out / name).write_bytes(png)
                    entry["images"].append(name)
                entries.append(entry)
                flag = "ERROR " + reply["error"] if "error" in reply else f"{len(images)} image(s)"
                print(f"[{n:02d}] {tool:<24} {seconds:6.1f}s  {flag}", flush=True)
    manifest = {"world": WORLD, "tools": tools, "entries": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="out/gallery")
    ap.add_argument("--only", default="inspect,fast,object,terrain,multi")
    ap.add_argument("--max-buldozers", type=int, default=2)
    args = ap.parse_args(argv)
    m = asyncio.run(run(Path(args.out), set(args.only.split(",")), args.max_buldozers))
    bad = [e for e in m["entries"] if "error" in e["reply"]]
    print(f"{len(m['entries'])} calls, {len(bad)} failed -> {args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
