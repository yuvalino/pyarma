"""Interactive viewers (windows): a free-fly terrain viewer and an orbiting object viewer.

They are thin shells around the offscreen :class:`~pyarma.render.renderer.Renderer`: every
frame is rendered to the offscreen target and blitted to the window, so what you see is what
the headless shots produce.  No simulation of any kind.

Terrain viewer keys: W/A/S/D move, Q/E down/up, Shift = fast, mouse drag = look,
wheel = change speed, B = toggle boxes, O = toggle objects, P = print the camera as a
``pyarma shot terrain`` command line, Esc = quit.

Object viewer keys: mouse drag = orbit, wheel = zoom, PageUp/PageDown (or +/-) = cycle LODs,
F = wireframe, T = textures, R = reset view, Esc = quit.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .camera import Camera

__all__ = ["view_terrain", "view_object"]

_BLIT = """
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var o: VOut;
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, i.uv);
}
"""


class _Window:
    """A rendercanvas window plus the blit pipeline that presents the offscreen image."""

    def __init__(self, session, title: str, size):
        from rendercanvas.auto import RenderCanvas, loop
        self.loop = loop
        self.canvas = RenderCanvas(title=title, size=size, update_mode="continuous", max_fps=60)
        session._ensure_gpu()
        self.session = session
        self.gpu = session.renderer.gpu
        dev = self.gpu.device
        self.context = self.canvas.get_context("wgpu")
        self.format = self.context.get_preferred_format(self.gpu.adapter)
        self.context.configure(device=dev, format=self.format)
        wgpu = self.gpu.wgpu
        shader = dev.create_shader_module(code=_BLIT)
        self.layout = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "float"}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {"type": "filtering"}}])
        self.pipeline = dev.create_render_pipeline(
            layout=dev.create_pipeline_layout(bind_group_layouts=[self.layout]),
            vertex={"module": shader, "entry_point": "vs", "buffers": []},
            primitive={"topology": "triangle-list"},
            fragment={"module": shader, "entry_point": "fs", "targets": [{"format": self.format}]})
        self.keys: set[str] = set()
        self.drag = None
        self.frames = 0
        self.max_frames = 0
        self.last = time.perf_counter()
        self.handlers = {}
        self.canvas.add_event_handler(self._on_event, "key_down", "key_up", "pointer_down", "pointer_up",
                                      "pointer_move", "wheel")

    def _on_event(self, ev):
        t = ev["event_type"]
        if t == "key_down":
            key = ev["key"]
            self.keys.add(key.lower() if len(key) == 1 else key)
            if key == "Escape":
                self.canvas.close()
            h = self.handlers.get("key")
            if h:
                h(key)
        elif t == "key_up":
            key = ev["key"]
            self.keys.discard(key.lower() if len(key) == 1 else key)
        elif t == "pointer_down":
            self.drag = (ev["x"], ev["y"])
        elif t == "pointer_up":
            self.drag = None
        elif t == "pointer_move" and self.drag is not None:
            dx, dy = ev["x"] - self.drag[0], ev["y"] - self.drag[1]
            self.drag = (ev["x"], ev["y"])
            h = self.handlers.get("drag")
            if h:
                h(dx, dy)
        elif t == "wheel":
            h = self.handlers.get("wheel")
            if h:
                h(ev["dy"])

    def pixel_size(self):
        w, h = self.canvas.get_physical_size()
        return max(16, int(w)), max(16, int(h))

    def present(self):
        """Blit the renderer's last offscreen colour image to the window."""
        dev = self.gpu.device
        group = dev.create_bind_group(layout=self.layout, entries=[
            {"binding": 0, "resource": self.session.renderer.color_view},
            {"binding": 1, "resource": self.gpu.sampler_clamp}])
        target = self.context.get_current_texture()
        enc = dev.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{
            "view": target.create_view(), "resolve_target": None, "clear_value": (0, 0, 0, 1),
            "load_op": "clear", "store_op": "store"}])
        rp.set_pipeline(self.pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()
        dev.queue.submit([enc.finish()])

    def run(self, draw, max_frames: int = 0):
        self.max_frames = max_frames

        def frame():
            now = time.perf_counter()
            dt = min(0.1, now - self.last)
            self.last = now
            draw(dt)
            self.present()
            self.frames += 1
            if self.max_frames and self.frames >= self.max_frames:
                self.canvas.close()

        self.canvas.request_draw(frame)
        self.loop.run()


def view_terrain(session, world, campos=None, lookat=None, size=(1280, 720), frames: int = 0,
                 max_distance: float = 2500.0) -> dict:
    """Open the free-fly terrain viewer.  ``frames`` > 0 closes it after that many frames (for tests)."""
    from .shots import _parse_size
    size = _parse_size(size)
    session._world(world)
    w = session.renderer.world
    sx, sz = w.size
    if campos is None:
        cx, cz = sx * 0.5, sz * 0.5
        campos = [cx, float(w.height_at(cx, cz)) + 150.0, cz - 400.0]
        lookat = [cx, float(w.height_at(cx, cz)), cz]
    pos = np.asarray(campos, dtype=np.float64)
    d = np.asarray(lookat, dtype=np.float64) - pos
    state = {
        "pos": pos,
        "yaw": math.atan2(d[0], d[2]),
        "pitch": math.atan2(d[1], math.hypot(d[0], d[2])),
        "speed": 60.0, "boxes": False, "objects": True, "fps": 0.0,
    }
    win = _Window(session, "pyarma terrain", size)

    def forward():
        cp = math.cos(state["pitch"])
        return np.array([math.sin(state["yaw"]) * cp, math.sin(state["pitch"]), math.cos(state["yaw"]) * cp])

    def on_drag(dx, dy):
        state["yaw"] += dx * 0.004
        state["pitch"] = max(-1.55, min(1.55, state["pitch"] - dy * 0.004))

    def on_wheel(dy):
        state["speed"] = max(2.0, min(3000.0, state["speed"] * (0.85 if dy > 0 else 1.18)))

    def on_key(key):
        k = key.lower()
        if k == "b":
            state["boxes"] = not state["boxes"]
        elif k == "o":
            state["objects"] = not state["objects"]
        elif k == "p":
            p, t = state["pos"], state["pos"] + forward() * 100.0
            print(f"pyarma shot terrain --world \"{world}\" --campos {p[0]:.1f} {p[1]:.1f} {p[2]:.1f} "
                  f"--lookat {t[0]:.1f} {t[1]:.1f} {t[2]:.1f} --out shot.png")

    win.handlers.update(drag=on_drag, wheel=on_wheel, key=on_key)

    def draw(dt):
        f = forward()
        right = np.array([math.cos(state["yaw"]), 0.0, -math.sin(state["yaw"])])
        move = np.zeros(3)
        keys = win.keys
        if "w" in keys:
            move += f
        if "s" in keys:
            move -= f
        if "d" in keys:
            move += right
        if "a" in keys:
            move -= right
        if "e" in keys:
            move[1] += 1.0
        if "q" in keys:
            move[1] -= 1.0
        speed = state["speed"] * (5.0 if "Shift" in keys else 1.0)
        state["pos"] = state["pos"] + move * speed * dt
        cam = Camera(position=state["pos"], target=state["pos"] + f, fov=65.0, near=0.5, far=max_distance)
        session.renderer.render(cam, win.pixel_size(), boxes=state["boxes"], objects=state["objects"],
                                max_distance=max_distance, readback=False)
        if dt > 0:
            state["fps"] = 0.9 * state["fps"] + 0.1 / dt
        if win.frames % 10 == 0:
            p = state["pos"]
            win.canvas.set_title(f"pyarma terrain - x {p[0]:.1f}  y {p[1]:.1f}  z {p[2]:.1f}  "
                                 f"speed {speed:.0f} m/s  {state['fps']:.0f} fps")

    win.run(draw, frames)
    return {"frames": win.frames, "position": state["pos"].tolist()}


def view_object(session, model, size=(1280, 720), frames: int = 0) -> dict:
    """Open the orbiting object viewer.  ``frames`` > 0 closes it after that many frames (for tests)."""
    from .shots import _parse_size
    size = _parse_size(size)
    renderer = session.renderer
    gm = renderer.store.model(str(model))
    if gm.missing and str(model) in renderer.store.errors:
        raise FileNotFoundError(f"{model}: {renderer.store.errors[str(model)]}")
    lo, hi = np.asarray(gm.bbox[0], np.float64), np.asarray(gm.bbox[1], np.float64)
    center = (lo + hi) * 0.5
    radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.01)
    state = {"yaw": math.radians(215.0), "pitch": math.radians(20.0), "dist": radius * 3.2, "lod": 0,
             "wire": False, "tex": True}
    win = _Window(session, "pyarma object", size)

    def on_drag(dx, dy):
        state["yaw"] += dx * 0.008
        state["pitch"] = max(-1.5, min(1.5, state["pitch"] + dy * 0.008))

    def on_wheel(dy):
        state["dist"] = max(radius * 0.2, min(radius * 40, state["dist"] * (1.12 if dy > 0 else 0.89)))

    def on_key(key):
        k = key.lower()
        n = max(1, len(gm.lods))
        if key in ("PageDown", "+", "=") or k == "l":
            state["lod"] = (state["lod"] + 1) % n
        elif key in ("PageUp", "-") or k == "k":
            state["lod"] = (state["lod"] - 1) % n
        elif k == "f":
            state["wire"] = not state["wire"]
        elif k == "t":
            state["tex"] = not state["tex"]
        elif k == "r":
            state.update(yaw=math.radians(215.0), pitch=math.radians(20.0), dist=radius * 3.2)

    win.handlers.update(drag=on_drag, wheel=on_wheel, key=on_key)

    def draw(dt):
        cp = math.cos(state["pitch"])
        offset = np.array([math.sin(state["yaw"]) * cp, math.sin(state["pitch"]), math.cos(state["yaw"]) * cp])
        cam = Camera(position=center + offset * state["dist"], target=center, fov=40.0,
                     near=max(radius * 0.01, 0.005), far=state["dist"] + radius * 4)
        res = renderer.render_model(str(model), cam, win.pixel_size(), lod=state["lod"], wireframe=state["wire"],
                                    textures=state["tex"], readback=False)
        if win.frames % 10 == 0:
            res_value = gm.lods[state["lod"]].resolution if gm.lods else 0
            win.canvas.set_title(f"pyarma object - {model}  LOD {state['lod'] + 1}/{max(1, len(gm.lods))} "
                                 f"(res {res_value:g}, {res.stats.get('triangles', 0)} tris)"
                                 f"{'  wire' if state['wire'] else ''}{'' if state['tex'] else '  no tex'}")

    win.run(draw, frames)
    return {"frames": win.frames, "lod": state["lod"]}
