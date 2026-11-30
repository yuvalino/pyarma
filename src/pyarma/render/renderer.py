"""Offscreen wgpu renderer for terrains and models.  No simulation, no window."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import cache as _cache
from .camera import Camera, aabbs_in_frustum, frustum_planes, spheres_in_frustum, sun_direction

__all__ = ["Gpu", "Renderer", "RenderResult", "save_png", "section_textures"]

CHUNK = 64                      # terrain cells per chunk side
ROAD_DEPTH_BIAS = -48           # depth-bias units for merged roads (towards the camera)
ROAD_MARGIN = 40.0              # metres around a chunk searched for road pieces that reach into it
COLOR_FORMAT = "rgba8unorm-srgb"
ID_FORMAT = "r32uint"
DEPTH_FORMAT = "depth32float"

SHADER = """
struct Globals {
    view_proj: mat4x4<f32>,
    sun: vec4<f32>,          // xyz = direction towards the sun, w = ambient
    cam: vec4<f32>,          // xyz = camera position, w = alpha test reference
    fog_color: vec4<f32>,    // rgb, a = fog density scale (0 = off)
    params: vec4<f32>,       // x = fog start, y = fog end, z = textures on (1) / off (0), w = unlit (1)
};
@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

// multi-material: group(1) holds colour map 0, group(2) the other layers
struct Multi {
    t: array<vec4<f32>, 10>,   // texgen 0..4: u row (a, b, c, second-uv-set flag), v row (a, b, c, 0)
    p: vec4<f32>,              // y = macro map present
    m0: vec4<f32>,             // max colour of layer 0 (linear)
    avg: array<vec4<f32>, 4>,  // average colour of each layer (linear)
};
@group(2) @binding(0) var co1: texture_2d<f32>;
@group(2) @binding(1) var co2: texture_2d<f32>;
@group(2) @binding(2) var co3: texture_2d<f32>;
@group(2) @binding(3) var mask_tex: texture_2d<f32>;
@group(2) @binding(4) var mc_tex: texture_2d<f32>;
@group(2) @binding(5) var<uniform> mm: Multi;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(7) uv2: vec2<f32>,
};
struct IIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) id: u32,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) id: u32,
    @location(4) uv2: vec2<f32>,
};
struct FOut {
    @location(0) color: vec4<f32>,
    @location(1) id: u32,
};

@vertex fn vs_terrain(v: VIn) -> VOut {
    var o: VOut;
    o.world = v.pos;
    o.normal = v.normal;
    o.uv = v.uv;
    o.uv2 = v.uv2;
    o.id = 0u;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    return o;
}

// draped road mesh: world-space vertices; uv2.x carries the object id as raw bits
@vertex fn vs_road(v: VIn) -> VOut {
    var o: VOut;
    o.world = v.pos;
    o.normal = v.normal;
    o.uv = v.uv;
    o.uv2 = v.uv2;
    o.id = bitcast<u32>(v.uv2.x);
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    return o;
}

@vertex fn vs_object(v: VIn, i: IIn) -> VOut {
    var o: VOut;
    let p = vec4<f32>(v.pos, 1.0);
    o.world = vec3<f32>(dot(i.m0, p), dot(i.m1, p), dot(i.m2, p));
    let n = vec4<f32>(v.normal, 0.0);
    o.normal = vec3<f32>(dot(i.m0, n), dot(i.m1, n), dot(i.m2, n));
    o.uv = v.uv;
    o.uv2 = v.uv2;
    o.id = i.id;
    o.clip = g.view_proj * vec4<f32>(o.world, 1.0);
    return o;
}

fn shade(base: vec3<f32>, n_in: vec3<f32>, world: vec3<f32>, wrap: f32) -> vec3<f32> {
    var lit = base;
    if (g.params.w < 0.5) {
        // some files store zero-length normals; fall back to "up" instead of NaN
        let n = normalize(n_in + vec3<f32>(0.0, 1.0e-5, 0.0));
        let d = dot(n, g.sun.xyz);
        // wrap = 1 gives half-lambert (soft, for foliage and two-sided faces)
        let diff = clamp((d + wrap) / (1.0 + wrap), 0.0, 1.0);
        lit = base * (g.sun.w + (1.0 - g.sun.w) * diff * 1.15);
    }
    let dist = distance(world, g.cam.xyz);
    let f = clamp((dist - g.params.x) / max(g.params.y - g.params.x, 1.0), 0.0, 1.0) * g.fog_color.a;
    return mix(lit, g.fog_color.rgb, f * f);
}

@fragment fn fs_terrain(i: VOut) -> FOut {
    var o: FOut;
    let c = textureSample(tex, samp, i.uv);
    o.color = vec4<f32>(shade(c.rgb, i.normal, i.world, 0.3), 1.0);
    o.id = 0u;
    return o;
}

@fragment fn fs_terrain_plain(i: VOut) -> FOut {
    // no satellite image: colour by height and slope
    var o: FOut;
    let n = normalize(i.normal);
    let h = i.world.y;
    var c = mix(vec3<f32>(0.20, 0.33, 0.12), vec3<f32>(0.42, 0.40, 0.25), clamp(h / 350.0, 0.0, 1.0));
    c = mix(vec3<f32>(0.33, 0.31, 0.29), c, smoothstep(0.75, 0.93, n.y));
    c = mix(vec3<f32>(0.62, 0.57, 0.40), c, smoothstep(0.5, 4.0, h));
    c = mix(vec3<f32>(0.25, 0.24, 0.18), c, smoothstep(-25.0, 0.5, h));
    o.color = vec4<f32>(shade(c, i.normal, i.world, 0.3), 1.0);
    o.id = 0u;
    return o;
}

@fragment fn fs_water(i: VOut) -> FOut {
    var o: FOut;
    let c = vec3<f32>(0.035, 0.13, 0.20);
    o.color = vec4<f32>(shade(c, vec3<f32>(0.0, 1.0, 0.0), i.world, 0.3), 0.80);
    o.id = 0u;
    return o;
}

fn base_colour(i: VOut) -> vec4<f32> {
    let c = textureSample(tex, samp, i.uv);
    if (g.params.z < 0.5) {
        return vec4<f32>(0.62, 0.62, 0.62, c.a);
    }
    return c;
}

// opaque: texture alpha is ignored
@fragment fn fs_object(i: VOut) -> FOut {
    var o: FOut;
    let c = base_colour(i);
    o.color = vec4<f32>(shade(c.rgb, i.normal, i.world, 0.6), 1.0);
    o.id = i.id;
    return o;
}

// alpha tested (cut-out) at 0.5
@fragment fn fs_object_test(i: VOut) -> FOut {
    var o: FOut;
    let c = base_colour(i);
    if (c.a < 0.5) {
        discard;
    }
    o.color = vec4<f32>(shade(c.rgb, i.normal, i.world, 0.6), 1.0);
    o.id = i.id;
    return o;
}

fn dither(pos: vec2<f32>) -> f32 {
    return fract(sin(dot(floor(pos), vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// Tree / TreeAdv families.  group(2): co1 = stage 2 (colour multiplier, alpha = ambient occlusion),
// mm.t[4..5] = texgen 2, mm.p = (stage-2 factor, stage 2 present, colourise, 0),
// mm.avg[0..2] = rows of the colourisation matrix.
@fragment fn fs_object_foliage(i: VOut) -> FOut {
    var o: FOut;
    let c = textureSample(tex, samp, i.uv);
    let s2 = textureSample(co1, samp, mxf(2, i));
    // Alpha test with screen-space noise ("alpha dither"): texels at 0.5 or more always pass,
    // texels below 0.12 never, in between a noise-dependent share passes.  Binary-alpha leaf
    // textures behave exactly like a 0.5 test; soft-alpha ones keep partial coverage.
    let n = dither(i.clip.xy);
    if (c.a < 0.12 + 0.38 * n * n) {
        discard;
    }
    var albedo = c.rgb;
    var ao = 1.0;
    if (mm.p.y > 0.5) {
        albedo = albedo * s2.rgb * mm.p.x;
        ao = s2.a;
    }
    if (mm.p.z > 0.5) {
        albedo = max(vec3<f32>(dot(mm.avg[0].rgb, albedo), dot(mm.avg[1].rgb, albedo), dot(mm.avg[2].rgb, albedo)),
                     vec3<f32>(0.0));
    }
    if (g.params.z < 0.5) {
        albedo = vec3<f32>(0.45, 0.55, 0.35);
    }
    o.color = vec4<f32>(shade(albedo, i.normal, i.world, 1.0) * mix(0.7, 1.0, ao), 1.0);
    o.id = i.id;
    return o;
}

// alpha blended, drawn after everything opaque without depth writes
@fragment fn fs_object_blend(i: VOut) -> FOut {
    var o: FOut;
    let c = base_colour(i);
    if (c.a < 0.02) {
        discard;
    }
    o.color = vec4<f32>(shade(c.rgb, i.normal, i.world, 0.6), c.a);
    o.id = i.id;
    return o;
}

fn mxf(k: i32, i: VOut) -> vec2<f32> {
    let a = mm.t[2 * k];
    let b = mm.t[2 * k + 1];
    var uv = i.uv;
    if (a.w > 0.5) {
        uv = i.uv2;
    }
    return vec2<f32>(a.x * uv.x + a.y * uv.y + a.z, b.x * uv.x + b.y * uv.y + b.z);
}

fn layered(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>, m: vec4<f32>) -> vec3<f32> {
    // mask red -> layer 1, green -> layer 2, blue -> layer 3, over layer 0; only layer 0 has a max colour
    return mix(mix(mix(c0 * mm.m0.rgb, c1, m.r), c2, m.g), c3, m.b);
}

@fragment fn fs_object_multi(i: VOut) -> FOut {
    var o: FOut;
    let muv = mxf(4, i);
    let m = textureSample(mask_tex, samp, muv);
    let c0 = textureSample(tex, samp, mxf(0, i)).rgb;
    let c1 = textureSample(co1, samp, mxf(1, i)).rgb;
    let c2 = textureSample(co2, samp, mxf(2, i)).rgb;
    let c3 = textureSample(co3, samp, mxf(3, i)).rgb;
    let mc = textureSample(mc_tex, samp, muv);
    var c = layered(c0, c1, c2, c3, m);
    // the macro map re-tints: ratio to the average layered colour, clamped, weighted by its alpha
    let avg = layered(mm.avg[0].rgb, mm.avg[1].rgb, mm.avg[2].rgb, mm.avg[3].rgb, m);
    let factor = clamp(mc.rgb / max(avg, vec3<f32>(1.0e-4)), vec3<f32>(0.0), vec3<f32>(2.0));
    c = mix(c, c * factor, mc.a * mm.p.y);
    if (g.params.z < 0.5) {
        c = vec3<f32>(0.62, 0.62, 0.62);
    }
    o.color = vec4<f32>(shade(c, i.normal, i.world, 0.6), 1.0);
    o.id = i.id;
    return o;
}

@fragment fn fs_wire(i: VOut) -> FOut {
    var o: FOut;
    o.color = vec4<f32>(0.02, 0.02, 0.02, 1.0);
    o.id = i.id;
    return o;
}
"""

VERTEX_LAYOUT = {
    "array_stride": 40, "step_mode": "vertex",
    "attributes": [
        {"format": "float32x3", "offset": 0, "shader_location": 0},
        {"format": "float32x3", "offset": 12, "shader_location": 1},
        {"format": "float32x2", "offset": 24, "shader_location": 2},
        {"format": "float32x2", "offset": 32, "shader_location": 7},
    ],
}
INSTANCE_DTYPE = np.dtype([("m", "<f4", (3, 4)), ("id", "<u4"), ("pad", "<u4", 3)])
INSTANCE_LAYOUT = {
    "array_stride": 64, "step_mode": "instance",
    "attributes": [
        {"format": "float32x4", "offset": 0, "shader_location": 3},
        {"format": "float32x4", "offset": 16, "shader_location": 4},
        {"format": "float32x4", "offset": 32, "shader_location": 5},
        {"format": "uint32", "offset": 48, "shader_location": 6},
    ],
}


class Gpu:
    """Device, pipelines and shared samplers.  Create once, reuse for many renders."""

    def __init__(self, power_preference: str = "high-performance", request=None):
        from . import _device
        t0 = time.perf_counter()
        made = request.wait() if request is not None else _device.create_device(power_preference)
        self.wgpu = made["wgpu"]
        self.adapter = made["adapter"]
        self.device = made["device"]
        self.has_bc = made["has_bc"]
        self.init_seconds = made["seconds"]
        self._build()
        self.build_seconds = time.perf_counter() - t0

    def _build(self) -> None:
        wgpu, dev = self.wgpu, self.device
        self.shader = dev.create_shader_module(code=SHADER)
        self.globals_layout = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
             "buffer": {"type": "uniform"}}])
        self.texture_layout = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "float"}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {"type": "filtering"}}])
        self.layout = dev.create_pipeline_layout(bind_group_layouts=[self.globals_layout, self.texture_layout])
        tex_entry = {"visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "float"}}
        self.multi_layout = dev.create_bind_group_layout(entries=[
            {"binding": i, **tex_entry} for i in range(5)] + [
            {"binding": 5, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "uniform"}}])
        self.layout_multi = dev.create_pipeline_layout(
            bind_group_layouts=[self.globals_layout, self.texture_layout, self.multi_layout])
        self.sampler_repeat = dev.create_sampler(address_mode_u="repeat", address_mode_v="repeat",
                                                 mag_filter="linear", min_filter="linear", mipmap_filter="linear",
                                                 max_anisotropy=8)
        self.sampler_clamp = dev.create_sampler(address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
                                                mag_filter="linear", min_filter="linear", mipmap_filter="linear")
        self._pipeline_specs = {
            "terrain": dict(vs="vs_terrain", fs="fs_terrain", instanced=False),
            "terrain_plain": dict(vs="vs_terrain", fs="fs_terrain_plain", instanced=False),
            "water": dict(vs="vs_terrain", fs="fs_water", instanced=False, blend=True, depth_write=False),
            "object": dict(vs="vs_object", fs="fs_object", instanced=True),
            "object_test": dict(vs="vs_object", fs="fs_object_test", instanced=True),
            "object_foliage": dict(vs="vs_object", fs="fs_object_foliage", instanced=True, multi=True),
            "object_multi": dict(vs="vs_object", fs="fs_object_multi", instanced=True, multi=True),
            "object_blend": dict(vs="vs_object", fs="fs_object_blend", instanced=True, blend=True,
                                 depth_write=False),
            "wire": dict(vs="vs_object", fs="fs_wire", instanced=True, topology="line-list"),
            # merged roads: blended, no depth write, biased towards the camera
            "road": dict(vs="vs_road", fs="fs_object_blend", instanced=False, blend=True, depth_write=False,
                         depth_bias=ROAD_DEPTH_BIAS),
            "road_solid": dict(vs="vs_road", fs="fs_object", instanced=False, depth_bias=ROAD_DEPTH_BIAS),
        }
        self._pipelines = {}
        self._samplers = {}
        self.white = self.create_texture_rgba(np.full((1, 1, 4), 255, np.uint8))
        self.white_group = self.texture_group(self.white, repeat=True)

    def pipeline(self, name: str):
        """Pipelines are compiled on first use (each costs tens of milliseconds)."""
        p = self._pipelines.get(name)
        if p is None:
            p = self._pipelines[name] = self._pipeline(**self._pipeline_specs[name])
        return p

    def _pipeline(self, vs: str, fs: str, *, instanced: bool, blend: bool = False, depth_write: bool = True,
                  topology: str = "triangle-list", depth_bias: int = 0, multi: bool = False):
        wgpu = self.wgpu
        color = {"format": COLOR_FORMAT}
        if blend:
            color["blend"] = {
                "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
                "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}}
        buffers = [VERTEX_LAYOUT] + ([INSTANCE_LAYOUT] if instanced else [])
        return self.device.create_render_pipeline(
            layout=self.layout_multi if multi else self.layout,
            vertex={"module": self.shader, "entry_point": vs, "buffers": buffers},
            primitive={"topology": topology, "front_face": "ccw", "cull_mode": "none"},
            depth_stencil={"format": DEPTH_FORMAT, "depth_write_enabled": depth_write,
                           "depth_compare": "less-equal", "depth_bias": depth_bias,
                           "depth_bias_slope_scale": -1.0 if depth_bias < 0 else 0.0},
            multisample={"count": 1},
            fragment={"module": self.shader, "entry_point": fs,
                      "targets": [color, {"format": ID_FORMAT, "write_mask": wgpu.ColorWrite.ALL}]},
        )

    # ---- textures -------------------------------------------------------------
    def create_texture_rgba(self, pixels: np.ndarray, srgb: bool = True):
        wgpu = self.wgpu
        h, w = pixels.shape[:2]
        tex = self.device.create_texture(size=(w, h, 1), format="rgba8unorm-srgb" if srgb else "rgba8unorm",
                                         usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        self.device.queue.write_texture({"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
                                        np.ascontiguousarray(pixels), {"offset": 0, "bytes_per_row": w * 4,
                                                                       "rows_per_image": h}, (w, h, 1))
        return tex

    def create_texture(self, t: "_cache.TextureData", max_size: int = 4096, srgb: bool = True):
        """Upload a cached texture; BC data goes to the GPU untouched.

        ``srgb=False`` for data textures (masks and the like) so they are sampled as stored.
        """
        wgpu = self.wgpu
        mips = list(t.mips)
        while len(mips) > 1 and max(mips[0][0], mips[0][1]) > max_size:
            mips.pop(0)
        w0, h0 = mips[0][0], mips[0][1]
        if t.format == "rgba8" or not self.has_bc:
            if t.format != "rgba8":
                from ..core import paa
                dec = {"bc1": paa.decode_dxt1, "bc2": paa.decode_dxt3, "bc3": paa.decode_dxt5}[t.format]
                mips = [(w, h, dec(bytes(d), w, h).tobytes()) for w, h, d in mips]
            fmt, block, bs = "rgba8unorm-srgb" if srgb else "rgba8unorm", 1, 4
        else:
            fmt = {"bc1": "bc1-rgba-unorm", "bc2": "bc2-rgba-unorm", "bc3": "bc3-rgba-unorm"}[t.format]
            if srgb:
                fmt += "-srgb"
            block, bs = 4, (8 if t.format == "bc1" else 16)
            # the base level must be a multiple of the block size
            while len(mips) > 1 and (mips[0][0] % 4 or mips[0][1] % 4):
                mips.pop(0)
            w0, h0 = mips[0][0], mips[0][1]
            if w0 % 4 or h0 % 4:
                return None
            # keep a contiguous chain of exact halvings
            chain = [mips[0]]
            for m in mips[1:]:
                pw, ph = chain[-1][0], chain[-1][1]
                if (m[0], m[1]) != (max(1, pw // 2), max(1, ph // 2)):
                    break
                chain.append(m)
            mips = chain
        # the tiniest levels are never visible but cost one upload call each
        while len(mips) > 1 and max(mips[-1][0], mips[-1][1]) < 16:
            mips.pop()
        tex = self.device.create_texture(size=(w0, h0, 1), format=fmt, mip_level_count=len(mips),
                                         usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        q = self.device.queue
        for level, (w, h, data) in enumerate(mips):
            if block == 1:
                layout = {"offset": 0, "bytes_per_row": w * 4, "rows_per_image": h}
                size = (w, h, 1)
            else:
                bw, bh = (w + 3) // 4, (h + 3) // 4
                layout = {"offset": 0, "bytes_per_row": bw * bs, "rows_per_image": bh}
                size = (bw * 4, bh * 4, 1)
            q.write_texture({"texture": tex, "mip_level": level, "origin": (0, 0, 0)}, data, layout, size)
        return tex

    def sampler(self, clamp_u: bool, clamp_v: bool):
        key = (bool(clamp_u), bool(clamp_v))
        smp = self._samplers.get(key)
        if smp is None:
            smp = self._samplers[key] = self.device.create_sampler(
                address_mode_u="clamp-to-edge" if clamp_u else "repeat",
                address_mode_v="clamp-to-edge" if clamp_v else "repeat",
                mag_filter="linear", min_filter="linear", mipmap_filter="linear", max_anisotropy=8)
        return smp

    def texture_group(self, tex, repeat: bool = True, clamp=None):
        smp = self.sampler(*clamp) if clamp is not None else (self.sampler_repeat if repeat else self.sampler_clamp)
        return self.device.create_bind_group(layout=self.texture_layout, entries=[
            {"binding": 0, "resource": tex.create_view()},
            {"binding": 1, "resource": smp}])

    def buffer(self, data, usage: str):
        wgpu = self.wgpu
        flags = {"vertex": wgpu.BufferUsage.VERTEX, "index": wgpu.BufferUsage.INDEX,
                 "uniform": wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST}[usage]
        return self.device.create_buffer_with_data(data=np.ascontiguousarray(data), usage=flags)


@dataclass
class RenderResult:
    color: np.ndarray                  # (h, w, 4) uint8 sRGB
    ids: np.ndarray | None = None      # (h, w) uint32, 0 = no object, else object index + 1
    depth: np.ndarray | None = None    # (h, w) float32 clip depth 0..1
    stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    def save(self, path, compress_level: int = 1) -> None:
        save_png(self.color, path, compress_level)

    def object_ids(self) -> np.ndarray:
        """Sorted indices (into world.objects) of the objects visible in the image."""
        if self.ids is None:
            return np.zeros(0, dtype=np.int64)
        u = np.unique(self.ids)
        return (u[u > 0] - 1).astype(np.int64)


def save_png(rgba: np.ndarray, path, compress_level: int = 1) -> None:
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(rgba[..., :3]), "RGB").save(path, compress_level=compress_level)


def _grid_indices(n: int) -> np.ndarray:
    """Triangle indices of an n x n vertex grid plus skirt quads on its 4 edges."""
    i = np.arange(n - 1)
    a = (i[:, None] * n + i[None, :]).ravel()
    tris = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], -1).ravel()
    edges = [np.arange(n), np.arange(n) + n * (n - 1), np.arange(n) * n, np.arange(n) * n + n - 1]
    parts = [tris]
    base = n * n
    for k, e in enumerate(edges):
        s = base + k * n + np.arange(n)
        parts.append(np.stack([e[:-1], e[1:], s[:-1], e[1:], s[1:], s[:-1]], -1).ravel())
    return np.concatenate(parts).astype(np.uint32)


_GRID_CACHE: dict[int, np.ndarray] = {}


class Renderer:
    """Renders a world (terrain + objects) or a single model to numpy images."""

    def __init__(self, fs=None, gpu: Gpu | None = None, *, use_cache: bool = True, max_texture_size: int = 1024,
                 colorize_foliage: bool = True):
        if fs is None:
            from ..core.vfs import default_fs
            fs = default_fs()
        self.fs = fs
        self.gpu = gpu
        self.store = _cache.ModelStore(fs, use_cache=use_cache)
        self.store.max_texture_size = max_texture_size
        self.use_cache = use_cache
        self.max_texture_size = max_texture_size
        self.world = None
        self.satellite = None
        self._index = None
        self._chunk_bounds = None
        self._model_radius: dict[int, tuple] = {}
        self._gpu_lods: dict = {}
        self._gpu_tex: dict = {}
        self._tex: dict = {}
        self._land_tex: dict = {}
        self._land = False
        self._road_cache: dict = {}
        self._road_models: dict = {}
        self._road_mask = None
        #: apply the calibrated stand-in for DayZ's ``treeColorization`` (see docs/formats/material.md)
        self.colorize_foliage = colorize_foliage
        self._chunk_tex: dict = {}
        self._targets: dict = {}
        self._globals = None
        self._globals_group = None

    # ---- setup ----------------------------------------------------------------
    def ensure_gpu(self) -> Gpu:
        if self.gpu is None:
            self.gpu = Gpu()
        if self._globals is None:
            self._globals = self.gpu.buffer(np.zeros(128 // 4, np.float32), "uniform")
            self._globals_group = self.gpu.device.create_bind_group(
                layout=self.gpu.globals_layout,
                entries=[{"binding": 0, "resource": {"buffer": self._globals, "offset": 0, "size": 128}}])
        return self.gpu

    def set_world(self, world, satellite="auto") -> None:
        """Use a :class:`~pyarma.core.world.World`.  ``satellite`` is a BMP path, None, or "auto"."""
        from ..core.spatial import GridIndex
        self.world = world
        self._chunk_tex.clear()
        self._model_radius.clear()
        if satellite == "auto":
            satellite = world.meta.get("satellite")
        self.satellite = None
        if satellite:
            try:
                self.satellite = _cache.Satellite(satellite)
            except (OSError, ValueError):
                self.satellite = None
        sx, sz = world.size
        self._index = world.meta.get("index")
        if self._index is None:
            pos = world.positions
            self._index = GridIndex(pos[:, 0], pos[:, 2], cell=128.0, bounds=(0.0, 0.0, sx, sz))
        self._land_tex.clear()
        self._road_cache.clear()
        self._road_models.clear()
        self._road_mask = None
        self._land = bool(self.satellite is None and world.materials and world.material_index is not None)
        if "normals" not in world.meta:
            world.meta["normals"] = _cache.compute_normals(world.heights, world.cell_size)
        h = np.asarray(world.heights)
        ny, nx = h.shape
        cz, cx = math.ceil(ny / CHUNK), math.ceil(nx / CHUNK)
        lo = np.full((cz, cx), np.inf, np.float32)
        hi = np.full((cz, cx), -np.inf, np.float32)
        for j in range(cz):
            rows = h[j * CHUNK:min(ny, (j + 1) * CHUNK + 1)]
            for i in range(cx):
                blk = rows[:, i * CHUNK:min(nx, (i + 1) * CHUNK + 1)]
                lo[j, i], hi[j, i] = blk.min(), blk.max()
        self._chunk_bounds = (lo, hi)

    def load_world(self, path, satellite="auto", source: str = "auto") -> None:
        self.set_world(_cache.load_world(path, use_cache=self.use_cache, source=source), satellite)

    # ---- render targets ---------------------------------------------------------
    def _target(self, w: int, h: int):
        t = self._targets.get((w, h))
        if t is None:
            wgpu, dev = self.gpu.wgpu, self.gpu.device
            usage = (wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
                     | wgpu.TextureUsage.TEXTURE_BINDING)
            t = {
                "color": dev.create_texture(size=(w, h, 1), format=COLOR_FORMAT, usage=usage),
                "id": dev.create_texture(size=(w, h, 1), format=ID_FORMAT, usage=usage),
                "depth": dev.create_texture(size=(w, h, 1), format=DEPTH_FORMAT, usage=usage),
            }
            t["views"] = {k: v.create_view() for k, v in list(t.items())}
            self._targets.clear()           # keep one size around
            self._targets[(w, h)] = t
        return t

    def _read(self, tex, w: int, h: int, bpp: int, dtype) -> np.ndarray:
        src = {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)}
        if dtype is np.float32:
            src["aspect"] = "depth-only"
        data = self.gpu.device.queue.read_texture(
            src,
            {"offset": 0, "bytes_per_row": w * bpp, "rows_per_image": h}, (w, h, 1))
        return np.frombuffer(data, dtype=dtype).reshape(h, w, -1)

    # ---- terrain ----------------------------------------------------------------
    def _select_chunks(self, cam: Camera, planes, size, max_distance: float) -> list:
        """Visible terrain chunks as ``(i, j, step, pixels per metre)``; ``step`` is the grid decimation."""
        world = self.world
        cell = world.cell_size
        lo, hi = self._chunk_bounds
        cz, cx = lo.shape
        jj, ii = np.meshgrid(np.arange(cz), np.arange(cx), indexing="ij")
        span = CHUNK * cell
        blo = np.stack([ii * span, lo, jj * span], -1).reshape(-1, 3).astype(np.float64)
        bhi = np.stack([(ii + 1) * span, hi, (jj + 1) * span], -1).reshape(-1, 3).astype(np.float64)
        vis = aabbs_in_frustum(planes, blo, bhi)
        # distance from the camera to each chunk box
        d = np.linalg.norm(np.maximum(np.maximum(blo - cam.position, cam.position - bhi), 0.0), axis=1)
        if not cam.is_ortho:
            vis &= d <= max_distance
        ids = np.flatnonzero(vis)
        ppm = cam.pixels_per_meter(np.maximum(d[ids], 1.0), size[1])
        out = []
        for k, cid in enumerate(ids):
            j, i = divmod(int(cid), cx)
            step = int(min(8, max(1, 2 ** math.floor(math.log2(max(1.0, 20.0 / (cell * ppm[k])))))))
            out.append((i, j, step, float(ppm[k])))
        return out

    def _terrain_draws(self, chunks: list, stats: dict):
        world = self.world
        h = world.heights
        normals = world.meta["normals"]
        ny, nx = h.shape
        cell = world.cell_size
        cz, cx = self._chunk_bounds[0].shape
        sat = self.satellite
        verts, inds, draws = [], [], []
        vbase = ibase = 0
        for i, j, step, chunk_ppm in chunks:
            rows = np.minimum(np.arange(0, CHUNK + 1, step) + j * CHUNK, ny - 1)
            cols = np.minimum(np.arange(0, CHUNK + 1, step) + i * CHUNK, nx - 1)
            n = rows.size
            hh = np.asarray(h[np.ix_(rows, cols)], dtype=np.float32)
            nn = np.asarray(normals[np.ix_(rows, cols)], dtype=np.float32) * (1.0 / 127.0)
            u = np.linspace(0.0, 1.0, n, dtype=np.float32)
            group = None
            tex_px = 0
            land_uv = None
            if sat is not None:
                group, tex_px = self._chunk_texture(sat, i, j, cx, cz, chunk_ppm)
            elif self._land:
                group, land_uv = self._land_texture(i, j)
            if tex_px:
                u_t = u * ((tex_px - 1.0) / tex_px) + 0.5 / tex_px
            else:
                u_t = u
            v = np.zeros((n * n + 4 * n, 10), np.float32)
            g = v[:n * n].reshape(n, n, 10)
            g[..., 0] = (np.arange(0, CHUNK + 1, step, dtype=np.float32) + i * CHUNK)[None, :] * cell
            g[..., 1] = hh
            g[..., 2] = (np.arange(0, CHUNK + 1, step, dtype=np.float32) + j * CHUNK)[:, None] * cell
            g[..., 3:6] = nn
            if land_uv is not None:
                # satellite segment addressed by world position (the material's texgen)
                ux, uz, u0, vx, vz, v0 = land_uv
                g[..., 6] = g[..., 0] * ux + g[..., 2] * uz + u0
                g[..., 7] = g[..., 0] * vx + g[..., 2] * vz + v0
            else:
                g[..., 6] = u_t[None, :]
                g[..., 7] = u_t[:, None]
            flat = v[:n * n]
            edges = [np.arange(n), np.arange(n) + n * (n - 1), np.arange(n) * n, np.arange(n) * n + n - 1]
            for e_i, e in enumerate(edges):
                s = v[n * n + e_i * n:n * n + (e_i + 1) * n]
                s[:] = flat[e]
                s[:, 1] -= 4.0 * step * cell * 0.25 + 2.0
            idx = _GRID_CACHE.get(n)
            if idx is None:
                idx = _GRID_CACHE[n] = _grid_indices(n)
            verts.append(v)
            inds.append(idx)
            draws.append((ibase, idx.size, vbase, group))
            vbase += v.shape[0]
            ibase += idx.size
        stats["terrain_chunks"] = len(draws)
        stats["terrain_triangles"] = ibase // 3
        if not draws:
            return None
        gpu = self.gpu
        return {"vb": gpu.buffer(np.concatenate(verts), "vertex"),
                "ib": gpu.buffer(np.concatenate(inds), "index"), "draws": draws}

    def _chunk_texture(self, sat, i: int, j: int, cx: int, cz: int, ppm: float):
        """Bind group with the satellite pixels of chunk (i, j) at a mip matching its screen size."""
        world = self.world
        sx, sz = world.size
        sat_ppm = sat.width / sx
        level = int(max(0, min(sat.num_levels - 1, math.floor(math.log2(max(1e-6, sat_ppm / max(ppm, 1e-6)))))))
        key = (i, j, level)
        hit = self._chunk_tex.get(key)
        if hit is None:
            span_px_x = sat.width / (sx / (CHUNK * world.cell_size))
            span_px_z = sat.height / (sz / (CHUNK * world.cell_size))
            x0 = int(round(i * span_px_x)) >> level
            x1 = max(x0 + 1, min(sat.width, int(round((i + 1) * span_px_x))) >> level)
            y0 = int(round(j * span_px_z)) >> level
            y1 = max(y0 + 1, min(sat.height, int(round((j + 1) * span_px_z))) >> level)
            px = sat.region(level, x0, y0, x1, y1)
            tex = self.gpu.create_texture_rgba(px)
            hit = (self.gpu.texture_group(tex, repeat=False), px.shape[1])
            if len(self._chunk_tex) > 600:
                self._chunk_tex.clear()
            self._chunk_tex[key] = hit
        return hit

    def _land_texture(self, i: int, j: int):
        """Satellite segment of terrain chunk (i, j) for worlds textured by land materials.

        The land material of the chunk's centre cell names an rvmat whose stage 0 is the
        satellite segment, addressed by a world-position texgen.  Returns (bind group, uv terms)
        or (None, None) when the material or texture cannot be resolved.
        """
        key = (i, j)
        hit = self._land_tex.get(key)
        if hit is None:
            from ..core import material as _mat
            world = self.world
            hit = (None, None)
            mi = world.material_index
            sx, sz = world.size
            cell = world.cell_size
            x = min((i + 0.5) * CHUNK * cell, sx - 1.0)
            z = min((j + 0.5) * CHUNK * cell, sz - 1.0)
            lx = min(int(x / sx * mi.shape[1]), mi.shape[1] - 1)
            lz = min(int(z / sz * mi.shape[0]), mi.shape[0] - 1)
            idx = int(mi[lz, lx])
            name = world.materials[idx] if 0 <= idx < len(world.materials) else ""
            mat = _mat.load_rvmat(name, self.fs) if name else None
            if mat is not None and mat.stage(0):
                gen = mat.texgen(0)
                tex, _ = self._texture(mat.stage(0))
                if tex is not None and gen.uv_source == _mat.UV_SOURCES["worldpos"]:
                    hit = (self.gpu.texture_group(tex, clamp=(True, True)), gen.world_xz())
            if len(self._land_tex) > 4096:
                self._land_tex.clear()
            self._land_tex[key] = hit
        return hit

    # ---- merged roads -----------------------------------------------------------
    def _is_road_model(self, model_index: int) -> bool:
        hit = self._road_models.get(model_index)
        if hit is None:
            from .roads import is_merged_road
            hit = self._road_models[model_index] = bool(
                is_merged_road(self.store.model_info(self.world.models[model_index])))
        return hit

    def road_mask(self) -> np.ndarray:
        """Boolean array over ``world.objects``: True for merged roads (class road, no geometry)."""
        if self._road_mask is None:
            world = self.world
            per_model = np.array([self._is_road_model(i) for i in range(len(world.models))], dtype=bool)
            if per_model.size == 0:
                self._road_mask = np.zeros(len(world.objects), dtype=bool)
            else:
                self._road_mask = per_model[np.asarray(world.objects["model"])]
        return self._road_mask

    def _road_pieces(self, i: int, j: int):
        """Road pieces that may reach into chunk (i, j): world-space LOD 0 of each, in object order."""
        world = self.world
        span = CHUNK * world.cell_size
        rect = (i * span, j * span, (i + 1) * span, (j + 1) * span)
        cand = self._index.query_box(rect[0] - ROAD_MARGIN, rect[1] - ROAD_MARGIN, rect[2] + ROAD_MARGIN,
                                     rect[3] + ROAD_MARGIN)
        pieces = []
        if cand.size == 0:
            return rect, pieces
        midx = np.asarray(world.objects["model"][cand])
        for obj, m in zip(cand.tolist(), midx.tolist()):
            if not self._is_road_model(int(m)):
                continue
            gm = self.store.model(world.models[int(m)])
            if not gm.lods:
                continue
            lod = gm.lods[0]
            tr = np.asarray(world.objects["transform"][obj], dtype=np.float64)
            rot = tr[:3].T                                   # columns aside, up, dir
            v = np.array(lod.vertices, dtype=np.float64)
            v[:, :3] = (v[:, :3] - np.asarray(gm.center, np.float64)) @ rot.T + tr[3]
            v[:, 3:6] = v[:, 3:6] @ rot.T
            tris = np.asarray(lod.indices).reshape(-1, 3)
            sections = [(sec["texture"], sec["start"] // 3, sec["count"] // 3) for sec in lod.sections]
            pieces.append((obj, v, tris, sections))
        return rect, pieces

    def _road_draws(self, chunks: list, stats: dict):
        """GPU buffers of the draped road mesh of every visible chunk (built once per chunk and step)."""
        from .roads import drape_roads
        out = []
        tris = 0
        for i, j, step, _ppm in chunks:
            key = (i, j, step)
            hit = self._road_cache.get(key, 0)
            if hit == 0:
                hit = None
                rect, pieces = self._road_pieces(i, j)
                if pieces:
                    vertices, by_tex = drape_roads(self.world, pieces, step, rect)
                    if vertices.shape[0]:
                        idx, draws, first = [], [], 0
                        for tex, t in by_tex.items():
                            idx.append(t.reshape(-1))
                            draws.append((tex, first, int(t.size)))
                            first += int(t.size)
                        hit = {"vb": self.gpu.buffer(vertices, "vertex"),
                               "ib": self.gpu.buffer(np.concatenate(idx), "index"), "draws": draws,
                               "triangles": first // 3}
                if len(self._road_cache) > 2048:
                    self._road_cache.clear()
                self._road_cache[key] = hit
            if hit is not None:
                out.append(hit)
                tris += hit["triangles"]
        stats["road_chunks"] = len(out)
        stats["road_triangles"] = tris
        return out

    def _water(self, cam: Camera):
        sx, sz = self.world.size
        m = 30000.0
        v = np.zeros((4, 10), np.float32)
        v[:, 0] = [-m, sx + m, -m, sx + m]
        v[:, 2] = [-m, -m, sz + m, sz + m]
        v[:, 4] = 1.0
        return {"vb": self.gpu.buffer(v, "vertex"),
                "ib": self.gpu.buffer(np.array([0, 2, 1, 1, 2, 3], np.uint32), "index")}

    # ---- objects ----------------------------------------------------------------
    def _gpu_lod(self, model: "_cache.GpuModel", lod_index: int, boxes: bool = False, wire: bool = False):
        key = (model.path.lower(), lod_index, boxes, wire)
        hit = self._gpu_lods.get(key)
        if hit is not None:
            return hit
        gpu = self.gpu
        if boxes or model.missing or not model.lods:
            lo, hi = np.asarray(model.bbox[0], np.float32), np.asarray(model.bbox[1], np.float32)
            v, idx = _box_mesh(lo, hi)
            sections = [_plain_section(idx.size, "#(argb,8,8,3)color(0.85,0.25,0.75,1.0,co)"
                                       if model.missing and not boxes else "#(argb,8,8,3)color(0.62,0.6,0.56,1.0,co)")]
        else:
            lod = model.lods[lod_index]
            v, idx, sections = lod.vertices, lod.indices, lod.sections
        if wire:
            tri = np.asarray(idx).reshape(-1, 3)
            idx = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1).astype(np.uint32)
            sections = [_plain_section(idx.size, "")]
        hit = {"vb": gpu.buffer(v, "vertex"), "ib": gpu.buffer(idx, "index"), "sections": sections,
               "triangles": int(np.asarray(idx).size // 3)}
        self._gpu_lods[key] = hit
        return hit

    def _texture(self, path: str):
        """(gpu texture or None, TextureData or None) for a path, uploaded once."""
        from ..core.material import texture_is_srgb
        key = path.lower()
        hit = self._tex.get(key)
        if hit is None:
            tex = data = None
            if path:
                data = self.store.texture(path)
                if data is not None:
                    tex = self.gpu.create_texture(data, self.max_texture_size, srgb=texture_is_srgb(path))
            hit = self._tex[key] = (tex, data)
        return hit

    def _texture_group(self, path: str, clamp=(False, False)):
        key = (path.lower(), bool(clamp[0]), bool(clamp[1]))
        group = self._gpu_tex.get(key)
        if group is None:
            tex, _ = self._texture(path)
            group = self.gpu.texture_group(tex if tex is not None else self.gpu.white, clamp=clamp)
            self._gpu_tex[key] = group
        return group

    def _multi_groups(self, gl: dict, k: int):
        """Bind groups (colour layer 0; the other layers + parameters) of a multi-material section."""
        hit = gl.setdefault("multi", {}).get(k)
        if hit is None:
            sec = gl["sections"][k]
            gpu = self.gpu
            g1 = self._texture_group(sec["co"][0])
            names = [sec["co"][1], sec["co"][2], sec["co"][3], sec["mask"], sec["mc"]]
            views = []
            for nme in names:
                tex, _ = self._texture(nme)
                views.append((tex if tex is not None else gpu.white).create_view())
            u = np.zeros(64, np.float32)
            for i, xf in enumerate(sec["xf"]):
                u[8 * i:8 * i + 3] = xf[0:3]
                u[8 * i + 3] = float(sec.get("uvset", [0, 0, 0, 0, 1 if sec.get("mask_uv2") else 0])[i])
                u[8 * i + 4:8 * i + 7] = xf[3:6]
            mc_data = self._texture(sec["mc"])[1] if sec["mc"] else None
            u[41] = 1.0 if mc_data is not None else 0.0
            layers = [self._texture(t)[1] for t in sec["co"]]
            u[44:48] = 1.0
            if layers[0] is not None:
                u[44:47] = _srgb_to_linear(layers[0].max[:3])
            for i, d in enumerate(layers):
                u[48 + 4 * i:51 + 4 * i] = _srgb_to_linear(d.avg[:3]) if d is not None else (1.0, 1.0, 1.0)
                u[51 + 4 * i] = 1.0
            buf = gpu.buffer(u, "uniform")
            entries = [{"binding": i, "resource": v} for i, v in enumerate(views)]
            entries.append({"binding": 5, "resource": {"buffer": buf, "offset": 0, "size": 256}})
            g2 = gpu.device.create_bind_group(layout=gpu.multi_layout, entries=entries)
            hit = gl["multi"][k] = (g1, g2)
        return hit

    def _tree_group(self, gl: dict, k: int):
        """Bind group with stage 2 and the parameters of a tree-shader section."""
        hit = gl.setdefault("tree", {}).get(k)
        if hit is None:
            sec = gl["sections"][k]
            tree = sec["tree"]
            gpu = self.gpu
            tex2, data2 = self._texture(tree["stage2"]) if tree["stage2"] else (None, None)
            white = gpu.white.create_view()
            u = np.zeros(64, np.float32)
            u[32:35], u[35], u[36:39] = tree["xf"][0:3], float(tree["uvset"]), tree["xf"][3:6]
            # TreeAdv: base x stage 2 x 2^2.2 in linear space (mid-grey is neutral); classic: plain product
            u[40] = 4.5947 if tree["adv"] else 1.0
            u[41] = 1.0 if tex2 is not None else 0.0
            matrix = None
            if self.colorize_foliage and tree["colorization"] and not tree["trunk"]:
                base = self._texture(sec["texture"])[1]
                if base is not None:
                    avg = np.array(_srgb_to_linear(base.avg[:3]))
                    if data2 is not None:
                        avg = avg * np.array(_srgb_to_linear(data2.avg[:3])) * u[40]
                    matrix = foliage_colorization_matrix(avg)
            if matrix is not None:
                u[42] = 1.0
                for r in range(3):
                    u[48 + 4 * r:51 + 4 * r] = matrix[r]
            buf = gpu.buffer(u, "uniform")
            views = [tex2.create_view() if tex2 is not None else white, white, white, white, white]
            entries = [{"binding": i, "resource": v} for i, v in enumerate(views)]
            entries.append({"binding": 5, "resource": {"buffer": buf, "offset": 0, "size": 256}})
            hit = gl["tree"][k] = gpu.device.create_bind_group(layout=gpu.multi_layout, entries=entries)
        return hit

    def _model_for(self, model_index: int) -> "_cache.GpuModel":
        path = self.world.models[model_index]
        m = self.store.model(path)
        if m.missing and not m.lods:
            tb = self.world.meta.get("template_bounds", {}).get(path.lower())
            if tb and m.info.get("box") is None:
                lo, hi = np.asarray(tb[0], np.float32), np.asarray(tb[1], np.float32)
                if np.all(hi > lo):
                    m.bbox = np.stack([lo, hi])
                    m.center = (lo + hi) * 0.5
                    m.radius = float(np.linalg.norm(hi - lo) * 0.5)
                m.info["box"] = True
        return m

    def _object_draws(self, cam: Camera, planes, size, max_distance: float, stats: dict, boxes: bool,
                      min_pixels: float, lod_bias: float, object_mask=None):
        world = self.world
        objs = world.objects
        if len(objs) == 0:
            return None
        x0, z0, x1, z1 = cam.ground_bounds()
        if not cam.is_ortho:
            x0, x1 = max(x0, cam.position[0] - max_distance), min(x1, cam.position[0] + max_distance)
            z0, z1 = max(z0, cam.position[2] - max_distance), min(z1, cam.position[2] + max_distance)
        pad = 60.0
        cand = self._index.query_box(x0 - pad, z0 - pad, x1 + pad, z1 + pad)
        if object_mask is not None:
            # only draw the objects selected by a boolean array over world.objects
            cand = cand[np.asarray(object_mask)[cand]]
        stats["object_candidates"] = int(cand.size)
        if cand.size == 0:
            return None
        tr = np.asarray(objs["transform"][cand], dtype=np.float64)
        pos = tr[:, 3, :]
        midx = np.asarray(objs["model"][cand])
        # coarse cull with a generous radius, before touching any model
        keep = spheres_in_frustum(planes, pos, np.full(cand.size, 60.0))
        dist = np.linalg.norm(pos - cam.position, axis=1) if not cam.is_ortho else np.zeros(cand.size)
        if not cam.is_ortho:
            keep &= dist <= max_distance
        cand, tr, pos, midx, dist = cand[keep], tr[keep], pos[keep], midx[keep], dist[keep]
        if cand.size == 0:
            return None
        used = np.unique(midx)
        if self.use_cache:
            self.store.prewarm(model_paths=[world.models[int(m)] for m in used
                                            if world.models[int(m)].lower() not in self.store.models])
        models = {int(m): self._model_for(int(m)) for m in used}
        # merged roads are part of the terrain (see _road_draws), never ordinary objects
        road_models = [int(m) for m in used if self._is_road_model(int(m))]
        if road_models:
            keep = ~np.isin(midx, road_models)
            cand, tr, pos, midx, dist = cand[keep], tr[keep], pos[keep], midx[keep], dist[keep]
            if cand.size == 0:
                return None
            used = np.unique(midx)
            models = {int(m): models[int(m)] for m in used}
        radius = np.zeros(int(used.max()) + 1)
        nlods = np.ones(int(used.max()) + 1, dtype=np.int64)
        for m, gm in models.items():
            radius[m] = gm.radius
            nlods[m] = max(1, len(gm.lods))
        scale = np.linalg.norm(tr[:, 0, :], axis=1)
        r = radius[midx] * scale
        keep = spheres_in_frustum(planes, pos, r)
        px = 2.0 * r * cam.pixels_per_meter(np.maximum(dist, 0.5), size[1])
        keep &= px >= min_pixels
        cand, tr, pos, midx, px = cand[keep], tr[keep], pos[keep], midx[keep], px[keep]
        if cand.size == 0:
            return None
        # LOD: full detail above ~350 px on screen, one LOD down per halving
        lod = np.floor(np.log2(np.maximum(350.0 * lod_bias / np.maximum(px, 1e-3), 1.0))).astype(np.int64)
        lod = np.minimum(lod, nlods[midx] - 1)
        # instance matrices: world = R (v - c) + p, with R's columns = aside, up, dir
        rot = np.transpose(tr[:, :3, :], (0, 2, 1))
        centers = np.stack([np.asarray(models[int(m)].center, np.float64) for m in used])
        cmap = np.zeros(int(used.max()) + 1, dtype=np.int64)
        cmap[used] = np.arange(used.size)
        c = centers[cmap[midx]]
        inst = np.zeros(cand.size, dtype=INSTANCE_DTYPE)
        inst["m"][:, :, :3] = rot
        inst["m"][:, :, 3] = pos - np.einsum("nij,nj->ni", rot, c)
        inst["id"] = cand + 1
        key = midx.astype(np.int64) * 16 + lod
        order = np.argsort(key, kind="stable")
        inst = inst[order]
        key = key[order]
        uniq, first, counts = np.unique(key, return_index=True, return_counts=True)
        draws = []
        tris = 0
        want_tex = set()
        for k, f, n in zip(uniq.tolist(), first.tolist(), counts.tolist()):
            gm = models[k // 16]
            gl = self._gpu_lod(gm, k % 16, boxes=boxes)
            draws.append((gl, f, n))
            tris += gl["triangles"] * n
            for sec in gl["sections"]:
                for t in section_textures(sec):
                    if t.lower() not in self._tex:
                        want_tex.add(t)
        if want_tex and self.use_cache:
            self.store.prewarm(texture_paths=sorted(want_tex))
        stats["objects_drawn"] = int(cand.size)
        stats["object_models"] = int(used.size)
        stats["object_batches"] = len(draws)
        stats["object_triangles"] = int(tris)
        return {"instances": self.gpu.buffer(inst, "vertex"), "draws": draws, "count": int(cand.size)}

    # ---- frame ------------------------------------------------------------------
    def _write_globals(self, cam: Camera, sun, ambient: float, fog: bool, textures: bool, unlit: bool,
                       alpha_ref: float, sky) -> None:
        g = np.zeros(32, np.float32)
        g[:16] = cam.view_proj().T.astype(np.float32).ravel()
        g[16:19] = sun
        g[19] = ambient
        g[20:23] = cam.position
        g[23] = alpha_ref
        g[24:27] = _srgb_to_linear(sky)
        g[27] = 1.0 if (fog and not cam.is_ortho) else 0.0
        g[28] = cam.far * 0.45
        g[29] = cam.far * 0.985
        g[30] = 1.0 if textures else 0.0
        g[31] = 1.0 if unlit else 0.0
        self.gpu.device.queue.write_buffer(self._globals, 0, g.tobytes())

    def render(self, camera: Camera, size=(1920, 1080), *, terrain: bool = True, objects: bool = True,
               water: bool = True, boxes: bool = False, sun=None, ambient: float = 0.42, fog: bool = True,
               max_distance: float | None = None, ids: bool = False, depth: bool = False,
               min_pixels: float = 1.5, lod_bias: float = 1.0, textures: bool = True,
               sky=(0.52, 0.66, 0.85), readback: bool = True, object_mask=None,
               opaque_objects: bool = False) -> RenderResult:
        """Render the current world.  Returns an image plus optional id/depth buffers."""
        if self.world is None:
            raise RuntimeError("no world loaded (call load_world or set_world)")
        t0 = time.perf_counter()
        gpu = self.ensure_gpu()
        w, h = int(size[0]), int(size[1])
        camera.aspect = w / h
        if max_distance is None:
            max_distance = camera.far
        camera.far = min(camera.far, max_distance) if not camera.is_ortho else camera.far
        sun = sun_direction() if sun is None else np.asarray(sun, dtype=np.float64)
        sun = sun / np.linalg.norm(sun)
        planes = frustum_planes(camera.view_proj())
        stats: dict = {}
        timings: dict = {}
        self._write_globals(camera, sun, ambient, fog, textures, False, 0.4, sky)
        t1 = time.perf_counter()
        chunks = self._select_chunks(camera, planes, (w, h), max_distance)
        tdraw = self._terrain_draws(chunks, stats) if terrain else None
        want_roads = objects and (object_mask is None or bool(np.asarray(object_mask)[self.road_mask()].any()))
        rdraw = self._road_draws(chunks, stats) if want_roads else None
        t2 = time.perf_counter()
        odraw = self._object_draws(camera, planes, (w, h), max_distance, stats, boxes, min_pixels,
                                   lod_bias, object_mask) if objects else None
        t3 = time.perf_counter()
        result = self._draw(w, h, camera, tdraw, odraw, water and terrain, ids, depth, sky, textures,
                            readback=readback, opaque_objects=opaque_objects, road_draws=rdraw)
        t4 = time.perf_counter()
        timings.update(setup=t1 - t0, terrain_prepare=t2 - t1, objects_prepare=t3 - t2, draw_readback=t4 - t3,
                       total=t4 - t0)
        stats.update(self.store.stats)
        stats["errors"] = len(self.store.errors)
        result.stats, result.timings = stats, timings
        return result

    def _draw(self, w, h, camera, tdraw, odraw, water, want_ids, want_depth, sky, textures=True,
              wire_draws=None, readback: bool = True, opaque_objects: bool = False,
              road_draws=None) -> RenderResult:
        gpu = self.gpu
        target = self._target(w, h)
        views = target["views"]
        enc = gpu.device.create_command_encoder()
        # the clear colour is given in linear space for an sRGB target
        lin = _srgb_to_linear(sky)
        rp = enc.begin_render_pass(
            color_attachments=[
                {"view": views["color"], "resolve_target": None, "clear_value": (lin[0], lin[1], lin[2], 1.0),
                 "load_op": "clear", "store_op": "store"},
                {"view": views["id"], "resolve_target": None, "clear_value": (0, 0, 0, 0),
                 "load_op": "clear", "store_op": "store"}],
            depth_stencil_attachment={"view": views["depth"], "depth_clear_value": 1.0,
                                      "depth_load_op": "clear", "depth_store_op": "store"})
        rp.set_bind_group(0, self._globals_group)
        if tdraw is not None:
            rp.set_vertex_buffer(0, tdraw["vb"])
            rp.set_index_buffer(tdraw["ib"], "uint32")
            current = None
            for first, count, base, group in tdraw["draws"]:
                name = "terrain" if group is not None else "terrain_plain"
                if name != current:
                    rp.set_pipeline(gpu.pipeline(name))
                    current = name
                rp.set_bind_group(1, group if group is not None else gpu.white_group)
                rp.draw_indexed(count, 1, first, base, 0)
        if road_draws:
            # merged roads: right after the terrain they lie on, before ordinary objects
            rp.set_pipeline(gpu.pipeline("road_solid" if opaque_objects else "road"))
            for rd in road_draws:
                rp.set_vertex_buffer(0, rd["vb"])
                rp.set_index_buffer(rd["ib"], "uint32")
                for tex, first, count in rd["draws"]:
                    rp.set_bind_group(1, self._texture_group(tex) if textures else gpu.white_group)
                    rp.draw_indexed(count, 1, first, 0, 0)
        blended = []
        if odraw is not None:
            rp.set_pipeline(gpu.pipeline("object"))
            rp.set_vertex_buffer(1, odraw["instances"])
            for gl, first, n in odraw["draws"]:
                rp.set_vertex_buffer(0, gl["vb"])
                rp.set_index_buffer(gl["ib"], "uint32")
                for k, sec in enumerate(gl["sections"]):
                    if sec["kind"] == "multi":
                        g1, g2 = self._multi_groups(gl, k)
                        rp.set_pipeline(gpu.pipeline("object_multi"))
                        rp.set_bind_group(1, g1)
                        rp.set_bind_group(2, g2)
                        rp.draw_indexed(sec["count"], n, sec["start"], 0, first)
                        continue
                    mode = sec.get("alpha", "opaque")
                    if opaque_objects:
                        mode = "opaque"         # diagnostics: every section writes depth, alpha ignored
                    elif mode == "blend" or sec.get("no_zwrite"):
                        blended.append((gl, sec, first, n))
                        continue
                    if sec.get("tree") is not None:
                        rp.set_pipeline(gpu.pipeline("object_foliage"))
                        rp.set_bind_group(1, self._texture_group(sec["texture"], sec.get("clamp", (False, False))))
                        rp.set_bind_group(2, self._tree_group(gl, k))
                        rp.draw_indexed(sec["count"], n, sec["start"], 0, first)
                        continue
                    name = "object" if mode == "opaque" else "object_test"
                    rp.set_pipeline(gpu.pipeline(name))
                    rp.set_bind_group(1, self._texture_group(sec["texture"], sec.get("clamp", (False, False))))
                    rp.draw_indexed(sec["count"], n, sec["start"], 0, first)
        if wire_draws is not None:
            rp.set_pipeline(gpu.pipeline("wire"))
            rp.set_vertex_buffer(1, wire_draws["instances"])
            rp.set_bind_group(1, gpu.white_group)
            for gl, first, n in wire_draws["draws"]:
                rp.set_vertex_buffer(0, gl["vb"])
                rp.set_index_buffer(gl["ib"], "uint32")
                rp.draw_indexed(gl["sections"][0]["count"], n, 0, 0, first)
        if water:
            wq = self._water(camera)
            rp.set_pipeline(gpu.pipeline("water"))
            rp.set_bind_group(1, gpu.white_group)
            rp.set_vertex_buffer(0, wq["vb"])
            rp.set_index_buffer(wq["ib"], "uint32")
            rp.draw_indexed(6, 1, 0, 0, 0)
        if blended:
            # alpha-blended and no-depth-write (decal) sections, after everything opaque, in file order
            rp.set_pipeline(gpu.pipeline("object_blend"))
            rp.set_vertex_buffer(1, odraw["instances"])
            for gl, sec, first, n in blended:
                rp.set_vertex_buffer(0, gl["vb"])
                rp.set_index_buffer(gl["ib"], "uint32")
                rp.set_bind_group(1, self._texture_group(sec["texture"], sec.get("clamp", (False, False))))
                rp.draw_indexed(sec["count"], n, sec["start"], 0, first)
        rp.end()
        gpu.device.queue.submit([enc.finish()])
        self.color_view = views["color"]
        if not readback:
            return RenderResult(color=np.zeros((0, 0, 4), np.uint8))
        color = self._read(target["color"], w, h, 4, np.uint8)
        out = RenderResult(color=color)
        if want_ids:
            out.ids = self._read(target["id"], w, h, 4, np.uint32)[..., 0]
        if want_depth:
            out.depth = self._read(target["depth"], w, h, 4, np.float32)[..., 0]
        return out

    # ---- single model -------------------------------------------------------------
    def render_model(self, path: str, camera: Camera | None = None, size=(1280, 960), *, lod: int = 0,
                     wireframe: bool = False, textures: bool = True, sun=None, ambient: float = 0.5,
                     ids: bool = False, depth: bool = False, sky=(0.36, 0.38, 0.42),
                     readback: bool = True) -> RenderResult:
        """Render one P3D (game path, OS path, or a path inside a mounted PBO)."""
        t0 = time.perf_counter()
        gpu = self.ensure_gpu()
        w, h = int(size[0]), int(size[1])
        model = self.store.model(path)
        if model.missing and path in self.store.errors:
            raise FileNotFoundError(f"{path}: {self.store.errors[path]}")
        t1 = time.perf_counter()
        if camera is None:
            camera = self.model_camera(model, w / h)
        camera.aspect = w / h
        lod = max(0, min(lod, len(model.lods) - 1))
        inst = np.zeros(1, dtype=INSTANCE_DTYPE)
        inst["m"][0, :, :3] = np.eye(3)
        inst["id"] = 1
        ibuf = gpu.buffer(inst, "vertex")
        sun = sun_direction(azimuth_deg=215.0) if sun is None else np.asarray(sun, dtype=np.float64)
        sun = sun / np.linalg.norm(sun)
        self._write_globals(camera, sun, ambient, False, textures, False, 0.4, sky)
        gl = self._gpu_lod(model, lod)
        odraw = {"instances": ibuf, "draws": [(gl, 0, 1)]}
        wire = None
        if wireframe:
            wire = {"instances": ibuf, "draws": [(self._gpu_lod(model, lod, wire=True), 0, 1)]}
        t2 = time.perf_counter()
        res = self._draw(w, h, camera, None, odraw, False, ids, depth, sky, textures, wire, readback=readback)
        t3 = time.perf_counter()
        res.timings = {"model_load": t1 - t0, "prepare": t2 - t1, "draw_readback": t3 - t2, "total": t3 - t0}
        res.stats = {"lod": lod, "lods": len(model.lods), "triangles": gl["triangles"],
                     "sections": len(gl["sections"]), **self.store.stats, "errors": len(self.store.errors)}
        return res

    @staticmethod
    def model_camera(model: "_cache.GpuModel", aspect: float = 4 / 3, azimuth_deg: float = 215.0,
                     elevation_deg: float = 20.0, distance_scale: float = 1.0) -> Camera:
        """A camera that frames the whole model."""
        lo, hi = np.asarray(model.bbox[0], np.float64), np.asarray(model.bbox[1], np.float64)
        center = (lo + hi) * 0.5
        radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 0.01)
        cam = Camera.oblique(center, radius, aspect, azimuth_deg, elevation_deg, fov=40.0)
        if distance_scale != 1.0:
            cam.position = center + (cam.position - center) * distance_scale
        cam.near = max(radius * 0.01, 0.005)
        cam.far = float(np.linalg.norm(cam.position - center)) + radius * 4
        return cam


FOLIAGE_TARGET_HUE = 100.0      # degrees: the green that colourised crowns are turned to
FOLIAGE_HUE_LIMIT = 80.0        # crowns already greener than this are left alone


def foliage_colorization_matrix(avg_linear_rgb):
    """CALIBRATED APPROXIMATION, not a specified formula.

    DayZ tree materials carry a ``treeColorization`` parameter whose formula is unknown.  Crown
    textures of such materials are orange/brown; this returns a 3x3 matrix (rows) that rotates
    the hue of the crown's average colour to ``FOLIAGE_TARGET_HUE`` about the grey axis and
    darkens it slightly, or None when the crown is already green.  The parameter values
    themselves are not used.
    """
    import colorsys
    rgb = np.clip(np.asarray(avg_linear_rgb, dtype=np.float64), 1e-6, None)
    hue = colorsys.rgb_to_hsv(*(rgb / rgb.max()))[0] * 360.0
    if hue >= FOLIAGE_HUE_LIMIT and hue <= 180.0:
        return None
    if hue > 180.0:
        hue -= 360.0                               # reds just below 0 degrees
    angle = math.radians(FOLIAGE_TARGET_HUE - hue)
    c, s_ = math.cos(angle), math.sin(angle)
    k = np.full((3, 3), 1.0 / 3.0)
    w = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]) / math.sqrt(3.0)
    # rotation about (1,1,1); with RGB as axes a positive angle moves red towards green
    rot = c * np.eye(3) + (1.0 - c) * k + s_ * w
    return (rot * 0.85).astype(np.float32)


def _plain_section(count: int, texture: str) -> dict:
    return {"start": 0, "count": int(count), "texture": texture, "flags": 0, "kind": "simple", "foliage": False,
            "alpha": "opaque", "clamp": [False, False], "no_zwrite": False}


def section_textures(sec: dict) -> list:
    """Every texture path a section record needs."""
    if sec["kind"] == "multi":
        return [t for t in (*sec["co"], sec["mask"], sec["mc"]) if t]
    out = [sec["texture"]] if sec["texture"] else []
    if sec.get("tree") and sec["tree"]["stage2"]:
        out.append(sec["tree"]["stage2"])
    return out


def _srgb_to_linear(rgb):
    return [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb]


def _box_mesh(lo, hi):
    """Flat-shaded box as (N, 8) vertices + uint32 indices."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    faces = [
        ((0, 1, 0), [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]),
        ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
        ((1, 0, 0), [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
        ((-1, 0, 0), [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]),
        ((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0, 0, -1), [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]),
    ]
    v = np.zeros((24, 10), np.float32)
    idx = []
    for f, (n, corners) in enumerate(faces):
        for k, c in enumerate(corners):
            v[f * 4 + k, :3] = c
            v[f * 4 + k, 3:6] = n
            v[f * 4 + k, 6:8] = (k in (1, 2), k in (2, 3))
        b = f * 4
        idx += [b, b + 1, b + 2, b, b + 2, b + 3]
    return v, np.asarray(idx, np.uint32)
