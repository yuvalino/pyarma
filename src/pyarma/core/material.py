"""Materials: one description for ODOL-embedded materials and .rvmat files.

A :class:`Material` answers what a renderer needs for a model section: which
shader family it uses, the stage textures, and the UV source/transform of
every stage.  See docs/formats/material.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Material", "TexGen", "from_odol", "from_config", "load_rvmat", "PIXEL_SHADERS",
           "FOLIAGE_SHADERS", "MULTI"]

#: Pixel shader ids as stored in ODOL materials (public wiki table) -> rvmat ``PixelShaderID`` names.
PIXEL_SHADERS = {
    0: "Normal", 1: "NormalDXTA", 2: "NormalMap", 3: "NormalMapThrough", 4: "NormalMapSpecularDIMap",
    5: "NormalMapDiffuse", 6: "Detail", 8: "Water", 10: "White", 12: "AlphaShadow", 13: "AlphaNoShadow",
    15: "DetailMacroAS", 18: "NormalMapSpecularMap", 19: "NormalMapDetailSpecularMap",
    20: "NormalMapMacroASSpecularMap", 21: "NormalMapDetailMacroASSpecularMap",
    22: "NormalMapSpecularDIMap", 23: "NormalMapDetailSpecularDIMap", 24: "NormalMapMacroASSpecularDIMap",
    25: "NormalMapDetailMacroASSpecularDIMap", 56: "Glass", 58: "NormalMapSpecularThrough", 59: "Grass",
    60: "NormalMapThroughSimple", 102: "Super", 103: "Multi", 107: "Tree", 110: "Skin", 111: "CalmWater",
    114: "TreeAdv", 116: "TreeAdvTrunk",
}
_BY_NAME = {v.lower(): k for k, v in PIXEL_SHADERS.items()}
MULTI = 103
#: Shaders whose alpha is a cut-out (leaves, grass), never a blend.
FOLIAGE_SHADERS = frozenset({3, 58, 59, 60, 107, 114, 116})

#: ``uvSource`` values.  1 = first UV set ("tex"); 5 was observed on every multi-material mask
#: stage whose rvmat says ``uvSource = "tex1"`` (second UV set).
UV_TEX, UV_TEX1 = 1, 5
_UV_BY_NAME = {"none": 0, "tex": UV_TEX, "tex1": UV_TEX1}


@dataclass
class TexGen:
    uv_source: int = UV_TEX
    #: rows (u', v'): u' = a*u + b*v + c
    u: tuple = (1.0, 0.0, 0.0)
    v: tuple = (0.0, 1.0, 0.0)

    @property
    def second_set(self) -> bool:
        return self.uv_source == UV_TEX1


@dataclass
class Material:
    name: str = ""
    pixel_shader: int = 0
    stages: list = field(default_factory=list)          # texture path per stage ("" = none)
    texgens: list = field(default_factory=list)         # TexGen per stage (same length as stages)
    render_flags: int = 0

    @property
    def shader_name(self) -> str:
        return PIXEL_SHADERS.get(self.pixel_shader, str(self.pixel_shader))

    @property
    def is_multi(self) -> bool:
        return self.pixel_shader == MULTI and len(self.stages) >= 5

    @property
    def is_foliage(self) -> bool:
        return self.pixel_shader in FOLIAGE_SHADERS

    def stage(self, i: int) -> str:
        return self.stages[i] if 0 <= i < len(self.stages) else ""

    def texgen(self, i: int) -> TexGen:
        return self.texgens[i] if 0 <= i < len(self.texgens) else TexGen()


def _texgen_from_matrix(uv_source: int, m) -> TexGen:
    # m = 12 floats: rows aside, up, dir, pos.  u' = u*aside.x + v*up.x + pos.x ; v' likewise with .y
    return TexGen(int(uv_source), (float(m[0]), float(m[3]), float(m[9])), (float(m[1]), float(m[4]), float(m[10])))


def from_odol(info: dict) -> Material:
    """Build from the dict the ODOL reader stores in ``Lod.material_info``."""
    gens = [_texgen_from_matrix(g["uv_source"], g["matrix"]) for g in info.get("texgens", [])]
    idx = info.get("stage_texgen", [])
    stages = list(info.get("stages", []))
    texgens = [gens[idx[i]] if i < len(idx) and idx[i] < len(gens) else TexGen() for i in range(len(stages))]
    return Material(info.get("name", ""), int(info.get("pixel_shader", 0)), stages, texgens,
                    int(info.get("render_flags", 0)))


def _cfg_texgen(cls) -> TexGen:
    src = _UV_BY_NAME.get(str(cls.get("uvSource", "tex")).lower(), UV_TEX)
    t = cls.get("uvTransform")
    if t is None:
        return TexGen(src)
    a = [float(x) for x in t.get("aside", [1, 0, 0])]
    u = [float(x) for x in t.get("up", [0, 1, 0])]
    p = [float(x) for x in t.get("pos", [0, 0, 0])]
    return TexGen(src, (a[0], u[0], p[0]), (a[1], u[1], p[1]))


def from_config(cfg, name: str = "") -> Material:
    """Build from a parsed .rvmat (text or rapified)."""
    shader = str(cfg.get("PixelShaderID", "Normal"))
    ps = _BY_NAME.get(shader.lower(), 0)
    gens = {}
    stages: dict[int, tuple] = {}
    for key, cls in cfg.classes():
        low = key.lower()
        if low.startswith("texgen") and low[6:].isdigit():
            gens[int(low[6:])] = _cfg_texgen(cls)
    for key, cls in cfg.classes():
        low = key.lower()
        if low.startswith("stage") and low[5:].isdigit():
            n = int(low[5:])
            if "texGen" in cls and str(cls["texGen"]).strip().lstrip("-").isdigit():
                tg = gens.get(int(cls["texGen"]), TexGen())
            else:
                tg = _cfg_texgen(cls)
            stages[n] = (str(cls.get("texture", "")), tg)
    count = max(stages) + 1 if stages else 0
    return Material(name, ps, [stages.get(i, ("", TexGen()))[0] for i in range(count)],
                    [stages.get(i, ("", TexGen()))[1] for i in range(count)])


def load_rvmat(path: str, fs) -> Material | None:
    """Read an rvmat through a FileSystem; None if it does not exist or cannot be parsed."""
    try:
        return from_config(fs.read_config(path), path)
    except Exception:       # noqa: BLE001 - a missing/broken material must not stop a model load
        return None
