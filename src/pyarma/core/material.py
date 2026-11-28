"""Materials: one description for ODOL-embedded materials and .rvmat files.

A :class:`Material` answers what a renderer needs for a model section: the
shader, the numbered stage textures, the list of UV generators ("texgens")
and which alpha behaviour the material forces.  See docs/formats/material.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Material", "TexGen", "from_odol", "from_config", "load_rvmat", "PIXEL_SHADERS",
           "ALPHA_TEST_SHADERS", "MULTI", "RENDER_FLAGS", "texture_is_srgb", "UV_SOURCES"]

#: Pixel shader ids as stored in embedded materials -> rvmat ``PixelShaderID`` names.
PIXEL_SHADERS = {
    0: "Normal", 1: "NormalDXTA", 2: "NormalMap", 3: "NormalMapThrough", 4: "NormalMapGrass",
    5: "NormalMapDiffuse", 6: "Detail", 7: "Interpolation", 8: "Water", 9: "WaterSimple", 10: "White",
    11: "WhiteAlpha", 12: "AlphaShadow", 13: "AlphaNoShadow", 15: "DetailMacroAS", 16: "NormalMapMacroAS",
    17: "NormalMapDiffuseMacroAS", 18: "NormalMapSpecularMap", 19: "NormalMapDetailSpecularMap",
    20: "NormalMapMacroASSpecularMap", 21: "NormalMapDetailMacroASSpecularMap",
    22: "NormalMapSpecularDIMap", 23: "NormalMapDetailSpecularDIMap", 24: "NormalMapMacroASSpecularDIMap",
    25: "NormalMapDetailMacroASSpecularDIMap", 56: "Glass", 57: "NonTL", 58: "NormalMapSpecularThrough",
    59: "Grass", 60: "NormalMapThroughSimple", 61: "NormalMapSpecularThroughSimple", 62: "Road", 63: "Shore",
    64: "ShoreWet", 65: "Road2Pass", 66: "ShoreFoam", 67: "NonTLFlare", 68: "NormalMapThroughLowEnd",
    98: "Sprite", 99: "SpriteSimple", 100: "Cloud", 101: "Horizon", 102: "Super", 103: "Multi",
    104: "TerrainX", 105: "TerrainSimpleX", 106: "TerrainGrassX", 107: "Tree", 108: "TreePRT",
    109: "TreeSimple", 110: "Skin", 111: "CalmWater", 112: "TreeAToC", 113: "GrassAToC", 114: "TreeAdv",
    115: "TreeAdvSimple", 116: "TreeAdvTrunk", 117: "TreeAdvTrunkSimple", 118: "TreeAdvAToC",
    119: "TreeAdvSimpleAToC", 120: "TreeSN", 121: "SpriteExtTi", 122: "TerrainSNX", 127: "SuperExt",
    128: "SuperAToC", 129: "NonTLHeatHaze",
}
_BY_NAME = {v.lower(): k for k, v in PIXEL_SHADERS.items()}
MULTI = 103
#: Shaders that force a cut-out (alpha test) whatever the texture says.
ALPHA_TEST_SHADERS = frozenset({1, 3, 58, 60, 61, 107, 108, 109, 114, 115, 116, 117, 120})
#: The tree shader families: classic (Tree...) and advanced (TreeAdv... crown and trunk).
FOLIAGE_SHADERS = frozenset({107, 108, 109, 112, 114, 115, 116, 117, 118, 119, 120})
TREE_ADV_SHADERS = frozenset({114, 115, 116, 117, 118, 119})
TREE_TRUNK_SHADERS = frozenset({116, 117})

#: Material render flags, bit index -> name.
RENDER_FLAGS = ["AlwaysInShadow", "NoZWrite", "LandShadow", "", "NoColorWrite", "NoAlphaWrite", "AddBlend",
                "AlphaTest32", "AlphaTest64", "AlphaTest128", "Road", "NoTIWrite"]
_FLAG_BIT = {n.lower(): i for i, n in enumerate(RENDER_FLAGS) if n}

UV_SOURCES = {"none": 0, "tex": 1, "texwateranim": 2, "pos": 3, "norm": 4, "tex1": 5, "worldpos": 6,
              "worldnorm": 7, "texshoreanim": 8}
UV_TEX, UV_TEX1 = 1, 5

_LINEAR_SUFFIXES = ("_dt", "_detail", "_cdt", "_mco", "_no", "_non", "_nopx", "_noex", "_nohq", "_novhq",
                    "_nofhq", "_nof", "_nofex", "_ns", "_nsex", "_nshq", "_normalmap", "_mask", "_as", "_sm",
                    "_smdi", "_dtsmdi", "_sky", "_lco")
_LINEAR_TAGS = tuple(s[1:] for s in _LINEAR_SUFFIXES)


_SAT_TILE = __import__("re").compile(r"(^|[\\/])s_\d+_\d+_lco$")


def texture_is_srgb(path: str) -> bool:
    """Colour and macro maps are sRGB; masks, normal, detail, specular and AS maps are linear.

    The type comes from the name's last ``_suffix`` (or the tag of a procedural colour).
    """
    low = path.lower().strip()
    if low.startswith("#"):
        tag = low.rsplit(")", 1)[0].rsplit(",", 1)[-1].strip()
        return tag not in _LINEAR_TAGS
    stem = low.rsplit(".", 1)[0]
    if _SAT_TILE.search(stem):
        return True                 # satellite segments are colour despite the _lco suffix
    i = stem.rfind("_")
    return stem[i:] not in _LINEAR_SUFFIXES if i >= 0 else True


@dataclass
class TexGen:
    uv_source: int = UV_TEX
    #: rows (u', v'): u' = a*u + b*v + c
    u: tuple = (1.0, 0.0, 0.0)
    v: tuple = (0.0, 1.0, 0.0)
    #: contribution of the third source coordinate (the "dir" row); only used by 3-D sources
    w: tuple = (0.0, 0.0)

    def world_xz(self) -> tuple:
        """For ``uvSource = worldPos``: (u_per_x, u_per_z, u_0, v_per_x, v_per_z, v_0).

        The source is the world position (x, height, z); the height terms are ignored.
        """
        return (self.u[0], self.w[0], self.u[2], self.v[0], self.w[1], self.v[2])

    @property
    def second_set(self) -> bool:
        return self.uv_source == UV_TEX1

    def row(self) -> list:
        return list(self.u) + list(self.v)


@dataclass
class Material:
    name: str = ""
    pixel_shader: int = 0
    stages: list = field(default_factory=list)          # numbered stages only: texture path ("" = none)
    stage_texgen: list = field(default_factory=list)    # per stage: index into ``texgens``
    texgens: list = field(default_factory=list)         # TexGen by index
    render_flags: int = 0
    thermal_stage: str = ""
    #: emissive / ambient / diffuse / forced_diffuse / specular as RGBA lists (when known).  For the
    #: TreeAdv family these are shader parameters, not tints.
    colors: dict = field(default_factory=dict)
    #: DayZ only: ``treeColorization[]`` and ``plantWind[]`` (None when the material has none)
    tree_colorization: tuple | None = None
    plant_wind: tuple | None = None

    @property
    def shader_name(self) -> str:
        return PIXEL_SHADERS.get(self.pixel_shader, str(self.pixel_shader))

    @property
    def is_multi(self) -> bool:
        return self.pixel_shader == MULTI

    @property
    def forces_alpha_test(self) -> bool:
        return self.pixel_shader in ALPHA_TEST_SHADERS

    @property
    def is_foliage(self) -> bool:
        return self.pixel_shader in FOLIAGE_SHADERS

    def flag(self, name: str) -> bool:
        return bool(self.render_flags >> _FLAG_BIT[name.lower()] & 1)

    @property
    def alpha_test_flag(self) -> bool:
        return bool(self.render_flags & 0x380)

    def stage(self, i: int) -> str:
        return self.stages[i] if 0 <= i < len(self.stages) else ""

    def slot(self, k: int) -> TexGen:
        """Texgen number ``k`` (identity on the first UV set when it is not stored)."""
        return self.texgens[k] if 0 <= k < len(self.texgens) else TexGen()

    def texgen(self, stage: int) -> TexGen:
        """The texgen a stage refers to through its stored index (default: its own number, max 7)."""
        k = self.stage_texgen[stage] if 0 <= stage < len(self.stage_texgen) else min(stage, 7)
        return self.slot(k)


def _texgen_from_matrix(uv_source: int, m) -> TexGen:
    # m = 12 floats: rows aside, up, dir, pos.  u' = u*aside.x + v*up.x + pos.x ; v' likewise with .y
    return TexGen(int(uv_source), (float(m[0]), float(m[3]), float(m[9])), (float(m[1]), float(m[4]), float(m[10])),
                  (float(m[6]), float(m[7])))


def from_odol(info: dict) -> Material:
    """Build from the dict the ODOL reader stores in ``Lod.material_info``."""
    gens = [_texgen_from_matrix(g["uv_source"], g["matrix"]) for g in info.get("texgens", [])]
    stages = list(info.get("stages", []))
    idx = list(info.get("stage_texgen", []))
    idx += [min(i, 7) for i in range(len(idx), len(stages))]
    tc = info.get("tree_colorization")
    pw = info.get("plant_wind")
    return Material(info.get("name", ""), int(info.get("pixel_shader", 0)), stages, idx, gens,
                    int(info.get("render_flags", 0)), info.get("thermal_stage", ""),
                    {k: v for k, v in info.get("colors", {}).items() if k != "slot6"},
                    tuple(tc) if tc is not None and any(tc) else None,
                    tuple(pw) if pw is not None and any(pw) else None)


def _cfg_texgen(cls) -> TexGen:
    src = UV_SOURCES.get(str(cls.lookup("uvSource", "tex")).lower(), UV_TEX)
    t = cls.lookup("uvTransform")
    if t is None or not hasattr(t, "lookup"):
        return TexGen(src)
    a = [float(x) for x in t.lookup("aside", [1, 0, 0])]
    u = [float(x) for x in t.lookup("up", [0, 1, 0])]
    p = [float(x) for x in t.lookup("pos", [0, 0, 0])]
    d = [float(x) for x in t.lookup("dir", [0, 0, 1])]
    return TexGen(src, (a[0], u[0], p[0]), (a[1], u[1], p[1]), (d[0], d[1]))


def _floats(v):
    try:
        t = tuple(float(x) for x in v) if isinstance(v, list) and v else None
    except (TypeError, ValueError):
        return None
    return t if t and any(t) else None


def from_config(cfg, name: str = "") -> Material:
    """Build from a parsed .rvmat (text or rapified).  Class inheritance is honoured."""
    shader = str(cfg.get("PixelShaderID", "Normal"))
    ps = _BY_NAME.get(shader.lower(), 0)
    classes = {k.lower(): v for k, v in cfg.classes()}
    new_style = "texgen0" in classes
    gens: dict[int, TexGen] = {}
    stages: dict[int, tuple] = {}
    if new_style:
        for key, cls in classes.items():
            if key.startswith("texgen") and key[6:].isdigit():
                gens[int(key[6:])] = _cfg_texgen(cls)
    for key, cls in classes.items():
        if key.startswith("stage") and key[5:].isdigit():
            n = int(key[5:])
            if new_style:
                raw = str(cls.lookup("texGen", min(n, 7))).strip()
                k = int(float(raw)) if raw.replace(".", "", 1).lstrip("-").isdigit() else min(n, 7)
            else:
                k = min(n, 7)
                gens[k] = _cfg_texgen(cls)
            stages[n] = (str(cls.lookup("texture", "")), max(0, min(k, 7)))
    textured = [n for n, (t, _) in stages.items() if t]
    count = max(textured) + 1 if textured else 0
    ngen = max(gens) + 1 if gens else 0
    flags = 0
    for f in cfg.get("renderFlags", []) or []:
        bit = _FLAG_BIT.get(str(f).lower())
        if bit is not None:
            flags |= 1 << bit
    ti = classes.get("stageti")
    return Material(name, ps, [stages.get(i, ("", 0))[0] for i in range(count)],
                    [stages.get(i, ("", min(i, 7)))[1] for i in range(count)],
                    [gens.get(i, TexGen()) for i in range(ngen)], flags,
                    str(ti.lookup("texture", "")) if ti is not None else "",
                    {k: [float(x) for x in cfg[n]] for k, n in (
                        ("emissive", "emmisive"), ("ambient", "ambient"), ("diffuse", "diffuse"),
                        ("forced_diffuse", "forcedDiffuse"), ("specular", "specular"))
                     if isinstance(cfg.get(n), list)},
                    _floats(cfg.get("treeColorization")), _floats(cfg.get("plantWind")))


def load_rvmat(path: str, fs) -> Material | None:
    """Read an rvmat through a FileSystem; None if it does not exist or cannot be parsed.

    Names starting with ``#`` refer to a class in the game config, not to a file.
    """
    if not path or path.startswith("#"):
        return None
    try:
        return from_config(fs.read_config(path), path)
    except Exception:       # noqa: BLE001 - a missing/broken material must not stop a model load
        return None
