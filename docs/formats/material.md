# Materials and section texturing (`pyarma.core.material`, `pyarma.render.cache.build_sections`)

How a model section gets its colour.  Sources as in [README.md](README.md), plus
**internal spec: model texturing** - a plain-language specification written for this project by
a separate author (not part of this repository).  Where a behaviour was first inferred from
data and later replaced by the spec, the table says so.

## Material records

| Fact | Source |
|---|---|
| An ODOL LOD embeds every material it uses: numbered stage textures, a list of UV generators ("texgens"), per stage the index of its texgen, and one extra thermal stage that is not a numbered stage | wiki `P3D_File_Format_-_ODOLV4x`; thermal stage kept separate per internal spec: model texturing |
| Texgen = `ulong uvSource` + 12 floats (rows aside, up, dir, pos); `u' = u*aside.x + v*up.x + pos.x`, `v' = u*aside.y + v*up.y + pos.y` | wiki (layout); formula first checked on `house_1w01.p3d` against its rvmat, confirmed by the internal spec |
| `uvSource`: 0 none, 1 first UV set (`tex`), 5 second UV set (`tex1`), others position/normal based | 1 from the wiki, 5 first observed (mask stages of house_1w01 / a_castle_bastion); full list from the internal spec |
| rvmat files: `StageN { texture; texGen }` + `TexGenK { uvSource; class uvTransform }`, or old style where each `StageN` carries its own `uvSource`/`uvTransform`; a stage without `texGen` uses texgen N (max 7); classes may inherit (`class TexGen5 : TexGen0 {};`), nested classes included | wiki `Multimaterial` (example); observed in DayZ rvmats; rules from the internal spec.  Checked: the loose rvmat of house_1w01's wall material gives the same stages and texgens as the embedded record |
| Pixel shader ids (102 Super, 103 Multi, 107 Tree, 114 TreeAdv, 116 TreeAdvTrunk, 127 SuperExt, ...) | wiki table, completed from the internal spec |
| Material render flags by bit: 1 NoZWrite, 6 AddBlend, 7-9 AlphaTest32/64/128, ... | internal spec: model texturing |
| A section's material index outside the LOD's material list is followed by a material *name* string (normally empty) | internal spec (the wiki shows a single byte; identical for empty names) |

## Base colour of a section

Section texture; else stage 0 of its material; else white.  (internal spec: model texturing.
**Replaces** the earlier pyarma heuristic "first `_co`/`_ca` stage texture".)

Texture names ending in `.tga`/`.png` resolve to the `.paa` of the same name (first observed on
MLOD road parts under `P:\DZ`, rule confirmed by the internal spec).  Colour and macro maps are
sampled as sRGB; masks, normal, detail, specular and ambient maps as linear data, decided by the
file name's last `_suffix` (internal spec; before that everything was sampled as sRGB, which
skewed mask values).

Procedural textures `#(argb,w,h,mips)color(r,g,b,a,tag)` become a 1x1 texture.  Other formats
(`rgb`, `ai`, `a`, `i`) are accepted; other functions (`fresnel`, ...) are ignored (white).

## Multi-material (pixel shader "Multi")

| Fact | Source |
|---|---|
| Stages 0-3 colour layers, 4 mask, 5-8 detail/specular, 9 macro map, 10 ambient, 11-14 normal maps | wiki `Multimaterial` |
| Mask red/green/blue blend towards layers 1/2/3 over layer 0 | first **observed** (roof of house_1w01 samples blue and stage 3 is the roof sheet); confirmed by the internal spec |
| Blend: successive lerp in R, G, B order; only layer 0 is multiplied by the max colour (`MAXC` tag) of its texture | internal spec (**replaces** the assumed plain lerp) |
| Coordinates are fixed per slot: layer k uses texgen k, mask and macro map use texgen 4; each texgen picks its own UV set | internal spec (**replaces** "the texgen index stored with the stage"; identical on the DayZ files seen) |
| Macro map re-tints: `factor = macro.rgb / average layered colour`, clamped to 0..2, applied with weight `macro.a` | internal spec (**replaces** the assumed `mix(colour, macro.rgb, macro.a)`).  pyarma takes the average colour of each layer from its `AVGC` tag |

Not implemented: detail, specular, ambient and normal maps (the renderer is diffuse only).

## Hidden sections

Sections whose flags contain 0x400000 (hidden face) or 0x10000000 (hidden proxy face) are not
drawn (internal spec; **replaces** the guess "no texture and no material in a LOD with proxies").
Example: section 0 of `house_1w01.p3d` LOD 0 has flags 0x10002000 and 19 triangles = 19 proxies.

## Alpha

| Rule | Source |
|---|---|
| Binarized models: section flag 0x100 = alpha blended, 0x200 = alpha tested, neither = opaque (texture alpha ignored) | internal spec (**replaces** deciding from the texture format) |
| MLOD: from the face texture's PAA `FLAG` tag (bit 0 blend, bit 1 test); a procedural colour blends when a < 1 | internal spec |
| Shaders NormalDXTA, the "Through" family and the Tree family force alpha test; material flags AlphaTest32/64/128 turn blend into test | internal spec |
| Section flags 0x4000 / 0x8000 clamp U / V | internal spec |
| Material flag NoZWrite: no depth write (drawn in the blended pass) | internal spec |

Deliberate deviations (pyarma choices, not format facts):

* the alpha test threshold is 0.5, **except** tree/bush shaders, which use 0.16.  Observed: leaf
  texels of `b_amygdalusn1s_ep1_1_can.paa` have alpha 50..128 of 255, and a 0.5 cut-out removes
  most of the foliage without the engine's alpha-to-coverage;
* blended sections are drawn after all opaque geometry in batch order, not strictly back to
  front or in file order; AddBlend is drawn as normal blending.

## Verification

`tests/test_material.py`: rvmat parsing with inheritance and both styles; section records of
`house_1w01.p3d` equal the model's section list and flags; embedded material = loose rvmat; the
mask selects layer 3 on the roof; a top-down render's roof patch has the chromaticity of the roof
sheet texture; cached and freshly built section records are identical.
