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

## Tree shaders (Tree and TreeAdv families)

Source: **internal spec: foliage**, plus the data checks noted.

| Fact | Source |
|---|---|
| The leaf / bark colour is the section texture; stage 2 is a colour-multiplier map whose alpha is ambient occlusion; stage 2 uses texgen 2, which in DayZ rvmats reads the second UV set | internal spec: foliage; observed on the sections of all `P:\DZ\plants*` models: texgen 2 stores uvSource 5 (second set) for every material that carries `treeColorization` and for 348 of 408 TreeAdv/TreeAdvTrunk sections that do not |
| Classic Tree family: albedo = texture x stage 2.  TreeAdv family: albedo = texture x stage 2 x 4.5947 (= 2^2.2) in linear space, so an sRGB mid-grey stage 2 is neutral | internal spec: foliage |
| TreeAdv material colours (ambient, forced diffuse, emissive) are lighting parameters, not tints | internal spec: foliage.  pyarma never tinted with them and does not model them |
| DayZ material version 20: the sixth colour slot holds the rvmat's `treeColorization[]`, and the 104-byte extension block starts with `plantWind[]` | internal spec: foliage; checked on `t_betulapendula_1f.p3d`: embedded (-0.08, -15, 2, 0) and (0.05, 0.1, 50.95, 5.5) equal the loose rvmat's arrays |

Exposed as `Material.tree_colorization`, `Material.plant_wind` and `Material.colors`.

### Foliage colour: a calibrated approximation, not a specification

The formula behind `treeColorization` is **unknown** (it is not in any source available to this
project).  What the data shows: DayZ crown textures of materials *with* the parameter are
orange/brown (average hue 20-54 degrees over 75 sampled sections) and their stage-2 maps are
neutral grey, while crown textures of materials *without* it are yellow-green (median hue 65).

`pyarma.render.renderer.foliage_colorization_matrix` is a stand-in: for crown (not trunk)
sections of materials that carry the parameter, it rotates the hue of the crown's average colour
to 100 degrees (green) about the grey axis and darkens it by 15 %.  The parameter's *values* are
not used.  It is on by default and switchable (`Renderer(colorize_foliage=False)`,
`ShotSession(colorize_foliage=False)`, `--no-foliage-colorize`), in which case crowns show their
stored colours.  Nobody has compared the result with the game; treat the greens as plausible,
not as accurate.

## Alpha

| Rule | Source |
|---|---|
| Binarized models: section flag 0x100 = alpha blended, 0x200 = alpha tested, neither = opaque (texture alpha ignored) | internal spec (**replaces** deciding from the texture format) |
| MLOD: from the face texture's PAA `FLAG` tag (bit 0 blend, bit 1 test); a procedural colour blends when a < 1 | internal spec |
| Shaders NormalDXTA, the "Through" family and the Tree family force alpha test; material flags AlphaTest32/64/128 turn blend into test | internal spec |
| Section flags 0x4000 / 0x8000 clamp U / V | internal spec |
| Material flag NoZWrite: no depth write (drawn in the blended pass) | internal spec |

Tree-shader alpha.  The internal spec says tree shaders modulate alpha with screen-space noise
("alpha dither") and then test it at 0.5.  Checked on data how leaf alpha behaves per mip level:

| Texture | share of texels with alpha >= 0.5, mip 0 -> mip 5 | note |
|---|---|---|
| DayZ `t_betulapendula_3s_leaves_co.paa` (DXT1, FLAG 2) | 0.150 -> 0.146 | binary alpha, coverage kept in every mip; AVGC alpha = 0.15 = that coverage |
| Arma 2 `t_acer2s_1_ca.paa` (DXT5) | 0.252 -> 0.231 | same behaviour; AVGC alpha 0.25 |
| Arma 2 PMC `b_amygdalusn1s_ep1_1_can.paa` (128 px) | 0.031 -> 0.000 | soft alpha: 21 % of texels lie in 0.16..0.5, almost none above 0.5 |

So a plain 0.5 test is right for the first two kinds (their mips preserve coverage, and neither
AVGC nor MAXC rescales alpha - MAXC is white everywhere), but removes the soft-alpha PMC bushes,
which in the engine get their partial coverage from the noise modulation.  pyarma therefore
uses a dithered test for tree shaders: texels with alpha >= 0.5 always pass, below 0.12 never,
and in between a share that grows with alpha passes (threshold `0.12 + 0.38 * noise^2`, noise
fixed per pixel so renders stay deterministic).  For binary-alpha textures this equals the 0.5
test; for soft ones it keeps the foliage.  This **replaces** the earlier flat 0.16 threshold.
The exact noise function of the engine is not specified, so the in-between coverage is an
approximation.

Other deliberate deviations (pyarma choices, not format facts):

* blended sections are drawn after all opaque geometry in batch order, not strictly back to
  front or in file order; AddBlend is drawn as normal blending.

## Verification

`tests/test_material.py`: rvmat parsing with inheritance and both styles; section records of
`house_1w01.p3d` equal the model's section list and flags; embedded material = loose rvmat; the
mask selects layer 3 on the roof; a top-down render's roof patch has the chromaticity of the roof
sheet texture; cached and freshly built section records are identical; DayZ tree parameters equal
the rvmat's; a birch crown renders green-dominant with the colourisation and orange without;
Capraia's most common Arma 2 trees keep their crowns.
