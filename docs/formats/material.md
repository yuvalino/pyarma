# Materials and section texturing (`pyarma.core.material`, `pyarma.render.cache.build_sections`)

How a model section gets its colour.  Sources as in [README.md](README.md).

## Where the material comes from

| Fact | Source |
|---|---|
| An ODOL LOD embeds every material it uses: stage textures, a list of UV transforms ("texgens") and, per stage, the index of its transform | wiki `P3D_File_Format_-_ODOLV4x` (`LodMaterial`, `LodStageTexture.TransformIndex`, `LodStageTransform`) |
| A texgen = `ulong uvSource` + 12 floats: rows aside, up, dir, pos; `u' = u*aside.x + v*up.x + pos.x`, `v' = u*aside.y + v*up.y + pos.y` | wiki (layout); the formula was checked on `house_1w01.p3d`: embedded values `1.75, 1.75, pos.y 0.15` equal the rvmat's `aside[]={1.75,0,0}; up[]={0,1.75,0}; pos[]={0,0.15,0}` |
| MLOD faces name an `.rvmat` file instead; the same data is in its `StageN { texture; texGen / uvSource + uvTransform }` and `TexGenN` classes | wiki `Multimaterial` (example rvmat); observed in `P:\DZ\structures\residential\houses\data\housev_1i1_int_multi.rvmat` |
| `uvSource` value 1 = first UV set (`"tex"`); value 5 = second UV set (`"tex1"`) | wiki lists 1 = "Tex"; 5 = `tex1` observed: every embedded mask stage whose rvmat says `uvSource = "tex1"` stores 5 (house_1w01, a_castle_bastion) |
| Pixel shader ids (102 Super, 103 Multi, 107 Tree, 114 TreeAdv, 116 TreeAdvTrunk, ...) | wiki `P3D_File_Format_-_ODOLV4x` (reference table) |
| An ODOL LOD stores further UV sets after the first in its vertex table | wiki (`UVSets[nUVs-1]`); observed: second set of the house lies in 0..1 |

## Multi-material (pixel shader "Multi")

| Fact | Source |
|---|---|
| Stages 0-3 colour maps, 4 mask, 5-8 detail/specular, 9 macro map, 10 ambient, 11-14 normal maps; the model face has no texture | wiki `Multimaterial` |
| The mask's RGB "determine the mixing of the layers"; macro map and ambient map use the mask's coordinates; the macro map is a lerp with the base | wiki `Multimaterial` |
| Which mask colour selects which layer: black = stage 0, red = 1, green = 2, blue = 3 | **observed**: on `house_1w01.p3d` the roof vertices sample the mask at mean (0.22, 0.03, 0.73) and stage 3 is the roof sheet texture; on `a_castle_bastion.p3d` the top sampled blue too. Black = stage 0 follows from the wall base. |
| Blend formula | **assumed**: `mix(mix(mix(c0, c1, r), c2, g), c3, b)`, then `mix(c, macro.rgb, macro.a)`.  The wiki does not give the formula. |

## Other shaders

The section's own texture is the colour map.  When a section has no texture, pyarma takes the
first `_co`/`_ca` stage texture of its material (heuristic).  Procedural textures
`#(argb,w,h,mips)color(r,g,b,a,type)` become a 1x1 texture of that colour (syntax observed in
embedded stages; documented on the wiki's procedural textures page).

Detail, macro (outside Multi), ambient, specular and normal maps are ignored: the renderer is
diffuse only.

## Sections that are not drawn

A section with neither texture nor material in a LOD that has proxies is the set of proxy
placeholder triangles (observed: `house_1w01.p3d` LOD 1 has 19 proxies and exactly one such
section of 19 triangles).  It is dropped.

## Alpha

pyarma rule, not a format fact:

* foliage shaders (Tree, TreeAdv, TreeAdvTrunk, Grass, the "Through" family): alpha is a cut-out
  with a low threshold (0.16).  Observed: in `b_amygdalusn1s_ep1_1_can.paa` leaf texels have
  alpha 50..128 of 255, so the usual 0.5 threshold removes the foliage;
* other sections whose texture has an alpha channel (DXT2-5 or the PAA `FLAG` tag): texels with
  alpha >= 0.4 are drawn opaque, the rest is alpha-blended in a second pass without depth
  writes (glass, wire fences);
* everything else is opaque.

## Verification

`tests/test_material.py`: section records of `house_1w01.p3d` equal the model's section list;
the mask selects layer 3 on the roof; a top-down render's roof patch has the chromaticity of
`roof_grey_old_wave_01_co.paa` rather than the brick or plank maps.
