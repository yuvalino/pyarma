# WRP worlds (`pyarma.core.wrp`)

## 8WVR (Visitor / Arma 2 Terrain Builder export)

| Fact | Source |
|---|---|
| Header `"8WVR"`, texture grid x/y, terrain grid x/y (ulong), `float cellSize` | wiki `Wrp_File_Format_-_8WVR`; observed in the Capraia WRP (1024, 1024, 1024, 1024, 10.0) |
| `float elevations[y][x]`, row 0 = south ("bottom-left to top-right") | wiki; confirmed: equal to `heightfield.asc` after flipping the ASC rows |
| `ushort materialIndex[y][x]` | wiki |
| `ulong nMaterials`, each a chain of `ulong length + chars`, ended by length 0; entry 0 is empty | wiki; observed (1,843 materials, `...\data\layers\P_000-000_L00_L05.rvmat`) |
| Objects until EOF: `float[12] transform; ulong id; ulong nameLength; char name[nameLength]`; the last record has length 0 | wiki; observed |
| Transform = 4 rows of 3 floats: aside, up, dir, position (x east, y up, z north) | observed: last 3 floats are map coordinates; rotation rows match Terrain Builder yaw |
| The cell size belongs to the texture grid; terrain cell = `cellSize * texGrid / terrainGrid` | wiki `Wrp_File_Format_-_OPRWv17_to_24` (header notes) |
| The object position is the model's *bounding centre*, not its origin | observed: `wrp.y - (terrain + relative height)` equals the model's bounding-centre y (median error 8 cm over 188,323 objects) while x/z equal the Terrain Builder export exactly |

## 1WZD (DayZ Terrain Builder export)

Not documented on the wiki.  Everything below was **observed in
`P:\ngs\isoladicapraia\isoladicapraia.wrp`** after it was re-exported with the DayZ tools:

* identical to 8WVR up to and including the material list (same header fields, grids, names);
* each object record has **4 extra bytes between the name length and the name**
  (`00 EF 3F 01` on every object; meaning unknown), i.e. the record header is 60 bytes;
* the terminating record has length 0 (its floats are NaN patterns `88 7F C8 7F`).

Check: parsing with these rules yields exactly 188,323 objects and 505 distinct models - the
same numbers as `source\objects.txt` - and leaves exactly one 56-byte terminator.

## OPRW (binarized)

Implemented for version 32 (DayZ) and, untested on real files, 15..25.  The layout follows
**internal spec: oprw** (a plain-language specification written for this project, not part of
this repository; for v32 it was itself worked out from the two DayZ worlds).  The wiki page
`Wrp_File_Format_-_OPRWv17_to_24` covers the older versions and agrees on the overall order.

What pyarma reads: grid header, land material index grid (quadtree), heightmap (LZO, row 0 =
south), land material names, model names, static entities, and the flat block of fixed-size
object records (64 bytes in v32: id, model index, 4x3 transform, two trailing u32).  Skipped:
geography and sound grids, peaks, the `ENFI` blob, persistence and subdivision grids, the road
network, map objects.  Object transforms use the same bounding-centre convention as 8WVR.

Verified on `P:\DZ\worlds\chernarusplus\world\ChernarusPlus.wrp` and
`P:\DZ\worlds\enoch\world\enoch.wrp` (`tests/test_oprw.py`):

| | ChernarusPlus | Enoch |
|---|---|---|
| terrain grid, cell | 2048 x 2048, 7.5 m | 2048 x 2048, 6.25 m |
| land grid, cell | 256 x 256, 60 m | 256 x 256, 50 m |
| world size | 15360 m | 12800 m |
| objects / models | 2,971,218 / 2,352 | 2,931,496 / 2,468 |
| bytes left after the last block | 0 | 0 |

Observed, independent of the spec: `House_1W01.p3d` placements have their model origin within
1.5 m (median) of the terrain when the heightmap is read row 0 = south, and tens of metres off
with the transposed grid; the land material of a cell names an rvmat whose stage 0 is the
satellite segment `s_AAA_BBB_lco.paa`, addressed by a `worldPos` texgen that maps that cell
into 0..1 (this is how the renderer textures such terrains).
