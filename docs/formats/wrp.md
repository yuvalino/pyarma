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

## OPRW (binarized) - not implemented

`read_oprw` raises `WrpError`.  The wiki page `Wrp_File_Format_-_OPRWv17_to_24` documents
versions up to 24 (Arma 2); DayZ ships version 32 (`P:\DZ\worlds\chernarusplus\world\ChernarusPlus.wrp`),
whose differences have not been worked out yet.
