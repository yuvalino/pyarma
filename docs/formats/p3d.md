# P3D models (`pyarma.core.p3d`)

Both readers return `Model(lods)`; each `Lod` has render-ready numpy arrays.  Conventions
chosen by pyarma: positions in *model-origin* (MLOD) space, outward normals, triangles wound
so that `cross(p1 - p0, p2 - p0)` points along the outward normal, UVs with v down.

## MLOD (`mlod.py`)

| Fact | Source |
|---|---|
| `"MLOD"`, `ulong version (0x101)`, `ulong nLods`, then LODs | wiki `P3D_File_Format_-_MLOD` |
| LOD = `"P3DM"`/`"SP3X"`, major, minor, nPoints, nNormals, nFaces, flags, points (xyz + flags), normals (xyz), faces, `"TAGG"`, taggs, `float resolution` | wiki `P3D_File_Format_-_MLOD` |
| P3DM face = `ulong nVerts (3/4)`, 4 x (`point, normal, u, v`), `ulong flags`, `asciiz texture`, `asciiz material`; SP3X has a 32-char texture name first | wiki `P3D_Lod_Faces` |
| P3DM tagg = `byte active; asciiz name; ulong size; data`; SP3X name is 64 chars; `#EndOfFile#` ends the list | wiki `P3D_File_Format_-_MLOD` |
| `#Property#` = two 64-char strings; a non-`#` tagg of size nPoints + nFaces is a named selection (point weights then face flags) | wiki `P3D_File_Format_-_MLOD`, `P3D_Named_Selections` |
| Proxies are selections named `proxy:<path>.<number>` | wiki `P3D_File_Format_-_MLOD` |
| Stored normals point inward ("must be inverted") | wiki `P3D_File_Format_-_MLOD`; confirmed: negated normals point away from the centroid on `P:\Bandage_mlod.p3d` (100 % of vertices) |
| Reversing the corner order gives faces whose geometric normal agrees with the negated vertex normals | observed on `P:\Bandage_mlod.p3d` (mean dot 0.95) |
| LOD resolution values (1e13 geometry, 1e15 memory, ...) | wiki `P3D_Model_Info` ("Resolution Values") |

## ODOL (`odol.py`) - v40..v50 (Arma / Arma 2 / OA) and v53..v56 (DayZ)

### Header

| Fact | Source |
|---|---|
| `"ODOL"`, `ulong version`, `ulong nLods` | wiki `P3D_File_Format_-_ODOLV4x` |
| ModelInfo starts with `float resolutions[nLods]`, then `ulong`, 2 floats, 3 ulongs, vec3, 2 colours, float viewDensity, bbox min, bbox max, (v52+: visual bbox min/max), boundingCenter, geometryCenter, centerOfMass | wiki `P3D_Model_Info` |
| All LOD points are relative to the bounding centre: `MLOD point = ODOL point + centre` | wiki `P3D_Model_Info`; confirmed against MLOD pairs |
| After ModelInfo + animations: `ulong start[nLods]; ulong end[nLods]` file offsets | wiki `P3D_File_Format_-_ODOLV4x` |
| LODs are *not* stored in table order; ranges tile the rest of the file exactly and the last ends at EOF | observed in `P:\ca\plants_pmc\bush\b_hip2s_pmc.p3d`, `P:\DZ\structures\residential\houses\House_1W01.p3d`, `P:\ca\structures\castle\a_castle_bastion.p3d` |

pyarma does **not** decode the variable-length middle of ModelInfo (skeleton, DayZ extras) or the
animation classes.  It finds the offset table structurally: the unique position after the fixed
prefix where 2n integers describe n contiguous ranges ending at EOF.  This found the table in
100 % of 4,391 sampled files.

### LOD body

| Fact | Source |
|---|---|
| Order of blocks: proxies, sub-skeleton map, bone links, (v50+: vertex count; else point flags), 2 ulongs, bbox min/max, centre, radius, textures, materials, 2 edge arrays, faces, sections, named selections, properties, frames, colours/flags, vertex table size, (v50+: point flags), vertex table | wiki `P3D_File_Format_-_ODOLV4x` (`ODOLv4xLod`) |
| v51+ has one extra float after the vertex count | wiki (listed for v52); observed in v53/v54/v56 files (`P:\Bandage.p3d`: the 4 bytes `88 7F 88 7F` after the count) |
| Proxy = `asciiz, float[12], ulong, ulong, long, ulong` | wiki `P3D_Lod_Proxies` |
| Arrays are `ulong count` + data, packed only when the raw size is >= 1024 bytes (LZO from v47, LZSS before); "condensed" arrays add a `bool defaultFill` | wiki `P3D_File_Format_-_ODOLV4x` |
| Face = `byte n (3/4); ushort index[n]`; preceded by `ulong nFaces; ulong allocationSize; ushort 0` | wiki `P3D_Lod_Faces` |
| Section = 2 face offsets, 2 material offsets, user value, `short textureIndex`, `ulong flags`, `long materialIndex` (+1 byte if -1), `ulong n` + n floats | wiki `P3D_Lod_Sections`; the trailing `ulong 2 + 2 floats` read as a counted array is our interpretation, consistent with every sampled file |
| Section face offsets are byte offsets in the in-memory layout: 8 bytes per triangle, 10 per quad | wiki `P3D_Lod_Faces` ("AllocationSize"), `P3D_Lod_Sections` |
| Named selection = name, faces (ushort[]), `ulong 0`, `bool`, sections (ulong[]), vertices (ushort[]), weights (byte[]) | wiki `P3D_Named_Selections` |
| Material = name, type, 6 colours, specular power, pixel/vertex shader ids, main light, fog mode, surface (asciiz), render flags array, stage count, texgen count, stages (`filter, asciiz texture, texgen index`, + 1 byte from type 11), texgens (`ulong + float[12]`), one trailing stage from type 10 | wiki `P3D_File_Format_-_ODOLV4x` (`LodMaterial`, `LodStageTexture`, `LodStageTransform`) |
| **DayZ**: an extra block sits between the 6 colours and specular power: 56 bytes in material type 16 (v53), 104 bytes in type 20 (v54, v56) | observed: `P:\bread.p3d` (v53, type 16), `P:\Bandage.p3d` (v54, type 20) hex dumps - the pixel shader id / surface string only line up with these sizes; then confirmed by parsing 2,753 v56 files without error. The wiki only says v53 "added Specular... and thermal info to rvmats" |
| UV set (v45+) = 4 floats (min u, min v, max u, max v) + condensed array of 2 x int16; `uv = (i16 / 65535 + 0.5) * (max - min) + min` | wiki (structure: "float uvScaling[4]", compressed UV); the decode formula was confirmed by comparing UV ranges with the MLOD of the same model (equal to 1e-3) |
| Normals (v45+) = condensed array of ulong, 3 x 10-bit signed fields, / 511 | wiki `CompressedXYZTriplet` |
| Normal sign: the wiki scales by **-1/511**; pyarma uses +1/511 | observed: with -1/511 normals are exactly opposite (dot -0.9999) to the MLOD reader's outward normals on `P:\Bandage.p3d` vs `P:\Bandage_mlod.p3d` |
| Vertex table continues with ST coords, vertex bone refs, neighbour refs - not read (not needed; the LOD end offset is known) | wiki `VertexTable` |
| Diffuse texture of a section with no face texture: first `_co`/`_ca` stage texture of its embedded material | pyarma heuristic; observed on `a_castle_bastion.p3d` (multi-material walls) |

### Verification

* **Every** model on the data drive parses and passes `core.p3d.validate` (index ranges, sections
  contiguous and covering all faces, non-zero normals of unit length, visual LODs inside the header
  bounding box, selections in range, no unknown LOD type) - `tools/validate_models.py`:
  * `P:\DZ`: 8,258 files (8,073 ODOL v56 + 185 MLOD), 53,722 LODs, 0 problems.  7,830 files have a
    geometry LOD, 4,586 a memory LOD.  Data oddities reported as warnings, not errors: 3,222 LODs
    contain some zero-length normals (stored as packed value 0), 2 LODs have extreme UV values.
  * `P:\ca`: 4,912 files (ODOL v40/v48/v49/v50 + 3 MLOD), 41,856 LODs, 0 problems.
* MLOD cross-check (`tools/compare_mlod_pairs.py`): for the 13 models that exist as ODOL and as an
  editable MLOD copy in `P:\` (5 x v53, 8 x v54), all 54 visual LODs have identical triangle
  counts, bounding boxes, UV ranges, orientation and texture sets.  For 8 of those models the
  current **v56** build under `P:\DZ` was compared with the same MLOD: all 40 visual LODs match
  (one model, m14, has a different bounding box, i.e. a newer build of the mesh).
* Render check (`tools/render_models.py`): every 30th model of `P:\DZ` (276) - 274 draw visible
  geometry, 2 have no visual LOD.
* Observed while validating: the sub-skeleton bone map is stored raw even when it is 1024+ bytes
  (`P:\ca\characters2\civil\woman\valentinavictim\valentinavictim.p3d`, the only file with
  such a large map), although the wiki calls it "potentially compressed".

### Not implemented

Skeleton and animation classes, the rest of ModelInfo (mass, class/damage strings), edges,
LOD frames (skipped), ST coordinates, bone weights.  ODOL v7 (OFP) and v58+ (Arma 3) are rejected.
