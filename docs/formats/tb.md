# Terrain Builder sources (`pyarma.core.tb`)

All facts on this page were observed in `P:\ngs\isoladicapraia\source\`.

## heightfield.asc

Standard ESRI ASCII grid: header lines `ncols`, `nrows`, `xllcorner`, `yllcorner`, `cellsize`,
`NODATA_value`, then rows of numbers, **northernmost row first** (general, ESRI format).
pyarma flips it so that row 0 is south, like WRP elevations.  Capraia: 1024 x 1024, cell 10,
xllcorner 200000, heights -50..445.

## objects.txt

One object per line: `"name";x;y;yaw;pitch;roll;scale;z;` (+ one more field, always `0` here).

| Field | Meaning | How we know |
|---|---|---|
| name | template name (key into the .tml libraries) | all 505 names resolve in `TemplateLibs\*.tml` |
| x, y | easting, northing; x includes the ASC `xllcorner` (200000) | subtracting it gives 0..10240 and matches WRP x/z exactly |
| yaw | degrees, clockwise seen from above | rotation rows equal the WRP matrices (188,323 objects, tolerance 2e-3) |
| roll | degrees, applied after yaw about the world z axis, negative sense: `M = Rz(-roll) Ry(yaw)` | the 196 objects with roll (max 0.09 deg) match the WRP matrices only with this order and sign |
| pitch | degrees | **unverified** - no object in the data has pitch; assumed `Rz(-roll) Rx(pitch) Ry(yaw)` |
| scale | uniform scale | matches the WRP row lengths |
| z | height of the model's own y = 0 plane above the terrain | see below |

Relation to WRP positions: `wrp.y = terrain(x, z) + z + BoundingCenter.y * scale`, with the
template's `BoundingCenter`.  With bilinear terrain interpolation the median error against the
exported WRP is 8 cm (95th percentile 46 cm); the exact interpolation Terrain Builder uses on
slopes was not determined (splitting cells into triangles along either diagonal fits no better).

## .tml template libraries

XML: `<Library name=...>` containing `<Template>` elements with `<Name>`, `<File>` (game path of
the p3d) and `<BoundingMin>`, `<BoundingMax>`, `<BoundingCenter>` (`X`/`Y`/`Z` attributes).
`BoundingCenter` equals the ODOL header's bounding centre of the model (checked on
`a_castle_bastion`).  Parsed with regular expressions because such files are not guaranteed to
be well-formed XML.

## layers.cfg

A text config (see config.md): `class Layers { class <name> { texture = ...; material = ...; }; };`
and `class Legend { picture = ...; class Colors { <name>[] = {{r,g,b}, ...}; }; };`.

## satellite.bmp

Uncompressed 24-bit BMP, 10240 x 10240, bottom-up (general BMP format).  Its bottom row is the
southern edge of the map, 1 pixel = 1 m here.  The renderer memory-maps it.
