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

Relation to WRP positions: `z` is the height of the model's **origin** above the ground **under that
origin** (not under x/y, which is the bounding centre): `origin = (x, y) - (BoundingCenter * M).xz`,
`origin.y = terrain(origin) + z`, and the WRP position is `origin + BoundingCenter * M`.  Templates with
`<AutoCenter>0</AutoCenter>` are placed by the origin itself (their BoundingCenter is only the middle of
the box).  Verified on Capraia: all 188,323 rows against the original release (99.9 % within 7 mm) and
191,090 rows against a fresh Terrain Builder export (within 1.5 cm).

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
