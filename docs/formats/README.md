# Format notes and provenance

pyarma is a clean-room implementation.  Every fact used by the readers comes from one of:

* **wiki** - the public Bohemia Interactive community wiki, read through Wayback Machine
  snapshots: `https://web.archive.org/web/2024/https://community.bistudio.com/wiki/<Page>`;
* **observed** - looking at real data files (hex dumps, counts, round trips);
* **black box** - running a third-party tool and using only its output; its code was never
  read;
* **general** - well known public algorithms (S3TC/DXT block layout, LZO1X stream format).

No engine source and no decompiled code was consulted.

| File | Formats |
|---|---|
| [compression.md](compression.md) | LZSS, LZO1X |
| [pbo.md](pbo.md) | PBO archives |
| [paa.md](paa.md) | PAA / PAC textures |
| [config.md](config.md) | config.cpp / rvmat text, rapified binary |
| [p3d.md](p3d.md) | P3D models: MLOD, ODOL v40-v56 |
| [wrp.md](wrp.md) | WRP worlds: 8WVR, 1WZD (OPRW: not implemented) |
| [tb.md](tb.md) | Terrain Builder: .asc, objects.txt, .tml, layers.cfg |
| [material.md](material.md) | materials, multi-material blending, alpha rules |

Data referred to below lives on the modding drive: `P:\DZ` (extracted DayZ data), `P:\ca`
(extracted Arma 2 data), `P:\ngs\isoladicapraia` (Capraia terrain project) and the Arma 2
Operation Arrowhead install (`...\Arma 2 Operation Arrowhead\`).
