<p align="center"><img src="docs/pyarma-logo.png" alt="pyarma" width="240"></p>

<h1 align="center">pyarma</h1>

Clean-room Python readers for Bohemia Interactive "Real Virtuality" (Arma 2 / DayZ) file formats,
plus a lightweight headless renderer that turns areas of a terrain - or single models - into PNGs.

* `pyarma.core` - pure Python + numpy, no GPU.  Reusable by other tools.
* `pyarma.render` - offscreen wgpu renderer, screenshot API/CLI and two viewers
  (optional: `pip install pyarma[render]`).

No engine source or decompiled code was used; see [docs/formats](docs/formats/README.md) for where
every format fact comes from.  License: TBD (see `LICENSE`).

![Capraia overview](examples/capraia_overview.png)

## Install

```
python -m venv .venv
.venv\Scripts\pip install -e .[render,dev]      # render: wgpu + pillow; viewers also need glfw
```

Game data is located through a *file system* of mounted banks.  By default the directory in
`PYARMA_DATA_ROOT` (default `P:\`) is mounted as the root; add PBOs with `--mount` / `--mount-dir`
or `FileSystem.mount()`.

## Core

| Module | What it reads | Status |
|---|---|---|
| `core.io` | binary reader, LZSS (+ test encoder), LZO1X decode | done |
| `core.pbo` | PBO header/entries, packed entries, encrypted PBOs detected | done |
| `core.vfs` | `FileSystem`: PBO + directory banks, prefixes, priorities, mount/unmount | done |
| `core.config` | config.cpp / rvmat text (with `#include`, simple `#define`), rapified binary | done (no function macros) |
| `core.paa` | PAA: DXT1-5 kept raw (LZO unwrapped), ARGB formats, numpy decode | done |
| `core.p3d` | MLOD; ODOL v40-v50 (Arma 2) and v53-v56 (DayZ): header, skeleton, geometry, sections, materials, selections, proxies | done (no bone weights) |
| `core.material` | embedded materials and .rvmat: shader, stages, texgens, flags | done |
| `core.wrp` | `8WVR`, `1WZD` (DayZ Terrain Builder export), binarized `OPRW` v32 (DayZ) | done (OPRW 15-25 untested) |
| `core.tb` | heightfield `.asc`, `objects.txt`, `.tml`, `layers.cfg` -> `World` | done |
| `core.spatial` | grid index for "objects in box" | done |

```python
from pyarma.core.vfs import FileSystem
from pyarma.core import tb, wrp

fs = FileSystem()
fs.mount(r"D:\Games\Arma 2 Operation Arrowhead\Common")        # every PBO in the folder
fs.mount_dir("P:\\")                                           # loose files; later mounts win
model = fs.read_model(r"ca\plants_pmc\bush\b_hip2s_pmc.p3d")   # Model -> lods -> numpy arrays
lod = model.lods[model.visual_lods()[0]]
print(lod.positions.shape, lod.indices.shape, [s.texture for s in lod.sections])

world = tb.load_project(r"P:\ngs\isoladicapraia")              # or wrp.read_wrp("x.wrp")
print(world.grid_size, world.cell_size, len(world.objects), world.models[:3])
```

A `World` has `heights[row, col]` (row 0 = south), `models` (p3d paths) and `objects`, a numpy
structured array of `(model index, id, 4x3 transform)`.

## Rendering

```
pyarma render area  --world P:\ngs\isoladicapraia --center 5290 8960 --radius 220 --cam top --size 1920x1080 --out area.png
pyarma shot terrain --world P:\ngs\isoladicapraia --campos 5100 330 8750 --lookat 5290 262 8960 --out a.png
pyarma shot object  --model dz\structures\residential\houses\house_1w01.p3d --out b.png [--lod 1] [--wireframe]
pyarma shot batch shots.json --out-dir out          # many shots, one process, one GPU device
pyarma shot batch -                                 # server mode: one JSON shot per stdin line
pyarma view terrain --world P:\ngs\isoladicapraia   # WASD/QE fly, drag to look, Shift fast, wheel = speed
pyarma view object  --model <p3d>                   # drag to orbit, PgUp/PgDn LOD, F wireframe, T textures
pyarma cache build  --world P:\ngs\isoladicapraia   # prewarm models, textures and satellite mips
pyarma info <file.p3d|.paa|.pbo|.wrp|config>
```

Every command accepts `--mount <pbo or dir>` (repeatable), `--mount-dir <folder of PBOs>`,
`--root <dir>` and `--timings`.  The same from Python:

```python
from pyarma.render.shots import ShotSession
with ShotSession(mount_dirs=[r"...\Expansion\Addons"]) as s:
    res = s.terrain(r"P:\ngs\isoladicapraia", campos=(5100, 330, 8750), lookat=(5290, 262, 8960),
                    size=(1920, 1080), time_of_day=16, ids=True, out="a.png")
    print(res.object_ids())          # indices into world.objects that are visible
    s.object(r"dz\structures\residential\houses\house_1w01.p3d", out="b.png")
    s.batch("shots.json", out_dir="out")
```

What the renderer does: terrain chunks (64 x 64 cells) with distance LOD, textured from the
satellite image (memory-mapped, mips cached); objects as instanced draws per (model, LOD) with
numpy frustum culling; DXT1/DXT5 uploaded directly as BC1/BC3; alpha test; one sun light, diffuse
texture only; optional depth and object-id buffers.  It is a viewer, not a simulation.

Known limits: diffuse colour only (multi-materials blend their four colour maps by the mask, but detail,
normal and specular maps are ignored); no shadows, no clutter; `--boxes` draws bounding boxes instead of meshes.

### Speed

Parsed data is cached under `%LOCALAPPDATA%\pyarma\cache` (`PYARMA_CACHE_DIR`), keyed by source
path + mtime + size (for PBO entries: the PBO's identity + entry).  Measured on an RTX 3070 Ti,
see [benchmarks/RESULTS.md](benchmarks/RESULTS.md) (`python benchmarks/shots.py`): a warm object
shot takes about 1 s per process, a Capraia terrain shot about 1.3 s, and batch mode about
0.04-0.1 s per shot.  Most of a single shot is creating the GPU device (~0.65 s).

## Tests

```
.venv\Scripts\python -m pytest
```

Synthetic tests always run.  Real-data tests look under `PYARMA_DATA_ROOT` (default `P:\`) and skip
when files are missing; tests that read the original game's PBOs look under `PYARMA_A2_ROOT`.
`tools/commit.sh` runs the suite and refuses to commit when it fails.
