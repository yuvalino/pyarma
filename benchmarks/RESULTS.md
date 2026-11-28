# pyarma shot timings

- date: 2026-11-28, Python 3.12.3, Windows-11-10.0.26200-SP0
- GPU: NVIDIA GeForce RTX 3070 Ti (Vulkan)
- object: `dz\structures\residential\houses\house_1w01.p3d` at 1280x960; terrain: `P:\ngs\isoladicapraia` at 1920x1080, camera 5100 330 8750 -> 5290 262 8960, view distance 3000 m

## Cold cache (empty cache directory, one run)

- object shot: 1.38 s wall  (start-up/imports/exit 0.60, GPU init 0.79, data load 0.69, render 0.03, PNG 0.06)
- terrain shot: 7.45 s wall  (start-up/imports/exit 0.70, GPU init 1.04, data load 0.85, render 5.81, PNG 0.08) - 100 models, 3928 objects; includes building the satellite mip pyramid

## Warm cache (median of 5 fresh processes)

- object shot: 0.96 s wall  (start-up/imports/exit 0.59, GPU init 0.68, data load 0.01, render 0.03, PNG 0.06)  - target < 1 s: met
- terrain shot: 1.31 s wall  (start-up/imports/exit 0.62, GPU init 0.66, data load 0.03, render 0.34, PNG 0.09)  - target < 2 s: met
  (3928 objects of 100 models, 2224438 object triangles, 18 terrain chunks)

## Batch mode (24 terrain + 24 object shots in one process)

- whole process: 5.01 s for 48/48 shots = 0.104 s per shot overall
- terrain shots (1920x1080): first 0.952 s, median of the rest 0.103 s
- object shots (1280x960): first 0.059 s, median of the rest 0.040 s
- target well under 0.5 s per shot: met

