# pyarma shot timings

- date: 2026-11-28, Python 3.12.3, Windows-11-10.0.26200-SP0
- GPU: NVIDIA GeForce RTX 3070 Ti (Vulkan)
- object: `dz\structures\residential\houses\house_1w01.p3d` at 1280x960; terrain: `P:\DZ\worlds\chernarusplus\world\ChernarusPlus.wrp` at 1920x1080, camera 6300 120 2250 -> 6650 20 2600, view distance 3000 m

## Cold cache (empty cache directory, one run)

- object shot: 1.67 s wall  (start-up/imports/exit 0.60, GPU init 0.73, data load 0.98, render 0.03, PNG 0.05)
- terrain shot: 49.98 s wall  (start-up/imports/exit 0.81, GPU init 0.82, data load 2.41, render 46.64, PNG 0.11) - 1038 models, 97097 objects; includes building the satellite mip pyramid

## Warm cache (median of 3 fresh processes)

- object shot: 0.96 s wall  (start-up/imports/exit 0.60, GPU init 0.66, data load 0.02, render 0.04, PNG 0.05)  - target < 1 s: met
- terrain shot: 4.33 s wall  (start-up/imports/exit 0.80, GPU init 0.66, data load 0.03, render 3.15, PNG 0.11)  - target < 2 s: NOT met
  (97097 objects of 1038 models, 4307661 object triangles, 42 terrain chunks)

## Batch mode (8 terrain + 8 object shots in one process)

- whole process: 24.48 s for 16/16 shots = 1.530 s per shot overall
- terrain shots (1920x1080): first 5.619 s, median of the rest 2.406 s
- object shots (1280x960): first 0.053 s, median of the rest 0.038 s
- target well under 0.5 s per shot: NOT met

