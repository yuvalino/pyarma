"""Render many models (one small picture each) as a smoke test of parsing + texturing.

    python tools/render_models.py P:\\DZ --every 25 [--sheet sheet.png]

Reports how many models produced visible geometry and how many assets failed to resolve.
"""
from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--sheet")
    a = ap.parse_args()
    from pyarma.render.shots import ShotSession
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.root) for f in fs if f.lower().endswith(".p3d"))
    files = files[::a.every]
    visible = empty = failed = 0
    tiles = []
    with ShotSession(max_texture_size=512) as s:
        for f in files:
            try:
                res = s.object(f, size=(a.size, a.size), ids=True)
            except Exception as e:      # noqa: BLE001
                failed += 1
                print(f"FAILED {f}: {type(e).__name__}: {e}")
                continue
            if (res.ids > 0).mean() > 0.002:
                visible += 1
                tiles.append(res.color[..., :3])
            else:
                empty += 1
                if s.renderer.store.model(f).lods:
                    print(f"nothing visible: {f}")
        errs = s.renderer.store.errors
        print(f"{len(files)} models: {visible} visible, {empty} without visible geometry "
              f"(no visual LOD or nothing drawn), {failed} failed; "
              f"{len(s.renderer.store.textures)} textures used, {len(errs)} assets unresolved")
        for k, v in list(errs.items())[:15]:
            print(f"  {k}: {v[:100]}")
    if a.sheet and tiles:
        import numpy as np
        from PIL import Image
        cols = 16
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((rows * a.size, cols * a.size, 3), np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet[r * a.size:(r + 1) * a.size, c * a.size:(c + 1) * a.size] = t
        Image.fromarray(sheet).save(a.sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
