"""Worker process for parallel cache builds.

Run as ``python -m pyarma.render.cache_worker``: reads a JSON job list from
stdin (``{"spec": fs spec, "jobs": [[kind, game_path, out_file], ...]}``) and
prints ``[[game_path, error-or-null], ...]`` as JSON.  A plain subprocess is
used instead of ``multiprocessing`` so callers do not need a
``if __name__ == "__main__"`` guard.
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    from ..core.vfs import FileSystem
    from .cache import _build_model, _build_texture, write_pack

    req = json.load(sys.stdin)
    fs = FileSystem.from_spec(req["spec"])
    out = []
    for kind, game_path, out_file in req["jobs"]:
        try:
            data = fs.read(game_path)
            meta, arrays = _build_model(data, game_path, fs) if kind == "model" else _build_texture(data)
            write_pack(out_file, meta, arrays)
            out.append([game_path, None])
        except Exception as e:      # noqa: BLE001 - reported to the parent
            out.append([game_path, f"{type(e).__name__}: {e}"])
    fs.close()
    json.dump(out, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
