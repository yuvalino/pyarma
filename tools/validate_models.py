"""Parse and validate every .p3d below a directory, in parallel.  Prints coverage numbers.

    python tools/validate_models.py P:\\DZ [--json report.json] [--workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def check(path: str) -> dict:
    from pyarma.core import p3d
    from pyarma.core.p3d.validate import validate_model
    rec = {"path": path}
    try:
        m = p3d.read_p3d(path)
        rec.update(format=m.format, version=m.version)
        rec.update(validate_model(m))
    except Exception as e:      # noqa: BLE001
        rec.update(format="?", version=0, problems=[f"header: {type(e).__name__}: {e}"], warnings=[], lods=0, kinds=[],
                   vertices=0, triangles=0)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = [os.path.join(d, f) for d, _, fs in os.walk(a.root) for f in fs if f.lower().endswith(".p3d")]
    files.sort()
    if a.limit:
        files = files[::max(1, len(files) // a.limit)]
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        recs = list(pool.map(check, files, chunksize=16))
    dt = time.perf_counter() - t
    by = collections.Counter((r["format"], r["version"]) for r in recs)
    bad = [r for r in recs if r["problems"]]
    kinds = collections.Counter(k for r in recs for k in r["kinds"])
    warned = [r for r in recs if r["warnings"]]
    print(f"{len(recs)} files in {dt:.0f}s: {len(recs) - len(bad)} without problems, {len(bad)} with problems, "
          f"{len(warned)} with data warnings ({sum(len(r['warnings']) for r in warned)} LODs: "
          f"{sum('zero-length' in w for r in warned for w in r['warnings'])} with zero-length normals, "
          f"{sum('extreme uv' in w for r in warned for w in r['warnings'])} with extreme uv values)")
    print("by format/version:", dict(sorted(by.items(), key=str)))
    print("LODs:", sum(r["lods"] for r in recs), " visual vertices:", sum(r["vertices"] for r in recs),
          " visual triangles:", sum(r["triangles"] for r in recs))
    print("LOD kinds:", dict(kinds.most_common()))
    print("files with geometry LOD:", sum("geometry" in r["kinds"] for r in recs),
          " with memory LOD:", sum("memory" in r["kinds"] for r in recs))
    groups = collections.Counter()
    example = {}
    for r in bad:
        for p in r["problems"]:
            key = re.sub(r"\d+", "N", p)[:90]
            groups[key] += 1
            example.setdefault(key, (r["path"], p))
    for key, n in groups.most_common(25):
        print(f"  {n:5d}  {key}\n         e.g. {example[key][0]}: {example[key][1][:160]}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(recs, f)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
