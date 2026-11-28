"""Virtual file system: resolve game paths against directories and PBOs.

Game paths look like ``dz\\plants\\tree\\t_x.p3d`` or ``\\ca\\data\\x.paa``:
backslash separated, case-insensitive, rooted at the virtual ``P:`` drive.
"""
from __future__ import annotations

import os
from pathlib import Path

from .pbo import Pbo, PboError

__all__ = ["Vfs", "normalize", "default_vfs"]


def normalize(path: str) -> str:
    """Canonical key for a game path: lower case, backslashes, no leading slash or drive."""
    p = str(path).replace("/", "\\").strip()
    if len(p) > 1 and p[1] == ":":
        p = p[2:]
    while "\\\\" in p:
        p = p.replace("\\\\", "\\")
    return p.strip("\\").lower()


class Vfs:
    """Search order: directories (in the order added), then mounted PBOs."""

    def __init__(self, roots=(), pbos=()):
        self.roots: list[Path] = []
        self.pbos: list[tuple[str, Pbo]] = []
        self._dir_cache: dict[str, dict[str, str]] = {}
        self._resolve_cache: dict[str, object] = {}
        for r in roots:
            self.add_root(r)
        for p in pbos:
            self.mount_pbo(p)

    # ---- configuration ----------------------------------------------------
    def add_root(self, directory) -> None:
        self.roots.append(Path(directory))
        self._resolve_cache.clear()

    def mount_pbo(self, path, prefix: str | None = None) -> Pbo:
        pbo = path if isinstance(path, Pbo) else Pbo(path)
        if prefix is None:
            prefix = pbo.prefix or pbo.path.stem
        self.pbos.append((normalize(prefix), pbo))
        self._resolve_cache.clear()
        return pbo

    def mount_pbo_dir(self, directory, *, recursive: bool = False) -> int:
        """Mount every readable PBO in a directory; unreadable (encrypted) ones are skipped."""
        d = Path(directory)
        n = 0
        for p in sorted(d.rglob("*.pbo") if recursive else d.glob("*.pbo")):
            try:
                self.mount_pbo(p)
                n += 1
            except (PboError, OSError):
                continue
        return n

    # ---- lookup -----------------------------------------------------------
    def _listdir(self, directory: str) -> dict[str, str]:
        d = self._dir_cache.get(directory)
        if d is None:
            try:
                d = {n.lower(): n for n in os.listdir(directory)}
            except OSError:
                d = {}
            self._dir_cache[directory] = d
        return d

    def _find_on_disk(self, root: Path, key: str) -> Path | None:
        direct = root / key
        if direct.is_file():       # fast path (always works on case-insensitive file systems)
            return direct
        if os.name == "nt":
            return None
        cur = str(root)
        for part in key.split("\\"):
            real = self._listdir(cur).get(part)
            if real is None:
                return None
            cur = os.path.join(cur, real)
        return Path(cur) if os.path.isfile(cur) else None

    def resolve(self, path: str):
        """Return a ``Path`` (file on disk), a ``(Pbo, entry_name)`` tuple, or ``None``."""
        key = normalize(path)
        hit = self._resolve_cache.get(key, 0)
        if hit != 0:
            return hit
        found = None
        if os.path.isabs(str(path)) and os.path.isfile(str(path)):
            found = Path(path)
        if found is None:
            for root in self.roots:
                found = self._find_on_disk(root, key)
                if found is not None:
                    break
        if found is None:
            for prefix, pbo in self.pbos:
                if prefix and not (key == prefix or key.startswith(prefix + "\\")):
                    continue
                inner = key[len(prefix):].lstrip("\\") if prefix else key
                if inner in pbo:
                    found = (pbo, inner)
                    break
        self._resolve_cache[key] = found
        return found

    def exists(self, path: str) -> bool:
        return self.resolve(path) is not None

    def read(self, path: str) -> bytes:
        hit = self.resolve(path)
        if hit is None:
            raise FileNotFoundError(path)
        if isinstance(hit, Path):
            return hit.read_bytes()
        pbo, inner = hit
        return pbo.read(inner)

    def stamp(self, path: str):
        """(identity, mtime_ns, size) for cache keys, or None if the path does not resolve."""
        hit = self.resolve(path)
        if hit is None:
            return None
        if isinstance(hit, Path):
            st = hit.stat()
            return (str(hit).lower(), st.st_mtime_ns, st.st_size)
        pbo, inner = hit
        st = pbo.path.stat()
        e = pbo.entry(inner)
        return (f"{str(pbo.path).lower()}|{inner}", st.st_mtime_ns, e.data_size)


def default_vfs() -> Vfs:
    """VFS rooted at ``PYARMA_DATA_ROOT`` (default ``P:\\``), plus ``PYARMA_PBO_DIRS`` (``;`` separated)."""
    v = Vfs([os.environ.get("PYARMA_DATA_ROOT", "P:\\")])
    for d in filter(None, os.environ.get("PYARMA_PBO_DIRS", "").split(os.pathsep)):
        v.mount_pbo_dir(d)
    return v
