"""Filebank file system: game paths resolved against mounted PBOs and directories.

Game paths look like ``dz\\plants\\tree\\t_x.p3d`` or ``\\ca\\data\\x.paa``.
Like the game, lookups are case-insensitive, ``/`` and ``\\`` are equivalent
and a leading ``\\`` (or a drive letter such as ``P:``) is ignored.

Every mounted *bank* serves the paths below its prefix:

* a PBO - prefix from its header ``prefix`` property, else the file name;
* a raw directory - prefix given at mount time (default: none, i.e. the
  directory is the virtual root, like ``P:\\``).

**Priority**: when several banks provide the same path, the bank with the
highest ``priority`` wins; among equal priorities the *most recently mounted*
bank wins (so later mounts override earlier ones, like mods over base data).

An absolute OS path to an existing file is always readable directly, without
any mount.
"""
from __future__ import annotations

import os
from pathlib import Path

from .pbo import Pbo, PboError

__all__ = ["FileSystem", "Bank", "PboBank", "DirBank", "normalize", "default_fs", "Vfs", "default_vfs",
           "open_model", "open_texture", "open_config"]


def normalize(path: str) -> str:
    """Canonical key of a game path: lower case, backslashes, no leading slash or drive."""
    p = str(path).replace("/", "\\").strip()
    if len(p) > 1 and p[1] == ":":
        p = p[2:]
    while "\\\\" in p:
        p = p.replace("\\\\", "\\")
    return p.strip("\\").lower()


class Bank:
    """One mounted source of files."""
    kind = "bank"

    def __init__(self, path, prefix: str, priority: int = 0):
        self.path = Path(path)
        self.prefix = normalize(prefix)
        self.priority = priority
        self.order = 0

    def _inner(self, key: str) -> str | None:
        """Path relative to this bank, or None if the key is outside its prefix."""
        if not self.prefix:
            return key
        if key.startswith(self.prefix + "\\"):
            return key[len(self.prefix) + 1:]
        return None

    # subclasses: has / read / stamp / names / close
    def close(self) -> None:
        pass

    def __repr__(self):
        return f"<{type(self).__name__} {str(self.path)!r} prefix={self.prefix!r} priority={self.priority}>"


class PboBank(Bank):
    kind = "pbo"

    def __init__(self, path, prefix: str | None = None, priority: int = 0):
        self.pbo = path if isinstance(path, Pbo) else Pbo(path)
        if prefix is None:
            prefix = self.pbo.prefix or self.pbo.path.stem
        super().__init__(self.pbo.path, prefix, priority)

    def has(self, inner: str) -> bool:
        return inner in self.pbo

    def read(self, inner: str) -> bytes:
        return self.pbo.read(inner)

    def stamp(self, inner: str):
        e = self.pbo.entry(inner)
        return (f"{str(self.pbo.path).lower()}|{inner}", self.pbo.mtime_ns, self.pbo.file_size, e.data_size)

    def names(self) -> list[str]:
        return [n.replace("/", "\\").lstrip("\\") for n in self.pbo.names()]

    def close(self) -> None:
        self.pbo.close()


class DirBank(Bank):
    kind = "dir"

    def __init__(self, path, prefix: str = "", priority: int = 0):
        super().__init__(path, prefix, priority)
        self._listing: dict[str, dict[str, str]] = {}

    def _listdir(self, directory: str) -> dict[str, str]:
        d = self._listing.get(directory)
        if d is None:
            try:
                d = {n.lower(): n for n in os.listdir(directory)}
            except OSError:
                d = {}
            self._listing[directory] = d
        return d

    def _find(self, inner: str) -> str | None:
        direct = os.path.join(str(self.path), inner)
        if os.path.isfile(direct):      # always enough on case-insensitive file systems
            return direct
        if os.name == "nt":
            return None
        cur = str(self.path)
        for part in inner.split("\\"):
            real = self._listdir(cur).get(part)
            if real is None:
                return None
            cur = os.path.join(cur, real)
        return cur if os.path.isfile(cur) else None

    def has(self, inner: str) -> bool:
        return self._find(inner) is not None

    def read(self, inner: str) -> bytes:
        p = self._find(inner)
        if p is None:
            raise FileNotFoundError(inner)
        with open(p, "rb") as f:
            return f.read()

    def os_path(self, inner: str) -> Path | None:
        p = self._find(inner)
        return Path(p) if p else None

    def stamp(self, inner: str):
        p = self._find(inner)
        st = os.stat(p)
        return (p.lower(), st.st_mtime_ns, st.st_size, st.st_size)

    def names(self, below: str = "") -> list[str]:
        base = os.path.join(str(self.path), below) if below else str(self.path)
        out = []
        n = len(str(self.path).rstrip("\\/")) + 1
        for d, _, files in os.walk(base):
            for f in files:
                out.append(os.path.join(d, f)[n:].replace("/", "\\"))
        return out


class FileSystem:
    """A set of mounted banks with game-style path resolution."""

    def __init__(self, mounts=(), roots=()):
        self.banks: list[Bank] = []
        self.skipped: list[tuple[str, str]] = []     # (path, reason) of PBOs that could not be mounted
        self._order = 0
        self._sorted: list[Bank] | None = None
        self._cache: dict[str, tuple[Bank, str] | None] = {}
        for r in roots:
            self.mount_dir(r)
        for m in mounts:
            self.mount(m)

    # ---- mounting -------------------------------------------------------------
    def _add(self, bank: Bank) -> Bank:
        self._order += 1
        bank.order = self._order
        self.banks.append(bank)
        self._sorted = None
        self._cache.clear()
        return bank

    def mount_pbo(self, path, prefix: str | None = None, priority: int = 0) -> PboBank:
        """Mount one PBO.  Raises :class:`PboError` if it is unreadable or encrypted."""
        return self._add(PboBank(path, prefix, priority))

    def mount_dir(self, path, prefix: str = "", priority: int = 0) -> DirBank:
        """Mount a raw directory as a bank (``prefix=""`` makes it the virtual root)."""
        if not os.path.isdir(path):
            raise FileNotFoundError(f"not a directory: {path}")
        return self._add(DirBank(path, prefix, priority))

    def mount_pbo_dir(self, path, *, recursive: bool = False, priority: int = 0) -> list[PboBank]:
        """Mount every PBO in a folder (e.g. an ``Addons`` directory).

        Encrypted or otherwise unreadable PBOs are skipped and recorded in
        :attr:`skipped`; they never fail the whole mount.
        """
        d = Path(path)
        if not d.is_dir():
            raise FileNotFoundError(f"not a directory: {path}")
        out = []
        it = d.rglob("*") if recursive else d.iterdir()
        for p in sorted(it, key=lambda x: str(x).lower()):
            if p.suffix.lower() != ".pbo" or not p.is_file():
                continue
            try:
                out.append(self.mount_pbo(p, priority=priority))
            except (PboError, OSError) as e:
                self.skipped.append((str(p), str(e)))
        return out

    def mount(self, path, prefix: str | None = None, priority: int = 0):
        """Mount a PBO file, or every PBO inside a directory.

        Returns the bank (file) or the list of banks (directory).  To mount a
        directory of loose files use :meth:`mount_dir`.
        """
        p = Path(path)
        if p.is_dir():
            return self.mount_pbo_dir(p, priority=priority)
        return self.mount_pbo(p, prefix, priority)

    def unmount(self, target) -> int:
        """Unmount a bank (handle), or every bank mounted from a path.

        A directory path also unmounts the PBOs that were mounted from inside
        it.  File handles are released and cached lookups are dropped.
        Returns the number of banks removed.
        """
        if isinstance(target, Bank):
            victims = [b for b in self.banks if b is target]
        elif isinstance(target, (list, tuple)):
            return sum(self.unmount(t) for t in target)
        else:
            want = os.path.normcase(os.path.abspath(str(target)))
            victims = []
            for b in self.banks:
                bp = os.path.normcase(os.path.abspath(str(b.path)))
                if bp == want or (b.kind == "pbo" and os.path.dirname(bp) == want):
                    victims.append(b)
        for b in victims:
            b.close()
            self.banks.remove(b)
        if victims:
            self._sorted = None
            self._cache.clear()
        return len(victims)

    def spec(self) -> list:
        """Picklable description of the mounts, see :meth:`from_spec` (used by worker processes)."""
        return [(b.kind, str(b.path), b.prefix, b.priority) for b in sorted(self.banks, key=lambda b: b.order)]

    @classmethod
    def from_spec(cls, spec) -> "FileSystem":
        fs = cls()
        for kind, path, prefix, priority in spec:
            try:
                if kind == "pbo":
                    fs.mount_pbo(path, prefix, priority)
                else:
                    fs.mount_dir(path, prefix, priority)
            except (PboError, OSError) as e:
                fs.skipped.append((path, str(e)))
        return fs

    def close(self) -> None:
        for b in list(self.banks):
            b.close()
        self.banks.clear()
        self._sorted = None
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- lookup ---------------------------------------------------------------
    def _by_priority(self) -> list[Bank]:
        if self._sorted is None:
            self._sorted = sorted(self.banks, key=lambda b: (b.priority, b.order), reverse=True)
        return self._sorted

    def resolve(self, path: str) -> tuple[Bank, str] | None:
        """``(bank, path inside the bank)`` of the winning provider, or None."""
        key = normalize(path)
        hit = self._cache.get(key, 0)
        if hit != 0:
            return hit
        found = None
        for b in self._by_priority():
            inner = b._inner(key)
            if inner and b.has(inner):
                found = (b, inner)
                break
        self._cache[key] = found
        return found

    @staticmethod
    def _os_file(path) -> str | None:
        s = str(path)
        if os.path.isabs(s) and os.path.isfile(s):
            return s
        return None

    def exists(self, path: str) -> bool:
        return self.resolve(path) is not None or self._os_file(path) is not None

    def read(self, path: str) -> bytes:
        hit = self.resolve(path)
        if hit is not None:
            return hit[0].read(hit[1])
        direct = self._os_file(path)
        if direct is not None:
            with open(direct, "rb") as f:
                return f.read()
        raise FileNotFoundError(f"{path} (not found in {len(self.banks)} mounted banks)")

    def stamp(self, path: str):
        """Identity for cache keys: ``(bank file | entry, mtime_ns, bank size, entry size)`` or None."""
        hit = self.resolve(path)
        if hit is not None:
            return hit[0].stamp(hit[1])
        direct = self._os_file(path)
        if direct is not None:
            st = os.stat(direct)
            return (direct.lower(), st.st_mtime_ns, st.st_size, st.st_size)
        return None

    def os_path(self, path: str) -> Path | None:
        """The real file behind a path if it lives in a directory bank (or is an OS path)."""
        hit = self.resolve(path)
        if hit is not None:
            return hit[0].os_path(hit[1]) if isinstance(hit[0], DirBank) else None
        direct = self._os_file(path)
        return Path(direct) if direct else None

    def list(self, prefix: str = "") -> list[str]:
        """Sorted game paths (lower case) below ``prefix`` across all banks.

        Listing a directory bank walks the file system below the prefix, so
        prefer a narrow prefix on big roots.
        """
        want = normalize(prefix)
        out: set[str] = set()
        for b in self.banks:
            if isinstance(b, DirBank):
                if not b.prefix:
                    rel = want
                elif want.startswith(b.prefix):
                    rel = want[len(b.prefix):].strip("\\")
                elif b.prefix.startswith(want):
                    rel = ""
                else:
                    continue
                while rel and not os.path.isdir(os.path.join(str(b.path), rel)):
                    rel = rel.rpartition("\\")[0]
                names = b.names(rel)
            else:
                if b.prefix and not (b.prefix.startswith(want) or want.startswith(b.prefix)):
                    continue
                names = b.names()
            for n in names:
                full = (b.prefix + "\\" + n.lower()) if b.prefix else n.lower()
                if full.startswith(want):
                    out.add(full)
        return sorted(out)

    # ---- typed convenience ------------------------------------------------------
    def read_model(self, path: str):
        return open_model(path, self)

    def read_texture(self, path: str):
        return open_texture(path, self)

    def read_config(self, path: str):
        return open_config(path, self)


def open_model(path, fs: FileSystem | None = None):
    """Read a P3D by game path through ``fs``, or directly by OS path."""
    from . import p3d
    if fs is None:
        return p3d.read_p3d(path)
    return p3d.read_p3d(fs.read(str(path)), name=str(path))


def open_texture(path, fs: FileSystem | None = None):
    from . import paa
    if fs is None:
        return paa.read_paa(path)
    return paa.read_paa(fs.read(str(path)))


def open_config(path, fs: FileSystem | None = None):
    """Read a text or rapified config (config.cpp/.bin, .rvmat) with ``#include`` resolved via ``fs``."""
    from . import config
    if fs is None:
        return config.load(path)
    return config.parse(fs.read(str(path)), fs=fs, base=str(path))


def default_fs() -> FileSystem:
    """File system built from the environment.

    * ``PYARMA_DATA_ROOT`` (default ``P:\\``) is mounted as the root directory bank;
    * every folder in ``PYARMA_PBO_DIRS`` (``;`` separated) has its PBOs mounted
      at lower priority, so loose files win over packed ones.
    """
    fs = FileSystem()
    for d in filter(None, os.environ.get("PYARMA_PBO_DIRS", "").split(os.pathsep)):
        if os.path.isdir(d):
            fs.mount_pbo_dir(d, priority=-1)
    root = os.environ.get("PYARMA_DATA_ROOT", "P:\\")
    if os.path.isdir(root):
        fs.mount_dir(root)
    return fs


# backwards compatible names
Vfs = FileSystem
default_vfs = default_fs
