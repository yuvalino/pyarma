"""State shared by the tools of one MCP server process (= one client session).

Holds the file system, one lazily created renderer and a registry of Buldozer instances.
Everything heavy is created on first use.
"""
from __future__ import annotations

import itertools
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Workspace", "Instance", "WorkspaceError"]


class WorkspaceError(RuntimeError):
    """A tool was used in a way the current state does not allow (message is shown to the caller)."""


@dataclass
class Instance:
    """One running Buldozer and what it currently shows."""
    id: str
    mode: str                      # "object" | "terrain"
    link: object                   # ObjectLink | TerrainLink
    lock: threading.RLock = field(default_factory=threading.RLock)
    started: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    model: str | None = None
    world: str | None = None
    region: tuple | None = None
    state: dict = field(default_factory=dict)

    def status(self) -> dict:
        s = {"buldozer": self.id, "mode": self.mode, "alive": bool(self.link.is_alive())}
        if self.model:
            s["model"] = self.model
        if self.world:
            s["world"] = self.world
        if self.region:
            s["region"] = list(self.region)
        s.update(self.state)
        return s


class Workspace:
    def __init__(self, mounts=(), mount_dirs=(), root="auto", out_dir=None, max_instances: int = 2,
                 inline_max: int = 1024, world_source: str = "auto"):
        self.mounts, self.mount_dirs, self.root = list(mounts), list(mount_dirs), root
        self.world_source = world_source
        self.max_instances = int(max_instances)
        self.inline_max = int(inline_max)
        self.out_dir = Path(out_dir or os.environ.get("PYARMA_MCP_OUT")
                            or Path(tempfile.gettempdir()) / "pyarma-mcp" / str(os.getpid()))
        self.instances: dict[str, Instance] = {}
        self._ids = itertools.count(1)
        self._shots = None
        self._fs = None
        self._worlds: dict = {}
        self._index: dict = {}
        self._lock = threading.RLock()
        # the GPU device lives on one thread, whatever thread a tool is called from
        self._render = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyarma-render")
        self._shot_n = itertools.count(1)

    # ---- files ------------------------------------------------------------------
    @property
    def fs(self):
        if self._shots is not None:
            return self._shots.fs
        if self._fs is None:
            from ..render.shots import build_fs
            self._fs = build_fs(self.mounts, self.mount_dirs, self.root)
        return self._fs

    def mount(self, path: str) -> int:
        """Mount a PBO, a folder of loose files or a folder of PBOs.  Returns the number of banks added."""
        before = len(self.fs.banks)
        p = Path(path)
        if p.is_dir() and any(p.glob("*.pbo")):
            self.fs.mount_pbo_dir(p)
        else:
            self.fs.mount(p)
        return len(self.fs.banks) - before

    def out_path(self, stem: str, ext: str = ".png") -> str:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:60]
        return str(self.out_dir / f"{next(self._shot_n):04d}_{safe}{ext}")

    # ---- renderer ---------------------------------------------------------------
    def render(self, fn):
        """Run ``fn(ShotSession)`` on the render thread and return its result."""
        def job():
            if self._shots is None:
                from ..render.shots import ShotSession
                self._shots = ShotSession(fs=self.fs, eager_gpu=False, world_source=self.world_source)
            return fn(self._shots)
        return self._render.submit(job).result()

    # ---- worlds -----------------------------------------------------------------
    def world(self, path: str):
        """The parsed ``World`` for a .wrp file or a world directory (cached)."""
        key = os.path.normcase(os.path.abspath(str(self.fs.os_path(path) or path)))
        with self._lock:
            w = self._worlds.get(key)
            if w is None:
                # load through the renderer so the two share one copy of a large world
                def job(s):
                    s._world(key)
                    return s.renderer.world
                w = self.render(job)
                self._worlds[key] = w
            return w

    def world_index(self, path: str):
        """Grid index over the world's object positions (x, z)."""
        w = self.world(path)
        with self._lock:
            idx = self._index.get(id(w))
            if idx is None:
                from ..core.spatial import GridIndex
                pos = w.positions
                idx = GridIndex(pos[:, 0], pos[:, 2], cell=100.0)
                self._index[id(w)] = idx
            return w, idx

    # ---- Buldozer instances -----------------------------------------------------
    def start(self, mode: str, size=(1280, 720), **cfg) -> Instance:
        if mode not in ("object", "terrain"):
            raise WorkspaceError("mode must be 'object' or 'terrain'")
        with self._lock:
            self.reap()
            if len(self.instances) >= self.max_instances:
                raise WorkspaceError(f"{len(self.instances)} Buldozer instances are running, the limit is "
                                     f"{self.max_instances}; stop one first ({', '.join(self.instances)})")
            from .. import buldozer
            n = next(self._ids)
            config = buldozer.BuldozerConfig.detect()
            config.size = tuple(int(v) for v in size)
            # tile the windows so a screen-copy capture never sees two overlapping viewers
            config.position = (16 + (n - 1) % 2 * (config.size[0] + 16), 32 + (n - 1) // 2 * (config.size[1] + 48))
            for k, v in cfg.items():
                setattr(config, k, v)
            link = (buldozer.ObjectLink if mode == "object" else buldozer.TerrainLink)(config)
            link.launch()
            inst = Instance(id=f"b{n}", mode=mode, link=link)
            self.instances[inst.id] = inst
            return inst

    def get(self, id: str | None = None, mode: str | None = None) -> Instance:
        """The instance named ``id``; without an id, the only one running (of ``mode``, if given)."""
        with self._lock:
            self.reap()
            if id:
                inst = self.instances.get(id)
                if inst is None:
                    raise WorkspaceError(f"no Buldozer '{id}' (running: {', '.join(self.instances) or 'none'})")
            else:
                pool = [i for i in self.instances.values() if mode is None or i.mode == mode]
                if not pool:
                    want = f" in {mode} mode" if mode else ""
                    raise WorkspaceError(f"no Buldozer is running{want}; call buldozer_start first")
                if len(pool) > 1:
                    raise WorkspaceError("several Buldozers are running, say which: " + ", ".join(i.id for i in pool))
                inst = pool[0]
            if mode and inst.mode != mode:
                raise WorkspaceError(f"Buldozer {inst.id} is in {inst.mode} mode; this needs {mode} mode")
            inst.last_used = time.time()
            return inst

    def reap(self) -> list[str]:
        """Forget instances whose process has gone away."""
        dead = [k for k, i in self.instances.items() if not i.link.is_alive()]
        for k in dead:
            try:
                self.instances.pop(k).link.close()
            except Exception:       # noqa: BLE001 - it is already gone
                pass
        return dead

    def stop(self, id: str | None = None) -> list[str]:
        with self._lock:
            ids = [id] if id else list(self.instances)
            out = []
            for k in ids:
                inst = self.instances.pop(k, None)
                if inst is None:
                    raise WorkspaceError(f"no Buldozer '{k}'")
                with inst.lock:
                    inst.link.close()
                out.append(k)
            return out

    def close(self):
        try:
            self.stop()
        finally:
            self._render.shutdown(wait=False, cancel_futures=True)
            if self._shots is not None:
                self._shots.close()
            elif self._fs is not None:
                self._fs.close()
