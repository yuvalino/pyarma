"""MCP server exposing pyarma to an AI client over stdio.

    pyarma-mcp [--mount PBO_OR_DIR] [--mount-dir FOLDER] [--root DIR] [--out DIR] [--max-buldozers N]

One server process serves one client session, so every session has its own renderer and its own
Buldozer instances.  Each tool returns a short JSON text block followed by its images (PNG,
reduced to ``--inline-max`` pixels; the full-size file path is in the JSON under ``files``).
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import typing

from . import tools as _tools
from .results import Reply, png_bytes
from .workspace import Workspace, WorkspaceError

__all__ = ["build_server", "main"]

INSTRUCTIONS = """\
pyarma reads Arma/DayZ game data and shows it two ways.
* render_* tools use pyarma's own fast renderer (no window, about a second): stills of terrain areas and models.
* buldozer_* tools drive the real engine viewer: animations, true materials, live terrain edits. Start one with
  buldozer_start (slow, tens of seconds), reuse it, stop it when done.  check_animation sweeps a controller and
  returns one labelled sheet.
Coordinates are metres: x east, y up, z north.  Paths are game paths such as dz\\structures\\...\\house.p3d.
Inspect before rendering: model_info, model_animations, world_info, objects_in_area are cheap and return text only.
"""


def _to_content(reply: Reply, image_cls):
    data = dict(reply.data)
    if reply.files:
        data["files"] = reply.files
    out = [json.dumps(data, default=_json, separators=(",", ":"))]
    out += [image_cls(data=png_bytes(im), format="png") for im in reply.images]
    return out


def _json(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def _wrap(fn, ws: Workspace, image_cls):
    """``fn(ws, **kw) -> Reply`` as a function an MCP server can register (``ws`` bound, typed signature)."""
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    params = [p.replace(annotation=hints.get(p.name, typing.Any)) for p in list(sig.parameters.values())[1:]]

    @functools.wraps(fn)
    def tool(**kw):
        try:
            return _to_content(fn(ws, **kw), image_cls)
        except WorkspaceError as e:
            return [json.dumps({"error": str(e)})]
        except Exception as e:      # noqa: BLE001 - report it to the model instead of killing the session
            return [json.dumps({"error": f"{type(e).__name__}: {e}"})]

    tool.__signature__ = sig.replace(parameters=params, return_annotation=list)
    tool.__annotations__ = {p.name: p.annotation for p in params} | {"return": list}
    del tool.__wrapped__                # so the server inspects the wrapper, not fn
    return tool


def build_server(ws: Workspace):
    """An MCP server with every tool of :mod:`pyarma.mcp.tools` bound to ``ws``."""
    try:                                    # mcp 2.x
        from mcp.server.mcpserver import MCPServer as Server, Image
    except ImportError:                     # mcp 1.x
        from mcp.server.fastmcp import FastMCP as Server, Image
    server = Server("pyarma", instructions=INSTRUCTIONS)
    for name, fn in _tools.TOOLS.items():
        server.tool(name=name, description=inspect.getdoc(fn), structured_output=False)(_wrap(fn, ws, Image))
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pyarma-mcp", description=__doc__.split("\n")[0])
    ap.add_argument("--mount", action="append", default=[], metavar="PBO_OR_DIR")
    ap.add_argument("--mount-dir", action="append", default=[], metavar="FOLDER")
    ap.add_argument("--root", default="auto", help="directory mounted as the virtual P: root (default P:\\)")
    ap.add_argument("--out", default=None, help="where full-size images are written (default: a temp folder)")
    ap.add_argument("--max-buldozers", type=int, default=2, help="how many Buldozer instances one session may run")
    ap.add_argument("--inline-max", type=int, default=1024, help="longest side of images returned inline")
    args = ap.parse_args(argv)
    root = None if str(args.root).lower() == "none" else args.root
    ws = Workspace(mounts=args.mount, mount_dirs=args.mount_dir, root=root, out_dir=args.out,
                   max_instances=args.max_buldozers, inline_max=args.inline_max)
    try:
        build_server(ws).run("stdio")
    finally:
        ws.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
