"""MCP server for pyarma: lets an AI client inspect game data, render it and drive Buldozer.

* :mod:`pyarma.mcp.tools` - the tools as plain functions (usable without MCP);
* :mod:`pyarma.mcp.workspace` - per-session state: file system, renderer, Buldozer instances;
* :mod:`pyarma.mcp.server` - the stdio server (``pyarma-mcp`` / ``python -m pyarma.mcp``).
"""
from .results import Reply
from .workspace import Workspace, WorkspaceError

__all__ = ["Reply", "Workspace", "WorkspaceError"]
