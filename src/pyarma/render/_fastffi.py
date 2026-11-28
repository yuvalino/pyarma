"""Startup speed-up for wgpu-py's cffi layer.

wgpu-py creates C structs with ``ffi.new("WGPUSomething *")``.  The first time
cffi sees each type string it runs a full pycparser pass (about 45 ms each on
this code base, 1.3 s over the ~30 distinct types one render needs).  The
strings are almost always ``Name``, ``Name *`` or ``Name[]`` for a type that is
already declared, so they can be resolved directly from cffi's declaration
table.  Anything else falls back to the normal parser.

This relies on cffi internals (``ffi._parser``); if they are not what we
expect, :func:`install` silently does nothing.
"""
from __future__ import annotations

import re

_PATTERN = re.compile(r"^\s*(?:(struct|union)\s+)?([A-Za-z_]\w*)\s*(\*|\[\])?\s*$")
_installed = False


def install() -> bool:
    global _installed
    if _installed:
        return True
    try:
        from cffi import model
        from wgpu.backends.wgpu_native._ffi import ffi

        parser = ffi._parser
        declarations = parser._declarations
        original = parser.parse_type
        primitives = model.PrimitiveType.ALL_PRIMITIVE_TYPES

        def parse_type(cdecl):
            try:
                m = _PATTERN.match(cdecl)
                if m:
                    kind, name, suffix = m.groups()
                    tp = None
                    if kind:
                        decl = declarations.get(f"{kind} {name}")
                        tp = decl[0] if decl else None
                    else:
                        decl = declarations.get(f"typedef {name}")
                        if decl:
                            tp = decl[0]
                        elif name in primitives:
                            tp = model.PrimitiveType(name)
                    if tp is not None:
                        if suffix == "*":
                            tp = model.PointerType(tp)
                        elif suffix == "[]":
                            tp = model.ArrayType(tp, None)
                        return tp
            except Exception:       # noqa: BLE001 - any surprise: use the real parser
                pass
            return original(cdecl)

        parser.parse_type = parse_type
        _installed = True
    except Exception:               # noqa: BLE001
        _installed = False
    return _installed
