"""Config parsing: text (config.cpp / .rvmat / .cfg) and rapified binary.

Both parsers return a :class:`ConfigClass` - a ``dict`` subclass whose values
are ``str`` / ``int`` / ``float`` / ``list`` (arrays, possibly nested) /
``ConfigClass`` (nested classes).  Key lookup is case-insensitive, original
spelling is preserved for iteration.
"""
from __future__ import annotations

import re
from pathlib import Path

from .io import BinaryReader

__all__ = ["ConfigClass", "ConfigError", "parse_text", "parse_rap", "parse", "load", "is_rap"]


class ConfigError(ValueError):
    pass


class ConfigClass(dict):
    """A config class: a case-insensitive, order-preserving dict."""

    def __init__(self, name: str = "", parent: str = ""):
        super().__init__()
        self.name = name
        self.parent = parent
        self.outer = None           # enclosing class (None for the file root)
        self.externs: list[str] = []
        self.deletes: list[str] = []
        self._keys: dict[str, str] = {}

    def __setitem__(self, key, value):
        low = key.lower()
        old = self._keys.get(low)
        if old is not None and old != key:
            super().__delitem__(old)
        self._keys[low] = key
        super().__setitem__(key, value)

    def __getitem__(self, key):
        return super().__getitem__(self._keys[key.lower()])

    def __contains__(self, key):
        return isinstance(key, str) and key.lower() in self._keys

    def get(self, key, default=None):
        k = self._keys.get(key.lower())
        return default if k is None else super().__getitem__(k)

    def base(self):
        """The class this one inherits from: looked up by name in the enclosing scopes."""
        if not self.parent:
            return None
        scope = self.outer
        while scope is not None:
            # the enclosing class, then what the enclosing class inherits
            holder = scope
            for _ in range(32):
                if holder is None:
                    break
                cand = holder.get(self.parent)
                if isinstance(cand, ConfigClass) and cand is not self:
                    return cand
                holder = holder.base()
            scope = scope.outer
        return None

    def lookup(self, key, default=None):
        """Like ``get`` but also searches inherited classes (``class A : B``)."""
        cur = self
        for _ in range(32):
            if cur is None:
                break
            if key in cur:
                return cur[key]
            cur = cur.base()
        return default

    def classes(self):
        """Iterate over (name, ConfigClass) children."""
        return [(k, v) for k, v in self.items() if isinstance(v, ConfigClass)]

    def path(self, *names, default=None):
        """Nested lookup: ``cfg.path("CfgWorlds", "Capraia", "mapSize")``."""
        cur = self
        for n in names:
            if not isinstance(cur, ConfigClass) or n not in cur:
                return default
            cur = cur[n]
        return cur

    def to_dict(self) -> dict:
        """Plain nested dicts with lower-cased keys (handy for comparisons)."""
        out = {}
        for k, v in self.items():
            out[k.lower()] = v.to_dict() if isinstance(v, ConfigClass) else v
        return out

    def __repr__(self):
        return f"ConfigClass({self.name!r}, {dict.__repr__(self)})"


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------

_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)$")
_HEX_RE = re.compile(r"^[+-]?0[xX][0-9a-fA-F]+$")
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")


def _convert_scalar(s: str):
    s = s.strip()
    if _HEX_RE.match(s):
        return int(s, 16)
    if _NUM_RE.match(s):
        if re.match(r"^[+-]?\d+$", s):
            v = int(s)
            if -2**31 <= v < 2**31:
                return v
            return float(v)
        return float(s)
    return s


def _strip_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == '"':
                    if j + 1 < n and text[j + 1] == '"':
                        j += 2
                        continue
                    break
                j += 1
            out.append(text[i:j + 1])
            i = j + 1
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


_INCLUDE_RE = re.compile(r'''#\s*include\s*[<"]([^">]+)[">]''')


def _preprocess(text: str, fs=None, base: str = "", depth: int = 0, defines=None) -> str:
    """Drop preprocessor lines; apply simple object-like ``#define``s.

    ``#include`` is followed when a file system is given: a path with a
    leading backslash is a game path, anything else is relative to ``base``.
    """
    top = defines is None
    if top:
        defines = {}
    lines = []
    pending = ""
    for line in text.splitlines():
        if pending:
            line = pending + line
            pending = ""
        stripped = line.lstrip()
        if stripped.startswith("#"):
            if stripped.rstrip().endswith("\\"):
                pending = stripped.rstrip()[:-1]
                lines.append("")
                continue
            m = re.match(r"#\s*define\s+([A-Za-z_]\w*)(\(.*?\))?\s*(.*)$", stripped)
            if m and not m.group(2):
                defines[m.group(1)] = m.group(3).strip()
            inc = _INCLUDE_RE.match(stripped)
            if inc and fs is not None and depth < 16:
                target = inc.group(1).replace("/", "\\")
                if not target.startswith("\\") and base:
                    target = base.replace("/", "\\").rpartition("\\")[0] + "\\" + target
                try:
                    raw = fs.read(target)
                except (FileNotFoundError, OSError):
                    raw = None
                if raw is not None and not is_rap(raw):
                    sub = _strip_comments(_decode(raw))
                    lines.append(_preprocess(sub, fs, target, depth + 1, defines))
                    continue
            lines.append("")
            continue
        lines.append(line)
    text = "\n".join(lines)
    if defines and top:
        pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(defines, key=len, reverse=True)) + r")\b")
        for _ in range(8):
            new = _replace_outside_strings(text, pat, defines)
            if new == text:
                break
            text = new
    return text


def _replace_outside_strings(text: str, pat, defines) -> str:
    parts = re.split(r'("(?:[^"]|"")*")', text)
    for i in range(0, len(parts), 2):
        parts[i] = pat.sub(lambda m: defines[m.group(1)], parts[i])
    return "".join(parts)


class _TextParser:
    def __init__(self, text: str, fs=None, base: str = ""):
        self.s = _preprocess(_strip_comments(text), fs, base)
        self.i = 0
        self.n = len(self.s)

    def error(self, msg: str):
        line = self.s.count("\n", 0, self.i) + 1
        raise ConfigError(f"{msg} (line {line})")

    def ws(self):
        s, n = self.s, self.n
        i = self.i
        while i < n and s[i] in " \t\r\n":
            i += 1
        self.i = i

    def ident(self) -> str:
        self.ws()
        m = _IDENT_RE.match(self.s, self.i)
        if not m:
            self.error(f"identifier expected, got {self.s[self.i:self.i + 20]!r}")
        self.i = m.end()
        return m.group(0)

    def expect(self, ch: str):
        self.ws()
        if self.i >= self.n or self.s[self.i] != ch:
            self.error(f"{ch!r} expected, got {self.s[self.i:self.i + 20]!r}")
        self.i += 1

    def peek(self) -> str:
        self.ws()
        return self.s[self.i] if self.i < self.n else ""

    def quoted(self) -> str:
        # at an opening quote; "" is an escaped quote; adjacent strings joined with \n
        s = self.s
        out = []
        i = self.i + 1
        while True:
            j = s.find('"', i)
            if j < 0:
                self.error("unterminated string")
            out.append(s[i:j])
            if j + 1 < self.n and s[j + 1] == '"':
                out.append('"')
                i = j + 2
                continue
            self.i = j + 1
            break
        return "".join(out)

    def value(self, terminators: str):
        self.ws()
        if self.i < self.n and self.s[self.i] == '"':
            v = self.quoted()
            # `"a" \n "b"` concatenation
            while True:
                save = self.i
                self.ws()
                if self.s.startswith("\\n", self.i):
                    self.i += 2
                    self.ws()
                    if self.i < self.n and self.s[self.i] == '"':
                        v += "\n" + self.quoted()
                        continue
                self.i = save
                break
            return v
        if self.i < self.n and self.s[self.i] == "{":
            return self.array()
        j = self.i
        s = self.s
        while j < self.n and s[j] not in terminators:
            j += 1
        raw = s[self.i:j]
        self.i = j
        return _convert_scalar(raw)

    def array(self) -> list:
        self.expect("{")
        items = []
        while True:
            c = self.peek()
            if c == "}":
                self.i += 1
                return items
            if c == "":
                self.error("unterminated array")
            items.append(self.value(",};"))
            c = self.peek()
            if c in ",;":
                self.i += 1
            elif c != "}":
                self.error("',' or '}' expected in array")

    def body(self, cls: ConfigClass, top: bool = False) -> ConfigClass:
        while True:
            c = self.peek()
            if c == "":
                if top:
                    return cls
                self.error("unexpected end of file in class body")
            if c == "}":
                if top:
                    self.error("unbalanced '}'")
                self.i += 1
                return cls
            if c == ";":
                self.i += 1
                continue
            name = self.ident()
            low = name.lower()
            nxt = self.peek()
            if low == "class" and nxt not in "=[":
                cname = self.ident()
                parent = ""
                c = self.peek()
                if c == ":":
                    self.i += 1
                    parent = self.ident()
                    c = self.peek()
                if c == "{":
                    self.i += 1
                    child = ConfigClass(cname, parent)
                    child.outer = cls
                    self.body(child)
                    cls[cname] = child
                    if self.peek() == ";":
                        self.i += 1
                else:
                    self.expect(";")
                    cls.externs.append(cname)
                continue
            if low == "delete" and nxt not in "=[":
                cls.deletes.append(self.ident())
                self.expect(";")
                continue
            if low == "enum" and nxt == "{":
                depth = 0
                while self.i < self.n:
                    ch = self.s[self.i]
                    self.i += 1
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            break
                if self.peek() == ";":
                    self.i += 1
                continue
            if nxt == "[":
                self.i += 1
                self.expect("]")
                self.ws()
                append = False
                if self.s.startswith("+=", self.i):
                    self.i += 2
                    append = True
                else:
                    self.expect("=")
                arr = self.array()
                if append and isinstance(cls.get(name), list):
                    arr = cls[name] + arr
                cls[name] = arr
                if self.peek() == ";":
                    self.i += 1
                continue
            self.expect("=")
            cls[name] = self.value(";\n}")
            if self.peek() == ";":
                self.i += 1


def parse_text(text: str, fs=None, base: str = "") -> ConfigClass:
    return _TextParser(text, fs, base).body(ConfigClass(), top=True)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


# --------------------------------------------------------------------------
# rapified
# --------------------------------------------------------------------------

RAP_MAGIC = b"\0raP"


def is_rap(data: bytes) -> bool:
    return data[:4] == RAP_MAGIC


def _rap_array(r: BinaryReader) -> list:
    n = r.compressed_int()
    out = []
    for _ in range(n):
        t = r.u8()
        out.append(_rap_value(r, t))
    return out


def _rap_value(r: BinaryReader, t: int):
    if t == 0:
        return r.asciiz()
    if t == 1:
        return r.f32()
    if t == 2:
        return r.i32()
    if t == 3:
        return _rap_array(r)
    if t == 4:  # variable reference (string)
        return r.asciiz()
    raise ConfigError(f"unknown rap value type {t} at {r.pos}")


def _rap_class(r: BinaryReader, offset: int, name: str) -> ConfigClass:
    r.seek(offset)
    cls = ConfigClass(name, r.asciiz())
    n = r.compressed_int()
    pending = []
    for _ in range(n):
        et = r.u8()
        if et == 0:  # class: name + offset of body
            cname = r.asciiz()
            off = r.u32()
            cls[cname] = None  # keep ordering
            pending.append((cname, off))
        elif et == 1:  # scalar value
            st = r.u8()
            key = r.asciiz()
            cls[key] = _rap_value(r, st)
        elif et == 2:  # array
            key = r.asciiz()
            cls[key] = _rap_array(r)
        elif et == 3:  # extern class
            cls.externs.append(r.asciiz())
        elif et == 4:  # delete
            cls.deletes.append(r.asciiz())
        elif et == 5:  # array with flags (+=)
            r.u32()
            key = r.asciiz()
            cls[key] = _rap_array(r)
        else:
            raise ConfigError(f"unknown rap entry type {et} at {r.pos - 1}")
    for cname, off in pending:
        child = _rap_class(r, off, cname)
        child.outer = cls
        cls[cname] = child
    return cls


def parse_rap(data: bytes) -> ConfigClass:
    if not is_rap(data):
        raise ConfigError("not a rapified config (missing \\0raP)")
    r = BinaryReader(data, 4)
    r.u32()  # always 0
    r.u32()  # always 8
    r.u32()  # offset of enum table
    return _rap_class(r, 16, "")


def parse(data, fs=None, base: str = "") -> ConfigClass:
    """Parse bytes or str, auto-detecting rapified input.

    ``fs``/``base`` (a :class:`~pyarma.core.vfs.FileSystem` and the path of this
    file inside it) enable ``#include`` resolution for text configs.
    """
    if isinstance(data, str):
        return parse_text(data, fs, base)
    if is_rap(data):
        return parse_rap(data)
    return parse_text(_decode(data), fs, base)


def load(path) -> ConfigClass:
    return parse(Path(path).read_bytes())

