import struct

import pytest

from conftest import data_path
from pyarma.core import config

TEXT = r'''
// comment
#define MACRO 42
class CfgPatches
{
    class Test : Base
    {
        units[] = {};
        weapons[] = {"a", "b ""quoted""", 3, 1.5, {1, 2}};
        requiredVersion = 0.1;
        name = "hello; world // not a comment";
        bare = some\path\x.paa;   /* block */
        number = MACRO;
        neg = -7;
        hex = 0x10;
    };
    class Forward;
    delete Gone;
};
value[] += {1};
'''


def test_text_parse():
    c = config.parse_text(TEXT)
    t = c["CfgPatches"]["Test"]
    assert t.name == "Test" and t.parent == "Base"
    assert t["units"] == []
    assert t["weapons"] == ["a", 'b "quoted"', 3, 1.5, [1, 2]]
    assert t["requiredVersion"] == pytest.approx(0.1)
    assert t["name"] == "hello; world // not a comment"
    assert t["bare"] == "some\\path\\x.paa"
    assert t["number"] == 42 and t["neg"] == -7 and t["hex"] == 16
    assert c["cfgpatches"]["TEST"] is t          # case-insensitive
    assert c["CfgPatches"].externs == ["Forward"]
    assert c["CfgPatches"].deletes == ["Gone"]
    assert c["value"] == [1]
    assert c.path("CfgPatches", "Test", "neg") == -7
    assert c.path("CfgPatches", "Nope", "x", default=5) == 5


def test_text_errors():
    with pytest.raises(config.ConfigError):
        config.parse_text("class A { x = 1; ")
    with pytest.raises(config.ConfigError):
        config.parse_text("class A { x[] = {1, 2; };")


def cint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def build_rap():
    """Hand-assemble: class A : P { s="str"; f=1.5; i=-3; arr[]={1,"x",{2.0}}; class B {}; };"""
    out = bytearray(b"\0raP" + struct.pack("<III", 0, 8, 0))
    assert len(out) == 16
    # root body: no parent, 1 entry: class A at offset X
    root = b"\0" + cint(1) + b"\x00A\0"
    a_off = 16 + len(root) + 4
    out += root + struct.pack("<I", a_off)
    body = b"P\0" + cint(5)
    body += b"\x01\x00s\0str\0"
    body += b"\x01\x01f\0" + struct.pack("<f", 1.5)
    body += b"\x01\x02i\0" + struct.pack("<i", -3)
    body += b"\x02arr\0" + cint(3) + b"\x02" + struct.pack("<i", 1) + b"\x00x\0" + b"\x03" + cint(1) \
        + b"\x01" + struct.pack("<f", 2.0)
    body += b"\x00B\0"
    b_off = a_off + len(body) + 4
    out += body + struct.pack("<I", b_off)
    out += b"\0" + cint(0)
    out += struct.pack("<I", 0)  # enum table
    return bytes(out)


def test_rap_synthetic():
    data = build_rap()
    assert config.is_rap(data)
    c = config.parse(data)
    a = c["A"]
    assert a.parent == "P"
    assert a["s"] == "str" and a["f"] == 1.5 and a["i"] == -3
    assert a["arr"] == [1, "x", [2.0]]
    assert isinstance(a["B"], config.ConfigClass) and len(a["B"]) == 0
    assert list(a) == ["s", "f", "i", "arr", "B"]


def test_rap_rejects_text():
    with pytest.raises(config.ConfigError):
        config.parse_rap(b"class A {};")


# ---- real data ------------------------------------------------------------

def test_capraia_config_cpp(capraia_dir):
    c = config.load(capraia_dir / "config.cpp")
    assert "CfgPatches" in c
    worlds = c["CfgWorlds"]
    assert len(worlds.classes()) >= 1


def _approx_equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_approx_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_approx_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == pytest.approx(b, rel=1e-5, abs=1e-6)
    if isinstance(a, (int, float)) != isinstance(b, (int, float)):
        # the binary keeps "1" as a string where the text has a bare 1, or vice versa
        return str(a) == str(b)
    return a == b


def test_real_config_bin_parses():
    """A rapified config.bin as shipped (found under the data root)."""
    import itertools
    root = data_path("DZ")
    found = list(itertools.islice(root.rglob("config.bin"), 1))
    if not found:
        pytest.skip("no rapified config.bin below the data root")
    c = config.load(found[0])
    assert "CfgPatches" in c
