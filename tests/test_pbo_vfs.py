import struct

import pytest

from pyarma.core import pbo, vfs
from pyarma.core.io import lzss_compress


def build_pbo(files, prefix="my\\addon"):
    """files: {name: (payload, packed)}"""
    out = bytearray(b"\0" + struct.pack("<5I", 0x56657273, 0, 0, 0, 0))
    out += b"prefix\0" + prefix.encode() + b"\0" + b"product\0test\0" + b"\0"
    blobs = []
    for name, (payload, packed) in files.items():
        blob = lzss_compress(payload) if packed else payload
        out += name.encode() + b"\0" + struct.pack("<5I", 0x43707273 if packed else 0,
                                                    len(payload) if packed else 0, 0, 1234, len(blob))
        blobs.append(blob)
    out += b"\0" + struct.pack("<5I", 0, 0, 0, 0, 0)
    for b in blobs:
        out += b
    out += b"\0" + b"\x11" * 20
    return bytes(out)


@pytest.fixture
def sample_pbo(tmp_path):
    files = {
        "config.cpp": (b"class CfgPatches {};", False),
        "Data\\Big.txt": (b"lorem ipsum dolor " * 200, True),
        "data\\empty.bin": (b"", False),
    }
    p = tmp_path / "addon.pbo"
    p.write_bytes(build_pbo(files))
    return p, files


def test_pbo_synthetic(sample_pbo):
    path, files = sample_pbo
    b = pbo.Pbo(path)
    assert b.prefix == "my\\addon"
    assert b.properties["product"] == "test"
    assert b.names() == list(files)
    assert len(b) == 3
    assert b.read("config.cpp") == files["config.cpp"][0]
    assert b.read("data/big.TXT") == files["Data\\Big.txt"][0]      # case/slash insensitive
    assert b.entry("data\\big.txt").packed and b.entry("data\\big.txt").size == 3600
    assert b.read("data\\empty.bin") == b""
    assert "DATA\\BIG.TXT" in b and "nope" not in b
    with pytest.raises(KeyError):
        b.read("nope")


def test_pbo_bad_method(tmp_path):
    p = tmp_path / "bad.pbo"
    p.write_bytes(b"x\0" + struct.pack("<5I", 0xDEADBEEF, 0, 0, 0, 0) + b"\0" + bytes(20))
    with pytest.raises(pbo.PboError):
        pbo.Pbo(p)


def test_normalize():
    assert vfs.normalize("\\CA\\Data/x.PAA") == "ca\\data\\x.paa"
    assert vfs.normalize("P:\\dz\\\\a.p3d") == "dz\\a.p3d"


def test_vfs_dirs_and_pbos(tmp_path, sample_pbo):
    root = tmp_path / "root"
    (root / "DZ" / "Plants").mkdir(parents=True)
    (root / "DZ" / "Plants" / "Tree.p3d").write_bytes(b"tree")
    (root / "my" / "addon").mkdir(parents=True)
    (root / "my" / "addon" / "config.cpp").write_bytes(b"loose file wins")
    v = vfs.Vfs([root])
    v.mount_pbo(sample_pbo[0])
    assert v.read("dz\\plants\\tree.p3d") == b"tree"
    assert v.read("\\DZ\\PLANTS\\TREE.P3D") == b"tree"
    assert v.read("my\\addon\\config.cpp") == b"loose file wins"
    assert v.read("my\\addon\\data\\big.txt") == sample_pbo[1]["Data\\Big.txt"][0]
    assert v.exists("MY/ADDON/data/big.txt")
    assert not v.exists("my\\other\\data\\big.txt")
    assert v.stamp("dz\\plants\\tree.p3d")[2] == 4
    assert v.stamp("my\\addon\\data\\big.txt") is not None
    assert v.stamp("missing") is None
    with pytest.raises(FileNotFoundError):
        v.read("missing.p3d")
    # absolute paths pass straight through
    assert v.read(str(root / "DZ" / "Plants" / "Tree.p3d")) == b"tree"


def test_vfs_mount_dir_skips_garbage(tmp_path, sample_pbo):
    (tmp_path / "broken.pbo").write_bytes(b"x\0" + struct.pack("<5I", 0xDEADBEEF, 0, 0, 0, 0))
    v = vfs.Vfs()
    assert v.mount_pbo_dir(tmp_path) == 1


# ---- real data + black-box cross-check ------------------------------------

