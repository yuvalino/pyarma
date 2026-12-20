import os
import shutil
import struct

import pytest

from conftest import A2_ROOT, data_path
from pyarma.core import pbo, vfs
from pyarma.core.io import lzss_compress


def build_pbo(files, prefix="my\\addon", extra_props=()):
    """files: {name: (payload, packed)}"""
    out = bytearray(b"\0" + struct.pack("<5I", 0x56657273, 0, 0, 0, 0))
    if prefix is not None:
        out += b"prefix\0" + prefix.encode() + b"\0"
    out += b"product\0test\0"
    for k, v in extra_props:
        out += k.encode() + b"\0" + v.encode() + b"\0"
    out += b"\0"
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


FILES = {
    "config.cpp": (b"class CfgPatches {};", False),
    "Data\\Big.txt": (b"lorem ipsum dolor " * 200, True),
    "data\\empty.bin": (b"", False),
}


@pytest.fixture
def sample_pbo(tmp_path):
    p = tmp_path / "addon.pbo"
    p.write_bytes(build_pbo(FILES))
    return p


# ---- Pbo --------------------------------------------------------------------

def test_pbo_synthetic(sample_pbo):
    b = pbo.Pbo(sample_pbo)
    assert b.prefix == "my\\addon"
    assert b.properties["product"] == "test"
    assert b.names() == list(FILES)
    assert len(b) == 3
    assert b.read("config.cpp") == FILES["config.cpp"][0]
    assert b.read("data/big.TXT") == FILES["Data\\Big.txt"][0]      # case/slash insensitive
    assert b.read("\\data\\empty.bin") == b""
    assert "DATA\\BIG.TXT" in b and "nope" not in b
    with pytest.raises(KeyError):
        b.read("nope")
    b.close()


def test_pbo_compressed_entry(sample_pbo):
    b = pbo.Pbo(sample_pbo)
    e = b.entry("data\\big.txt")
    assert e.packed and e.size == 3600 and e.data_size < 3600
    assert b.read(e) == b"lorem ipsum dolor " * 200
    b.close()


def test_pbo_bad_method(tmp_path):
    p = tmp_path / "bad.pbo"
    p.write_bytes(b"x\0" + struct.pack("<5I", 0xDEADBEEF, 0, 0, 0, 0) + b"\0" + bytes(20))
    with pytest.raises(pbo.PboError):
        pbo.Pbo(p)


def test_pbo_garbage_and_truncated(tmp_path):
    p = tmp_path / "garbage.pbo"
    p.write_bytes(b"A" * 5000)
    with pytest.raises(pbo.PboError):
        pbo.Pbo(p)
    q = tmp_path / "short.pbo"
    q.write_bytes(build_pbo(FILES)[:-2000])
    with pytest.raises(pbo.PboError):
        pbo.Pbo(q)


def test_pbo_encrypted_flag(tmp_path):
    p = tmp_path / "enc.pbo"
    p.write_bytes(build_pbo(FILES, extra_props=[("hprotect", "setup")]))
    with pytest.raises(pbo.PboEncryptedError):
        pbo.Pbo(p)
    q = tmp_path / "enc2.pbo"
    q.write_bytes(b"\0" + struct.pack("<5I", 0x56657273, 0, 0, 0, 0) + b"\0"
                  + b"a.bin\0" + struct.pack("<5I", 0x456E6372, 0, 0, 0, 4)
                  + b"\0" + bytes(20) + b"xxxx")
    with pytest.raises(pbo.PboEncryptedError):
        pbo.Pbo(q)


# ---- FileSystem ---------------------------------------------------------------

def test_normalize():
    assert vfs.normalize("\\CA\\Data/x.PAA") == "ca\\data\\x.paa"
    assert vfs.normalize("P:\\dz\\\\a.p3d") == "dz\\a.p3d"
    assert vfs.normalize("/ca/x") == "ca\\x"


@pytest.fixture
def root_dir(tmp_path):
    root = tmp_path / "root"
    (root / "DZ" / "Plants").mkdir(parents=True)
    (root / "DZ" / "Plants" / "Tree.p3d").write_bytes(b"tree")
    (root / "my" / "addon").mkdir(parents=True)
    (root / "my" / "addon" / "config.cpp").write_bytes(b"loose file")
    return root


def test_fs_dir_bank(root_dir):
    fs = vfs.FileSystem()
    fs.mount_dir(root_dir)
    assert fs.read("dz\\plants\\tree.p3d") == b"tree"
    assert fs.read("\\DZ/PLANTS\\TREE.P3D") == b"tree"
    assert fs.exists("dz\\plants\\tree.p3d") and not fs.exists("dz\\plants\\bush.p3d")
    assert fs.list("dz\\") == ["dz\\plants\\tree.p3d"]
    assert fs.list() == ["dz\\plants\\tree.p3d", "my\\addon\\config.cpp"]
    assert fs.os_path("dz\\plants\\tree.p3d").read_bytes() == b"tree"
    st = fs.stamp("dz\\plants\\tree.p3d")
    assert st[2] == 4 and st[0].endswith("tree.p3d")
    assert fs.stamp("missing") is None
    with pytest.raises(FileNotFoundError):
        fs.read("missing.p3d")
    # raw OS paths work without any mount
    assert vfs.FileSystem().read(str(root_dir / "DZ" / "Plants" / "Tree.p3d")) == b"tree"
    assert vfs.FileSystem().exists(str(root_dir / "DZ" / "Plants" / "Tree.p3d"))


def test_fs_dir_bank_with_prefix(root_dir):
    fs = vfs.FileSystem()
    fs.mount_dir(root_dir / "DZ" / "Plants", prefix="some\\where")
    assert fs.read("some\\where\\tree.p3d") == b"tree"
    assert not fs.exists("tree.p3d")
    assert fs.list("some\\") == ["some\\where\\tree.p3d"]


def test_fs_pbo_bank_and_listing(sample_pbo):
    fs = vfs.FileSystem()
    bank = fs.mount(sample_pbo)
    assert bank.prefix == "my\\addon" and bank.kind == "pbo"
    assert fs.read("my\\addon\\data\\big.txt") == FILES["Data\\Big.txt"][0]
    assert fs.exists("MY/ADDON/data/big.txt")
    assert not fs.exists("my\\other\\data\\big.txt")
    assert not fs.exists("my\\addon")                       # a prefix alone is not a file
    assert fs.list("my\\addon\\data\\") == ["my\\addon\\data\\big.txt", "my\\addon\\data\\empty.bin"]
    assert len(fs.list("my\\")) == 3
    assert fs.os_path("my\\addon\\config.cpp") is None
    ident, mtime, size, entry_size = fs.stamp("my\\addon\\config.cpp")
    assert ident.endswith("addon.pbo|config.cpp") and size == sample_pbo.stat().st_size and entry_size == 20


def test_fs_pbo_prefix_fallback_and_override(tmp_path):
    p = tmp_path / "NoPrefix.pbo"
    p.write_bytes(build_pbo({"a.txt": (b"x", False)}, prefix=None))
    fs = vfs.FileSystem()
    assert fs.mount(p).prefix == "noprefix"                 # file name when the header has none
    assert fs.read("noprefix\\a.txt") == b"x"
    fs.mount_pbo(p, prefix="other\\place")
    assert fs.read("other\\place\\a.txt") == b"x"


def test_fs_priority_later_mount_wins(root_dir, sample_pbo):
    fs = vfs.FileSystem()
    d = fs.mount_dir(root_dir)
    fs.mount(sample_pbo)                                    # mounted later -> overrides the loose file
    assert fs.read("my\\addon\\config.cpp") == FILES["config.cpp"][0]
    fs.unmount(d)
    fs.mount_dir(root_dir)                                  # now the directory is the later mount
    assert fs.read("my\\addon\\config.cpp") == b"loose file"
    assert fs.read("my\\addon\\data\\big.txt") == FILES["Data\\Big.txt"][0]   # falls through to the PBO


def test_fs_explicit_priority_beats_mount_order(root_dir, sample_pbo):
    fs = vfs.FileSystem()
    fs.mount_dir(root_dir, priority=10)
    fs.mount(sample_pbo)
    assert fs.read("my\\addon\\config.cpp") == b"loose file"
    fs2 = vfs.FileSystem()
    fs2.mount(sample_pbo, priority=10)
    fs2.mount_dir(root_dir)
    assert fs2.read("my\\addon\\config.cpp") == FILES["config.cpp"][0]


def test_fs_mount_folder_skips_unreadable(tmp_path, sample_pbo):
    (tmp_path / "broken.pbo").write_bytes(b"x\0" + struct.pack("<5I", 0xDEADBEEF, 0, 0, 0, 0))
    (tmp_path / "enc.pbo").write_bytes(build_pbo(FILES, prefix="enc", extra_props=[("hprotect", "setup")]))
    (tmp_path / "notes.txt").write_text("not a pbo")
    fs = vfs.FileSystem()
    banks = fs.mount(tmp_path)                              # a directory: mounts the PBOs inside
    assert [b.path.name for b in banks] == ["addon.pbo"]
    assert sorted(os.path.basename(p) for p, _ in fs.skipped) == ["broken.pbo", "enc.pbo"]
    assert any("encrypted" in reason for _, reason in fs.skipped)
    assert fs.read("my\\addon\\config.cpp") == FILES["config.cpp"][0]
    assert not fs.exists("enc\\config.cpp")


def test_fs_unmount_releases_handles_and_cache(tmp_path, sample_pbo):
    fs = vfs.FileSystem()
    bank = fs.mount(sample_pbo)
    assert fs.read("my\\addon\\config.cpp")                 # opens the file handle, fills the cache
    assert fs.unmount(sample_pbo) == 1
    assert not fs.exists("my\\addon\\config.cpp")           # cache entry evicted
    assert bank.pbo._fh is None
    moved = tmp_path / "moved.pbo"
    os.rename(sample_pbo, moved)                            # would fail on Windows with an open handle
    os.remove(moved)
    assert fs.unmount(sample_pbo) == 0

    # unmount by handle, and of a whole mounted folder
    d = tmp_path / "addons"
    d.mkdir()
    for n in ("a.pbo", "b.pbo"):
        (d / n).write_bytes(build_pbo({"f.txt": (n.encode(), False)}, prefix=n[0]))
    banks = fs.mount(d)
    assert fs.read("a\\f.txt") == b"a.pbo" and fs.read("b\\f.txt") == b"b.pbo"
    assert fs.unmount(banks[0]) == 1
    assert not fs.exists("a\\f.txt") and fs.exists("b\\f.txt")
    assert fs.unmount(d) == 1
    assert fs.banks == []
    shutil.rmtree(d)


def test_fs_context_manager_closes(sample_pbo):
    with vfs.FileSystem([sample_pbo]) as fs:
        bank = fs.banks[0]
        fs.read("my\\addon\\config.cpp")
        assert bank.pbo._fh is not None
    assert bank.pbo._fh is None and fs.banks == []


def test_typed_loaders_and_config_include(tmp_path):
    from pyarma.core import config
    files = {
        "config.cpp": (b'#include "inc\\defs.hpp"\nclass A { v = VALUE;\n#include "\\my\\addon\\inc\\body.hpp"\n};', False),
        "inc\\defs.hpp": (b"#define VALUE 7\n", False),
        "inc\\body.hpp": (b"w = 8;", True),
    }
    p = tmp_path / "inc.pbo"
    p.write_bytes(build_pbo(files))
    fs = vfs.FileSystem([p])
    c = fs.read_config("my\\addon\\config.cpp")
    assert c["A"]["v"] == 7 and c["A"]["w"] == 8
    # without a file system includes are ignored, not an error
    assert "A" in config.parse(files["config.cpp"][0])


# ---- real data -------------------------------------------------------------------

def _oa_pbo(*parts):
    p = A2_ROOT.joinpath(*parts)
    if not p.exists():
        pytest.skip(f"game PBO not available: {p}")
    return p


def test_oa_desert_pbo_prefix_and_config():
    path = _oa_pbo("Expansion", "Addons", "desert_e.pbo")
    b = pbo.Pbo(path)
    assert b.prefix == "ca\\desert_e"
    cfg = b.read("config.bin")
    assert cfg[:4] == b"\0raP"
    from pyarma.core import config
    assert "CfgPatches" in config.parse(cfg)
    b.close()


def test_oa_plants_pmc_pbo_matches_extracted_copy():
    path = _oa_pbo("Common", "PLANTS_PMC.PBO")
    fs = vfs.FileSystem()
    bank = fs.mount(path)
    assert bank.prefix == "ca\\plants_pmc"
    game_path = "ca\\plants_pmc\\bush\\b_hip2s_pmc.p3d"
    assert fs.exists(game_path)
    data = fs.read("\\CA/Plants_PMC\\bush\\B_hip2s_pmc.p3d")
    assert data[:4] == b"ODOL"
    extracted = data_path("ca", "plants_pmc", "bush", "b_hip2s_pmc.p3d")
    assert data == extracted.read_bytes()
    m = fs.read_model(game_path)
    assert m.version == 50 and m.lods[0].triangle_count == 5147
    tex = m.lods[0].sections[0].texture
    assert fs.read_texture(tex).width >= 64               # the texture resolves inside the same PBO
    fs.close()


def test_oa_encrypted_pbo_is_skipped_gracefully(tmp_path):
    enc = _oa_pbo("PMC", "Addons", "plants_pmc.pbo")
    with pytest.raises(pbo.PboEncryptedError):
        pbo.Pbo(enc)
    fs = vfs.FileSystem()
    banks = fs.mount(enc.parent)                            # the whole folder: must not raise
    assert all(b.path != enc for b in banks)
    assert any(os.path.normcase(p) == os.path.normcase(str(enc)) for p, _ in fs.skipped)
    fs.close()


def test_oa_mount_common_folder():
    common = _oa_pbo("Common")
    fs = vfs.FileSystem()
    banks = fs.mount(common)
    assert len(banks) > 20
    assert fs.exists("ca\\plants_pmc\\bush\\b_hip2s_pmc.p3d")
    fs.close()
    assert all(b.pbo._fh is None for b in banks)
