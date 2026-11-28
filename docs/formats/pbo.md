# PBO (`pyarma.core.pbo`, `pyarma.core.vfs`)

| Fact | Source |
|---|---|
| File = entry table, then entry data back to back, then `00` + 20-byte SHA-1 | wiki `PBO_File_Format` |
| Entry = `asciiz name; ulong method; ulong originalSize; ulong reserved; ulong timestamp; ulong dataSize` | wiki `PBO_File_Format` |
| Table ends with an entry whose name is empty | wiki `PBO_File_Format` |
| First entry may be the header extension: empty name, method `0x56657273` ('Vers'), followed by asciiz key/value pairs until an empty key | wiki `PBO_File_Format`; observed in `Expansion\Addons\desert_e.pbo` (`prefix`, `product`) |
| Method `0x43707273` ('Cprs') = LZSS packed, `originalSize` = unpacked size; method 0 = stored | wiki `PBO_File_Format` |
| Method `0x456E6372` ('Encr') = encrypted entry | wiki `PBO_File_Format` |
| `prefix` property = the virtual directory the PBO is mounted at; without it the file name is used | wiki `PBO_File_Format`; observed (`ca\desert_e`, `ca\plants_pmc`) |
| Protected DLC PBOs carry an `hprotect` property and their entry table is not plain | observed in `PMC\Addons\plants_pmc.pbo` (header shows `hprotect`, `setup`, `registry` keys; the table that follows does not parse). |

Behaviour chosen by pyarma (not format facts): a PBO with `hprotect` or any 'Encr' entry raises
`PboEncryptedError`; a table that describes more bytes than the file holds raises `PboError`.

## Verification

* `ca\plants_pmc\bush\b_hip2s_pmc.p3d` read through the mounted PBO is byte-identical to the
  copy extracted earlier to `P:\ca\...`.

## File system semantics (`FileSystem`)

Game-path rules (case-insensitive, `/` = `\`, leading `\` ignored) follow the wiki's description
of file paths in `P3D_File_Format_-_ODOLV4x` ("File Paths").  Mount priority (explicit priority,
then most recent mount wins) is a pyarma design decision.
