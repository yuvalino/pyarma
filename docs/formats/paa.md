# PAA / PAC textures (`pyarma.core.paa`)

| Fact | Source |
|---|---|
| `ushort type`, then TAGGs, then palette, then mipmaps, then a zero-size terminator | wiki `PAA_File_Format` |
| Types: `0xFF01` DXT1, `0xFF02`..`0xFF05` DXT2..5, `0x4444` ARGB4444, `0x1555` ARGB1555, `0x8888` ARGB8888, `0x8080` gray+alpha | wiki `PAA_File_Format` |
| TAGG = `"GGAT"`, 4-char name stored reversed (`CGVA` = AVGC ...), `ulong length`, payload | wiki `PAA_File_Format`; observed in `P:\DZ\structures\residential\houses\data\housev_1i1_int_details_co.paa` (AVGC, MAXC, OFFS) |
| AVGC = average colour, FLAG = transparency flag (non-zero: has alpha), OFFS = 16 mip offsets | wiki `PAA_File_Format` |
| Palette = `ushort count` + `count * 3` bytes (0 for all modern files) | wiki `PAA_File_Format` |
| Mipmap = `ushort width; ushort height; 3-byte size; data` | wiki `PAA_File_Format`; observed (first mip header `00 84 00 04 72 5D 07`) |
| DXT mip with bit 15 of width set is LZO packed; the real width is `width & 0x7FFF` | wiki `PAA_File_Format`; observed: the 1024/512/256 mips of the file above have the bit, 128 and below do not |
| Non-DXT mips are always LZSS packed, with a *signed* checksum | wiki `PAA_File_Format` (no such file exists in the sampled DayZ data, so only the synthetic tests cover this path; the checksum is not verified for PAA) |
| Encoded size: DXT1 8 bytes / 4x4 block, DXT2-5 16 bytes / block, 16-bit formats 2 bytes / pixel, 8888 4 bytes / pixel | wiki `PAA_File_Format`; general (S3TC) |
| DXT1/3/5 block decoding (565 endpoints, 2-bit indices, 3-colour + transparent mode when c0 <= c1, 8/6-step alpha) | general (S3TC, linked from the wiki page) |
| ARGB8888 pixel bytes are B, G, R, A | general (little-endian ARGB); unverified on real data |
| AVGC is stored B, G, R, A | assumed (a little-endian ARGB value, as the wiki example `FF443D39` suggests); the decoded mean colour of the sample texture is close to it (~11/255 darker per channel, so the tag is not a plain mean) |

DXT payloads are returned untouched (after undoing LZO) so that the renderer can upload them
as BC1/BC2/BC3.

## Verification

`tests/test_paa.py`: 40 files sampled from `P:\DZ\structures` (formats DXT1 and DXT5 only):
power-of-two sizes, mip chain halves exactly, payload sizes match the block count, full
decode of a 1024x1024 LZO-packed texture agrees with its lower mips.
