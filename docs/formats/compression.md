# Compression (`pyarma.core.io`)

## LZSS (BI flavour)

Used by: packed PBO entries, non-DXT PAA mipmaps, ODOL < v47.

| Fact | Source |
|---|---|
| Stream = flag bytes, each followed by up to 8 items; bit set (LSB first) = literal byte, bit clear = 2-byte pointer | wiki `Compressed_LZSS_File_Format` |
| Pointer: `offset = b1 \| (b2 & 0xF0) << 4`, `length = (b2 & 0x0F) + 3`, source position = `output position - offset` | wiki `Compressed_LZSS_File_Format` |
| References before the start of the output read spaces (0x20) - the 4 KiB window is pre-filled | wiki `Compressed_LZSS_File_Format` |
| Only the *output* size is known; decoding stops when it is reached | wiki `Compressed_LZSS_File_Format`, `PBO_File_Format` |
| A 4-byte additive checksum of the output follows the stream (unsigned bytes; signed for PAA) | wiki `Compressed_LZSS_File_Format`, `PAA_File_Format` |
| Overlapping copies (offset < length) must copy byte by byte | general (LZ77 family); confirmed by round trip tests |

`lzss_compress` is our own greedy encoder, written from the stream description above so that
tests can round-trip data.  It was validated by decoding real packed PBO entries with the
decoder and by the checksum.

## LZO1X

Used by: ODOL v47+, DXT mipmaps in PAA whose width has bit 15 set.

| Fact | Source |
|---|---|
| BI uses stock LZO1X (oberhumer) streams | wiki `Compressed_LZO_File_Format` |
| Instruction encoding (first byte > 17 literal run; M1..M4 match classes by the ranges <16, 16..31, 32..63, >=64; length/distance bit layout; 2 low "state" bits = trailing literals; end marker = M4 with distance 0) | wiki `Compressed_LZO_File_Format` (publishes the reference decoder); general (LZO1X stream format) |
| The decoder must report how many *input* bytes it consumed, because ODOL arrays store no compressed size | wiki `P3D_File_Format_-_ODOLV4x` ("Decompression") |

The decoder in `io.py` is an independent Python state machine implementing that stream format.
`lzo1x_compress_literal` produces a valid stream consisting of one literal run (not a real
compressor); it exists for tests.  Verified against real data: every LZO block of 4,391 sampled
models and 150 sampled textures decodes to exactly the expected size.
