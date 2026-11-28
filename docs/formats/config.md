# Configs (`pyarma.core.config`)

## Text (config.cpp, .rvmat, layers.cfg, model.cfg)

The text grammar is the publicly documented class syntax (`class Name : Parent { key = value;
array[] = {...}; };`, `class X;` forward declarations, `delete X;`, `array[] += {...}`), as seen
in every addon's `config.cpp`.  Observed in: `P:\ngs\isoladicapraia\config.cpp`,
`source\layers.cfg`.

Supported preprocessor subset: comments, object-like `#define`, `#include` (resolved through a
`FileSystem`; a leading `\` means a game path, otherwise relative to the including file).
Function-like macros, `#ifdef` and `__EVAL` are **not** implemented.

## Rapified binary (config.bin, binarized .rvmat)

| Fact | Source |
|---|---|
| Header `"\0raP"`, `ulong 0`, `ulong 8`, `ulong enumOffset`; root class body at offset 16 | wiki `raP_File_Format_-_Elite` |
| Class body = `asciiz inheritedName; compressedInt nEntries; entries` | wiki `raP_File_Format_-_Elite` |
| Entry type 0 = class (`asciiz name; ulong bodyOffset`), 1 = value (`byte subtype; asciiz name; value`), 2 = array (`asciiz name; array`), 3 = extern class, 4 = delete, 5 = array with a leading `ulong flags` (`+=`) | wiki `raP_File_Format_-_Elite` |
| Value subtypes: 0 string (asciiz), 1 float, 2 long, 3 nested array, 4 variable (asciiz) | wiki `raP_File_Format_-_Elite` |
| Array = `compressedInt n` then n x (`byte type` + value) | wiki `raP_File_Format_-_Elite` |
| compressedInt = 7 bits per byte, low group first, high bit = continue | wiki `raP_File_Format_-_Elite` |

## Verification

* `config.bin` inside `desert_e.pbo` parses and contains `CfgPatches`.
