"""What a tool returns: a small JSON-able record plus images, kept cheap for a model to read."""
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Reply", "downscale", "png_bytes", "write_png", "tile", "label"]

#: longest side, in pixels, of an image returned inline
INLINE_MAX = 1024


@dataclass
class Reply:
    """Result of one tool call.

    ``data`` is the structured answer; ``images`` are (H, W, 3) uint8 arrays already reduced for
    inline use; ``files`` are the full-size PNGs written to disk (same order as ``images``).
    """
    data: dict = field(default_factory=dict)
    images: list = field(default_factory=list)
    files: list = field(default_factory=list)

    def add_image(self, image: np.ndarray, path: str | None = None, max_side: int = INLINE_MAX):
        image = rgb(image)
        if path:
            write_png(image, path)
            self.files.append(str(path))
        self.images.append(downscale(image, max_side))
        return self


def rgb(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] == 4:
        a = a[:, :, :3]
    return np.ascontiguousarray(a, dtype=np.uint8)


def downscale(image: np.ndarray, max_side: int = INLINE_MAX) -> np.ndarray:
    """Shrink so the longest side is at most ``max_side`` (area average for integer factors)."""
    image = rgb(image)
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    try:
        from PIL import Image
        scale = max_side / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        return np.asarray(Image.fromarray(image).resize(size, Image.LANCZOS))
    except ImportError:
        k = -(-max(h, w) // max_side)           # integer box filter
        h2, w2 = h // k * k, w // k * k
        return image[:h2, :w2].reshape(h2 // k, k, w2 // k, k, 3).mean(axis=(1, 3)).astype(np.uint8)


def png_bytes(image: np.ndarray, level: int = 6) -> bytes:
    image = rgb(image)
    h, w = image.shape[:2]
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = image.reshape(h, w * 3)

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), level)) + chunk(b"IEND", b""))


def write_png(image: np.ndarray, path) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(str(path))) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(png_bytes(image))
    return str(path)


def label(image: np.ndarray, text: str) -> np.ndarray:
    """Burn a caption bar into the top-left corner (needs Pillow; without it the image is returned as is)."""
    image = rgb(image)
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return image
    im = Image.fromarray(image)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("segoeui.ttf", max(12, im.height // 28))
    except OSError:
        font = ImageFont.load_default()
    box = d.textbbox((0, 0), text, font=font)
    pad = 6
    d.rectangle([0, 0, box[2] + 2 * pad, box[3] + 2 * pad], fill=(0, 0, 0))
    d.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def tile(images, cols: int = 4, labels=None, gap: int = 4, cell_max: int = 512) -> np.ndarray:
    """One contact sheet from several frames (each reduced to ``cell_max`` and optionally labelled)."""
    frames = [downscale(im, cell_max) for im in images]
    if not frames:
        raise ValueError("no frames")
    if labels:
        frames = [label(f, str(t)) for f, t in zip(frames, labels)]
    ch = max(f.shape[0] for f in frames)
    cw = max(f.shape[1] for f in frames)
    cols = max(1, min(cols, len(frames)))
    rows = -(-len(frames) // cols)
    sheet = np.full((rows * ch + (rows - 1) * gap, cols * cw + (cols - 1) * gap, 3), 24, dtype=np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        y, x = r * (ch + gap), c * (cw + gap)
        sheet[y:y + f.shape[0], x:x + f.shape[1]] = f
    return sheet
