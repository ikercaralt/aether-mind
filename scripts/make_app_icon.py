"""Generate small PNG and ICO application icons using only the Python standard library."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def _png_icon(size: int = 256) -> bytes:
    rows = bytearray()
    center = (size - 1) / 2
    radius = size * 0.43
    for y in range(size):
        rows.append(0)
        for x in range(size):
            dx, dy = x - center, y - center
            inside = dx * dx + dy * dy <= radius * radius
            # A simple white A glyph on the blue circular background.
            ax = abs(dx)
            rel_y = dy / size
            glyph = (
                inside
                and -0.22 <= rel_y <= 0.23
                and abs(ax - (0.25 - max(rel_y, 0.0) * 0.55) * size) <= size * 0.035
            ) or (
                inside
                and 0.04 * size <= dy <= 0.12 * size
                and ax <= size * 0.13
            )
            rows.extend((255, 255, 255, 255) if glyph else ((31, 111, 235, 255) if inside else (0, 0, 0, 0)))

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(rows), level=9))
        + _chunk(b"IEND", b"")
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    png = _png_icon()
    (assets / "aether_icon.png").write_bytes(png)

    # ICO v1 can contain an embedded PNG for modern Windows icon readers.
    directory = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 22)
    (assets / "aether_icon.ico").write_bytes(directory + entry + png)
    print(f"[OK] Iconos generados: {assets / 'aether_icon.png'} y {assets / 'aether_icon.ico'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
