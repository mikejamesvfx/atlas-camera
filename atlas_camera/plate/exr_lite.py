"""Dependency-free scanline OpenEXR writer/reader with a real dataWindow.

Why this exists: a comp patch is only useful to Nuke if it lands in the right
place by itself. EXR says where through two header boxes -- ``displayWindow``
(the plate format) and ``dataWindow`` (where the pixels actually are). Write
a 300x200 patch with dataWindow at its plate position and displayWindow the
full plate, and a Nuke Read places it with no Transform, bbox already tight.

OpenImageIO does this too, but it is an optional extra in Atlas Camera and a
ComfyUI install may not have it; this writer needs only numpy and zlib, so a
``git pull`` is enough.

Supports HALF / FLOAT channels, NO or ZIP compression (16-line blocks, the
standard byte-split + delta predictor, falling back to raw per block when
zlib does not shrink it). Ported from atlas-vfx ``platelock/core/exr.py``
(MIT), extended with the window offset, half pixels and ZIP.
"""

from __future__ import annotations

import struct
import zlib

_MAGIC = 20000630
_PIXEL = {"half": (1, "<f2", 2), "float": (2, "<f4", 4)}
_COMPRESSION = {"none": 0, "zip": 3}
_LINES = {"none": 1, "zip": 16}


def _np():
    import numpy as np
    return np


def _attr(name: str, typ: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data


def _encode(typ: str, value) -> bytes:
    np = _np()
    if typ == "string":
        return str(value).encode("utf-8")
    if typ == "float":
        return struct.pack("<f", float(value))
    if typ == "double":
        return struct.pack("<d", float(value))
    if typ == "int":
        return struct.pack("<i", int(value))
    if typ == "v2f":
        return struct.pack("<ff", *map(float, value))
    if typ == "box2i":
        return struct.pack("<iiii", *map(int, value))
    if typ == "m44f":
        return np.asarray(value, "<f4").reshape(16).tobytes()
    raise ValueError(f"unsupported attribute type {typ}")


def _zip_pack(raw: bytes) -> bytes:
    """EXR ZIP: split even/odd bytes, delta-predict, deflate."""
    np = _np()
    a = np.frombuffer(raw, np.uint8)
    t = np.concatenate([a[0::2], a[1::2]]).astype(np.int16)
    d = t.copy()
    d[1:] = (t[1:] - t[:-1] + 128) & 0xFF
    return zlib.compress(d.astype(np.uint8).tobytes(), 6)


def _zip_unpack(comp: bytes, size: int) -> bytes:
    np = _np()
    d = np.frombuffer(zlib.decompress(comp), np.uint8).astype(np.int32)
    t = np.empty_like(d)
    if len(d):
        t[0] = d[0]
        t[1:] = d[1:] - 128
        t = np.cumsum(t) & 0xFF
    t = t.astype(np.uint8)
    half = (len(t) + 1) // 2
    out = np.empty(len(t), np.uint8)
    out[0::2] = t[:half]
    out[1::2] = t[half:]
    return out.tobytes()[:size]


def write_exr(path: str, channels: dict, *, data_window=None, display_size=None,
              pixel_type: str = "half", compression: str = "zip", attrs: dict | None = None) -> str:
    """Write ``channels`` {"R": HxW, ...} (equal shapes) to ``path``.

    data_window: (x0, y0) top-left of these pixels inside the display window
    (default (0, 0)). display_size: (width, height) of the plate (default the
    channel size). attrs: extra header attributes {name: (type, value)} with
    type string / float / double / int / v2f / box2i / m44f.
    """
    np = _np()
    if pixel_type not in _PIXEL:
        raise ValueError(f"pixel_type {pixel_type!r}: one of {tuple(_PIXEL)}")
    if compression not in _COMPRESSION:
        raise ValueError(f"compression {compression!r}: one of {tuple(_COMPRESSION)}")
    names = sorted(channels)                       # EXR wants alphabetical channel order
    ptype, dtype, nbytes = _PIXEL[pixel_type]
    arrs = [np.ascontiguousarray(np.nan_to_num(np.asarray(channels[n], np.float32)).astype(dtype))
            for n in names]
    h, w = arrs[0].shape
    for a in arrs:
        if a.shape != (h, w):
            raise ValueError("all channels must share a shape")
    x0, y0 = (int(data_window[0]), int(data_window[1])) if data_window is not None else (0, 0)
    dw, dh = (int(display_size[0]), int(display_size[1])) if display_size is not None else (w, h)
    chl = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", ptype, 0, 1, 1) for n in names) + b"\0"
    header = (struct.pack("<ii", _MAGIC, 2)
              + _attr("channels", "chlist", chl)
              + _attr("compression", "compression", bytes([_COMPRESSION[compression]]))
              + _attr("dataWindow", "box2i", struct.pack("<iiii", x0, y0, x0 + w - 1, y0 + h - 1))
              + _attr("displayWindow", "box2i", struct.pack("<iiii", 0, 0, dw - 1, dh - 1))
              + _attr("lineOrder", "lineOrder", b"\0")
              + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
              + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"".join(_attr(k, t, _encode(t, v)) for k, (t, v) in sorted((attrs or {}).items()))
              + b"\0")
    per = _LINES[compression]
    blocks = []
    for b0 in range(0, h, per):
        b1 = min(h, b0 + per)
        raw = b"".join(a[y].tobytes() for y in range(b0, b1) for a in arrs)
        data = raw
        if compression == "zip":
            packed = _zip_pack(raw)
            if len(packed) < len(raw):
                data = packed
        blocks.append(struct.pack("<ii", y0 + b0, len(data)) + data)
    start = len(header) + 8 * len(blocks)
    offsets, pos = [], start
    for blk in blocks:
        offsets.append(pos)
        pos += len(blk)
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{len(blocks)}Q", *offsets))
        for blk in blocks:
            f.write(blk)
    return path


def read_header(path: str) -> dict:
    """Parsed header: {name: (type, raw bytes)} plus decoded windows."""
    with open(path, "rb") as f:
        buf = f.read()
    attrs, _ = _parse_header(buf)
    return attrs


def _parse_header(buf: bytes):
    magic, _ver = struct.unpack_from("<ii", buf, 0)
    if magic != _MAGIC:
        raise ValueError("not an EXR")
    p = 8
    attrs = {}
    while buf[p] != 0:
        e = buf.index(b"\0", p); name = buf[p:e].decode(); p = e + 1
        e = buf.index(b"\0", p); typ = buf[p:e].decode(); p = e + 1
        (size,) = struct.unpack_from("<i", buf, p); p += 4
        attrs[name] = (typ, buf[p:p + size]); p += size
    attrs["_dataWindow"] = struct.unpack("<iiii", attrs["dataWindow"][1])
    attrs["_displayWindow"] = struct.unpack("<iiii", attrs["displayWindow"][1])
    return attrs, p + 1


def read_exr(path: str) -> tuple[dict, dict]:
    """Read files written by ``write_exr`` -> (channels {name: HxW float32}, header)."""
    np = _np()
    with open(path, "rb") as f:
        buf = f.read()
    attrs, p = _parse_header(buf)
    comp = attrs["compression"][1][0]
    if comp not in (0, 3):
        raise ValueError(f"compression {comp} not supported by exr_lite")
    chl = attrs["channels"][1]
    chans, q = [], 0
    while chl[q] != 0:
        e = chl.index(b"\0", q)
        (pt,) = struct.unpack_from("<i", chl, e + 1)
        chans.append((chl[q:e].decode(), pt)); q = e + 1 + 16
    x0, y0, x1, y1 = attrs["_dataWindow"]
    w, h = x1 - x0 + 1, y1 - y0 + 1
    per = 16 if comp == 3 else 1
    nblocks = -(-h // per)
    offsets = struct.unpack_from(f"<{nblocks}Q", buf, p)
    out = {n: np.empty((h, w), np.float32) for n, _ in chans}
    for off in offsets:
        y, size = struct.unpack_from("<ii", buf, off)
        lines = min(per, y1 - y + 1)
        raw_size = sum(w * (2 if pt == 1 else 4) for _, pt in chans) * lines
        data = buf[off + 8: off + 8 + size]
        if comp == 3 and size < raw_size:
            data = _zip_unpack(data, raw_size)
        o = 0
        for ly in range(lines):
            for n, pt in chans:
                dt, nb = ("<f2", 2) if pt == 1 else ("<f4", 4)
                out[n][y - y0 + ly] = np.frombuffer(data, dt, w, o).astype(np.float32)
                o += nb * w
    return out, attrs
