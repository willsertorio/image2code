#!/usr/bin/env python3
"""Step 1: Generate a nadir orthographic top-down plan view and surface detail patch of a rock outcrop via OpenRouter."""

import argparse
import base64
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-3.1-flash-image"
DEFAULT_SIZE = 1024
DEFAULT_RETRIES = 2
REQUEST_TIMEOUT_S = 300

MIN_MAGENTA_SHARE = 0.03
MAX_MAGENTA_SHARE = 0.60
MIN_ROCK_IOU = 0.80

PROMPT = (
    "Create a true vertical nadir orthographic plan-view photograph of the rock outcrop "
    "from the reference photograph, looking straight down at 90 degrees directly from overhead, "
    "exactly like an aerial survey orthophoto, photogrammetry orthomosaic, or vertical satellite image. "
    "The camera axis must be strictly vertical with zero tilt, zero perspective, no horizon, "
    "no oblique angle, no isometric or three-quarter view, and no side faces of cliffs, ledges, "
    "or vertical rock walls visible; every rock dome, slab, block, and boulder must be seen strictly "
    "by its top surface only, never from the side.\n\n"
    "Faithfully match the exact geology and rock character of the attached photograph: the same stone "
    "type, mineral colours, weathering patterns, striations, and subtle staining; the same kind, width, "
    "and density of joints, fractures, and crevices; the same proportion of large smooth rounded rock "
    "domes to angular broken blocks; and the same kind of loose boulders and rubble. Arrange the rock "
    "as one single continuous, organically shaped outcrop centered in a square frame, filling about "
    "85 percent of the image area with a natural irregular rocky outline and clear margin around all sides.\n\n"
    "Remove every man-made object, building, structure, railing, person, plant taller than tiny flat "
    "surface moss or lichen, water, surf, and sky, replacing those areas seamlessly with natural bare "
    "rock that matches the rest of the outcrop.\n\n"
    "Use completely flat, diffuse, shadowless overcast lighting with neutral daylight white balance "
    "so only the true intrinsic colours of the stone are shown: no sunset or golden-hour tint, no "
    "directional sunlight, no cast shadows, no dark sunlit-versus-shaded sides, and no specular "
    "highlights (only natural subtle darkening deep inside narrow cracks and joints). Keep sharp "
    "photographic focus, crisp joint edges, and fine natural stone grain across the entire outcrop.\n\n"
    "Make everything outside the natural outer edge of the rock outcrop a completely flat, solid, "
    "uniform pure magenta (#FF00FF, RGB 255, 0, 255) with a crisp, hard, clean silhouette edge and "
    "no fade, vignette, drop shadow, or colour spill onto the magenta. "
    "Include no text, border, frame, grid, wireframe, scale bar, labels, or watermark."
)

PHOTO_SCALE_PROMPT = (
    "You are given three reference pictures of the same coastal rocky place:\n"
    "- Image 1: the photograph re-projected to a straight-down orthographic plan view. "
    "It is stretched and smeared along the viewing direction, with magenta (#FF00FF) gaps where "
    "the photograph saw nothing and flat dark blue for the sea.\n"
    "- Image 2: the exact plan layout guide in the exact same framing as Image 1: light grey for rock, "
    "dark blue for sea, a small yellow dot at the anchor position, and a small cyan triangle at the "
    "camera position opening toward the north (top of image).\n"
    "- Image 3: the original photograph of this place.\n\n"
    "Paint a clean, complete, sharp straight-down orthographic aerial photograph of this exact place "
    "in EXACTLY the framing of Image 1 (same size, no zoom, no crop, no shift, no rotation; rock "
    "strictly where Image 2 is light grey, sea strictly where Image 2 is dark blue, and the rock-to-sea "
    "boundary strictly where Image 2 has it).\n\n"
    "Keep the exact layout of the place: the same large rounded boulders in the south (near the camera "
    "triangle) and the jointed dome in the north around the yellow dot. Fill every magenta gap and "
    "replace all smeared stretches from Image 1 with believable granite continuing the same joint "
    "pattern, fractures, and block sizes. Match the real granite of Image 3 with its authentic joints, "
    "weathering, grain, and mineral tones.\n\n"
    "Use flat, shadowless overcast light with neutral daylight white balance: no sunset or golden-hour "
    "tint, no directional sunlight, no cast shadows, and no bright specular glare (only natural subtle "
    "darkening deep inside narrow cracks and joints). Paint the sea region as plain dark sea water.\n\n"
    "Include no lighthouse, no buildings or structures, no people, no railings, no plants on the rock, "
    "no markers (the yellow dot and cyan triangle from Image 2 must NOT appear anywhere in the image), "
    "no magenta pixels, no text, no border, no frame, no grid, and no watermark."
)

DETAIL_PROMPT = (
    "Create a close-up, strictly straight-down orthographic texture photograph of a square patch "
    "about 2 metres by 2 metres of the bare rock surface from the reference photograph, photographed "
    "vertically from about 2 metres directly above the rock at a 90-degree angle with zero tilt and "
    "zero perspective distortion.\n\n"
    "Fill the entire square frame completely edge to edge with continuous bare rock surface only: "
    "no joints or crevices wider than a finger, no outer edges or silhouette of the rock, no background, "
    "no magenta, no sky, no water, no soil, no plants or vegetation larger than tiny flat lichen specks, "
    "and no man-made objects.\n\n"
    "Faithfully match the exact stone of the reference photograph with its true intrinsic colours, "
    "mineral composition, and weathering: razor-sharp photographic focus across the entire frame showing "
    "fine mineral grain, crystal speckle, small pits, micro-roughness, subtle hairline cracks, tiny flat "
    "lichen specks, and faint natural staining authentic to that rock.\n\n"
    "Use completely flat, diffuse, shadowless overcast lighting with neutral daylight white balance: "
    "no sunset or golden-hour colour cast, no directional sunlight, no cast shadows, no bright glare or "
    "specular highlights, and no vignette or corner darkening. Keep the texture evenly detailed and "
    "uniform in brightness and feature scale across the entire frame, with no single standout crack, "
    "stain, boulder, or dominant landmark that would become obvious when the patch is repeated. "
    "Include no text, border, frame, grid, scale bar, labels, or watermark."
)


def sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def parse_jpeg_size(data: bytes) -> tuple[int | None, int | None]:
    if not data.startswith(b"\xff\xd8"):
        return None, None
    pos = 2
    n = len(data)
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", data[pos:pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        if marker in sof_markers and seg_len >= 7:
            height, width = struct.unpack(">HH", data[pos + 3:pos + 7])
            return width, height
        pos += seg_len
    return None, None


def decode_png_to_rgb(data: bytes) -> tuple[int, int, bytearray, bool]:
    """Decode a non-interlaced PNG into 8-bit RGB bytes.

    Returns (width, height, rgb_bytes, is_already_8bit_rgb).
    """
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")

    pos = 8
    n = len(data)
    width = height = bit_depth = color_type = interlace = None
    palette = None
    trns = None
    idat_parts = []

    while pos + 8 <= n:
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        pos += 8
        if pos + length + 4 > n:
            raise ValueError(f"Truncated PNG chunk {ctype!r}")
        chunk_data = data[pos:pos + length]
        pos += length + 4

        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if comp != 0 or filt != 0:
                raise ValueError(f"Unsupported PNG compression/filter: {comp}/{filt}")
            if interlace != 0:
                raise ValueError(f"Unsupported interlaced PNG (method={interlace})")
        elif ctype == b"PLTE":
            palette = chunk_data
        elif ctype == b"tRNS":
            trns = chunk_data
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if width is None or height is None:
        raise ValueError("PNG missing IHDR chunk")
    if not idat_parts:
        raise ValueError("PNG missing IDAT chunks")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color type: {color_type}")
    if bit_depth not in (8, 16) or (color_type == 3 and bit_depth != 8):
        raise ValueError(f"Unsupported PNG bit depth {bit_depth} for color type {color_type}")

    channels = channels_map[color_type]
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    stride = width * bpp

    raw = zlib.decompress(b"".join(idat_parts))
    expected = height * (1 + stride)
    if len(raw) < expected:
        raise ValueError(f"Decompressed PNG data too short: {len(raw)} < {expected}")

    unfiltered = bytearray(height * stride)
    prev = bytearray(stride)
    in_off = 0
    out_off = 0

    for _ in range(height):
        ftype = raw[in_off]
        in_off += 1
        row = bytearray(raw[in_off:in_off + stride])
        in_off += stride

        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(bpp):
                row[i] = (row[i] + (prev[i] >> 1)) & 0xFF
            for i in range(bpp, stride):
                row[i] = (row[i] + ((row[i - bpp] + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(bpp):
                row[i] = (row[i] + prev[i]) & 0xFF
            for i in range(bpp, stride):
                a = row[i - bpp]
                b = prev[i]
                c = prev[i - bpp]
                p = a + b - c
                pa = p - a
                if pa < 0:
                    pa = -pa
                pb = p - b
                if pb < 0:
                    pb = -pb
                pc = p - c
                if pc < 0:
                    pc = -pc
                if pa <= pb and pa <= pc:
                    pr = a
                elif pb <= pc:
                    pr = b
                else:
                    pr = c
                row[i] = (row[i] + pr) & 0xFF
        else:
            raise ValueError(f"Invalid PNG filter type: {ftype}")

        unfiltered[out_off:out_off + stride] = row
        out_off += stride
        prev = row

    pixel_count = width * height
    if color_type == 2 and bit_depth == 8:
        return width, height, unfiltered, True

    rgb = bytearray(pixel_count * 3)
    if color_type == 6 and bit_depth == 8:
        alphas = unfiltered[3::4]
        if min(alphas) == 255:
            rgb[0::3] = unfiltered[0::4]
            rgb[1::3] = unfiltered[1::4]
            rgb[2::3] = unfiltered[2::4]
        else:
            out_i = 0
            for r, g, b, a in zip(
                unfiltered[0::4], unfiltered[1::4], unfiltered[2::4], alphas
            ):
                if a == 255:
                    rgb[out_i] = r
                    rgb[out_i + 1] = g
                    rgb[out_i + 2] = b
                elif a == 0:
                    rgb[out_i] = 255
                    rgb[out_i + 1] = 0
                    rgb[out_i + 2] = 255
                else:
                    inv = 255 - a
                    rgb[out_i] = (r * a + 255 * inv) // 255
                    rgb[out_i + 1] = (g * a) // 255
                    rgb[out_i + 2] = (b * a + 255 * inv) // 255
                out_i += 3
    elif color_type == 2 and bit_depth == 16:
        rgb[0::3] = unfiltered[0::6]
        rgb[1::3] = unfiltered[2::6]
        rgb[2::3] = unfiltered[4::6]
    elif color_type == 6 and bit_depth == 16:
        alphas = unfiltered[6::8]
        if min(alphas) == 255:
            rgb[0::3] = unfiltered[0::8]
            rgb[1::3] = unfiltered[2::8]
            rgb[2::3] = unfiltered[4::8]
        else:
            out_i = 0
            for r, g, b, a in zip(
                unfiltered[0::8], unfiltered[2::8], unfiltered[4::8], alphas
            ):
                inv = 255 - a
                rgb[out_i] = (r * a + 255 * inv) // 255
                rgb[out_i + 1] = (g * a) // 255
                rgb[out_i + 2] = (b * a + 255 * inv) // 255
                out_i += 3
    elif color_type == 0 and bit_depth == 8:
        rgb[0::3] = unfiltered
        rgb[1::3] = unfiltered
        rgb[2::3] = unfiltered
    elif color_type == 0 and bit_depth == 16:
        hi = unfiltered[0::2]
        rgb[0::3] = hi
        rgb[1::3] = hi
        rgb[2::3] = hi
    elif color_type == 4 and bit_depth == 8:
        out_i = 0
        for g, a in zip(unfiltered[0::2], unfiltered[1::2]):
            inv = 255 - a
            rgb[out_i] = (g * a + 255 * inv) // 255
            rgb[out_i + 1] = (g * a) // 255
            rgb[out_i + 2] = (g * a + 255 * inv) // 255
            out_i += 3
    elif color_type == 3:
        if palette is None:
            raise ValueError("Indexed PNG missing PLTE chunk")
        out_i = 0
        trns_len = len(trns) if trns is not None else 0
        for idx in unfiltered:
            p = idx * 3
            r, g, b = palette[p], palette[p + 1], palette[p + 2]
            a = trns[idx] if idx < trns_len else 255
            if a == 255:
                rgb[out_i] = r
                rgb[out_i + 1] = g
                rgb[out_i + 2] = b
            else:
                inv = 255 - a
                rgb[out_i] = (r * a + 255 * inv) // 255
                rgb[out_i + 1] = (g * a) // 255
                rgb[out_i + 2] = (b * a + 255 * inv) // 255
            out_i += 3
    else:
        raise ValueError(f"Unsupported PNG format: color_type={color_type}, bit_depth={bit_depth}")

    return width, height, rgb, False


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb: bytearray) -> bytes:
    row_bytes = width * 3
    raw = bytearray(height * (1 + row_bytes))
    src = 0
    dst = 0
    for _ in range(height):
        raw[dst] = 0
        raw[dst + 1:dst + 1 + row_bytes] = rgb[src:src + row_bytes]
        src += row_bytes
        dst += 1 + row_bytes

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def compute_magenta_share(rgb: bytearray, total_pixels: int) -> tuple[float, int]:
    magenta = 0
    for r, g, b in zip(rgb[0::3], rgb[1::3], rgb[2::3]):
        if r > 200 and g < 90 and b > 200:
            magenta += 1
    return magenta / total_pixels, magenta


def resize_rgb_nearest(
    rgb: bytearray, src_w: int, src_h: int, dst_w: int, dst_h: int
) -> bytearray:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    out = bytearray(dst_w * dst_h * 3)
    x_idx = [min(src_w - 1, int((x + 0.5) * src_w / dst_w)) * 3 for x in range(dst_w)]
    row_stride = src_w * 3
    dst_pos = 0
    for y in range(dst_h):
        sy = min(src_h - 1, int((y + 0.5) * src_h / dst_h))
        base = sy * row_stride
        for xo in x_idx:
            p = base + xo
            out[dst_pos] = rgb[p]
            out[dst_pos + 1] = rgb[p + 1]
            out[dst_pos + 2] = rgb[p + 2]
            dst_pos += 3
    return out


def compute_rock_iou(
    rgb: bytearray,
    width: int,
    height: int,
    guide_is_rock: bytearray,
    guide_w: int,
    guide_h: int,
) -> tuple[float, float, float, float]:
    """Resize RGB image to guide size and measure rock-region IoU vs guide mask.

    Sea is detected as bluish dark pixels with low red share.
    Returns (iou, pred_rock_share, pred_sea_share, pred_magenta_share).
    """
    resized = resize_rgb_nearest(rgb, width, height, guide_w, guide_h)
    total = guide_w * guide_h
    inter = 0
    union = 0
    pred_rock_count = 0
    pred_sea_count = 0
    pred_magenta_count = 0

    for r, g, b, g_rock in zip(
        resized[0::3], resized[1::3], resized[2::3], guide_is_rock
    ):
        if r > 200 and g < 90 and b > 200:
            pred_magenta_count += 1
            is_rock = False
        else:
            s = r + g + b
            is_sea = (
                r < 115
                and g < 155
                and b < 170
                and b >= r + 5
                and b >= g - 12
                and s > 0
                and (r * 100 < s * 29)
                and ((b - r) * 100 >= b * 18)
            )
            if is_sea:
                pred_sea_count += 1
                is_rock = False
            else:
                pred_rock_count += 1
                is_rock = True

        if g_rock:
            union += 1
            if is_rock:
                inter += 1
        elif is_rock:
            union += 1

    iou = (inter / union) if union > 0 else 0.0
    return (
        iou,
        pred_rock_count / total,
        pred_sea_count / total,
        pred_magenta_count / total,
    )


def _draw_filled_circle(
    rgb: bytearray, w: int, h: int, cx: float, cy: float, radius: float, color: tuple[int, int, int]
) -> None:
    r_sq = radius * radius
    x0 = max(0, int(math.floor(cx - radius)))
    x1 = min(w - 1, int(math.ceil(cx + radius)))
    y0 = max(0, int(math.floor(cy - radius)))
    y1 = min(h - 1, int(math.ceil(cy + radius)))
    cr, cg, cb = color
    for y in range(y0, y1 + 1):
        dy = y - cy
        dy_sq = dy * dy
        row_off = y * w * 3
        for x in range(x0, x1 + 1):
            dx = x - cx
            if dx * dx + dy_sq <= r_sq:
                p = row_off + x * 3
                rgb[p] = cr
                rgb[p + 1] = cg
                rgb[p + 2] = cb


def _draw_north_triangle(
    rgb: bytearray,
    w: int,
    h: int,
    apex_x: float,
    apex_y: float,
    tri_h: float,
    half_w: float,
    color: tuple[int, int, int],
) -> None:
    """Draw a filled triangle with apex at (apex_x, apex_y) opening north (-y)."""
    y0 = max(0, int(math.floor(apex_y - tri_h)))
    y1 = min(h - 1, int(math.ceil(apex_y)))
    cr, cg, cb = color
    for y in range(y0, y1 + 1):
        t = (apex_y - y) / tri_h
        if t < 0.0 or t > 1.0:
            continue
        span = t * half_w
        x0 = max(0, int(math.floor(apex_x - span)))
        x1 = min(w - 1, int(math.ceil(apex_x + span)))
        row_off = y * w * 3
        for x in range(x0, x1 + 1):
            p = row_off + x * 3
            rgb[p] = cr
            rgb[p + 1] = cg
            rgb[p + 2] = cb


def build_guide_image(
    plan_mask_path: Path, layout: dict
) -> tuple[int, int, bytearray, bytes, float]:
    """Build the photo-scale guide PNG from plan_mask.png and layout.json.

    Returns (width, height, guide_is_rock, guide_png_bytes, guide_rock_share).
    """
    mask_bytes = plan_mask_path.read_bytes()
    w, h, mask_rgb, _ = decode_png_to_rgb(mask_bytes)
    total = w * h

    guide_is_rock = bytearray(total)
    guide_rgb = bytearray(total * 3)
    rock_r, rock_g, rock_b = 195, 195, 195
    sea_r, sea_g, sea_b = 18, 40, 72
    rock_count = 0

    for i, (r, g, b) in enumerate(zip(mask_rgb[0::3], mask_rgb[1::3], mask_rgb[2::3])):
        j = i * 3
        if r + g + b >= 384:
            guide_is_rock[i] = 1
            rock_count += 1
            guide_rgb[j] = rock_r
            guide_rgb[j + 1] = rock_g
            guide_rgb[j + 2] = rock_b
        else:
            guide_rgb[j] = sea_r
            guide_rgb[j + 1] = sea_g
            guide_rgb[j + 2] = sea_b

    size_m = float(layout["size_m"])
    tile_min = layout["tile_min_xy"]
    min_x, min_y = float(tile_min[0]), float(tile_min[1])

    def world_to_px(wx: float, wy: float) -> tuple[float, float]:
        u = (wx - min_x) / size_m
        v = (wy - min_y) / size_m
        col = u * (w - 1)
        row = (1.0 - v) * (h - 1)
        return col, row

    anchor = layout["anchor_world"]
    ax, ay = world_to_px(float(anchor[0]), float(anchor[1]))

    cam = layout["camera"]
    cam_pos = cam["pos"]
    cx, cy = world_to_px(float(cam_pos[0]), float(cam_pos[1]))

    dim = min(w, h)
    dot_r = max(5.0, round(dim * 0.012))
    tri_h = max(14.0, round(dim * 0.030))

    vfov_deg = float(cam.get("vfov_deg", 35.0))
    aspect = float(cam.get("aspect", 1.5))
    tan_half_h = math.tan(math.radians(vfov_deg * 0.5)) * aspect
    tan_half_h = max(0.45, min(0.85, tan_half_h))
    half_w = tri_h * tan_half_h

    # If camera apex falls outside the tile, clamp into frame so the marker stays visible.
    if cx < 0 or cx > w - 1 or cy < 0 or cy > h - 1:
        orig_cx, orig_cy = cx, cy
        cx = max(half_w + 2.0, min(w - 1.0 - half_w - 2.0, cx))
        cy = max(tri_h + 2.0, min(h - 3.0, cy))
        print(
            f"[topview:guide] Note: camera position ({orig_cx:.1f}, {orig_cy:.1f}) "
            f"outside tile; clamped marker to ({cx:.1f}, {cy:.1f})"
        )

    # Draw small yellow dot at anchor position (with thin dark outline for legibility).
    _draw_filled_circle(guide_rgb, w, h, ax, ay, dot_r + 1.5, (30, 30, 30))
    _draw_filled_circle(guide_rgb, w, h, ax, ay, dot_r, (255, 230, 0))

    # Draw small cyan triangle at camera position opening toward the north.
    _draw_north_triangle(
        guide_rgb, w, h, cx, cy + 2.5, tri_h + 4.0, (tri_h + 4.0) * tan_half_h + 1.5, (30, 30, 30)
    )
    _draw_north_triangle(guide_rgb, w, h, cx, cy, tri_h, half_w, (0, 235, 255))

    print(
        f"[topview:guide] Size: {w}x{h} | guide rock share: {rock_count / total * 100:.2f}% | "
        f"anchor px: ({ax:.1f}, {ay:.1f}) | camera px: ({cx:.1f}, {cy:.1f})"
    )

    guide_png = encode_rgb_png(w, h, guide_rgb)
    return w, h, guide_is_rock, guide_png, rock_count / total


def parse_data_uri(uri: str) -> tuple[str, bytes]:
    if not isinstance(uri, str) or not uri.startswith("data:") or "," not in uri:
        raise ValueError("Returned image URL is not a valid data URI")
    header, b64_data = uri.split(",", 1)
    mime = header[5:].split(";", 1)[0].strip().lower()
    raw_bytes = base64.b64decode(b64_data)
    return mime, raw_bytes


def to_data_uri(data: bytes) -> str:
    mime = sniff_image_mime(data)
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def call_openrouter(
    model: str, api_key: str, image_data_uris: str | list[str], prompt: str
) -> dict:
    uris = [image_data_uris] if isinstance(image_data_uris, str) else list(image_data_uris)
    content: list[dict] = [{"type": "text", "text": prompt}]
    for uri in uris:
        content.append({"type": "image_url", "image_url": {"url": uri}})

    payload = {
        "model": model,
        "modalities": ["image", "text"],
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        resp_text = resp.read().decode("utf-8")
    return json.loads(resp_text)


def extract_image_uri(resp_json: dict) -> str:
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Missing choices in response: {list(resp_json.keys())}")
    message = choices[0].get("message") or {}
    images = message.get("images")
    if not isinstance(images, list) or not images:
        text_preview = str(message.get("content", ""))[:200]
        raise ValueError(f"Response contained no images (text={text_preview!r})")
    image_url = (images[0].get("image_url") or {}).get("url")
    if not image_url:
        raise ValueError("Response image entry missing image_url.url")
    return image_url


def format_cost(cost) -> str:
    if isinstance(cost, (int, float)):
        return f"${cost:.6f}"
    return str(cost)


def generate_photo_scale_top(
    work_dir: Path,
    model: str,
    api_key: str,
    ortho_data_uri: str,
    guide_data_uri: str,
    photo_data_uri: str,
    guide_w: int,
    guide_h: int,
    guide_is_rock: bytearray,
    target_size: int,
    retries: int,
) -> dict:
    prompt_path = work_dir / "top_prompt.txt"
    total_attempts = max(1, retries + 1)
    last_error = "Unknown error"
    current_prompt = PHOTO_SCALE_PROMPT
    best: dict | None = None
    image_uris = [ortho_data_uri, guide_data_uri, photo_data_uri]

    for attempt in range(1, total_attempts + 1):
        prompt_path.write_text(current_prompt, encoding="utf-8")
        print(
            f"[topview:top] Attempt {attempt}/{total_attempts} (photo-scale): "
            f"calling OpenRouter with 3 images..."
        )
        t0 = time.monotonic()
        try:
            resp_json = call_openrouter(model, api_key, image_uris, current_prompt)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_error = f"HTTP {exc.code}: {exc.reason} ({err_body})"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_error = f"Request error: {exc}"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        elapsed = time.monotonic() - t0
        usage_raw = resp_json.get("usage") or {}
        usage_info = {
            "model": model,
            "mode": "photo-scale",
            "prompt_tokens": usage_raw.get("prompt_tokens"),
            "completion_tokens": usage_raw.get("completion_tokens"),
            "cost": usage_raw.get("cost"),
        }
        for k, v in usage_raw.items():
            if k not in usage_info:
                usage_info[k] = v

        cost_str = format_cost(usage_info.get("cost"))
        print(
            f"[topview:top] Response in {elapsed:.1f}s | "
            f"tokens: prompt={usage_info['prompt_tokens']}, completion={usage_info['completion_tokens']} | "
            f"cost: {cost_str}"
        )

        try:
            image_uri = extract_image_uri(resp_json)
            mime, img_bytes = parse_data_uri(image_uri)
        except Exception as exc:
            last_error = f"Image extraction failed: {exc}"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        actual_mime = sniff_image_mime(img_bytes)
        if actual_mime != "image/png":
            last_error = f"Expected PNG for IoU check, got header={mime}, sniffed={actual_mime}"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        try:
            width, height, rgb, is_rgb_png = decode_png_to_rgb(img_bytes)
        except Exception as exc:
            last_error = f"PNG decode failed: {exc}"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        if min(width, height) < min(256, max(64, target_size // 4)):
            last_error = f"Image too small: {width}x{height} (expected around {target_size})"
            print(f"[topview:top] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        iou, pred_rock_share, pred_sea_share, pred_mag_share = compute_rock_iou(
            rgb, width, height, guide_is_rock, guide_w, guide_h
        )
        usage_info["rock_iou"] = round(iou, 4)

        print(
            f"[topview:top] Image size: {width}x{height} (guide: {guide_w}x{guide_h}) | "
            f"rock IoU: {iou:.4f} (min: {MIN_ROCK_IOU:.2f}) | "
            f"pred rock: {pred_rock_share * 100:.2f}%, sea: {pred_sea_share * 100:.2f}%, "
            f"magenta: {pred_mag_share * 100:.2f}% | cost: {cost_str}"
        )

        candidate = {
            "attempt": attempt,
            "iou": iou,
            "width": width,
            "height": height,
            "rgb": rgb,
            "img_bytes": img_bytes,
            "is_rgb_png": is_rgb_png,
            "usage": usage_info,
            "prompt": current_prompt,
        }
        if best is None or iou > best["iou"]:
            best = candidate

        if iou >= MIN_ROCK_IOU:
            break

        last_error = f"Rock IoU {iou:.4f} below minimum {MIN_ROCK_IOU:.2f}"
        print(f"[topview:top] Attempt {attempt} below IoU threshold: {last_error}", file=sys.stderr)
        if attempt < total_attempts:
            current_prompt = (
                PHOTO_SCALE_PROMPT
                + f"\n\nPREVIOUS ATTEMPT FEEDBACK: The previous attempt achieved a rock-region IoU of "
                f"{iou:.4f} (must be at least {MIN_ROCK_IOU:.2f}) against the guide in Image 2. "
                f"Match the rock/sea layout and coastline boundary of Image 1 and Image 2 much more "
                f"strictly—zero zoom, zero crop, zero shift, zero rotation; paint bare rock strictly "
                f"where Image 2 is light grey and plain dark blue sea water strictly where Image 2 is dark blue."
            )
            time.sleep(2)

    if best is None:
        raise RuntimeError(f"top (photo-scale) failed after {total_attempts} attempt(s): {last_error}")

    if best["iou"] < MIN_ROCK_IOU:
        print(
            f"[topview:top] WARNING: Best rock IoU {best['iou']:.4f} (attempt {best['attempt']}/{total_attempts}) "
            f"is below {MIN_ROCK_IOU:.2f}; keeping best result."
        )

    prompt_path.write_text(best["prompt"], encoding="utf-8")

    if best["width"] != target_size or best["height"] != target_size:
        print(
            f"[topview:top] Note: image dimensions {best['width']}x{best['height']} differ from "
            f"--size {target_size}; keeping native resolution."
        )

    out_png = work_dir / "top.png"
    if best["is_rgb_png"]:
        out_png.write_bytes(best["img_bytes"])
    else:
        out_png.write_bytes(encode_rgb_png(best["width"], best["height"], best["rgb"]))

    print(
        f"[topview:top] Selected attempt {best['attempt']}/{total_attempts} | "
        f"final rock IoU: {best['iou']:.4f} | "
        f"saved RGB PNG: {out_png} ({out_png.stat().st_size} bytes)"
    )
    return best["usage"]


def generate_image(
    label: str,
    work_dir: Path,
    out_stem: str,
    prompt: str,
    model: str,
    api_key: str,
    photo_data_uri: str,
    target_size: int,
    retries: int,
    check_magenta: bool,
) -> dict:
    prompt_path = work_dir / f"{out_stem}_prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    total_attempts = max(1, retries + 1)
    last_error = "Unknown error"

    for attempt in range(1, total_attempts + 1):
        print(f"[topview:{label}] Attempt {attempt}/{total_attempts}: calling OpenRouter...")
        t0 = time.monotonic()
        try:
            resp_json = call_openrouter(model, api_key, photo_data_uri, prompt)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_error = f"HTTP {exc.code}: {exc.reason} ({err_body})"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_error = f"Request error: {exc}"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        elapsed = time.monotonic() - t0
        usage_raw = resp_json.get("usage") or {}
        usage_info = {
            "model": model,
            "prompt_tokens": usage_raw.get("prompt_tokens"),
            "completion_tokens": usage_raw.get("completion_tokens"),
            "cost": usage_raw.get("cost"),
        }
        for k, v in usage_raw.items():
            if k not in usage_info:
                usage_info[k] = v

        cost_str = format_cost(usage_info.get("cost"))
        print(
            f"[topview:{label}] Response in {elapsed:.1f}s | "
            f"tokens: prompt={usage_info['prompt_tokens']}, completion={usage_info['completion_tokens']} | "
            f"cost: {cost_str}"
        )

        try:
            image_uri = extract_image_uri(resp_json)
            mime, img_bytes = parse_data_uri(image_uri)
        except Exception as exc:
            last_error = f"Image extraction failed: {exc}"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        actual_mime = sniff_image_mime(img_bytes)
        if actual_mime == "image/jpeg" or (mime in ("image/jpeg", "image/jpg") and actual_mime != "image/png"):
            width, height = parse_jpeg_size(img_bytes)
            out_jpg = work_dir / f"{out_stem}.jpg"
            out_jpg.write_bytes(img_bytes)
            size_str = f"{width}x{height}" if width and height else "unknown"
            print(f"[topview:{label}] WARNING: Model returned JPEG instead of PNG; saved raw bytes to {out_jpg}")
            print(
                f"[topview:{label}] Image size: {size_str} (size check: {target_size}) | "
                f"magenta share: skipped (JPEG) | cost: {cost_str}"
            )
            return usage_info

        if actual_mime != "image/png":
            last_error = f"Unsupported image format returned: header={mime}, sniffed={actual_mime}"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        try:
            width, height, rgb, is_rgb_png = decode_png_to_rgb(img_bytes)
        except Exception as exc:
            last_error = f"PNG decode failed: {exc}"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        total_pixels = width * height
        if check_magenta:
            magenta_share, magenta_count = compute_magenta_share(rgb, total_pixels)
            print(
                f"[topview:{label}] Image size: {width}x{height} (size check: {target_size}) | "
                f"magenta share: {magenta_share * 100:.2f}% ({magenta_count}/{total_pixels}) | "
                f"cost: {cost_str}"
            )
        else:
            magenta_share = 0.0
            print(
                f"[topview:{label}] Image size: {width}x{height} (size check: {target_size}) | "
                f"magenta check: skipped | cost: {cost_str}"
            )

        if min(width, height) < min(256, max(64, target_size // 4)):
            last_error = f"Image too small: {width}x{height} (expected around {target_size})"
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        if check_magenta and (magenta_share < MIN_MAGENTA_SHARE or magenta_share > MAX_MAGENTA_SHARE):
            last_error = (
                f"Magenta share {magenta_share * 100:.2f}% outside allowed range "
                f"[{MIN_MAGENTA_SHARE * 100:.0f}%, {MAX_MAGENTA_SHARE * 100:.0f}%]"
            )
            print(f"[topview:{label}] Attempt {attempt} failed: {last_error}", file=sys.stderr)
            if attempt < total_attempts:
                time.sleep(2)
            continue

        if width != target_size or height != target_size:
            print(
                f"[topview:{label}] Note: image dimensions {width}x{height} differ from --size {target_size}; "
                f"keeping native resolution."
            )

        out_png = work_dir / f"{out_stem}.png"
        if is_rgb_png:
            out_png.write_bytes(img_bytes)
        else:
            out_png.write_bytes(encode_rgb_png(width, height, rgb))

        print(f"[topview:{label}] Saved RGB PNG: {out_png} ({out_png.stat().st_size} bytes)")
        return usage_info

    raise RuntimeError(f"{label} failed after {total_attempts} attempt(s): {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a top-down orthographic plan view and surface detail patch of a rock outcrop."
    )
    parser.add_argument("--work", required=True, help="Work folder containing photo.png")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter image model")
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help="Expected image size for final size check",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Number of retries on error or failed check",
    )
    parser.add_argument(
        "--no-detail",
        action="store_true",
        help="Skip generating detail.png",
    )
    args = parser.parse_args()

    work_dir = Path(args.work)
    photo_path = work_dir / "photo.png"
    if not photo_path.is_file():
        print(f"ERROR: Input photo not found: {photo_path}", file=sys.stderr)
        sys.exit(1)

    photo_bytes = photo_path.read_bytes()
    photo_mime = sniff_image_mime(photo_bytes)
    photo_data_uri = to_data_uri(photo_bytes)

    ortho_path = work_dir / "ortho.png"
    plan_mask_path = work_dir / "plan_mask.png"
    photo_scale_mode = ortho_path.is_file() and plan_mask_path.is_file()

    api_key = os.environ.get("OPENROUTER_API_KEY") or "sk-or-v1-proxy"

    print(f"[topview] Input: {photo_path} ({len(photo_bytes)} bytes, {photo_mime})")
    print(
        f"[topview] Mode: {'photo-scale' if photo_scale_mode else 'free-outcrop'} | "
        f"Model: {args.model}, target size check: {args.size}, "
        f"retries: {args.retries}, detail: {'skip' if args.no_detail else 'enabled'}"
    )

    usage_all: dict[str, dict] = {}
    usage_path = work_dir / "top_usage.json"

    if photo_scale_mode:
        layout_path = work_dir / "layout.json"
        if not layout_path.is_file():
            print(
                f"ERROR: Photo-scale mode requires layout.json, not found: {layout_path}",
                file=sys.stderr,
            )
            sys.exit(1)

        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        ortho_bytes = ortho_path.read_bytes()
        ortho_data_uri = to_data_uri(ortho_bytes)

        guide_w, guide_h, guide_is_rock, guide_png_bytes, _ = build_guide_image(
            plan_mask_path, layout
        )
        guide_path = work_dir / "top_guide.png"
        guide_path.write_bytes(guide_png_bytes)
        guide_data_uri = to_data_uri(guide_png_bytes)
        print(f"[topview] Saved guide PNG: {guide_path} ({len(guide_png_bytes)} bytes)")

        try:
            top_usage = generate_photo_scale_top(
                work_dir=work_dir,
                model=args.model,
                api_key=api_key,
                ortho_data_uri=ortho_data_uri,
                guide_data_uri=guide_data_uri,
                photo_data_uri=photo_data_uri,
                guide_w=guide_w,
                guide_h=guide_h,
                guide_is_rock=guide_is_rock,
                target_size=args.size,
                retries=args.retries,
            )
        except RuntimeError as exc:
            print(f"ERROR: topview {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        try:
            top_usage = generate_image(
                label="top",
                work_dir=work_dir,
                out_stem="top",
                prompt=PROMPT,
                model=args.model,
                api_key=api_key,
                photo_data_uri=photo_data_uri,
                target_size=args.size,
                retries=args.retries,
                check_magenta=True,
            )
        except RuntimeError as exc:
            print(f"ERROR: topview {exc}", file=sys.stderr)
            sys.exit(1)

    usage_all["top"] = top_usage
    usage_path.write_text(json.dumps(usage_all, indent=2) + "\n", encoding="utf-8")

    if not args.no_detail:
        try:
            detail_usage = generate_image(
                label="detail",
                work_dir=work_dir,
                out_stem="detail",
                prompt=DETAIL_PROMPT,
                model=args.model,
                api_key=api_key,
                photo_data_uri=photo_data_uri,
                target_size=args.size,
                retries=args.retries,
                check_magenta=False,
            )
        except RuntimeError as exc:
            print(f"ERROR: topview {exc}", file=sys.stderr)
            sys.exit(1)

        usage_all["detail"] = detail_usage
        usage_path.write_text(json.dumps(usage_all, indent=2) + "\n", encoding="utf-8")

    costs = [
        entry.get("cost")
        for entry in usage_all.values()
        if isinstance(entry.get("cost"), (int, float))
    ]
    total_cost_str = format_cost(sum(costs)) if costs else "None"
    print(f"[topview] Saved usage: {usage_path}")
    print(f"[topview] Total cost: {total_cost_str}")


if __name__ == "__main__":
    main()
