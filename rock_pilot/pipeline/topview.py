#!/usr/bin/env python3
"""Step 1: Generate a nadir orthographic top-down plan view and surface detail patch of a rock outcrop via OpenRouter."""

import argparse
import base64
import json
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


def parse_data_uri(uri: str) -> tuple[str, bytes]:
    if not isinstance(uri, str) or not uri.startswith("data:") or "," not in uri:
        raise ValueError("Returned image URL is not a valid data URI")
    header, b64_data = uri.split(",", 1)
    mime = header[5:].split(";", 1)[0].strip().lower()
    raw_bytes = base64.b64decode(b64_data)
    return mime, raw_bytes


def call_openrouter(model: str, api_key: str, photo_data_uri: str, prompt: str) -> dict:
    payload = {
        "model": model,
        "modalities": ["image", "text"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": photo_data_uri}},
                ],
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
    photo_b64 = base64.b64encode(photo_bytes).decode("ascii")
    photo_data_uri = f"data:{photo_mime};base64,{photo_b64}"

    api_key = os.environ.get("OPENROUTER_API_KEY") or "sk-or-v1-proxy"

    print(f"[topview] Input: {photo_path} ({len(photo_bytes)} bytes, {photo_mime})")
    print(
        f"[topview] Model: {args.model}, target size check: {args.size}, "
        f"retries: {args.retries}, detail: {'skip' if args.no_detail else 'enabled'}"
    )

    usage_all: dict[str, dict] = {}
    usage_path = work_dir / "top_usage.json"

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
