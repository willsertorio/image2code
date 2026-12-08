#!/usr/bin/env python3
"""Download Poly Haven library assets and build tree cards, LOD meshes, or sky panoramas for a scene."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BLENDER_PY = "/tmp/claude-0/s/987796648373/scratchpad/bl/bin/python"
USER_AGENT = "scene-pipeline"
POLYHAVEN_FILES_URL = "https://api.polyhaven.com/files/{asset}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB
MAX_RETRIES = 3


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            print(f"  [retry {attempt}/{MAX_RETRIES}] GET {url} failed: {exc}", flush=True)
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def download_file(url: str, dest: Path, expected_size: int | None) -> int:
    """Download url to dest in chunks. Returns bytes downloaded (0 if skipped)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        print(f"  skip {dest.name} ({expected_size / (1024 * 1024):.1f} MB, already present)", flush=True)
        return 0

    tmp_path = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            downloaded = 0
            next_report = 10 * 1024 * 1024
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                total = expected_size
                if total is None:
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        total = int(cl)
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        if total:
                            print(
                                f"  downloading {dest.name}: "
                                f"{downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB",
                                flush=True,
                            )
                        else:
                            print(
                                f"  downloading {dest.name}: {downloaded / (1024 * 1024):.1f} MB",
                                flush=True,
                            )
                        next_report += 10 * 1024 * 1024

            if expected_size is not None and downloaded != expected_size:
                raise IOError(
                    f"Size mismatch for {dest.name}: got {downloaded} bytes, expected {expected_size}"
                )
            tmp_path.replace(dest)
            print(f"  downloaded {dest.name} ({downloaded / (1024 * 1024):.2f} MB)", flush=True)
            return downloaded
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"  [retry {attempt}/{MAX_RETRIES}] download {dest.name} failed: {exc}", flush=True)
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Failed to download {url} to {dest}: {last_err}")


def download_polyhaven_gltf(asset: str, asset_dir: Path) -> tuple[Path, int]:
    """Download 1k glTF and all included files for a Poly Haven asset."""
    api_url = POLYHAVEN_FILES_URL.format(asset=urllib.parse.quote(asset))
    print(f"Fetching Poly Haven manifest for '{asset}'...", flush=True)
    files_json = fetch_json(api_url)

    try:
        gltf_entry = files_json["gltf"]["1k"]["gltf"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(f"Asset '{asset}' has no gltf/1k/gltf entry in Poly Haven API") from exc

    gltf_url = gltf_entry["url"]
    gltf_name = Path(urllib.parse.urlparse(gltf_url).path).name
    gltf_path = asset_dir / gltf_name

    total_bytes = download_file(gltf_url, gltf_path, gltf_entry.get("size"))

    includes = gltf_entry.get("include", {})
    for rel_path, info in includes.items():
        dest = asset_dir / rel_path
        total_bytes += download_file(info["url"], dest, info.get("size"))

    return gltf_path, total_bytes


def download_polyhaven_sky(asset: str, library_dir: Path) -> tuple[Path, int]:
    """Download tonemapped JPG panorama for a Poly Haven sky asset."""
    api_url = POLYHAVEN_FILES_URL.format(asset=urllib.parse.quote(asset))
    print(f"Fetching Poly Haven manifest for sky '{asset}'...", flush=True)
    files_json = fetch_json(api_url)

    try:
        tonemapped = files_json["tonemapped"]
        sky_url = tonemapped["url"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(f"Asset '{asset}' has no tonemapped entry in Poly Haven API") from exc

    sky_name = Path(urllib.parse.urlparse(sky_url).path).name or f"{asset}.jpg"
    sky_path = library_dir / sky_name
    total_bytes = download_file(sky_url, sky_path, tonemapped.get("size"))
    return sky_path, total_bytes


def build_sky_jpg(src_path: Path, meshes_dir: Path, name: str) -> Path:
    """Resize tonemapped sky panorama to 4096x2048 JPEG quality 88."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    meshes_dir.mkdir(parents=True, exist_ok=True)
    out_path = meshes_dir / f"{name}.jpg"
    resample = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((4096, 2048), resample)
        resized.save(out_path, format="JPEG", quality=88)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return out_path


def render_cards(blender_py: str, card_render_script: Path, gltf_path: Path, meshes_dir: Path, name: str) -> None:
    meshes_dir.mkdir(parents=True, exist_ok=True)
    cmd = [blender_py, str(card_render_script), str(gltf_path), str(meshes_dir), name]
    print(f"Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"card_render.py failed for '{name}' with exit code {proc.returncode}")


def build_tree_slabs(blender_py: str, tree_slabs_script: Path, gltf_path: Path, meshes_dir: Path, name: str) -> None:
    meshes_dir.mkdir(parents=True, exist_ok=True)
    cmd = [blender_py, str(tree_slabs_script), str(gltf_path), str(meshes_dir), name]
    print(f"Running: {' '.join(cmd)}", flush=True)
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"tree_slabs.py failed for '{name}' with exit code {returncode}")


def count_cards(meshes_dir: Path, name: str) -> int:
    if not meshes_dir.exists():
        return 0
    return len(list(meshes_dir.glob(f"{name}_*.png")))


def count_meshes(meshes_dir: Path, name: str) -> int:
    if not meshes_dir.exists():
        return 0
    return len(list(meshes_dir.glob(f"{name}_*.glb")))


def write_credits(library_dir: Path, assets: list[str]) -> None:
    library_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    lines: list[str] = []
    for asset in assets:
        if asset in seen:
            continue
        seen.add(asset)
        lines.append(f"{asset} | Poly Haven, CC0 | https://polyhaven.com/a/{asset}\n")
    credits_path = library_dir / "CREDITS.txt"
    credits_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {credits_path}", flush=True)


def print_table(rows: list[tuple[str, str, str, float, int, float]]) -> None:
    headers = ("name", "kind", "asset", "MB downloaded", "files made", "seconds")
    formatted = [
        (name, kind, asset, f"{mb:.2f}", str(files), f"{sec:.1f}")
        for name, kind, asset, mb, files, sec in rows
    ]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in formatted)) if formatted else len(headers[i])
        for i in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" if i < 3 else f"{{:>{w}}}" for i, w in enumerate(widths))
    print("\n" + fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in formatted:
        print(fmt.format(*r))


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Poly Haven assets and build tree cards, LOD meshes, or sky panoramas.")
    parser.add_argument("scene_folder", type=Path, help="Path to scene folder containing scene.json")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if meshes/<name>_0.png, meshes/<name>_0_near.glb, or meshes/<name>.jpg already exists",
    )
    args = parser.parse_args()

    scene_dir = args.scene_folder.resolve()
    scene_json_path = scene_dir / "scene.json"
    if not scene_json_path.is_file():
        print(f"Error: {scene_json_path} not found", file=sys.stderr)
        return 1

    scene = json.loads(scene_json_path.read_text(encoding="utf-8"))
    entries = scene.get("library") or []
    if not entries:
        print("No 'library' entries in scene.json; nothing to do.")
        return 0

    blender_py = os.environ.get("BLENDER_PY", DEFAULT_BLENDER_PY)
    script_dir = Path(__file__).resolve().parent
    card_render_script = script_dir / "card_render.py"
    tree_slabs_script = script_dir / "tree_slabs.py"
    library_dir = scene_dir / "library"
    meshes_dir = scene_dir / "meshes"

    rows: list[tuple[str, str, str, float, int, float]] = []
    polyhaven_assets: list[str] = []

    for entry in entries:
        source = entry.get("source")
        if source != "polyhaven":
            print(f"Skipping library entry '{entry.get('name')}' with unsupported source '{source}'", flush=True)
            continue

        name = entry["name"]
        asset = entry["asset"]
        as_kind = entry.get("as") or ""
        polyhaven_assets.append(asset)

        t0 = time.monotonic()
        first_card = meshes_dir / f"{name}_0.png"
        first_mesh = meshes_dir / f"{name}_0_near.glb"
        sky_out = meshes_dir / f"{name}.jpg"
        if as_kind == "card" and first_card.exists() and not args.force:
            files_made = count_cards(meshes_dir, name)
            print(f"Skipping '{name}' ({asset}): {first_card} already exists ({files_made} files)", flush=True)
            rows.append((name, as_kind, asset, 0.0, files_made, time.monotonic() - t0))
            continue
        if as_kind == "mesh" and first_mesh.exists() and not args.force:
            files_made = count_meshes(meshes_dir, name)
            print(f"Skipping '{name}' ({asset}): {first_mesh} already exists ({files_made} files)", flush=True)
            rows.append((name, as_kind, asset, 0.0, files_made, time.monotonic() - t0))
            continue
        if as_kind == "sky" and sky_out.exists() and not args.force:
            print(f"Skipping '{name}' ({asset}): {sky_out} already exists", flush=True)
            rows.append((name, as_kind, asset, 0.0, 1, time.monotonic() - t0))
            continue

        if as_kind == "sky":
            sky_src, total_bytes = download_polyhaven_sky(asset, library_dir)
            build_sky_jpg(sky_src, meshes_dir, name)
            files_made = 1
        else:
            asset_dir = library_dir / asset
            gltf_path, total_bytes = download_polyhaven_gltf(asset, asset_dir)

            if as_kind == "card":
                render_cards(blender_py, card_render_script, gltf_path, meshes_dir, name)
                files_made = count_cards(meshes_dir, name)
            elif as_kind == "mesh":
                build_tree_slabs(blender_py, tree_slabs_script, gltf_path, meshes_dir, name)
                files_made = count_meshes(meshes_dir, name)
            else:
                files_made = 0

        elapsed = time.monotonic() - t0
        rows.append((name, as_kind, asset, total_bytes / (1024 * 1024), files_made, elapsed))

    if polyhaven_assets:
        write_credits(library_dir, polyhaven_assets)

    print_table(rows)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
