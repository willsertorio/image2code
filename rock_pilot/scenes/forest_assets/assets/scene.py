import bpy
import argparse
import glob
import json
import math
import os
import sys
import tempfile
import time
import numpy as np
from mathutils import Vector
from PIL import Image


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TERRAIN_SIZE = 1800.0
TERRAIN_CENTER_X = 0.0
TERRAIN_CENTER_Y = 60.0
TERRAIN_QUADS = 360  # 360x360 quads (<= 400x400 limit)

PHOTO_CAM_POS = (0.0, 0.0, 35.0)
PHOTO_CAM_PITCH_DEG = -8.0
PHOTO_CAM_LENS_MM = 35.0
PHOTO_CAM_SENSOR_W = 36.0
PHOTO_RES = (1200, 800)
ORBIT_RES = (960, 640)
DRONE_RES = (960, 640)

FOG_HEX = "#e6e8dc"
SKY_HEX = "#f6f1ea"
GROUND_HEX = "#2a2f22"
MIST_START = 75.0
MIST_DEPTH = 900.0
FOG_K = 0.0020  # exponential extinction /m beyond MIST_START

MEADOW_CENTER = (-40.0, -190.0)
MEADOW_RADIUS = 35.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Build and render foggy conifer valley scene.")
    parser.add_argument("--assets", required=True, help="Folder containing asset GLBs")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument(
        "--views",
        default="photo,orbit0,orbit1,orbit2,orbit3,drone",
        help="Comma-separated list of views to render",
    )
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per pixel")
    return parser.parse_args(argv)


def hex_to_srgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_linear_val(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear(h):
    return tuple(srgb_to_linear_val(c) for c in hex_to_srgb(h))


def srgb_to_linear_np(arr):
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)


def linear_to_srgb_np(arr):
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(arr <= 0.0031308, arr * 12.92, 1.055 * (arr ** (1.0 / 2.4)) - 0.055)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Analytic Terrain Height Function h(x, y)
# ---------------------------------------------------------------------------
def stream_y(x):
    """Meandering stream centerline curving +/-25 m along X."""
    return 138.0 + 20.0 * np.sin(x / 115.0 - 0.65) + 7.0 * np.cos(x / 58.0 + 1.05)


def _undulation_raw(x, y):
    """Deterministic multi-frequency noise: 250 m (+/-12 m) + 60 m (+/-3.5 m)."""
    k1 = 2.0 * np.pi / 250.0
    n250 = (
        0.42 * np.sin(k1 * (0.85 * x + 0.52 * y) + 0.4)
        + 0.33 * np.sin(k1 * (-0.48 * x + 0.88 * y) + 1.7)
        + 0.25 * np.cos(k1 * (0.31 * x - 0.95 * y) + 2.9)
    ) * 12.0

    k2 = 2.0 * np.pi / 60.0
    n60 = (
        0.40 * np.sin(k2 * (0.91 * x - 0.41 * y) + 1.1)
        + 0.35 * np.cos(k2 * (0.38 * x + 0.92 * y) + 0.5)
        + 0.25 * np.sin(k2 * (-0.76 * x - 0.65 * y) + 2.3)
    ) * 3.5
    return n250 + n60


def terrain_height(x, y):
    """Analytic height h(x, y) in metres with h(0, 0) = 0."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    scalar = x_arr.ndim == 0 and y_arr.ndim == 0

    ys = stream_y(x_arr)

    # 1. Behind camera (y < 0): gentle hill rising to +38 m at y = -300, easing beyond
    y_neg = np.minimum(y_arr, 0.0)
    h_back = 38.0 * (1.0 - np.exp(-((y_neg / 200.0) ** 2)))

    # 2. Foreground slope (y = 0..84): drops to z = -7 m at y = 78 so 9-16 m fir/oak
    #    crowns fill the bottom 25% of the -8 deg pitched photo frame and the hero yellow
    #    oak at (8, 78) sits ~15% from the bottom; then drops into valley floor z = -34 at y = ys.
    h_bench = -8.0 * smoothstep(8.0, 84.0, y_arr)
    h_drop = -26.0 * smoothstep(84.0, ys, y_arr)

    # 3. Opposite slope rising from y = ys (z = -34) to broad ridge at y ~= 420 (z ~= -2),
    #    then rolling gently down beyond.
    dy = np.maximum(y_arr - ys, 0.0)
    dy_eff = np.sqrt(dy * dy + 16.0 * 16.0) - 16.0
    ridge_dy = 282.0  # 138 + 282 = 420
    u = dy_eff / ridge_dy
    rise_total = 34.0  # -34 + 34 = 0 at Y = 420, X = 0
    rise = np.where(
        u <= 0.85,
        rise_total * (u / 0.92),
        rise_total * (0.924 + 0.076 * np.sin(np.clip((u - 0.85) / 0.15, 0.0, 1.0) * (np.pi * 0.5))),
    )
    over = np.maximum(dy_eff - ridge_dy, 0.0)
    roll_down = -16.0 * (1.0 - np.exp(-((over / 220.0) ** 2)))
    h_opp = np.where(dy_eff <= ridge_dy, rise, rise_total + roll_down)

    h_base = np.where(y_arr < 0.0, h_back, h_bench + h_drop + h_opp)

    # 4. Cross gradient on opposite slope: climbs from lower-left to upper-right
    w_opp = smoothstep(ys - 20.0, ys + 55.0, y_arr)
    h_cross = 0.20 * 195.0 * np.tanh(x_arr / 195.0) * w_opp

    # 5. Valley ends / side spurs rising smoothly to +60 m so no edge is ever in view
    h_spurs = 60.0 * smoothstep(420.0, 780.0, np.abs(x_arr))

    # 6. Dense gully running down opposite slope at X = -210: cut 10 m deep
    h_gully = -10.0 * np.exp(-(((x_arr + 210.0) / 22.0) ** 2)) * w_opp

    # 7. Undulation damped near camera (0, 0) and near hero oak (8, 78)
    r_cam = np.sqrt(x_arr * x_arr + y_arr * y_arr)
    r_hero = np.sqrt((x_arr - 8.0) ** 2 + (y_arr - 78.0) ** 2)
    w_noise = smoothstep(10.0, 55.0, r_cam) * (0.15 + 0.85 * smoothstep(12.0, 45.0, r_hero))
    h_noise = _undulation_raw(x_arr, y_arr) * w_noise

    # Gentle flattening inside meadow clearing at (-40, -190)
    r_meadow = np.sqrt((x_arr - MEADOW_CENTER[0]) ** 2 + (y_arr - MEADOW_CENTER[1]) ** 2)
    w_meadow = 1.0 - smoothstep(MEADOW_RADIUS * 0.6, MEADOW_RADIUS * 1.4, r_meadow)
    h_noise = h_noise * (1.0 - 0.70 * w_meadow)

    h = h_base + h_cross + h_spurs + h_gully + h_noise
    if scalar:
        return float(h)
    return h


# ---------------------------------------------------------------------------
# Terrain Mesh & Material
# ---------------------------------------------------------------------------
def build_terrain_mesh(out_dir):
    n = TERRAIN_QUADS + 1
    xs = np.linspace(
        TERRAIN_CENTER_X - TERRAIN_SIZE * 0.5,
        TERRAIN_CENTER_X + TERRAIN_SIZE * 0.5,
        n,
        dtype=np.float64,
    )
    ys = np.linspace(
        TERRAIN_CENTER_Y - TERRAIN_SIZE * 0.5,
        TERRAIN_CENTER_Y + TERRAIN_SIZE * 0.5,
        n,
        dtype=np.float64,
    )
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = terrain_height(xx, yy)

    np.save(os.path.join(out_dir, "terrain_heights.npy"), zz.astype(np.float32))

    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1).tolist()
    faces = []
    for j in range(TERRAIN_QUADS):
        row0 = j * n
        row1 = (j + 1) * n
        for i in range(TERRAIN_QUADS):
            faces.append((row0 + i, row0 + i + 1, row1 + i + 1, row1 + i))

    mesh = bpy.data.meshes.new("TerrainMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new("Terrain", mesh)
    bpy.context.scene.collection.objects.link(obj)

    # Matte ground material: dark duff #2a2f22, patches #34402c, meadow #4a5a3a
    mat = bpy.data.materials.new("GroundMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.96
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.05

    geom = nt.nodes.new("ShaderNodeNewGeometry")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.025
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.6

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*hex_to_linear("#2a2f22"), 1.0)
    ramp.color_ramp.elements[1].position = 0.68
    ramp.color_ramp.elements[1].color = (*hex_to_linear("#34402c"), 1.0)

    # Meadow clearing mask around (-40, -190), radius 35 m
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    dx_node = nt.nodes.new("ShaderNodeMath")
    dx_node.operation = "SUBTRACT"
    dx_node.inputs[1].default_value = MEADOW_CENTER[0]
    dy_node = nt.nodes.new("ShaderNodeMath")
    dy_node.operation = "SUBTRACT"
    dy_node.inputs[1].default_value = MEADOW_CENTER[1]

    dx2 = nt.nodes.new("ShaderNodeMath")
    dx2.operation = "MULTIPLY"
    dy2 = nt.nodes.new("ShaderNodeMath")
    dy2.operation = "MULTIPLY"
    sum_sq = nt.nodes.new("ShaderNodeMath")
    sum_sq.operation = "ADD"
    dist = nt.nodes.new("ShaderNodeMath")
    dist.operation = "SQRT"

    meadow_map = nt.nodes.new("ShaderNodeMapRange")
    meadow_map.clamp = True
    meadow_map.inputs["From Min"].default_value = MEADOW_RADIUS * 0.72
    meadow_map.inputs["From Max"].default_value = MEADOW_RADIUS * 1.10
    meadow_map.inputs["To Min"].default_value = 1.0
    meadow_map.inputs["To Max"].default_value = 0.0

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["B"].default_value = (*hex_to_linear("#4b593c"), 1.0)

    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], dx_node.inputs[0])
    nt.links.new(sep.outputs["Y"], dy_node.inputs[0])
    nt.links.new(dx_node.outputs["Value"], dx2.inputs[0])
    nt.links.new(dx_node.outputs["Value"], dx2.inputs[1])
    nt.links.new(dy_node.outputs["Value"], dy2.inputs[0])
    nt.links.new(dy_node.outputs["Value"], dy2.inputs[1])
    nt.links.new(dx2.outputs["Value"], sum_sq.inputs[0])
    nt.links.new(dy2.outputs["Value"], sum_sq.inputs[1])
    nt.links.new(sum_sq.outputs["Value"], dist.inputs[0])
    nt.links.new(dist.outputs["Value"], meadow_map.inputs["Value"])

    nt.links.new(meadow_map.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# Asset Loading, Alpha-Clip & Rich Foliage Colour Tuning
# ---------------------------------------------------------------------------
def tune_foliage_materials(mesh, asset_name, variant_idx):
    """Ensure foliage clips alpha at > 0.5, has no specular fireflies, and rich green hues."""
    for slot_idx, mat in enumerate(mesh.materials):
        if mat is None or not mat.use_nodes:
            continue

        if mat.users > 1:
            mat = mat.copy()
            mesh.materials[slot_idx] = mat

        nt = mat.node_tree
        bsdf = None
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            continue

        # Suppress specular fireflies on both wood and foliage
        bsdf.inputs["Roughness"].default_value = 0.88
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.08
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.08

        alpha_in = bsdf.inputs.get("Alpha")
        is_foliage = (alpha_in is not None and alpha_in.is_linked) or ("foliage" in mat.name.lower())
        if not is_foliage:
            continue

        # 1. Strict alpha > 0.5 clip
        if alpha_in is not None and alpha_in.is_linked:
            link = alpha_in.links[0]
            if not (link.from_node.type == "MATH" and link.from_node.operation == "GREATER_THAN"):
                from_sock = link.from_socket
                nt.links.remove(link)
                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = "GREATER_THAN"
                gt.inputs[1].default_value = 0.5
                nt.links.new(from_sock, gt.inputs[0])
                nt.links.new(gt.outputs["Value"], alpha_in)

        mat.use_backface_culling = False
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "CLIP"
            except Exception:
                pass

        # 2. Rich deep conifer blue-green (#163524..#224733) so near crowns are darker than
        #    #2c4a3a and clearly green-dominant (G > R + 15).
        base_in = bsdf.inputs.get("Base Color")
        if base_in is None:
            continue

        if asset_name == "tall_pine":
            target_hex = ("#163524", "#1b3e2b", "#143020")[variant_idx % 3]
            sat_boost, val_scale, mix_fac = 1.45, 0.72, 0.72
        elif asset_name == "young_fir":
            target_hex = ("#1d412e", "#224733", "#183928")[variant_idx % 3]
            sat_boost, val_scale, mix_fac = 1.40, 0.78, 0.70
        elif asset_name == "understory_oak" and variant_idx == 2:
            target_hex = "#cbbd2a"
            sat_boost, val_scale, mix_fac = 1.45, 1.25, 0.65
        else:
            target_hex = ("#1e4028", "#244a2f")[variant_idx % 2]
            sat_boost, val_scale, mix_fac = 1.35, 0.80, 0.65

        if base_in.is_linked:
            orig_sock = base_in.links[0].from_socket
            nt.links.remove(base_in.links[0])

            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Hue"].default_value = 0.5
            hsv.inputs["Saturation"].default_value = sat_boost
            hsv.inputs["Value"].default_value = val_scale

            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs["Factor"].default_value = mix_fac
            mix.inputs["B"].default_value = (*hex_to_linear(target_hex), 1.0)

            nt.links.new(orig_sock, hsv.inputs["Color"])
            nt.links.new(hsv.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], base_in)
        else:
            base_in.default_value = (*hex_to_linear(target_hex), 1.0)


def load_assets(assets_dir):
    """Import GLBs, keep originals hidden, return dict asset -> list of (mesh, tri_count)."""
    templates_col = bpy.data.collections.new("Templates")
    bpy.context.scene.collection.children.link(templates_col)

    assets = {}
    for asset_name in ("tall_pine", "young_fir", "understory_oak"):
        glb_path = os.path.join(assets_dir, f"{asset_name}.glb")
        if not os.path.isfile(glb_path):
            raise FileNotFoundError(f"Missing asset GLB: {glb_path}")

        before = set(bpy.data.objects.keys())
        bpy.ops.import_scene.gltf(filepath=glb_path)
        after = set(bpy.data.objects.keys())
        new_objs = [bpy.data.objects[name] for name in sorted(after - before)]

        for obj in new_objs:
            obj.hide_render = True
            obj.hide_viewport = True
            for col in list(obj.users_collection):
                col.objects.unlink(obj)
            templates_col.objects.link(obj)

        variants = []
        mesh_objs = [o for o in new_objs if o.type == "MESH"]
        for v in range(3):
            target = f"{asset_name}_{v}"
            found = None
            for o in mesh_objs:
                if o.name == target or o.name.startswith(target + "."):
                    found = o
                    break
            if found is None and v < len(mesh_objs):
                found = mesh_objs[v]
            if found is None:
                raise RuntimeError(f"Could not find variant {target} in {glb_path}")

            mesh = found.data
            tune_foliage_materials(mesh, asset_name, v)
            tris = sum(max(len(p.vertices) - 2, 0) for p in mesh.polygons)
            variants.append((mesh, tris))

        assets[asset_name] = variants

    return assets


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
def create_camera(name, pos, look_at=None, euler=None, lens=35.0, fov_deg=None):
    cam_data = bpy.data.cameras.new(name)
    cam_data.sensor_width = PHOTO_CAM_SENSOR_W
    cam_data.clip_start = 0.2
    cam_data.clip_end = 3000.0
    if fov_deg is not None:
        cam_data.lens_unit = "FOV"
        cam_data.angle = math.radians(fov_deg)
    else:
        cam_data.lens_unit = "MILLIMETERS"
        cam_data.lens = lens

    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = pos

    if look_at is not None:
        direction = Vector(look_at) - Vector(pos)
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    elif euler is not None:
        cam_obj.rotation_euler = euler

    return cam_obj


def build_cameras():
    cams = {}

    # Photo camera: (0, 0, 35), pitch -8 deg, roll 0, looking along +Y
    photo_euler = (math.radians(90.0 + PHOTO_CAM_PITCH_DEG), 0.0, 0.0)
    cams["photo"] = (
        create_camera("Cam_photo", PHOTO_CAM_POS, euler=photo_euler, lens=PHOTO_CAM_LENS_MM),
        PHOTO_RES,
    )

    # Focus point: 70 m ahead of photo camera on the ground
    fx, fy = 0.0, 70.0
    fz = terrain_height(fx, fy)
    focus = (fx, fy, fz)

    # Orbit 0..3: 160 m from focus, 60 m above focus (ensuring clearance above local canopy)
    orbit_specs = [
        ("orbit0", (fx, fy - 160.0)),
        ("orbit1", (fx + 160.0, fy)),
        ("orbit2", (fx, fy + 160.0)),
        ("orbit3", (fx - 160.0, fy)),
    ]
    for name, (cx, cy) in orbit_specs:
        local_g = terrain_height(cx, cy)
        cz = max(fz + 60.0, local_g + 44.0)
        cams[name] = (
            create_camera(f"Cam_{name}", (cx, cy, cz), look_at=focus, lens=35.0),
            ORBIT_RES,
        )

    # Drone: 220 m above focus looking straight down with 50 deg FOV
    drone_pos = (fx, fy, fz + 220.0)
    cams["drone"] = (
        create_camera("Cam_drone", drone_pos, euler=(0.0, 0.0, 0.0), fov_deg=50.0),
        DRONE_RES,
    )

    return cams


# ---------------------------------------------------------------------------
# Deterministic Planting (Poisson-disc + 25 m Clumping Noise)
# ---------------------------------------------------------------------------
class SpatialHash:
    def __init__(self, cell_size=5.0):
        self.cell_size = cell_size
        self.cells = {}

    def _key(self, x, y):
        return (int(math.floor(x / self.cell_size)), int(math.floor(y / self.cell_size)))

    def can_place(self, x, y, min_dist):
        r = int(math.ceil(min_dist / self.cell_size))
        cx, cy = self._key(x, y)
        md2 = min_dist * min_dist
        for ix in range(cx - r, cx + r + 1):
            for iy in range(cy - r, cy + r + 1):
                pts = self.cells.get((ix, iy))
                if pts:
                    for px, py in pts:
                        dx = x - px
                        dy = y - py
                        if dx * dx + dy * dy < md2:
                            return False
        return True

    def add(self, x, y):
        k = self._key(x, y)
        self.cells.setdefault(k, []).append((x, y))


def clump_noise_25m(x, y):
    """Deterministic clumping field in [0, 1] at 25 m wavelength."""
    k = 2.0 * math.pi / 25.0
    v = (
        0.45 * math.sin(k * (0.87 * x + 0.49 * y) + 0.7)
        + 0.35 * math.cos(k * (-0.52 * x + 0.85 * y) + 2.1)
        + 0.20 * math.sin(k * (0.28 * x - 0.96 * y) + 3.4)
    )
    return 0.5 + 0.5 * v


def in_any_camera_gap(x, y, orbit_cam_xy):
    # Photo camera gap: 8 m everywhere, 40 m in +/-35 deg cone toward +Y
    r2 = x * x + y * y
    if r2 < 64.0:
        return True
    if r2 < 1600.0 and y > 0.0:
        angle = abs(math.atan2(x, y))
        if angle <= math.radians(35.0):
            return True

    # >= 12 m clearance around every orbit camera
    for cx, cy in orbit_cam_xy:
        dx = x - cx
        dy = y - cy
        if dx * dx + dy * dy < 144.0:
            return True

    return False


def in_meadow(x, y, radius=MEADOW_RADIUS):
    dx = x - MEADOW_CENTER[0]
    dy = y - MEADOW_CENTER[1]
    return (dx * dx + dy * dy) < (radius * radius)


def in_stream_corridor(x, y, half_width=7.5):
    return abs(y - float(stream_y(x))) < half_width


def in_gully(x, y):
    return (y >= 115.0) and (y <= 400.0) and (abs(x + 210.0) <= 20.0)


def generate_placements(rng, orbit_cam_xy):
    """Generate deterministic placements and per-zone counts."""
    grid = SpatialHash(cell_size=5.0)
    placements = []
    zone_counts = {}

    def add_plant(zone, asset, variant, x, y, scale, min_dist=0.0):
        if min_dist > 0.0 and not grid.can_place(x, y, min_dist):
            return False
        # Snap origin to terrain sampled at trunk base, sunk 0.30 m to prevent floating
        z = terrain_height(x, y) - 0.30
        yaw = float(rng.uniform(0.0, 360.0))
        tilt_mag = math.radians(float(rng.uniform(0.0, 3.0)))
        tilt_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt_x = tilt_mag * math.cos(tilt_ang)
        tilt_y = tilt_mag * math.sin(tilt_ang)
        placements.append((asset, int(variant), float(x), float(y), float(z), yaw, float(scale), tilt_x, tilt_y))
        grid.add(x, y)
        zone_counts[zone] = zone_counts.get(zone, 0) + 1
        return True

    def pick_asset(weights):
        r = rng.random()
        acc = 0.0
        for name, w in weights:
            acc += w
            if r <= acc:
                return name
        return weights[-1][0]

    # 1. Hero yellow-green oak (understory_oak v2) at (8, 78)
    add_plant("hero_oak", "understory_oak", 2, 8.0, 78.0, 1.30, min_dist=0.0)

    # 2. Emergent pine ridge line: ~75 tall_pine scaled 1.15-1.30 on 25 m wide band
    #    from (-180, 190) to (+260, 400)
    p0 = np.array([-180.0, 190.0])
    p1 = np.array([260.0, 400.0])
    d_vec = p1 - p0
    length = float(np.linalg.norm(d_vec))
    perp = np.array([-d_vec[1], d_vec[0]]) / length
    emergent_count = 0
    for _ in range(1000):
        if emergent_count >= 75:
            break
        t = rng.uniform(0.0, 1.0)
        offset = rng.uniform(-12.5, 12.5)
        pt = p0 + t * d_vec + offset * perp
        x, y = float(pt[0]), float(pt[1])
        if in_any_camera_gap(x, y, orbit_cam_xy):
            continue
        v = int(rng.integers(0, 3))
        sc = float(rng.uniform(1.15, 1.30))
        if add_plant("emergents", "tall_pine", v, x, y, sc, min_dist=4.2):
            emergent_count += 1

    # 3. Orbit feature: Dense gully at X = -210 (400/ha, young_fir dominant)
    gully_target = 280
    gully_placed = 0
    for _ in range(6000):
        if gully_placed >= gully_target:
            break
        x = float(rng.uniform(-230.0, -190.0))
        y = float(rng.uniform(120.0, 395.0))
        if in_any_camera_gap(x, y, orbit_cam_xy):
            continue
        asset = pick_asset([("young_fir", 0.72), ("tall_pine", 0.18), ("understory_oak", 0.10)])
        v = int(rng.integers(0, 3))
        sc = float(rng.uniform(0.75, 1.25))
        if add_plant("gully", asset, v, x, y, sc, min_dist=2.4):
            gully_placed += 1

    # 4. Orbit feature: Sparse stream corridor oaks (15 m wide along stream_y)
    stream_placed = 0
    for _ in range(1000):
        if stream_placed >= 60:
            break
        x = float(rng.uniform(-420.0, 420.0))
        y = float(stream_y(x)) + float(rng.uniform(-6.5, 6.5))
        if in_any_camera_gap(x, y, orbit_cam_xy):
            continue
        v = int(rng.integers(0, 2))
        sc = float(rng.uniform(0.80, 1.20))
        if add_plant("stream_oaks", "understory_oak", v, x, y, sc, min_dist=6.5):
            stream_placed += 1

    # 5. Orbit feature: Ring of oaks around meadow clearing (-40, -190), radius 35 m
    for i in range(24):
        ang = (2.0 * math.pi * i / 24.0) + float(rng.uniform(-0.12, 0.12))
        rad = MEADOW_RADIUS + float(rng.uniform(1.5, 5.5))
        x = MEADOW_CENTER[0] + rad * math.cos(ang)
        y = MEADOW_CENTER[1] + rad * math.sin(ang)
        if in_any_camera_gap(x, y, orbit_cam_xy):
            continue
        v = int(rng.integers(0, 3))
        sc = float(rng.uniform(0.85, 1.25))
        add_plant("meadow_edge", "understory_oak", v, x, y, sc, min_dist=3.5)

    # 6. Main zones with Poisson-disc spacing + 40% clumping noise at 25 m scale
    def fill_zone(
        zone_name,
        target_count,
        x_min,
        x_max,
        y_min,
        y_max,
        weights,
        base_min_dist,
        oak_v01_only=False,
        exclude_fn=None,
        scale_range=(0.75, 1.25),
        clump_strength=0.40,
    ):
        placed = 0
        max_attempts = target_count * 35
        for _ in range(max_attempts):
            if placed >= target_count:
                break
            x = float(rng.uniform(x_min, x_max))
            y = float(rng.uniform(y_min, y_max))
            if in_any_camera_gap(x, y, orbit_cam_xy) or in_meadow(x, y):
                continue
            if exclude_fn is not None and exclude_fn(x, y):
                continue
            if in_stream_corridor(x, y) and rng.random() < 0.80:
                continue

            c = clump_noise_25m(x, y)
            if clump_strength > 0.0 and rng.random() > ((1.0 - clump_strength) + clump_strength * c):
                continue
            local_min_dist = base_min_dist * (1.15 - 0.30 * c)

            asset = pick_asset(weights)
            if asset == "understory_oak" and oak_v01_only:
                v = int(rng.integers(0, 2))
            else:
                v = int(rng.integers(0, 3))
            sc = float(rng.uniform(scale_range[0], scale_range[1]))
            if add_plant(zone_name, asset, v, x, y, sc, min_dist=local_min_dist):
                placed += 1

    # Near foreground crown carpet (Y 55-110, X +/-120): dense 9-16 m firs and oaks (~320/ha)
    # No tall pines right in front of the lens so we look down onto crown tops, not bare trunks.
    fill_zone(
        "near_canopy",
        420,
        -120.0,
        120.0,
        55.0,
        110.0,
        [("young_fir", 0.52), ("understory_oak", 0.48)],
        base_min_dist=2.8,
        oak_v01_only=True,
        scale_range=(0.80, 1.25),
        clump_strength=0.20,
    )

    # Near rear (Y 110-150, X +/-140): ~260/ha mixed pines, firs, oaks
    fill_zone(
        "near_rear",
        300,
        -140.0,
        140.0,
        110.0,
        150.0,
        [("tall_pine", 0.45), ("young_fir", 0.35), ("understory_oak", 0.20)],
        base_min_dist=3.0,
        oak_v01_only=True,
        scale_range=(0.75, 1.25),
    )

    # Middle: Y 150-300, X +/-260 (~7.8 ha, 180+/ha -> ~1500)
    fill_zone(
        "middle",
        1500,
        -260.0,
        260.0,
        150.0,
        300.0,
        [("tall_pine", 0.55), ("young_fir", 0.35), ("understory_oak", 0.10)],
        base_min_dist=3.0,
        exclude_fn=in_gully,
    )

    # Far: Y 300-480, X +/-380 (~13.7 ha, 100+/ha -> ~1400)
    fill_zone(
        "far",
        1400,
        -380.0,
        380.0,
        300.0,
        480.0,
        [("tall_pine", 0.70), ("young_fir", 0.30)],
        base_min_dist=3.8,
        exclude_fn=in_gully,
    )

    # Orbit foreground & camera slope (Y -120 to +55, X +/-220): fills the area visible in
    # orbit0/1/3 and drone so there is no bare ground between isolated trees (~110/ha -> ~850)
    fill_zone(
        "camera_slope",
        850,
        -220.0,
        220.0,
        -120.0,
        55.0,
        [("tall_pine", 0.45), ("young_fir", 0.35), ("understory_oak", 0.20)],
        base_min_dist=3.5,
    )

    # Beyond ridge: Y 480-760, X +/-640, ~600
    fill_zone(
        "beyond_ridge",
        600,
        -640.0,
        640.0,
        480.0,
        760.0,
        [("tall_pine", 0.70), ("young_fir", 0.30)],
        base_min_dist=7.0,
    )

    # Sides: X +/-220 to +/-760, Y -120 to 480, ~1050
    def in_core_zones(x, y):
        if -120.0 <= y <= 55.0 and abs(x) <= 220.0:
            return True
        if 55.0 <= y <= 150.0 and abs(x) <= 140.0:
            return True
        if 150.0 <= y <= 300.0 and abs(x) <= 260.0:
            return True
        if 300.0 <= y <= 480.0 and abs(x) <= 380.0:
            return True
        return in_gully(x, y)

    fill_zone(
        "sides",
        1050,
        -760.0,
        760.0,
        -120.0,
        480.0,
        [("tall_pine", 0.50), ("young_fir", 0.35), ("understory_oak", 0.15)],
        base_min_dist=5.5,
        exclude_fn=in_core_zones,
    )

    # Meadow surround (Y -280 to -120, X -160 to +100): denser surround so clearing pops
    fill_zone(
        "meadow_surround",
        420,
        -160.0,
        100.0,
        -280.0,
        -120.0,
        [("tall_pine", 0.45), ("young_fir", 0.35), ("understory_oak", 0.20)],
        base_min_dist=3.8,
    )

    # Behind: Y -760 to -120, X +/-760, ~950
    def in_meadow_surround(x, y):
        return (-280.0 <= y <= -120.0) and (-160.0 <= x <= 100.0)

    fill_zone(
        "behind",
        950,
        -760.0,
        760.0,
        -760.0,
        -120.0,
        [("tall_pine", 0.45), ("young_fir", 0.30), ("understory_oak", 0.25)],
        base_min_dist=6.5,
        exclude_fn=in_meadow_surround,
    )

    return placements, zone_counts


def instantiate_plants(placements, assets):
    """Create linked-duplicate objects for all placements."""
    plants_col = bpy.data.collections.new("Plants")
    bpy.context.scene.collection.children.link(plants_col)

    counts = {"tall_pine": 0, "young_fir": 0, "understory_oak": 0}
    total_tris = 0

    for idx, (asset, variant, x, y, z, yaw_deg, scale, tilt_x, tilt_y) in enumerate(placements):
        mesh_data, tris = assets[asset][variant]
        obj = bpy.data.objects.new(f"{asset}_{variant}_{idx:05d}", mesh_data)
        obj.location = (x, y, z)
        obj.rotation_euler = (tilt_x, tilt_y, math.radians(yaw_deg))
        obj.scale = (scale, scale, scale)
        plants_col.objects.link(obj)
        counts[asset] += 1
        total_tris += tris

    return counts, total_tris


# ---------------------------------------------------------------------------
# World, Lighting, Render Settings & Compositor
# ---------------------------------------------------------------------------
def setup_world_and_lighting(scene):
    world = bpy.data.worlds.new("ForestWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")

    sky_lin = (*hex_to_linear(SKY_HEX), 1.0)

    # Warm cream sky #f6f1ea at strength 1.2 for soft overcast ambient
    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_light.inputs["Color"].default_value = sky_lin
    bg_light.inputs["Strength"].default_value = 1.2

    # Camera background at strength 1.0 so sky reads #f6f1ea unclipped
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = sky_lin
    bg_cam.inputs["Strength"].default_value = 1.0

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])

    # Mist pass settings (linear distance MIST_START .. MIST_START + MIST_DEPTH)
    world.mist_settings.use_mist = True
    world.mist_settings.start = MIST_START
    world.mist_settings.depth = MIST_DEPTH
    world.mist_settings.falloff = "LINEAR"

    # Weak, large-angle overcast sun from behind-left, elevation 40 deg
    sun_data = bpy.data.lights.new("OvercastSun", type="SUN")
    sun_data.energy = 0.6
    sun_data.angle = math.radians(20.0)
    sun_data.color = (1.0, 0.97, 0.93)
    sun_obj = bpy.data.objects.new("OvercastSun", sun_data)
    bpy.context.scene.collection.objects.link(sun_obj)

    elev = math.radians(40.0)
    azim_dir = math.radians(45.0)
    ray_dir = Vector((math.cos(elev) * math.cos(azim_dir), math.cos(elev) * math.sin(azim_dir), -math.sin(elev)))
    sun_obj.rotation_euler = ray_dir.to_track_quat("-Z", "Y").to_euler()


def setup_render_settings(scene, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False

    # Eliminate white speckle fireflies: clamp indirect to 1.0 + OIDN denoiser
    scene.cycles.sample_clamp_indirect = 1.0
    scene.cycles.sample_clamp_direct = 4.0
    try:
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "denoiser"):
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_input_passes"):
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        scene.cycles.use_denoising = False

    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 1
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    # Standard view transform for exact linear pass inversion; Filmic rolloff applied in grade
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"

    scene.view_layers[0].use_pass_mist = True


def setup_compositor(scene, pass_dir):
    """Configure compositor to mix Mist fog AND export raw Image/Mist passes for height-fog + grade."""
    scene.render.use_compositing = True

    if hasattr(scene, "compositing_node_group"):
        nt = bpy.data.node_groups.new("FogCompositor", "CompositorNodeTree")
        scene.compositing_node_group = nt
        nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        out_node = nt.nodes.new("NodeGroupOutput")
        out_sock = out_node.inputs[0]
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("CompositorNodeComposite")
        out_sock = out_node.inputs["Image"]

    rl = nt.nodes.new("CompositorNodeRLayers")

    # Fallback exponential mist mix in compositor: fog_fac = 1 - exp(-FOG_K * MIST_DEPTH * mist)
    try:
        mul = nt.nodes.new("ShaderNodeMath")
    except Exception:
        mul = nt.nodes.new("CompositorNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = -FOG_K * MIST_DEPTH

    try:
        exp_node = nt.nodes.new("ShaderNodeMath")
    except Exception:
        exp_node = nt.nodes.new("CompositorNodeMath")
    exp_node.operation = "EXPONENT"

    try:
        sub = nt.nodes.new("ShaderNodeMath")
    except Exception:
        sub = nt.nodes.new("CompositorNodeMath")
    sub.operation = "SUBTRACT"
    sub.use_clamp = True
    sub.inputs[0].default_value = 1.0

    try:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.clamp_factor = True
        mix_fac = mix.inputs["Factor"]
        mix_a = mix.inputs["A"]
        mix_b = mix.inputs["B"]
        mix_out = mix.outputs["Result"]
        mix_b.default_value = (*hex_to_linear(FOG_HEX), 1.0)
    except Exception:
        mix = nt.nodes.new("CompositorNodeMixRGB")
        mix.blend_type = "MIX"
        mix.use_clamp = True
        mix_fac = mix.inputs["Fac"]
        mix_a = mix.inputs[1]
        mix_b = mix.inputs[2]
        mix_out = mix.outputs["Image"]
        mix_b.default_value = (*hex_to_linear(FOG_HEX), 1.0)

    nt.links.new(rl.outputs["Mist"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], exp_node.inputs[0])
    nt.links.new(exp_node.outputs["Value"], sub.inputs[1])
    nt.links.new(sub.outputs["Value"], mix_fac)
    nt.links.new(rl.outputs["Image"], mix_a)
    nt.links.new(mix_out, out_sock)

    file_out_ok = False
    mist_is_raw = False
    try:
        fout_img = nt.nodes.new("CompositorNodeOutputFile")
        fout_img.format.file_format = "PNG"
        fout_img.format.color_depth = "16"
        fout_img.format.color_mode = "RGB"

        fout_mist = nt.nodes.new("CompositorNodeOutputFile")
        fout_mist.format.file_format = "PNG"
        fout_mist.format.color_depth = "16"
        fout_mist.format.color_mode = "BW"
        if hasattr(fout_mist.format, "color_management"):
            try:
                fout_mist.format.color_management = "OVERRIDE"
                fout_mist.format.view_settings.view_transform = "Raw"
                mist_is_raw = True
            except Exception:
                mist_is_raw = False

        for fout, name, sock_type, src in (
            (fout_img, "raw_image", "RGBA", rl.outputs["Image"]),
            (fout_mist, "raw_mist", "FLOAT", rl.outputs["Mist"]),
        ):
            if hasattr(fout, "directory"):
                fout.directory = pass_dir
            else:
                fout.base_path = pass_dir

            if hasattr(fout, "file_output_items"):
                fout.file_output_items.clear()
                fout.file_output_items.new(sock_type, name)
                nt.links.new(src, fout.inputs[0])
            elif hasattr(fout, "file_slots"):
                fout.file_slots.clear()
                fout.file_slots.new(name)
                nt.links.new(src, fout.inputs[0])
            else:
                raise RuntimeError("Unsupported File Output node API")

        file_out_ok = True
    except Exception:
        file_out_ok = False
        mist_is_raw = False

    return file_out_ok, mist_is_raw


# ---------------------------------------------------------------------------
# Post-Processing: Bounded Height-Fog Integral + Director Grade
# ---------------------------------------------------------------------------
def load_png_float(path):
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    else:
        arr = arr.astype(np.float32) / 255.0
    return arr


def compute_camera_ray_z(cam_obj, width, height):
    """Return per-pixel world-space Z component of unit camera rays (shape H x W)."""
    mat = cam_obj.matrix_world.to_3x3()
    cam_data = cam_obj.data
    aspect = width / float(height)
    if cam_data.lens_unit == "FOV":
        hfov = cam_data.angle
        tan_hx = math.tan(hfov * 0.5)
        tan_hy = tan_hx / aspect
    else:
        tan_hx = (cam_data.sensor_width * 0.5) / cam_data.lens
        tan_hy = tan_hx / aspect

    u = np.linspace(-1.0, 1.0, width, dtype=np.float32) * tan_hx
    v = np.linspace(1.0, -1.0, height, dtype=np.float32) * tan_hy
    uu, vv = np.meshgrid(u, v, indexing="xy")

    inv_len = 1.0 / np.sqrt(uu * uu + vv * vv + 1.0)
    rz = (mat[2][0] * uu + mat[2][1] * vv - mat[2][2]) * inv_len
    return rz


def _fog_density_antideriv(z):
    """Antiderivative F(z) of height multiplier f(z):
    f(z) = 1.0 for z <= 40, linear ramp 1.0 -> 0.25 on [40, 80], 0.25 for z >= 80.
    """
    return np.where(
        z <= 40.0,
        z,
        np.where(
            z < 80.0,
            40.0 + (z - 40.0) - 0.75 * ((z - 40.0) ** 2) / 80.0,
            65.0 + 0.25 * (z - 80.0),
        ),
    )


def _fog_density_val(z):
    return np.where(z <= 40.0, 1.0, np.where(z < 80.0, 1.0 - 0.75 * (z - 40.0) / 40.0, 0.25))


def apply_fog_and_grade(img_path, mist_path, mist_is_raw, out_jpg, cam_obj):
    """Apply bounded height-layer exponential fog (0.0020 /m beyond 75 m) and director grade."""
    img_srgb = load_png_float(img_path)
    if img_srgb.ndim == 2:
        img_srgb = np.stack([img_srgb] * 3, axis=-1)
    elif img_srgb.shape[2] == 4:
        img_srgb = img_srgb[:, :, :3]

    h, w, _ = img_srgb.shape
    lin = srgb_to_linear_np(img_srgb)

    fog_lin = np.array(hex_to_linear(FOG_HEX), dtype=np.float32).reshape(1, 1, 3)
    sky_lin = np.array(hex_to_linear(SKY_HEX), dtype=np.float32).reshape(1, 1, 3)

    if mist_path is not None and os.path.isfile(mist_path):
        mist = load_png_float(mist_path)
        if mist.ndim == 3:
            mist = mist[:, :, 0]
        mist_lin = mist if mist_is_raw else srgb_to_linear_np(mist)
        dist_fog = mist_lin * MIST_DEPTH
        dist_total = MIST_START + dist_fog
        is_sky = mist_lin >= 0.998

        ray_z = compute_camera_ray_z(cam_obj, w, h)
        z_cam = np.float32(cam_obj.location.z)
        z0 = z_cam + np.minimum(dist_total, np.float32(MIST_START)) * ray_z
        z1 = z_cam + dist_total * ray_z
        dz = z1 - z0

        # Exact path-averaged height multiplier along the foggy segment of each ray
        f0 = _fog_density_antideriv(z0)
        f1 = _fog_density_antideriv(z1)
        safe_dz = np.where(np.abs(dz) > 1e-3, dz, 1.0)
        avg_mult = np.where(np.abs(dz) > 1e-3, (f1 - f0) / safe_dz, _fog_density_val(z0))

        tau = FOG_K * dist_fog * avg_mult
        trans = np.exp(-tau)[:, :, None]

        # Subtle shift from #e6e8dc fog toward #f6f1ea warm cream sky in far distance
        sky_blend = np.clip((dist_total - 280.0) / 320.0, 0.0, 1.0)[:, :, None]
        local_fog = fog_lin * (1.0 - sky_blend) + sky_lin * sky_blend

        lin = lin * trans + local_fog * (1.0 - trans)
        lin = np.where(is_sky[:, :, None], sky_lin, lin)

    # Gentle Filmic-style medium-low contrast tone curve preserving #f6f1ea sky & rich dark greens
    srgb = np.clip(linear_to_srgb_np(lin), 0.0, 1.0)
    lum = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2])[:, :, None]

    # Saturation -5%
    srgb = np.clip(lum + 0.95 * (srgb - lum), 0.0, 1.0)

    # Subtle teal shadow tint in deepest blacks without lifting dark greens to grey
    shadow_col = np.array(hex_to_srgb("#13261d"), dtype=np.float32).reshape(1, 1, 3)
    shadow_w = np.power(np.clip(1.0 - lum * 2.2, 0.0, 1.0), 2.5)
    srgb = srgb * (1.0 - 0.14 * shadow_w) + shadow_col * (0.14 * shadow_w)

    # Subtle vignette 10%
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    r2 = np.clip(xx * xx + yy * yy, 0.0, 1.4) / 1.4
    vig = (1.0 - 0.10 * r2)[:, :, None]
    srgb = np.clip(srgb * vig, 0.0, 1.0)

    out_u8 = (srgb * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out_u8, mode="RGB").save(out_jpg, format="JPEG", quality=92)


def find_latest_file(directory, prefix):
    matches = sorted(glob.glob(os.path.join(directory, f"{prefix}*.png")))
    return matches[-1] if matches else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    requested_views = [v.strip() for v in args.views.split(",") if v.strip()]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Build terrain & save terrain_heights.npy
    build_terrain_mesh(out_dir)

    # Build cameras first so every camera position gets a no-plant clearance radius
    cameras = build_cameras()
    scene.camera = cameras["photo"][0]
    orbit_cam_xy = [
        (cameras[name][0].location.x, cameras[name][0].location.y)
        for name in ("orbit0", "orbit1", "orbit2", "orbit3")
    ]

    # Load asset GLBs (originals kept hidden)
    assets = load_assets(args.assets)

    # Deterministic planting
    rng = np.random.default_rng(42)
    placements, zone_counts = generate_placements(rng, orbit_cam_xy)
    counts, total_tris = instantiate_plants(placements, assets)

    zone_summary = ", ".join(f"{k}={v}" for k, v in zone_counts.items())
    print(f"Zones: {zone_summary}")
    print(
        f"Plants: tall_pine={counts['tall_pine']}, "
        f"young_fir={counts['young_fir']}, "
        f"understory_oak={counts['understory_oak']} "
        f"(total={len(placements)}), instanced_triangles={total_tris}"
    )

    # World, lighting, Cycles settings
    setup_world_and_lighting(scene)
    setup_render_settings(scene, args.samples)

    # Save placements.json
    aspect = PHOTO_RES[0] / float(PHOTO_RES[1])
    sensor_h = PHOTO_CAM_SENSOR_W / aspect
    vfov_deg = math.degrees(2.0 * math.atan(sensor_h / (2.0 * PHOTO_CAM_LENS_MM)))
    placements_json = {
        "camera": {
            "pos": list(PHOTO_CAM_POS),
            "pitch_deg": PHOTO_CAM_PITCH_DEG,
            "vfov_deg": round(vfov_deg, 2),
        },
        "fog": {
            "color": FOG_HEX,
            "start_m": MIST_START,
            "depth_m": MIST_DEPTH,
        },
        "ground_color": GROUND_HEX,
        "terrain": {
            "size_m": TERRAIN_SIZE,
            "note": (
                "1800x1800 m centred at (0, 60); foreground slope Y=0..84 to z=-8 dropping to "
                "meandering valley floor z=-34 around Y=138; opposite slope rises to ridge z=0 "
                "at Y=420 with +0.20*X cross gradient, -10 m gully at X=-210, +60 m side spurs "
                "beyond |X|=420, +38 m hill behind camera, plus 250 m (+/-12 m) and 60 m (+/-3.5 m) undulation"
            ),
        },
        "plants": [
            [asset, variant, round(x, 3), round(y, 3), round(z, 3), round(yaw, 2), round(sc, 3)]
            for (asset, variant, x, y, z, yaw, sc, _, _) in placements
        ],
    }
    with open(os.path.join(out_dir, "placements.json"), "w", encoding="utf-8") as f:
        json.dump(placements_json, f, indent=2)

    # Setup compositor & render requested views
    with tempfile.TemporaryDirectory() as tmp_dir:
        pass_dir = os.path.join(tmp_dir, "passes")
        os.makedirs(pass_dir, exist_ok=True)
        file_out_ok, mist_is_raw = setup_compositor(scene, pass_dir)

        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "scene.blend"))

        for view_name in requested_views:
            if view_name not in cameras:
                raise ValueError(f"Unknown view '{view_name}'. Valid: {list(cameras.keys())}")

            cam_obj, (res_x, res_y) = cameras[view_name]
            scene.camera = cam_obj
            scene.render.resolution_x = res_x
            scene.render.resolution_y = res_y
            scene.render.resolution_percentage = 100

            for p in glob.glob(os.path.join(pass_dir, "*.png")):
                os.remove(p)

            comp_png = os.path.join(tmp_dir, f"{view_name}_comp.png")
            scene.render.filepath = comp_png

            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            elapsed = time.time() - t0

            raw_img = find_latest_file(pass_dir, "raw_image") if file_out_ok else None
            raw_mist = find_latest_file(pass_dir, "raw_mist") if file_out_ok else None

            out_jpg = os.path.join(out_dir, f"{view_name}.jpg")
            if raw_img and raw_mist:
                apply_fog_and_grade(raw_img, raw_mist, mist_is_raw, out_jpg, cam_obj)
            else:
                apply_fog_and_grade(comp_png, None, False, out_jpg, cam_obj)

            print(
                f"View {view_name} ({res_x}x{res_y}): {elapsed:.2f} s "
                f"[raw_mist={bool(raw_mist)}] -> {out_jpg}"
            )


if __name__ == "__main__":
    main()
