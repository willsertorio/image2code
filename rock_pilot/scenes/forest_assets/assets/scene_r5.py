import bpy
import argparse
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

PHOTO_CAM_POS = (0.0, 0.0, 24.0)
PHOTO_CAM_PITCH_DEG = -4.0
PHOTO_CAM_LENS_MM = 35.0
PHOTO_CAM_SENSOR_W = 36.0
PHOTO_RES = (1200, 800)
ORBIT_RES = (960, 640)
DRONE_RES = (960, 640)

FOG_HEX = "#e9eadf"
MID_FOG_HEX = "#dde5da"
SKY_HEX = "#f6f1ea"
GROUND_HEX = "#2a2f22"

MIST_PASS_START = 0.0
MIST_PASS_DEPTH = 1000.0
FOG_START_M = 15.0
FOG_DRONE_START_M = 165.0  # measured from canopy top (~180-205 m below drone)
FOG_K = 0.0060  # ~53% coverage at 140 m, ~89% coverage at 380 m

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
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel")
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

    # 2. Foreground slope (y = 0..84): drops to z = -8 m at y = 84 so 10-15 m conifer
    #    spires fill the bottom 25% of the -4 deg pitched photo frame and the hero yellow
    #    conifer at (8, 78) sits ~19% from the bottom; then drops into valley floor z = -34 at y = ys.
    h_bench = -8.0 * smoothstep(8.0, 84.0, y_arr)
    h_drop = -26.0 * smoothstep(84.0, ys, y_arr)

    # 3. Opposite slope rising from y = ys (z = -34) to broad ridge at y ~= 420 (z ~= -4 at X=0),
    #    then rolling gently down beyond. With cross gradient, canopy sits ~45% down at left
    #    edge and ~25% down at right edge, leaving the top ~30% pure fog and sky.
    dy = np.maximum(y_arr - ys, 0.0)
    dy_eff = np.sqrt(dy * dy + 16.0 * 16.0) - 16.0
    ridge_dy = 282.0  # 138 + 282 = 420
    u = dy_eff / ridge_dy
    rise_total = 30.0  # -34 + 30 = -4 at Y = 420, X = 0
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

    # 7. Undulation damped near camera (0, 0) and near hero tree (8, 78)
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

    # Matte ground material: dark duff #2a2f22, patches #34402c, meadow #3b4430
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
    mix_col.inputs["B"].default_value = (*hex_to_linear("#3b4430"), 1.0)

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
# Asset Loading, Alpha-Clip & Clean Rich Foliage Materials (No Sparkles)
# ---------------------------------------------------------------------------
def _configure_principled_surface(bsdf, specular_val=0.10, roughness_val=0.88):
    bsdf.inputs["Roughness"].default_value = roughness_val
    for name, val in (
        ("Specular IOR Level", specular_val),
        ("Specular", specular_val),
        ("Metallic", 0.0),
        ("Coat Weight", 0.0),
        ("Clearcoat", 0.0),
        ("Sheen Weight", 0.0),
        ("Sheen", 0.0),
        ("Transmission Weight", 0.0),
        ("Transmission", 0.0),
        ("Emission Strength", 0.0),
    ):
        sock = bsdf.inputs.get(name)
        if sock is not None:
            for lnk in list(sock.links):
                bsdf.id_data.links.remove(lnk)
            sock.default_value = val


def _apply_foliage_colour_nodes(nt, bsdf, col_dark, col_light):
    base_in = bsdf.inputs.get("Base Color")
    if base_in is None:
        return
    for lnk in list(base_in.links):
        nt.links.remove(lnk)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 2.0

    mix_fac = nt.nodes.new("ShaderNodeMath")
    mix_fac.operation = "MULTIPLY_ADD"
    mix_fac.use_clamp = True
    mix_fac.inputs[1].default_value = 0.65

    rand_scale = nt.nodes.new("ShaderNodeMath")
    rand_scale.operation = "MULTIPLY"
    rand_scale.inputs[1].default_value = 0.35

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.clamp_factor = True
    col_mix.inputs["A"].default_value = (*hex_to_linear(col_dark), 1.0)
    col_mix.inputs["B"].default_value = (*hex_to_linear(col_light), 1.0)

    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])
    nt.links.new(obj_info.outputs["Random"], rand_scale.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix_fac.inputs[0])
    nt.links.new(rand_scale.outputs["Value"], mix_fac.inputs[2])
    nt.links.new(mix_fac.outputs["Value"], col_mix.inputs["Factor"])
    nt.links.new(col_mix.outputs["Result"], base_in)


def tune_foliage_materials(mesh, asset_name, variant_idx):
    """Rebuild clean Principled BSDF materials: strict alpha > 0.5 clip, rich blue-green conifer
    or forest oak colours, leaf specular 0.1, roughness 0.88."""
    for slot_idx, mat in enumerate(mesh.materials):
        if mat is None or not mat.use_nodes:
            continue

        if mat.users > 1:
            mat = mat.copy()
            mesh.materials[slot_idx] = mat

        nt = mat.node_tree
        bsdf = None
        out_node = None
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
            elif node.type == "OUTPUT_MATERIAL":
                out_node = node
        if bsdf is None or out_node is None:
            continue

        surf_in = out_node.inputs.get("Surface")
        if surf_in is not None:
            for lnk in list(surf_in.links):
                nt.links.remove(lnk)
            nt.links.new(bsdf.outputs["BSDF"], surf_in)

        alpha_in = bsdf.inputs.get("Alpha")
        is_foliage = (alpha_in is not None and alpha_in.is_linked) or ("foliage" in mat.name.lower())
        if not is_foliage:
            _configure_principled_surface(bsdf, specular_val=0.05, roughness_val=0.92)
            continue

        _configure_principled_surface(bsdf, specular_val=0.10, roughness_val=0.88)

        # Strict alpha > 0.5 clip from the foliage image alpha channel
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
        if hasattr(mat, "alpha_threshold"):
            try:
                mat.alpha_threshold = 0.5
            except Exception:
                pass

        if asset_name == "tall_pine":
            col_dark = ("#18422d", "#1c4832", "#163d29")[variant_idx % 3]
            col_light = ("#255a3f", "#2b6145", "#21533a")[variant_idx % 3]
        elif asset_name == "young_fir":
            col_dark = ("#1c4731", "#204e37", "#19422e")[variant_idx % 3]
            col_light = ("#295d42", "#2e6448", "#25573d")[variant_idx % 3]
        else:
            col_dark = ("#244624", "#294c28", "#274926")[variant_idx % 3]
            col_light = ("#345c32", "#3a6337", "#365f34")[variant_idx % 3]

        _apply_foliage_colour_nodes(nt, bsdf, col_dark, col_light)


def make_hero_yellow_conifer_material(young_fir_mesh):
    """Clone young_fir foliage material with desaturated yellow-green #9a9a3a for the hero spire."""
    for slot_idx, mat in enumerate(young_fir_mesh.materials):
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        alpha_in = bsdf.inputs.get("Alpha")
        is_foliage = (alpha_in is not None and alpha_in.is_linked) or ("foliage" in mat.name.lower())
        if not is_foliage:
            continue

        hero_mat = mat.copy()
        hero_mat.name = "HeroYellowConiferFoliage"
        hnt = hero_mat.node_tree
        hbsdf = next((n for n in hnt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if hbsdf is not None:
            _configure_principled_surface(hbsdf, specular_val=0.10, roughness_val=0.88)
            _apply_foliage_colour_nodes(hnt, hbsdf, "#868630", "#a6a642")
        return slot_idx, hero_mat

    return None, None


def mesh_dimensions(mesh):
    coords = np.array([v.co for v in mesh.vertices], dtype=np.float64)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    width = float(max(maxs[0] - mins[0], maxs[1] - mins[1]))
    height = float(maxs[2] - mins[2])
    return width, height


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

    # Photo camera: (0, 0, 24), pitch -4 deg, roll 0, looking along +Y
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
    # Photo camera gap: 8 m everywhere, 45 m in +/-35 deg cone toward +Y
    r2 = x * x + y * y
    if r2 < 64.0:
        return True
    if r2 < 2025.0 and y > 0.0:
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


def in_photo_fg_view(x, y):
    """Immediate foreground cone (Y 15..85) where tall_pine bare trunks must not intrude."""
    return (15.0 <= y <= 85.0) and (abs(x) <= (0.85 * y + 25.0))


def generate_placements(rng, orbit_cam_xy, hero_scale):
    """Generate deterministic placements and per-zone counts."""
    grid = SpatialHash(cell_size=5.0)
    placements = []
    zone_counts = {}

    def add_plant(zone, asset, variant, x, y, scale, min_dist=0.0, is_hero=False):
        if min_dist > 0.0 and not grid.can_place(x, y, min_dist):
            return False
        z = terrain_height(x, y) - 0.15
        yaw = float(rng.uniform(0.0, 360.0))
        tilt_mag = math.radians(float(rng.uniform(0.0, 3.0)))
        tilt_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt_x = tilt_mag * math.cos(tilt_ang)
        tilt_y = tilt_mag * math.sin(tilt_ang)
        placements.append(
            (asset, int(variant), float(x), float(y), float(z), yaw, float(scale), tilt_x, tilt_y, is_hero)
        )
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

    # 1. Hero narrow conical yellow-green conifer (~10 m tall, ~4 m wide, #9a9a3a) at (8, 78)
    add_plant("hero_conifer", "young_fir", 0, 8.0, 78.0, hero_scale, min_dist=0.0, is_hero=True)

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
        v = int(rng.integers(0, 2))
        sc = float(rng.uniform(0.85, 1.25))
        add_plant("meadow_edge", "understory_oak", v, x, y, sc, min_dist=3.5)

    # 6. Main zones with Poisson-disc spacing + clumping noise at 25 m scale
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
        no_tall_pine_in_fg=False,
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
            if no_tall_pine_in_fg and asset == "tall_pine" and in_photo_fg_view(x, y):
                asset = "young_fir"

            if asset == "understory_oak" and oak_v01_only:
                v = int(rng.integers(0, 2))
            else:
                v = int(rng.integers(0, 3))
            sc = float(rng.uniform(scale_range[0], scale_range[1]))
            if add_plant(zone_name, asset, v, x, y, sc, min_dist=local_min_dist):
                placed += 1

    # Near foreground crown carpet (Y 60-110, X +/-130): 80% conifers (young_fir/tall_pine),
    # 20% understory_oak v0/v1 so the bottom of the frame is pointed conifer tops, not round blobs.
    fill_zone(
        "near_canopy",
        440,
        -130.0,
        130.0,
        60.0,
        110.0,
        [("young_fir", 0.60), ("tall_pine", 0.20), ("understory_oak", 0.20)],
        base_min_dist=2.6,
        oak_v01_only=True,
        scale_range=(0.85, 1.25),
        clump_strength=0.20,
        no_tall_pine_in_fg=True,
    )

    # Near transition (Y 110-150, X +/-140): conifer spires dominating
    fill_zone(
        "near_rear",
        300,
        -140.0,
        140.0,
        110.0,
        150.0,
        [("tall_pine", 0.72), ("young_fir", 0.16), ("understory_oak", 0.12)],
        base_min_dist=3.0,
        oak_v01_only=True,
        scale_range=(0.75, 1.25),
    )

    # Middle: Y 150-300, X +/-260 (~7.8 ha, 210/ha -> ~1650)
    fill_zone(
        "middle",
        1650,
        -260.0,
        260.0,
        150.0,
        300.0,
        [("tall_pine", 0.82), ("young_fir", 0.10), ("understory_oak", 0.08)],
        base_min_dist=3.0,
        exclude_fn=in_gully,
        scale_range=(0.75, 1.25),
        clump_strength=0.40,
    )

    # Far: Y 300-480, X +/-380 (~13.7 ha, 100+/ha -> ~1450)
    fill_zone(
        "far",
        1450,
        -380.0,
        380.0,
        300.0,
        480.0,
        [("tall_pine", 0.90), ("young_fir", 0.10)],
        base_min_dist=3.8,
        exclude_fn=in_gully,
        scale_range=(0.75, 1.25),
    )

    # Camera slope (Y -120 to +60, X +/-220): continuous forest for orbit0/1/3 and drone
    fill_zone(
        "camera_slope",
        880,
        -220.0,
        220.0,
        -120.0,
        60.0,
        [("tall_pine", 0.55), ("young_fir", 0.25), ("understory_oak", 0.20)],
        base_min_dist=3.4,
        oak_v01_only=True,
        no_tall_pine_in_fg=True,
    )

    # Beyond ridge: Y 480-760, X +/-640, ~600
    fill_zone(
        "beyond_ridge",
        600,
        -640.0,
        640.0,
        480.0,
        760.0,
        [("tall_pine", 0.85), ("young_fir", 0.15)],
        base_min_dist=7.0,
    )

    # Sides: X +/-220 to +/-760, Y -120 to 480, ~1050
    def in_core_zones(x, y):
        if -120.0 <= y <= 60.0 and abs(x) <= 220.0:
            return True
        if 60.0 <= y <= 150.0 and abs(x) <= 140.0:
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
        [("tall_pine", 0.65), ("young_fir", 0.20), ("understory_oak", 0.15)],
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
        [("tall_pine", 0.55), ("young_fir", 0.25), ("understory_oak", 0.20)],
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
        [("tall_pine", 0.55), ("young_fir", 0.20), ("understory_oak", 0.25)],
        base_min_dist=6.5,
        exclude_fn=in_meadow_surround,
    )

    return placements, zone_counts


def instantiate_plants(placements, assets, hero_slot_idx, hero_mat):
    """Create linked-duplicate objects for all placements."""
    plants_col = bpy.data.collections.new("Plants")
    bpy.context.scene.collection.children.link(plants_col)

    counts = {"tall_pine": 0, "young_fir": 0, "understory_oak": 0}
    total_tris = 0

    for idx, (asset, variant, x, y, z, yaw_deg, scale, tilt_x, tilt_y, is_hero) in enumerate(placements):
        mesh_data, tris = assets[asset][variant]
        obj = bpy.data.objects.new(f"{asset}_{variant}_{idx:05d}", mesh_data)
        obj.location = (x, y, z)
        obj.rotation_euler = (tilt_x, tilt_y, math.radians(yaw_deg))
        obj.scale = (scale, scale, scale)
        if is_hero and hero_slot_idx is not None and hero_mat is not None:
            obj.material_slots[hero_slot_idx].link = "OBJECT"
            obj.material_slots[hero_slot_idx].material = hero_mat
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
    sky_lin = (*hex_to_linear(SKY_HEX), 1.0)

    # Warm cream sky #f6f1ea at strength 1.5 for bright overcast ambient and sky
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = sky_lin
    bg.inputs["Strength"].default_value = 1.5
    nt.links.new(bg.outputs["Background"], out_node.inputs["Surface"])

    # Mist pass: 0..1000 m linear distance (fog start & exponential curve applied in compositor)
    world.mist_settings.use_mist = True
    world.mist_settings.start = MIST_PASS_START
    world.mist_settings.depth = MIST_PASS_DEPTH
    world.mist_settings.falloff = "LINEAR"

    print(
        f"Atmosphere (Mist+Position compositor, no volume): fog_color={FOG_HEX}, sky_color={SKY_HEX}x1.5, "
        f"fog_start={FOG_START_M}m, drone_start={FOG_DRONE_START_M}m, k={FOG_K}/m, "
        f"height_fog=+25% at z=20m -> +40% at z=60m (off for drone)"
    )

    # Weak, large-angle overcast sun from behind-left, elevation 40 deg, strength 0.6, angle 20 deg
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

    # OpenImageDenoise + tight clamping & glossy filter to eliminate white sparkles
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    scene.cycles.sample_clamp_direct = 2.0
    scene.cycles.sample_clamp_indirect = 0.5
    scene.cycles.blur_glossy = 1.0

    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 1
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    # AgX Medium Low Contrast with +0.4 exposure so sky reads ~#f3eee5
    try:
        scene.view_settings.view_transform = "AgX"
        for look_name in ("AgX - Medium Low Contrast", "Medium Low Contrast", "None"):
            try:
                scene.view_settings.look = look_name
                break
            except Exception:
                continue
    except Exception:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.4

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"

    scene.view_layers[0].use_pass_mist = True
    scene.view_layers[0].use_pass_position = True


def _new_node(nt, *candidates):
    last_err = None
    for name in candidates:
        try:
            return nt.nodes.new(name)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not create node from {candidates}: {last_err}")


def _make_math(nt, op, clamp=False):
    n = _new_node(nt, "ShaderNodeMath", "CompositorNodeMath")
    n.operation = op
    n.use_clamp = clamp
    return n


def _make_map_range(nt, fmin, fmax, tmin, tmax):
    n = _new_node(nt, "ShaderNodeMapRange", "CompositorNodeMapRange")
    if hasattr(n, "clamp"):
        n.clamp = True
    elif hasattr(n, "use_clamp"):
        n.use_clamp = True
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    out_sock = n.outputs["Result"] if "Result" in n.outputs else n.outputs["Value"]
    return n, n.inputs["Value"], out_sock


def _make_mix_rgba(nt):
    try:
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.clamp_factor = True
        return n, n.inputs["Factor"], n.inputs["A"], n.inputs["B"], n.outputs["Result"]
    except Exception:
        n = nt.nodes.new("CompositorNodeMixRGB")
        n.blend_type = "MIX"
        n.use_clamp = True
        return n, n.inputs["Fac"], n.inputs[1], n.inputs[2], n.outputs["Image"]


def setup_compositor(scene):
    """Build linear distance + height fog compositor using Mist and Position passes.
    Returns control Value nodes (mist_start_node, height_weight_node) updated per view."""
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

    # View-dependent controls
    mist_start_node = _new_node(nt, "ShaderNodeValue", "CompositorNodeValue")
    mist_start_node.outputs[0].default_value = FOG_START_M

    height_weight_node = _new_node(nt, "ShaderNodeValue", "CompositorNodeValue")
    height_weight_node.outputs[0].default_value = 1.0

    # Distance d = Mist * MIST_PASS_DEPTH
    d_mul = _make_math(nt, "MULTIPLY")
    d_mul.inputs[1].default_value = MIST_PASS_DEPTH
    nt.links.new(rl.outputs["Mist"], d_mul.inputs[0])

    # d_eff = max(d - mist_start, 0)
    d_sub = _make_math(nt, "SUBTRACT")
    nt.links.new(d_mul.outputs["Value"], d_sub.inputs[0])
    nt.links.new(mist_start_node.outputs[0], d_sub.inputs[1])

    d_eff = _make_math(nt, "MAXIMUM")
    d_eff.inputs[1].default_value = 0.0
    nt.links.new(d_sub.outputs["Value"], d_eff.inputs[0])

    # cov_dist = 1 - exp(-FOG_K * d_eff)  (53% at 140m, 89% at 380m)
    k_mul = _make_math(nt, "MULTIPLY")
    k_mul.inputs[1].default_value = -FOG_K
    nt.links.new(d_eff.outputs["Value"], k_mul.inputs[0])

    exp_node = _make_math(nt, "EXPONENT")
    nt.links.new(k_mul.outputs["Value"], exp_node.inputs[0])

    cov_dist = _make_math(nt, "SUBTRACT", clamp=True)
    cov_dist.inputs[0].default_value = 1.0
    nt.links.new(exp_node.outputs["Value"], cov_dist.inputs[1])

    # Height fog: +25% above z=+20 m, rising to +40% at z=+60 m (gated by distance & view weight)
    cov_total_sock = cov_dist.outputs["Value"]
    if "Position" in rl.outputs:
        sep_xyz = _new_node(nt, "ShaderNodeSeparateXYZ", "CompositorNodeSeparateXYZ")
        nt.links.new(rl.outputs["Position"], sep_xyz.inputs["Vector"])

        _, z1_in, z1_out = _make_map_range(nt, 5.0, 20.0, 0.0, 0.25)
        _, z2_in, z2_out = _make_map_range(nt, 20.0, 60.0, 0.0, 0.15)
        nt.links.new(sep_xyz.outputs["Z"], z1_in)
        nt.links.new(sep_xyz.outputs["Z"], z2_in)

        z_sum = _make_math(nt, "ADD", clamp=True)
        nt.links.new(z1_out, z_sum.inputs[0])
        nt.links.new(z2_out, z_sum.inputs[1])

        # Distance gate so near foreground (<70m) never gets height fog
        _, dg_in, dg_out = _make_map_range(nt, 70.0, 150.0, 0.0, 1.0)
        nt.links.new(d_mul.outputs["Value"], dg_in)

        h_gated = _make_math(nt, "MULTIPLY")
        nt.links.new(z_sum.outputs["Value"], h_gated.inputs[0])
        nt.links.new(dg_out, h_gated.inputs[1])

        h_weighted = _make_math(nt, "MULTIPLY")
        nt.links.new(h_gated.outputs["Value"], h_weighted.inputs[0])
        nt.links.new(height_weight_node.outputs[0], h_weighted.inputs[1])

        cov_add = _make_math(nt, "ADD", clamp=True)
        nt.links.new(cov_dist.outputs["Value"], cov_add.inputs[0])
        nt.links.new(h_weighted.outputs["Value"], cov_add.inputs[1])

        cov_cap = _make_math(nt, "MINIMUM")
        cov_cap.inputs[1].default_value = 0.98
        nt.links.new(cov_add.outputs["Value"], cov_cap.inputs[0])
        cov_total_sock = cov_cap.outputs["Value"]

    # Preserve sky pixels (Mist > 0.998) at pure world background #f6f1ea * 1.5
    is_sky = _make_math(nt, "GREATER_THAN")
    is_sky.inputs[1].default_value = 0.998
    nt.links.new(rl.outputs["Mist"], is_sky.inputs[0])

    not_sky = _make_math(nt, "SUBTRACT", clamp=True)
    not_sky.inputs[0].default_value = 1.0
    nt.links.new(is_sky.outputs["Value"], not_sky.inputs[1])

    cov_final = _make_math(nt, "MULTIPLY", clamp=True)
    nt.links.new(cov_total_sock, cov_final.inputs[0])
    nt.links.new(not_sky.outputs["Value"], cov_final.inputs[1])

    # Distance-dependent fog radiance: sage-tinted valley mist at ~150m transitioning to warm #e9eadf
    _, ft_in, ft_out = _make_map_range(nt, 150.0, 360.0, 0.0, 1.0)
    nt.links.new(d_mul.outputs["Value"], ft_in)

    mid_fog_lin = tuple(c * 0.42 for c in hex_to_linear(MID_FOG_HEX)) + (1.0,)
    far_fog_lin = tuple(c * 1.25 for c in hex_to_linear(FOG_HEX)) + (1.0,)

    _, fmix_fac, fmix_a, fmix_b, fmix_out = _make_mix_rgba(nt)
    fmix_a.default_value = mid_fog_lin
    fmix_b.default_value = far_fog_lin
    nt.links.new(ft_out, fmix_fac)

    # Mix fog over Cycles image
    _, cmix_fac, cmix_a, cmix_b, cmix_out = _make_mix_rgba(nt)
    nt.links.new(cov_final.outputs["Value"], cmix_fac)
    nt.links.new(rl.outputs["Image"], cmix_a)
    nt.links.new(fmix_out, cmix_b)
    nt.links.new(cmix_out, out_sock)

    return mist_start_node, height_weight_node


# ---------------------------------------------------------------------------
# Post-Processing: Saturation 0.95 + Subtle 10% Vignette + Diagnostics
# ---------------------------------------------------------------------------
def finish_grade_and_save(in_png, out_jpg, view_name):
    im = Image.open(in_png)
    arr = np.asarray(im)
    if arr.dtype == np.uint16:
        srgb = arr.astype(np.float32) / 65535.0
    else:
        srgb = arr.astype(np.float32) / 255.0
    if srgb.ndim == 2:
        srgb = np.stack([srgb] * 3, axis=-1)
    elif srgb.shape[2] == 4:
        srgb = srgb[:, :, :3]

    h, w, _ = srgb.shape

    # Saturation 0.95 (keeps rich conifer greens & sage mid-tones)
    lum = (0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2])[:, :, None]
    srgb = np.clip(lum + 0.95 * (srgb - lum), 0.0, 1.0)

    # Subtle 10% vignette, lighter on top sky band so sky stays ~#f3eee5
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    r2 = np.clip(xx * xx + yy * yy, 0.0, 1.4) / 1.4
    sky_mask = (lum[:, :, 0] > 0.88).astype(np.float32)
    vig_strength = 0.10 * (1.0 - 0.80 * sky_mask)
    vig = (1.0 - vig_strength * r2)[:, :, None]
    srgb = np.clip(srgb * vig, 0.0, 1.0)

    out_u8 = (srgb * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out_u8, mode="RGB").save(out_jpg, format="JPEG", quality=92)

    if view_name == "photo":
        fg_rgb = out_u8[int(h * 0.80) :, int(w * 0.10) : int(w * 0.90), :].astype(np.float32).mean(axis=(0, 1))
        mid_rgb = out_u8[int(h * 0.52) : int(h * 0.68), int(w * 0.15) : int(w * 0.85), :].astype(np.float32).mean(
            axis=(0, 1)
        )
        sky_rgb = out_u8[int(h * 0.02) : int(h * 0.12), int(w * 0.30) : int(w * 0.70), :].astype(np.float32).mean(
            axis=(0, 1)
        )
        print(
            f"Photo color check: fg_RGB=({fg_rgb[0]:.1f},{fg_rgb[1]:.1f},{fg_rgb[2]:.1f}), "
            f"mid_RGB=({mid_rgb[0]:.1f},{mid_rgb[1]:.1f},{mid_rgb[2]:.1f}) [G-R={mid_rgb[1]-mid_rgb[0]:.1f}], "
            f"sky_RGB=({sky_rgb[0]:.1f},{sky_rgb[1]:.1f},{sky_rgb[2]:.1f})"
        )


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

    # Compute uniform scale for the hero 10 m conical yellow-green conifer using young_fir_0
    yf0_mesh = assets["young_fir"][0][0]
    yf_w, yf_h = mesh_dimensions(yf0_mesh)
    hero_scale = float(np.clip(10.0 / max(yf_h, 1.0), 0.55, 1.35))
    hero_slot_idx, hero_mat = make_hero_yellow_conifer_material(yf0_mesh)
    print(f"Hero conifer (young_fir_0): base={yf_w:.2f}x{yf_h:.2f}m, scale={hero_scale:.3f} -> {yf_w*hero_scale:.2f}x{yf_h*hero_scale:.2f}m")

    # Deterministic planting
    rng = np.random.default_rng(42)
    placements, zone_counts = generate_placements(rng, orbit_cam_xy, hero_scale)
    counts, total_tris = instantiate_plants(placements, assets, hero_slot_idx, hero_mat)

    zone_summary = ", ".join(f"{k}={v}" for k, v in zone_counts.items())
    print(f"Zones: {zone_summary}")
    print(
        f"Plants: tall_pine={counts['tall_pine']}, "
        f"young_fir={counts['young_fir']}, "
        f"understory_oak={counts['understory_oak']} "
        f"(total={len(placements)}), instanced_triangles={total_tris}"
    )

    # World, lighting, Cycles & compositor settings
    setup_world_and_lighting(scene)
    setup_render_settings(scene, args.samples)
    mist_start_node, height_weight_node = setup_compositor(scene)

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
            "start_m": FOG_START_M,
            "depth_m": 380.0,
        },
        "ground_color": GROUND_HEX,
        "terrain": {
            "size_m": TERRAIN_SIZE,
            "note": (
                "1800x1800 m centred at (0, 60); foreground slope Y=0..84 to z=-8 dropping to "
                "meandering valley floor z=-34 around Y=138; opposite slope rises to ridge z=-4 "
                "at Y=420 with +0.20*X cross gradient, -10 m gully at X=-210, +60 m side spurs "
                "beyond |X|=420, +38 m hill behind camera, plus 250 m (+/-12 m) and 60 m (+/-3.5 m) undulation"
            ),
        },
        "plants": [
            [asset, variant, round(x, 3), round(y, 3), round(z, 3), round(yaw, 2), round(sc, 3)]
            for (asset, variant, x, y, z, yaw, sc, _, _, _) in placements
        ],
    }
    with open(os.path.join(out_dir, "placements.json"), "w", encoding="utf-8") as f:
        json.dump(placements_json, f, indent=2)

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "scene.blend"))

    # Render requested views
    with tempfile.TemporaryDirectory() as tmp_dir:
        for view_name in requested_views:
            if view_name not in cameras:
                raise ValueError(f"Unknown view '{view_name}'. Valid: {list(cameras.keys())}")

            cam_obj, (res_x, res_y) = cameras[view_name]
            scene.camera = cam_obj
            scene.render.resolution_x = res_x
            scene.render.resolution_y = res_y
            scene.render.resolution_percentage = 100

            # Exclude height fog and offset fog start to canopy top for drone view
            if view_name == "drone":
                mist_start_node.outputs[0].default_value = FOG_DRONE_START_M
                height_weight_node.outputs[0].default_value = 0.0
            else:
                mist_start_node.outputs[0].default_value = FOG_START_M
                height_weight_node.outputs[0].default_value = 1.0

            comp_png = os.path.join(tmp_dir, f"{view_name}_comp.png")
            scene.render.filepath = comp_png

            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            elapsed = time.time() - t0

            out_jpg = os.path.join(out_dir, f"{view_name}.jpg")
            finish_grade_and_save(comp_png, out_jpg, view_name)

            print(f"View {view_name} ({res_x}x{res_y}): {elapsed:.2f} s -> {out_jpg}")


if __name__ == "__main__":
    main()
