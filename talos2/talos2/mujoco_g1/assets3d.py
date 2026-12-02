"""Procedural 3D meshes and PBR-like textures for MuJoCo presentation scenes.

Generates reusable MjSpec mesh assets (organic tree crowns, conifer whorls,
shrubs, grass/fern tufts, angular UV-mapped rocks, sandbags, Jersey barriers)
and rich procedural textures (atmospheric skybox, bark, foliage, mossy stone,
wood planks, burlap, corrugated metal).
"""
import json
import os
import numpy as np
import mujoco
from PIL import Image
from scipy.ndimage import gaussian_filter

PRES_ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "assets", "presentation")
)


def load_pres_texture(name):
    """Load a cached CC0 photoscanned texture as uint8 RGB array, or None if absent."""
    p = os.path.join(PRES_ASSETS_DIR, "textures", f"{name}.jpg")
    if not os.path.exists(p):
        return None
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def tile_texture_to_world(tex_rgb, out_n, world_size_m, tile_size_m=4.0):
    """Tile a seamless photoscanned RGB texture across an (out_n, out_n, 3) ground map."""
    repeats = max(1, int(round(world_size_m / tile_size_m)))
    tile_px = max(32, int(np.ceil(out_n / repeats)))
    im = Image.fromarray(tex_rgb).resize((tile_px, tile_px), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    tiled = np.tile(arr, (repeats + 1, repeats + 1, 1))[:out_n, :out_n]
    return tiled


def register_pres_model(spec, model_id, scale=1.0):
    """Register a cached CC0 Poly Haven model (.obj + .png) on MjSpec; return [(mesh, mat), ...]."""
    mdir = os.path.join(PRES_ASSETS_DIR, "models", model_id)
    mp = os.path.join(mdir, "manifest.json")
    if not os.path.exists(mp):
        return None
    with open(mp, "r", encoding="utf-8") as f:
        parts = json.load(f)
    out = []
    s = [float(scale), float(scale), float(scale)]
    for p in parts:
        obj_p = os.path.join(mdir, p["obj"])
        if not os.path.exists(obj_p):
            continue
        mname = f"ph_{model_id}_{p['name']}"
        mat_name = f"{mname}_mat"
        spec.add_mesh(name=mname, file=obj_p, scale=s)
        if p.get("tex") and os.path.exists(os.path.join(mdir, p["tex"])):
            im = np.asarray(Image.open(os.path.join(mdir, p["tex"])).convert("RGB"), dtype=np.uint8)
            add_tex(spec, mat_name, im, repeat=(1, 1), rgba=p.get("rgba", [1, 1, 1, 1]), specular=0.18, shininess=0.2)
        else:
            spec.add_material(name=mat_name, rgba=p.get("rgba", [0.6, 0.6, 0.6, 1.0]), specular=0.18)
        out.append((mname, mat_name))
    return out if out else None


def place_pres_model(spec, parts, pos, euler=(0.0, 0.0, 0.0), group=4):
    """Place all mesh parts of a registered CC0 model at pos/euler as visual decor."""
    for mname, mat_name in parts:
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mname,
            pos=list(pos),
            euler=list(euler),
            material=mat_name,
            group=group,
            contype=0,
            conaffinity=0,
        )


# ---------------------------------------------------------------------------
# Procedural Textures
# ---------------------------------------------------------------------------

def add_tex(spec, name, img, repeat=(1, 1), uniform=False, rgba=(1, 1, 1, 1),
            specular=0.1, shininess=0.05, reflectance=0.0):
    """Register a 2D RGB texture and matching material on an MjSpec."""
    t = spec.add_texture(
        name=name + "_t",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=img.shape[1],
        height=img.shape[0],
        nchannel=3,
    )
    t.data = np.ascontiguousarray(img, dtype=np.uint8).tobytes()
    return spec.add_material(
        name=name,
        textures=["", name + "_t"],
        texrepeat=list(repeat),
        texuniform=uniform,
        rgba=list(rgba),
        specular=float(specular),
        shininess=float(shininess),
        reflectance=float(reflectance),
    )


def make_skybox_texture(spec, size=256, sun_dir=(-0.55, -0.35, -0.75)):
    """Build a 6-face atmospheric skybox with Rayleigh gradient, clouds, and sun glow."""
    # MuJoCo skybox vertical strip order: +X, -X, +Y, -Y, +Z (top), -Z (bottom)
    # Wait: in MuJoCo, Z is up; let's compute 3D direction vector per pixel for each face.
    s = np.linspace(-1.0 + 1.0 / size, 1.0 - 1.0 / size, size)
    u, v = np.meshgrid(s, -s)  # v goes top (+1) to bottom (-1)
    # Standard cubemap face directions (Z-up world):
    # Faces: Right(+X), Left(-X), Top(+Z), Bottom(-Z), Front(+Y), Back(-Y)
    # Even if face order varies slightly by viewer, symmetric horizon + upper clouds look seamless.
    faces_dirs = [
        (np.ones_like(u), v, -u),     # +X
        (-np.ones_like(u), v, u),     # -X
        (u, np.ones_like(u), v),      # +Y
        (-u, -np.ones_like(u), v),    # -Y
        (u, -v, np.ones_like(u)),     # +Z (zenith)
        (u, v, -np.ones_like(u)),     # -Z (nadir)
    ]
    sun = -np.asarray(sun_dir, float)
    sun /= np.linalg.norm(sun) + 1e-9

    rng = np.random.default_rng(77123)
    # Seamless-ish cloud noise field
    c_noise = gaussian_filter(rng.standard_normal((size, size)), 10.0)
    c_noise += 0.5 * gaussian_filter(rng.standard_normal((size, size)), 4.0)
    c_noise = (c_noise - c_noise.mean()) / (c_noise.std() + 1e-9)

    zenith_col = np.array([46, 86, 148], np.float32)
    mid_sky_col = np.array([112, 152, 196], np.float32)
    horizon_col = np.array([214, 212, 202], np.float32)
    ground_col = np.array([92, 98, 86], np.float32)
    sun_col = np.array([255, 238, 198], np.float32)

    strips = []
    for dx, dy, dz in faces_dirs:
        norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
        vx, vy, vz = dx / norm, dy / norm, dz / norm

        # Sky vs ground blend
        up = np.clip(vz, 0.0, 1.0)
        t_mid = np.clip(up / 0.35, 0.0, 1.0) ** 0.7
        t_zen = np.clip((up - 0.25) / 0.75, 0.0, 1.0) ** 0.85
        col = horizon_col * (1 - t_mid)[..., None] + mid_sky_col * t_mid[..., None]
        col = col * (1 - t_zen)[..., None] + zenith_col * t_zen[..., None]

        # Below horizon
        down = np.clip(-vz / 0.25, 0.0, 1.0)
        col = col * (1 - down)[..., None] + ground_col * down[..., None]

        # Wispy high clouds (only above horizon)
        cloud_mask = np.clip((vz - 0.06) / 0.35, 0.0, 1.0) * np.clip((c_noise - 0.35) * 0.7, 0.0, 0.85)
        col = col * (1 - cloud_mask)[..., None] + np.array([245, 244, 240], np.float32) * cloud_mask[..., None]

        # Sun glow & warm atmospheric scattering
        cos_sun = np.clip(vx * sun[0] + vy * sun[1] + vz * sun[2], 0.0, 1.0)
        halo = (cos_sun ** 10) * 0.38 + (cos_sun ** 120) * 0.65
        col = col + (sun_col - col) * np.clip(halo, 0.0, 0.9)[..., None]

        strips.append(np.clip(col, 0, 255).astype(np.uint8))

    strip = np.vstack(strips)
    sky = spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        width=size,
        height=size * 6,
        nchannel=3,
    )
    sky.data = np.ascontiguousarray(strip, dtype=np.uint8).tobytes()
    return sky


def tex_bark(rng, n=256):
    """Detailed furrowed tree bark with moss undertones."""
    x = np.arange(n)[None, :]
    warp = 3.5 * gaussian_filter(rng.standard_normal((n, n)), [14, 2])
    ridges = np.sin(x * 2 * np.pi / 11.0 + warp)
    fine = gaussian_filter(rng.standard_normal((n, n)), 1.0)
    v = 68 + 24 * ridges + 12 * fine + 6 * rng.standard_normal((n, n))
    moss = np.clip(gaussian_filter(rng.standard_normal((n, n)), 8.0) - 0.4, 0, 1)
    r = v * 0.95 - moss * 14
    g = v * 0.78 + moss * 18
    b = v * 0.56 - moss * 10
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def tex_leaves(rng, n=256, base=(52, 82, 34)):
    """Multi-scale dappled foliage texture with sunlit highlights and deep shadow pockets."""
    n1 = gaussian_filter(rng.standard_normal((n, n)), 4.0)
    n2 = gaussian_filter(rng.standard_normal((n, n)), 1.4)
    n3 = rng.standard_normal((n, n))
    nz = 0.5 * (n1 / (n1.std() + 1e-9)) + 0.35 * (n2 / (n2.std() + 1e-9)) + 0.15 * n3
    base_arr = np.array(base, np.float32)[None, None, :]
    img = base_arr * (1.0 + 0.30 * nz[..., None])
    # Subtle warm/cool leaf variation
    warm = gaussian_filter(rng.standard_normal((n, n)), 6.0)
    img[..., 0] += 10 * warm
    img[..., 1] += 6 * warm
    return np.clip(img, 0, 255).astype(np.uint8)


def tex_stone(rng, n=256):
    """Layered granite / concrete texture with cracks and lichen tint."""
    n_big = gaussian_filter(rng.standard_normal((n, n)), 6.0)
    n_mid = gaussian_filter(rng.standard_normal((n, n)), 2.0)
    n_fine = gaussian_filter(rng.standard_normal((n, n)), 0.7)
    v = 114 + 22 * n_big + 14 * n_mid + 8 * n_fine
    lichen = np.clip(gaussian_filter(rng.standard_normal((n, n)), 10.0) - 0.6, 0, 1)
    r = v - 10 * lichen
    g = v * 0.97 + 12 * lichen
    b = v * 0.90 - 14 * lichen
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def tex_wood(rng, n=256):
    """Weathered timber planks for trench duckboards, posts, and crates."""
    y = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    grain = np.sin(y * 2 * np.pi / 8.0 + 2.0 * gaussian_filter(rng.standard_normal((n, n)), [2, 16]))
    plank_seam = ((y % 42) < 2).astype(np.float32) * 35.0
    v = 108 + 14 * grain + 8 * gaussian_filter(rng.standard_normal((n, n)), [1, 8]) - plank_seam
    return np.clip(np.stack([v * 1.05, v * 0.84, v * 0.58], -1), 0, 255).astype(np.uint8)


def tex_burlap(rng, n=128):
    """Woven olive-tan burlap for sandbags."""
    y = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    weave = 0.5 * np.sin(x * np.pi / 2.0) + 0.5 * np.sin(y * np.pi / 2.0)
    dirt = gaussian_filter(rng.standard_normal((n, n)), 6.0)
    v = 128 + 10 * weave + 14 * dirt
    return np.clip(np.stack([v * 1.02, v * 0.94, v * 0.72], -1), 0, 255).astype(np.uint8)


def tex_metal_corrugated(rng, n=128):
    """Weathered corrugated steel for trench shelter roof & wreckage."""
    x = np.arange(n)[None, :]
    corrug = np.sin(x * 2 * np.pi / 12.0)
    rust = np.clip(gaussian_filter(rng.standard_normal((n, n)), 6.0) - 0.3, 0, 1)
    v = 92 + 22 * corrug + 8 * rng.standard_normal((n, n))
    r = v + 45 * rust
    g = v * 0.98 + 8 * rust
    b = v * 0.95 - 22 * rust
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Procedural 3D Mesh Builders
# ---------------------------------------------------------------------------

def _register_mesh(spec, name, verts, faces, texcoords=None):
    """Add a mesh asset to MjSpec with vertices, triangle faces, and optional UVs."""
    m = spec.add_mesh(name=name)
    v = np.asarray(verts, np.float32)
    f = np.asarray(faces, np.int32)
    m.uservert = v.ravel().tolist()
    m.userface = f.ravel().tolist()
    if texcoords is not None:
        m.usertexcoord = np.asarray(texcoords, np.float32).ravel().tolist()
    return m.name


def _icosphere_verts_faces(subdiv=2):
    """Generate a unit icosphere (verts, faces) without external dependencies."""
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    verts = np.asarray(verts, np.float32)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    verts = verts.tolist()
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []

        def midpoint(i0, i1):
            key = (min(i0, i1), max(i0, i1))
            if key in mid_cache:
                return mid_cache[key]
            p = np.array(verts[i0]) + np.array(verts[i1])
            p /= np.linalg.norm(p)
            idx = len(verts)
            verts.append(p.tolist())
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32)


def _sphere_uv(verts):
    """Compute spherical UV coordinates for a set of 3D vertices."""
    v = verts / (np.linalg.norm(verts, axis=1, keepdims=True) + 1e-9)
    u = 0.5 + np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi)
    w = 0.5 - np.arcsin(np.clip(v[:, 2], -1.0, 1.0)) / np.pi
    return np.c_[u, w].astype(np.float32)


def build_conifer_meshes(spec, rng, n_variants=5):
    """Build full-scale jagged multi-tiered pine/spruce canopy meshes (radius ~2.4-3.2m, height ~5.5-7.5m)."""
    names = []
    n_tiers = 7
    n_seg = 14  # alternating branch tips and inner notches -> star-like whorl
    for k in range(n_variants):
        verts = []
        faces = []
        uvs = []
        twist = rng.uniform(0, 2 * np.pi)
        tree_r = rng.uniform(2.3, 3.2)
        tree_h = rng.uniform(5.5, 7.5)
        for ti in range(n_tiers):
            f = ti / (n_tiers - 1)
            z_base = tree_h * (0.0 + 0.78 * f)
            r_outer = tree_r * (1.0 - 0.78 * f) * rng.uniform(0.92, 1.08)
            r_inner = r_outer * 0.52
            z_apex = z_base + tree_h * 0.24 * (1.0 - 0.30 * f)
            apex_idx = len(verts)
            verts.append([0.0, 0.0, z_apex])
            uvs.append([0.5, 1.0])

            ring_start = len(verts)
            phase = twist + ti * 0.65
            for si in range(n_seg):
                ang = phase + si * 2 * np.pi / n_seg
                is_tip = (si % 2 == 0)
                rad = (r_outer * rng.uniform(0.85, 1.15)) if is_tip else (r_inner * rng.uniform(0.85, 1.1))
                # Branch tips droop slightly downward
                dz = -0.06 * r_outer if is_tip else 0.01
                verts.append([rad * np.cos(ang), rad * np.sin(ang), z_base + dz])
                uvs.append([si / n_seg, 0.0])

            for si in range(n_seg):
                i1 = ring_start + si
                i2 = ring_start + (si + 1) % n_seg
                faces.append([apex_idx, i1, i2])

            # Close bottom of tier slightly inward so underside isn't hollow
            bot_idx = len(verts)
            verts.append([0.0, 0.0, z_base + 0.02])
            uvs.append([0.5, 0.5])
            for si in range(n_seg):
                i1 = ring_start + si
                i2 = ring_start + (si + 1) % n_seg
                faces.append([bot_idx, i2, i1])

        names.append(_register_mesh(spec, "conifer_%d" % k, verts, faces, uvs))
    return names


def build_deciduous_meshes(spec, rng, n_variants=5):
    """Build organic clumpy deciduous tree crown meshes from perturbed icospheres."""
    base_v, base_f = _icosphere_verts_faces(subdiv=2)
    names = []
    for k in range(n_variants):
        # Combine 4-6 overlapping displaced lobes into a single unified crown mesh
        all_v, all_f, all_uv = [], [], []
        n_lobes = int(rng.integers(4, 7))
        for li in range(n_lobes):
            v = base_v.copy()
            # Low-frequency organic lumps
            dirs = rng.normal(size=(5, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            amp = rng.uniform(0.14, 0.28, size=5)
            disp = np.ones(len(v), np.float32)
            for d_vec, a in zip(dirs, amp):
                disp += a * np.tanh(2.5 * (v @ d_vec))
            v *= disp[:, None]
            scale = rng.uniform(1.6, 2.5, size=3) * np.array([1.15, 1.15, 0.88])
            v *= scale[None, :]
            if li == 0:
                off = np.array([0.0, 0.0, 0.6], np.float32)
            else:
                az = (li - 1) * 2 * np.pi / max(1, n_lobes - 1) + rng.uniform(-0.3, 0.3)
                off = np.array([1.65 * np.cos(az), 1.65 * np.sin(az), rng.uniform(-0.4, 1.1)], np.float32)
            v += off[None, :]
            offset_idx = sum(len(x) for x in all_v)
            all_v.append(v)
            all_f.append(base_f + offset_idx)
            all_uv.append(_sphere_uv(v))
        verts = np.vstack(all_v)
        faces = np.vstack(all_f)
        uvs = np.vstack(all_uv)
        names.append(_register_mesh(spec, "crown_%d" % k, verts, faces, uvs))
    return names


def build_bush_meshes(spec, rng, n_variants=4):
    """Build organic spiky/lumpy shrub meshes (replaces smooth ellipsoids)."""
    base_v, base_f = _icosphere_verts_faces(subdiv=2)
    names = []
    for k in range(n_variants):
        v = base_v.copy()
        # High-frequency leafy bumps + flattened base
        dirs = rng.normal(size=(8, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        disp = np.ones(len(v), np.float32)
        for d_vec in dirs:
            disp += rng.uniform(0.12, 0.26) * np.maximum(0.0, v @ d_vec) ** 2
        v *= disp[:, None]
        v[:, 2] = np.where(v[:, 2] < 0, v[:, 2] * 0.4, v[:, 2] * 0.85)
        r_scale = rng.uniform(0.45, 0.85)
        v *= r_scale
        uvs = _sphere_uv(v)
        names.append(_register_mesh(spec, "bush_%d" % k, v, base_f, uvs))
    return names


def build_fern_meshes(spec, rng, n_variants=3):
    """Build radiating 3D fern / tall grass blade clusters (curved tapered fronds)."""
    names = []
    for k in range(n_variants):
        verts, faces, uvs = [], [], []
        n_fronds = int(rng.integers(7, 10))
        for fi in range(n_fronds):
            az = fi * 2 * np.pi / n_fronds + rng.uniform(-0.2, 0.2)
            ca, sa = np.cos(az), np.sin(az)
            length = rng.uniform(0.32, 0.58)
            height = rng.uniform(0.22, 0.42)
            width = rng.uniform(0.05, 0.09)
            # 3 segments along the frond, arching outward
            base_idx = len(verts)
            pts = [
                (0.0, 0.0, 0.0, width * 0.6),
                (0.45 * length, 0.65 * height, 0.0, width),
                (0.85 * length, 0.80 * height, 0.0, width * 0.55),
                (1.10 * length, 0.55 * height, 0.0, 0.005),
            ]
            # Side vector perpendicular to frond azimuth
            px, py = -sa, ca
            for si, (r_d, z_d, _, w_d) in enumerate(pts):
                cx, cy = r_d * ca, r_d * sa
                verts.append([cx - w_d * px, cy - w_d * py, z_d])
                verts.append([cx + w_d * px, cy + w_d * py, z_d])
                uvs.append([0.0, si / 3.0])
                uvs.append([1.0, si / 3.0])
            for si in range(3):
                i0 = base_idx + 2 * si
                # Double-sided triangles so fronds are visible from any angle
                faces.append([i0, i0 + 1, i0 + 2])
                faces.append([i0 + 1, i0 + 3, i0 + 2])
                faces.append([i0, i0 + 2, i0 + 1])
                faces.append([i0 + 1, i0 + 2, i0 + 3])
        names.append(_register_mesh(spec, "fern_%d" % k, verts, faces, uvs))
    return names


def build_rock_meshes(spec, rng, k=24, textured=True):
    """Build angular faceted rock meshes (5 to 28 cm) with optional UV coordinates."""
    out = []
    # Start from subdivided icosphere (subdiv=1 -> 42 verts) for clean watertight triangles
    base_v, base_f = _icosphere_verts_faces(subdiv=1)
    for i in range(k):
        size = float(rng.uniform(0.06, 0.28))
        v = base_v.copy()
        # Cleave planes for angular rock facets
        for _ in range(4):
            n_vec = rng.normal(size=3)
            n_vec /= np.linalg.norm(n_vec) + 1e-9
            d_cut = rng.uniform(0.45, 0.8)
            proj = v @ n_vec
            v = np.where((proj > d_cut)[:, None], v - (proj - d_cut)[:, None] * n_vec[None, :] * 0.85, v)
        v *= np.array([1.0, rng.uniform(0.65, 1.0), rng.uniform(0.38, 0.72)], np.float32) * size
        uvs = _sphere_uv(v) if textured else None
        name = _register_mesh(spec, "rock_%d" % i, v, base_f, uvs)
        out.append((name, size))
    return out


def build_sandbag_mesh(spec):
    """Build a rounded pillow-like sandbag mesh (~0.52 x 0.28 x 0.14 m)."""
    base_v, base_f = _icosphere_verts_faces(subdiv=2)
    v = base_v.copy()
    # Flatten top/bottom and pinch ends slightly like a filled burlap sack
    v[:, 0] *= 0.26
    v[:, 1] *= 0.14
    v[:, 2] *= 0.075
    pinch = 1.0 - 0.28 * (np.abs(v[:, 0]) / 0.26) ** 2
    v[:, 2] *= pinch
    v[:, 2] += 0.075
    return _register_mesh(spec, "sandbag", v, base_f, _sphere_uv(base_v))


def build_jersey_barrier_mesh(spec):
    """Build a 1.6m concrete Jersey barrier profile (extruded along X)."""
    # Cross-section in YZ (half-length X = 0.8m)
    prof = [
        (-0.30, 0.00), (0.30, 0.00),
        (0.30, 0.12), (0.14, 0.30),
        (0.09, 0.82), (-0.09, 0.82),
        (-0.14, 0.30), (-0.30, 0.12),
    ]
    n = len(prof)
    verts = []
    uvs = []
    for x in (-0.8, 0.8):
        for i, (y, z) in enumerate(prof):
            verts.append([x, y, z])
            uvs.append([0.0 if x < 0 else 1.0, i / n])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
    # End caps
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])
        faces.append([n, n + i, n + i + 1])
    return _register_mesh(spec, "jersey_barrier", verts, faces, uvs)
