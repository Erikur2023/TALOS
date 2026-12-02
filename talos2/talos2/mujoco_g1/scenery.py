"""Scene MuJoCo « realiste » generee depuis le monde (synthetique World ou tuile reelle RealWorld : MNT Copernicus,
OpenStreetMap, ESA WorldCover, imagerie satellite).

Deux profils :
- Simulation (`quality="sim"` ou `TALOS_DECOR=0`) : relief physique 0,5 m, boue molle, rochers, troncs de collision,
  texture 1024 px, eclairage minimal. Optimise pour la vitesse de simulation et le RL.
- Presentation (`quality="presentation"` et `decor=True`, defaut pour `TALOS_SCENE=real` / `presentation`) :
  ciel procedurale, eclairage 3 points + lanterne tactique, ombres 8K, flaques reflechissantes, maillages 3D
  organiques (coniferes, feuillus, buissons, fougeres, rochers UV, sacs de sable, tranchee amenagee).
"""
import os
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter, zoom

from . import assets3d as A

G_GROUND, G_OBST, G_DECOR = 2, 3, 4
# classes ESA WorldCover
TREE, SHRUB, GRASS, CROP, BUILT, BARE, WATER, WET = 10, 20, 30, 40, 50, 60, 80, 90
COL = {
    TREE: (62, 64, 38), SHRUB: (78, 86, 44), GRASS: (88, 108, 52), CROP: (118, 104, 68),
    BUILT: (118, 114, 106), BARE: (120, 106, 84), WATER: (36, 54, 68), WET: (58, 62, 40),
}


def _noise(rng, shape, sigma):
    """Bruit gaussien lisse de longueur de correlation sigma (pixels), norme."""
    if sigma > 3:
        f = sigma / 2.0
        small = (max(4, int(shape[0] / f) + 2), max(4, int(shape[1] / f) + 2))
        a = gaussian_filter(rng.standard_normal(small), 2.0)
        a = zoom(a, (shape[0] / small[0] * 1.0001, shape[1] / small[1] * 1.0001), order=1)[:shape[0], :shape[1]]
    else:
        a = gaussian_filter(rng.standard_normal(shape), sigma)
    return a / (a.std() + 1e-9)


def _bilinear(h, f):
    """Raffine une grille de sommets d'un facteur entier f (sommets d'origine conserves)."""
    n0, n1 = h.shape
    yi = np.linspace(0, n0 - 1, (n0 - 1) * f + 1)
    xi = np.linspace(0, n1 - 1, (n1 - 1) * f + 1)
    y0 = np.clip(np.floor(yi).astype(int), 0, n0 - 2); fy = (yi - y0)[:, None]
    x0 = np.clip(np.floor(xi).astype(int), 0, n1 - 2); fx = (xi - x0)[None, :]
    a, b = h[y0][:, x0], h[y0][:, x0 + 1]
    c, d = h[y0 + 1][:, x0], h[y0 + 1][:, x0 + 1]
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)


def _line_mask(lines, n, res, width):
    from PIL import Image, ImageDraw
    im = Image.new("L", (n, n), 0)
    dr = ImageDraw.Draw(im)
    for q in lines:
        q = np.asarray(q, float)
        if len(q) >= 2:
            dr.line([(float(x / res), float(y / res)) for x, y in q], fill=255, width=max(1, int(round(width / res))))
    return np.asarray(im) > 0


def landcover(world, n, res):
    """Classe WorldCover par cellule (res m)."""
    lc = getattr(world, "lc", None)
    if lc is not None:
        lc = np.asarray(lc)
        if lc.shape[0] != n:
            lc = zoom(lc, n / lc.shape[0], order=0)
        return lc
    rng = np.random.default_rng(60_000 + int(getattr(world, "seed", 0)))
    f = world.n / n
    td = zoom(world.tree_density, 1 / f, order=1)[:n, :n] if f != 1 else world.tree_density
    mud = zoom(world.mud.astype(float), 1 / f, order=0)[:n, :n] > 0.5 if f != 1 else world.mud
    slope = zoom(world.slope, 1 / f, order=1)[:n, :n] if f != 1 else world.slope
    lc = np.where(_noise(rng, (n, n), 30 / res) > 0.3, CROP, GRASS)
    lc = np.where(td > 0.015, TREE, lc)
    lc = np.where((td > 0.004) & (td <= 0.015), SHRUB, lc)
    lc = np.where(slope > 0.45, BARE, lc)
    lc = np.where(mud, WET, lc)
    return lc


def ground(world, relief_scale, factor=2, rough=0.02, crater_mode=None, crater_per_ha=2.0):
    """Relief physique raffine (sommets au pas res/factor) avec cratères, routes, boue creusee."""
    rng = np.random.default_rng(61_000 + int(getattr(world, "seed", 0)))
    res = world.res / factor
    h = _bilinear(world.height * relief_scale, factor)
    n = h.shape[0]
    h = h + rough * _noise(rng, h.shape, 1.0 / res)
    xs = np.arange(n) * res + world.res / 2
    X, Y = np.meshgrid(xs, xs)
    tracks = list(getattr(world, "tracks", []) or [])
    if tracks:
        road = _line_mask(tracks, n, res, 3.5)
        hs = gaussian_filter(h, 2.0 / res)
        h = np.where(road, hs - 0.03, h)
    craters = np.zeros((0, 3))
    if crater_mode == "anomalies" and len(getattr(world, "anomalies", [])):
        craters = np.asarray(world.anomalies, float)
    elif crater_per_ha > 0:
        nc = rng.poisson(crater_per_ha * world.size ** 2 / 1e4)
        craters = np.c_[rng.uniform(5, world.size - 5, (nc, 2)), rng.uniform(0.6, 1.6, nc)]
        for pt in (world.start, world.goal):
            craters = craters[np.hypot(*(craters[:, :2] - pt).T) > 8.0]
        if len(world.obst):
            dmin = np.min(np.hypot(craters[:, None, 0] - world.obst[None, :, 0], craters[:, None, 1] - world.obst[None, :, 1]), axis=1)
            craters = craters[dmin > 1.0]
        for cx, cy, r in craters:
            sl = (slice(max(0, int((cy - 2.5 * r) / res)), int((cy + 2.5 * r) / res) + 1),
                  slice(max(0, int((cx - 2.5 * r) / res)), int((cx + 2.5 * r) / res) + 1))
            rho = np.hypot(X[sl] - cx, Y[sl] - cy) / r
            d = 0.35 * r
            h[sl] += np.where(rho < 1, -d * (1 - rho ** 2), 0) + 0.12 * np.exp(-((rho - 1) / 0.4) ** 2)
    mud = _bilinear(world.mud.astype(float), factor) > 0.5
    h = np.where(mud, h - 0.04, h)
    return h, mud, craters, res                     # altitudes vraies (meme repere que world.height_at)


def ground_texture(world, lc, h, mud, craters, res_h, px=0.25, img_weight=0.55, max_px=2048, presentation=False):
    """Texture du sol (RGB) avec micro-details (brins d'herbe, litiere, gravier, boue, cratères)."""
    rng = np.random.default_rng(62_000 + int(getattr(world, "seed", 0)))
    size = world.size
    n = min(int(round(size / px)), max_px)
    px = size / n
    lcp = zoom(lc, n / lc.shape[0], order=0)[:n, :n]

    small = np.zeros(lc.shape + (3,), np.float32)
    for k, c in COL.items():
        small[lc == k] = c
    small[small.sum(-1) == 0] = COL[GRASS]
    small = np.stack([gaussian_filter(small[..., i], 1.2) for i in range(3)], -1)
    base = zoom(small, (n / lc.shape[0], n / lc.shape[1], 1), order=1)[:n, :n]

    nz = (0.45 * _noise(rng, (n, n), 6.0 / px)
          + 0.30 * _noise(rng, (n, n), 1.2 / px)
          + 0.25 * _noise(rng, (n, n), 0.25 / px)
          + 0.35 * rng.standard_normal((n, n)))
    tint = _noise(rng, (n, n), 15.0 / px)
    img = base * (1.0 + 0.14 * nz[..., None]) + np.stack([6 * tint, 10 * tint, -4 * tint], -1)

    if presentation:
        # Micro-detail photogrammetrique (Poly Haven CC0) fondu sans bordures en marches
        fg_tex = A.load_pres_texture("forrest_ground_01")
        if fg_tex is not None:
            fg_tile = A.tile_texture_to_world(fg_tex, n, size, tile_size_m=5.0)
            forest = (lcp == TREE) | (lcp == SHRUB)
            w_fg = gaussian_filter(np.where(forest, 0.58, np.where(lcp == GRASS, 0.35, 0.0)).astype(np.float32), 6.0)
            img = img * (1.0 - w_fg[..., None]) + fg_tile * w_fg[..., None]
        else:
            grain = rng.standard_normal((n, n))
            moss = np.clip(_noise(rng, (n, n), 2.5 / px) - 0.3, 0, 1)
            forest = (lcp == TREE) | (lcp == SHRUB)
            img[forest] = img[forest] * (1.0 - 0.18 * moss[forest, None]) + np.array([56, 46, 32]) * (0.18 * moss[forest, None])
            img[..., 1] += np.where((lcp == GRASS) | (lcp == SHRUB), 8.0 * grain, 0.0)
            img[..., 0] += np.where(forest, 6.0 * grain, 0.0)

    yy, xx = np.mgrid[0:n, 0:n] * px
    ang = np.pi * (0.5 + 0.5 * np.round(_noise(rng, (n, n), 40 / px)))
    furrow = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 2 * np.pi / 0.75)
    crop = lcp == CROP
    img[crop] *= (1 + 0.06 * furrow[crop])[:, None]

    hz = zoom(h, n / h.shape[0], order=1)[:n, :n]
    gy, gx = np.gradient(hz, px)
    shade = np.clip(1 + 1.15 * (-0.6 * gx + 0.5 * gy), 0.72, 1.18)
    img *= shade[..., None]

    sat = getattr(world, "img", None)
    if sat is not None:
        s = np.asarray(sat, np.float32)
        s = zoom(s, (n / s.shape[0], n / s.shape[1], 1), order=1)[:n, :n]
        img = img_weight * s * (1 + 0.08 * nz[..., None]) + (1 - img_weight) * img

    # Boue : brun sombre humide + flaques (texture photogrammetrique si dispo)
    ms = gaussian_filter(world.mud.astype(np.float32), 0.8)
    mp = (zoom(ms, n / ms.shape[0], order=1)[:n, :n] + 0.12 * _noise(rng, (n, n), 0.6 / px)) > 0.5
    puddle = mp & (_noise(rng, (n, n), 1.5 / px) > 0.95)
    wet = (1 + 0.16 * nz[mp])[:, None]
    mud_tex = A.load_pres_texture("brown_mud_02") if presentation else None
    if mud_tex is not None and mp.any():
        mud_tile = A.tile_texture_to_world(mud_tex, n, size, tile_size_m=3.5)
        img[mp] = img[mp] * 0.18 + mud_tile[mp] * 0.82 * (0.78 + 0.14 * nz[mp])[:, None]
    else:
        img[mp] = img[mp] * 0.22 + np.array([54, 40, 27]) * 0.78 * wet
    img[puddle] = img[puddle] * 0.25 + np.array([34, 36, 32]) * 0.75

    # Routes / chemins : gravier photogrammetrique, ornieres, bande herbeuse centrale
    tracks = list(getattr(world, "tracks", []) or [])
    if tracks:
        road = _line_mask(tracks, n, px, 3.2)
        rut = _line_mask(tracks, n, px, 2.2) & ~_line_mask(tracks, n, px, 1.0)
        center_strip = _line_mask(tracks, n, px, 0.75)
        grav_tex = A.load_pres_texture("bicolour_gravel") if presentation else None
        if grav_tex is not None and road.any():
            grav_tile = A.tile_texture_to_world(grav_tex, n, size, tile_size_m=3.0)
            img[road] = img[road] * 0.18 + grav_tile[road] * 0.82
        else:
            gravel = np.array([146, 136, 116]) * (1 + 0.18 * rng.standard_normal((road.sum(), 1)))
            img[road] = img[road] * 0.22 + gravel * 0.78
        img[rut & road] *= 0.74
        if presentation:
            img[center_strip] = img[center_strip] * 0.65 + np.array([76, 88, 46]) * 0.35

    # Cratères : terre retournee sombre + ejectas + bourrelet clair
    for cx, cy, r in craters:
        sl = (slice(max(0, int((cy - 2.2 * r) / px)), int((cy + 2.2 * r) / px) + 1),
              slice(max(0, int((cx - 2.2 * r) / px)), int((cx + 2.2 * r) / px) + 1))
        rho = np.hypot(xx[sl] - cx, yy[sl] - cy) / r
        sub = img[sl]
        inner, rim = rho < 1, (rho >= 1) & (rho < 1.65)
        sub[inner] = sub[inner] * 0.30 + np.array([58, 48, 38]) * 0.70 * (0.75 + 0.25 * rho[inner, None])
        sub[rim] = sub[rim] * 0.55 + np.array([136, 120, 96]) * 0.45
        if presentation:
            scorch = (rho >= 0.85) & (rho < 1.25)
            sub[scorch] *= 0.72

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img[::-1]


def _setup_lighting_and_sky(spec, world, is_pres):
    """Configure ciel, brume et eclairage (simple en sim, 3 points + atmosphère en presentation)."""
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(t)
    vis = spec.visual
    sun_dir = [-0.52, -0.35, -0.78]
    if is_pres:
        spec.add_texture(
            name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.18, 0.38, 0.70], rgb2=[0.78, 0.83, 0.88], width=512, height=512,
        )
        vis.map.fogstart, vis.map.fogend = 75, 320
        vis.rgba.fog = [0.76, 0.81, 0.87, 1.0]
        vis.rgba.haze = [0.78, 0.83, 0.88, 1.0]
        vis.quality.shadowsize = 8192
        vis.headlight.ambient = [0.16, 0.17, 0.20]
        vis.headlight.diffuse = [0.22, 0.22, 0.24]
        vis.headlight.specular = [0.05, 0.05, 0.05]
        cx, cy = world.size / 2.0, world.size / 2.0
        # 1. Soleil principal chaud (ombres portees nettes)
        spec.worldbody.add_light(
            pos=[cx + 90, cy + 60, 140], dir=sun_dir,
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[1.05, 0.92, 0.76], specular=[0.42, 0.38, 0.30],
            ambient=[0.08, 0.08, 0.10], castshadow=True,
        )
        # 2. Lumiere de ciel froide (debouchage des ombres)
        spec.worldbody.add_light(
            pos=[cx - 80, cy - 60, 120], dir=[0.50, 0.42, -0.75],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.28, 0.36, 0.48], specular=[0.04, 0.05, 0.07],
            castshadow=False,
        )
        # 3. Rim light rasante (separation des silhouettes)
        spec.worldbody.add_light(
            pos=[cx, cy + 100, 50], dir=[0.25, -0.82, -0.35],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.22, 0.20, 0.18], specular=[0.10, 0.10, 0.08],
            castshadow=False,
        )
    else:
        spec.add_texture(
            name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.42, 0.58, 0.78], rgb2=[0.78, 0.82, 0.86], width=256, height=256,
        )
        vis.map.fogstart, vis.map.fogend = 60, 260
        vis.rgba.fog = [0.70, 0.75, 0.80, 1]
        vis.rgba.haze = [0.74, 0.79, 0.84, 1]
        vis.quality.shadowsize = 2048
        vis.headlight.ambient = [0.32, 0.32, 0.32]
        vis.headlight.diffuse = [0.35, 0.35, 0.35]
        spec.worldbody.add_light(
            pos=[world.size / 2, world.size / 2, 120], dir=[0.45, 0.3, -1],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.85, 0.82, 0.74], castshadow=True,
        )


def _add_puddles(spec, world, craters, corridor, hz, rng):
    """Ajoute des flaques d'eau reflechissantes dans la boue et le fond des cratères."""
    from .scene import corridor_mask
    spec.add_material(
        name="puddle", rgba=[0.10, 0.14, 0.13, 0.86],
        specular=0.95, shininess=0.85, reflectance=0.45,
    )
    n_puddles = 0
    # Flaques dans les cratères
    for cx, cy, r in craters[:15]:
        if r >= 0.8:
            z = hz(cx, cy) + 0.03
            pr = float(r * 0.45)
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[pr, 0.008, 0],
                pos=[cx, cy, z], material="puddle", group=G_DECOR, contype=0, conaffinity=0,
            )
            n_puddles += 1
    # Flaques dans les zones de boue pres du corridor
    ii, jj = np.nonzero(world.mud)
    if len(ii):
        xy = np.c_[(jj + 0.5) * world.res, (ii + 0.5) * world.res]
        xy = xy[corridor_mask(xy, corridor, 10.0)]
        if len(xy):
            idx = rng.choice(len(xy), size=min(28, len(xy)), replace=False)
            for x, y in xy[idx]:
                z = hz(x, y) + 0.022
                rx, ry = float(rng.uniform(0.25, 0.50)), float(rng.uniform(0.22, 0.45))
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rx, ry, 0.006],
                    pos=[x, y, z], euler=[0, 0, float(rng.uniform(0, np.pi))],
                    material="puddle", group=G_DECOR, contype=0, conaffinity=0,
                )
                n_puddles += 1
    return n_puddles


def _add_start_marker(spec, world, hz):
    """Zone de depart tactique legere (4 jalons discrets a embout reflechissant)."""
    sx, sy = float(world.start[0]), float(world.start[1])
    spec.add_material(name="stake_mat", rgba=[0.20, 0.22, 0.18, 1], specular=0.2)
    spec.add_material(name="beacon_amber", rgba=[0.95, 0.65, 0.15, 1], emission=0.45)
    for ang in (0.78, 2.36, 3.93, 5.50):
        bx, by = sx + 1.15 * np.cos(ang), sy + 1.15 * np.sin(ang)
        bz = hz(bx, by)
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.018, 0.10, 0],
            pos=[bx, by, bz + 0.10], material="stake_mat", group=G_DECOR, contype=0, conaffinity=0,
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.020, 0.025, 0],
            pos=[bx, by, bz + 0.21], material="beacon_amber", group=G_DECOR, contype=0, conaffinity=0,
        )


def _add_trench_outpost(spec, world, hz, rng, ph_models=None):
    """Tranchee tactique detaillee : caillebotis bois, sacs de sable, abri tole, caisses/barils CC0, lanterne."""
    tr = getattr(world, "trench", np.zeros((0, 2)))
    if len(tr) < 2:
        return
    ph_models = ph_models or {}
    spec.add_material(name="crate_olive", rgba=[0.24, 0.30, 0.18, 1], specular=0.15)
    spec.add_material(name="med_accent", rgba=[0.78, 0.18, 0.14, 1], specular=0.2)
    spec.add_material(name="lantern_glow", rgba=[1.0, 0.72, 0.28, 1], emission=1.0)

    mid_idx = max(0, len(tr) // 2 - 1)
    for si, (a, b) in enumerate(zip(tr[:-1], tr[1:])):
        c = (a + b) / 2.0
        L = float(np.hypot(*(b - a)))
        yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        ca, sa = np.cos(yaw), np.sin(yaw)
        nx, ny = -sa, ca  # normale au segment
        zc = hz(*c)
        # Fond sombre de tranchee
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2 + 0.5, 0.58, 0.04],
            pos=[c[0], c[1], zc + 0.02], euler=[0, 0, yaw],
            material="trench", group=G_DECOR, contype=0, conaffinity=0,
        )
        # Caillebotis en bois le long du fond
        n_slats = max(2, int(L / 0.35))
        for k in range(n_slats):
            t_s = -L / 2 + (k + 0.5) * L / n_slats
            px, py = c[0] + t_s * ca, c[1] + t_s * sa
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.11, 0.42, 0.02],
                pos=[px, py, hz(px, py) + 0.055], euler=[0, 0, yaw],
                material="wood", group=G_DECOR, contype=0, conaffinity=0,
            )
        # Parapets de sacs de sable empiles (2 rangees sur chaque bord)
        n_bags = max(2, int(L / 0.52))
        for side in (-1.0, 1.0):
            for row in range(2):
                for bi in range(n_bags):
                    t_b = -L / 2 + (bi + 0.5 + 0.25 * row) * L / n_bags
                    bx = c[0] + t_b * ca + side * 0.72 * nx + rng.uniform(-0.02, 0.02)
                    by = c[1] + t_b * sa + side * 0.72 * ny + rng.uniform(-0.02, 0.02)
                    bz = hz(bx, by) + 0.02 + row * 0.125
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="sandbag",
                        pos=[bx, by, bz], euler=[0, 0, yaw + float(rng.uniform(-0.08, 0.08))],
                        material="burlap", group=G_DECOR, contype=0, conaffinity=0,
                    )
        # Abri couvert + caisses de ravitaillement + lanterne sur le segment central
        if si == mid_idx:
            # 4 poteaux en bois + toit en tole ondulee
            for sx_off in (-0.9, 0.9):
                for sy_off in (-0.65, 0.65):
                    px = c[0] + sx_off * ca + sy_off * nx
                    py = c[1] + sx_off * sa + sy_off * ny
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.045, 0.58, 0],
                        pos=[px, py, hz(px, py) + 0.58], material="wood",
                        group=G_DECOR, contype=0, conaffinity=0,
                    )
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.15, 0.85, 0.03],
                pos=[c[0], c[1], zc + 1.24], euler=[0.08, 0.0, yaw],
                material="metal", group=G_DECOR, contype=0, conaffinity=0,
            )
            # Caisses de ravitaillement + kit medical + baril (modeles CC0 Poly Haven si dispo)
            crate_parts = ph_models.get("old_military_crate")
            ammo_parts = ph_models.get("ammo_box")
            barrel_parts = ph_models.get("Barrel_01")
            if crate_parts:
                kx, ky = c[0] - 0.35 * ca - 0.05 * nx, c[1] - 0.35 * sa - 0.05 * ny
                A.place_pres_model(spec, crate_parts, [kx, ky, hz(kx, ky) + 0.06], [0, 0, yaw + 0.15], group=G_DECOR)
            else:
                kx, ky = c[0] - 0.4 * ca, c[1] - 0.4 * sa
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.24, 0.18, 0.16],
                    pos=[kx, ky, hz(kx, ky) + 0.22], euler=[0, 0, yaw],
                    material="crate_olive", group=G_DECOR, contype=0, conaffinity=0,
                )
            if ammo_parts:
                ax2, ay2 = c[0] + 0.38 * ca + 0.15 * nx, c[1] + 0.38 * sa + 0.15 * ny
                A.place_pres_model(spec, ammo_parts, [ax2, ay2, hz(ax2, ay2) + 0.06], [0, 0, yaw - 0.3], group=G_DECOR)
            if barrel_parts:
                bx2, by2 = c[0] + 1.15 * ca - 0.55 * nx, c[1] + 1.15 * sa - 0.55 * ny
                A.place_pres_model(spec, barrel_parts, [bx2, by2, hz(bx2, by2) + 0.01], [0, 0, 0.4], group=G_DECOR)
            # Antenne radio + lanterne tactique chaude
            ax, ay = c[0] - 0.85 * ca + 0.6 * nx, c[1] - 0.85 * sa + 0.6 * ny
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 1.35, 0],
                pos=[ax, ay, hz(ax, ay) + 1.35], material="metal",
                group=G_DECOR, contype=0, conaffinity=0,
            )
            lx, ly, lz = c[0], c[1], zc + 1.12
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.06, 0, 0],
                pos=[lx, ly, lz], material="lantern_glow",
                group=G_DECOR, contype=0, conaffinity=0,
            )
            spec.worldbody.add_light(
                pos=[lx, ly, lz], type=mujoco.mjtLightType.mjLIGHT_POINT,
                diffuse=[1.35, 0.82, 0.32], attenuation=[1.0, 0.22, 0.06], castshadow=False,
            )


def dress(spec, world, corridor_path, relief_scale=1.0, buffer_m=30.0, tree_height=5.0,
          crater_mode=None, decor=True, quality="presentation"):
    """Ajoute sol, vegetation, rochers, boue, ruines et props a spec."""
    from .scene import corridor_mask
    is_pres = bool(decor) and (quality == "presentation")
    rng = np.random.default_rng(63_000 + int(getattr(world, "seed", 0)))
    corridor = np.asarray(corridor_path, float)

    _setup_lighting_and_sky(spec, world, is_pres)

    # ---- sol physique ----
    h, mud, craters, res = ground(
        world, relief_scale, crater_mode=crater_mode,
        crater_per_ha=float(os.environ.get("TALOS_CRATERS_HA", "2.0")),
    )
    n = h.shape[0]
    lc = landcover(world, int(world.size / world.res), world.res)
    tex = ground_texture(
        world, lc, h, mud, craters, res,
        px=0.06 if is_pres else (0.15 if decor else 0.6),
        max_px=4096 if is_pres else (2048 if decor else 1024),
        presentation=is_pres,
    )
    A.add_tex(spec, "ground", tex, specular=0.06 if is_pres else 0.1, shininess=0.03)
    # MuJoCo ramene les donnees du hfield a [0, 1] (min -> 0) : on encode h - hmin et on pose le geom a z = hmin,
    # pour que le sol physique reste a l'altitude de world.height_at (tuiles reelles sous 0 m, crateres).
    hmin = float(h.min())
    span = float(h.max()) - hmin + 1e-3
    hf = spec.add_hfield(name="terrain", nrow=n, ncol=n, size=[(n - 1) / 2 * res, (n - 1) / 2 * res, span, 1.0])
    hf.userdata = ((h - hmin) / span).astype(np.float32).ravel().tolist()
    c0 = world.res / 2 + (n - 1) / 2 * res
    spec.worldbody.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", pos=[c0, c0, hmin],
        material="ground", group=G_GROUND, friction=[0.9, 0.005, 0.0001],
    )

    def hz(x, y):
        fx, fy = (x - world.res / 2) / res, (y - world.res / 2) / res
        j, i = int(np.clip(np.floor(fx), 0, n - 2)), int(np.clip(np.floor(fy), 0, n - 2))
        ax, ay = fx - j, fy - i
        return float((1 - ay) * ((1 - ax) * h[i, j] + ax * h[i, j + 1]) + ay * ((1 - ax) * h[i + 1, j] + ax * h[i + 1, j + 1]))

    # ---- materiaux ----
    bark_im = A.load_pres_texture("bark_brown_02") if is_pres else None
    A.add_tex(spec, "bark", bark_im if bark_im is not None else A.tex_bark(rng, 256 if is_pres else 128), repeat=(1, 3), specular=0.05)
    A.add_tex(spec, "stone", A.tex_stone(rng, 256 if is_pres else 128), repeat=(2, 2), specular=0.08)
    leaf_cols = [(44, 72, 28), (58, 86, 34), (36, 58, 28), (74, 90, 40), (32, 52, 30), (92, 84, 38)]
    for i, c in enumerate(leaf_cols):
        A.add_tex(spec, "leaf%d" % i, A.tex_leaves(rng, 256 if is_pres else 128, base=c), repeat=(2, 2), specular=0.06)
    if is_pres:
        A.add_tex(spec, "wood", A.tex_wood(rng, 256), repeat=(2, 2), specular=0.08)
        A.add_tex(spec, "burlap", A.tex_burlap(rng, 128), repeat=(1, 1), specular=0.04)
        metal_im = A.load_pres_texture("corrugated_iron_02")
        A.add_tex(spec, "metal", metal_im if metal_im is not None else A.tex_metal_corrugated(rng, 128), repeat=(2, 2), specular=0.45, shininess=0.4)
        spec.add_material(name="rock", textures=["", "stone_t"], texrepeat=[2, 2], rgba=[0.92, 0.90, 0.86, 1], specular=0.12)
    else:
        spec.add_material(name="rock", rgba=[0.50, 0.47, 0.42, 1], specular=0.05)
    spec.add_material(name="mudpad", rgba=[0.3, 0.24, 0.18, 0.0])
    spec.add_material(name="anomaly", rgba=[0.32, 0.30, 0.28, 1])
    spec.add_material(name="trench", rgba=[0.14, 0.11, 0.08, 1])

    # ---- maillages proceduraux + assets CC0 Poly Haven (presentation) ----
    ph_models = {}
    if is_pres:
        conifer_meshes = A.build_conifer_meshes(spec, rng, n_variants=5)
        crown_meshes = A.build_deciduous_meshes(spec, rng, n_variants=5)
        bush_meshes = A.build_bush_meshes(spec, rng, n_variants=4)
        fern_meshes = A.build_fern_meshes(spec, rng, n_variants=3)
        A.build_sandbag_mesh(spec)
        A.build_jersey_barrier_mesh(spec)
        for mid, sc in [
            ("old_military_crate", 0.60), ("ammo_box", 1.30), ("Barrel_01", 1.0),
            ("concrete_road_barrier", 1.0), ("tree_stump_01", 0.65), ("dead_tree_trunk_02", 0.65),
            ("boulder_01", 0.50), ("namaqualand_boulder_02", 0.45), ("namaqualand_boulder_03", 0.35),
            ("fern_02", 0.55),
        ]:
            parts = A.register_pres_model(spec, mid, scale=sc)
            if parts:
                ph_models[mid] = parts

    # ---- obstacles verite (arbres, murs, anomalies) pres du couloir ----
    keep = corridor_mask(world.obst[:, :2], corridor, buffer_m)
    ids = np.flatnonzero(keep)
    kinds = np.asarray(world.obst_kind)
    n_trees = len(world.trees)
    tree_h = getattr(world, "tree_h", None)
    decor_near = corridor_mask(world.obst[:, :2], corridor, buffer_m) if decor else np.zeros(len(world.obst), bool)
    made = []

    for k in ids:
        x, y, r = world.obst[k]
        if crater_mode == "anomalies" and kinds[k] == 1:
            continue
        made.append(k)
        z0 = hz(x, y)
        is_tree = k < n_trees and kinds[k] == 0
        is_wall = (not is_tree) and kinds[k] == 0

        if is_tree:
            H = float(tree_h[k]) if tree_h is not None else rng.uniform(9, 17)
            trunk = min(max(2.5, 0.45 * H), tree_height + 2)
            spec.worldbody.add_geom(
                name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[r, trunk / 2 + 0.3, 0], pos=[x, y, z0 + trunk / 2 - 0.3],
                material="bark", group=G_OBST,
            )
            if decor_near[k]:
                if H > trunk + 0.5:
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.72 * r, 0, 0],
                        fromto=[x, y, z0 + trunk - 0.4, x, y, z0 + 0.85 * H],
                        material="bark", group=G_DECOR, contype=0, conaffinity=0,
                    )
                conifer = rng.random() < 0.35
                mat = "leaf%d" % rng.integers(len(leaf_cols))
                if is_pres:
                    # Racines apparentes a la base du tronc
                    for ri in range(3):
                        az = rng.uniform(0, 2 * np.pi)
                        spec.worldbody.add_geom(
                            type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[max(0.05, 0.42 * r), 0, 0],
                            fromto=[x, y, z0 + 0.25, x + 2.1 * r * np.cos(az), y + 2.1 * r * np.sin(az), z0 - 0.08],
                            material="bark", group=G_DECOR, contype=0, conaffinity=0,
                        )
                    if conifer:
                        # Maillage de conifere pleine echelle + 2e etage si grand arbre
                        base_z = z0 + 0.24 * H
                        mn = conifer_meshes[int(rng.integers(len(conifer_meshes)))]
                        spec.worldbody.add_geom(
                            type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn,
                            pos=[x, y, base_z], euler=[0, 0, float(rng.uniform(0, 2 * np.pi))],
                            material=mat, group=G_DECOR, contype=0, conaffinity=0,
                        )
                        if H > 12.5:
                            mn2 = conifer_meshes[int(rng.integers(len(conifer_meshes)))]
                            spec.worldbody.add_geom(
                                type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn2,
                                pos=[x, y, base_z + 0.25 * H], euler=[0, 0, float(rng.uniform(0, 2 * np.pi))],
                                material=mat, group=G_DECOR, contype=0, conaffinity=0,
                            )
                    else:
                        # Branches maitresses + houppier organique pleine echelle
                        base_z = z0 + 0.34 * H
                        for _ in range(3):
                            az = rng.uniform(0, 2 * np.pi)
                            spec.worldbody.add_geom(
                                type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[max(0.04, 0.35 * r), 0, 0],
                                fromto=[x, y, base_z, x + 1.3 * np.cos(az), y + 1.3 * np.sin(az), base_z + 0.22 * H],
                                material="bark", group=G_DECOR, contype=0, conaffinity=0,
                            )
                        mn = crown_meshes[int(rng.integers(len(crown_meshes)))]
                        cz = z0 + 0.68 * H
                        spec.worldbody.add_geom(
                            type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn,
                            pos=[x, y, cz], euler=[0, 0, float(rng.uniform(0, 2 * np.pi))],
                            material=mat, group=G_DECOR, contype=0, conaffinity=0,
                        )
                else:
                    # Fallback decor leger
                    base = 0.3 * H
                    if conifer:
                        for s_ in range(5):
                            f = s_ / 4.0
                            rr = (0.22 * H) * (1.0 - 0.8 * f) + 0.3
                            spec.worldbody.add_geom(
                                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr, 0.12 * H],
                                pos=[x, y, z0 + base + f * (H - base) * 0.92],
                                material=mat, group=G_DECOR, contype=0, conaffinity=0,
                            )
                    else:
                        crown = np.clip(0.22 * H, 1.5, 4.5)
                        cz = z0 + base + 0.55 * (H - base)
                        for _ in range(6):
                            off = rng.normal(0, 1, 3) * np.array([0.55 * crown, 0.55 * crown, 0.35 * (H - base)])
                            rr = crown * rng.uniform(0.4, 0.65)
                            spec.worldbody.add_geom(
                                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr, rr * 0.85],
                                pos=[x + off[0], y + off[1], cz + off[2]],
                                material=mat, group=G_DECOR, contype=0, conaffinity=0,
                            )
        elif is_wall:
            hw = rng.uniform(0.6, 2.4)
            yaw_w = float(rng.uniform(0, np.pi))
            spec.worldbody.add_geom(
                name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=[r, r, hw / 2 + 0.2],
                pos=[x, y, z0 + hw / 2 - 0.2], euler=[0, 0, yaw_w], material="stone", group=G_OBST,
            )
            if is_pres:
                # Ruine ebrechee + gravats au pied
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX, size=[r * 0.55, r * 0.7, 0.25],
                    pos=[x + 0.25 * r, y, z0 + hw + 0.05], euler=[0.1, -0.08, yaw_w],
                    material="stone", group=G_DECOR, contype=0, conaffinity=0,
                )
        else:
            hgt = 1.6
            spec.worldbody.add_geom(
                name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hgt / 2 + 0.5, 0],
                pos=[x, y, z0 + hgt / 2 - 0.5], material="anomaly", group=G_OBST,
            )
            if is_pres:
                # Habillage obstacle tactique (barriere beton CC0 Poly Haven si dispo)
                yaw_a = float(rng.uniform(0, np.pi))
                if "concrete_road_barrier" in ph_models:
                    A.place_pres_model(spec, ph_models["concrete_road_barrier"], [x, y, z0 - 0.02], [0, 0, yaw_a], group=G_DECOR)
                else:
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="jersey_barrier",
                        pos=[x, y, z0 - 0.02], euler=[0, 0, yaw_a],
                        material="stone", group=G_DECOR, contype=0, conaffinity=0,
                    )

    # ---- buissons, fougeres, troncs couches (presentation) ----
    nbush, nfern = 0, 0
    if decor:
        n_lc = lc.shape[0]
        cand = rng.uniform(0, world.size, (7000, 2))
        cls = lc[np.clip((cand[:, 1] / world.res).astype(int), 0, n_lc - 1), np.clip((cand[:, 0] / world.res).astype(int), 0, n_lc - 1)]
        tr_pts = getattr(world, "trench", np.zeros((0, 2)))
        no_prop = lambda pts: (corridor_mask(pts, tr_pts, 2.2) if len(tr_pts) >= 2 else np.zeros(len(pts), bool)) | (
            np.hypot(*(pts - np.asarray(world.start)).T) < 1.8
        )
        p = np.select([cls == SHRUB, cls == TREE, cls == GRASS, cls == WET], [0.9, 0.38, 0.06, 0.28], 0.01)
        sel_b = cand[(rng.random(len(cand)) < p) & corridor_mask(cand, corridor, 18.0) & ~no_prop(cand)]
        for x, y in sel_b[:450]:
            z0 = hz(x, y)
            mat = "leaf%d" % rng.integers(len(leaf_cols))
            if is_pres:
                mn = bush_meshes[int(rng.integers(len(bush_meshes)))]
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn,
                    pos=[x, y, z0 + 0.12], euler=[0, 0, float(rng.uniform(0, 2 * np.pi))],
                    material=mat, group=G_DECOR, contype=0, conaffinity=0,
                )
            else:
                for _ in range(3):
                    rr = rng.uniform(0.25, 0.6)
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr * rng.uniform(0.8, 1.2), rr * 0.75],
                        pos=[x + rng.normal(0, 0.3), y + rng.normal(0, 0.3), z0 + rr * 0.55],
                        material=mat, group=G_DECOR, contype=0, conaffinity=0,
                    )
            nbush += 1

        if is_pres:
            # Fougeres et touffes d'herbes hautes pres de l'itineraire
            cand_f = rng.uniform(0, world.size, (9000, 2))
            cls_f = lc[np.clip((cand_f[:, 1] / world.res).astype(int), 0, n_lc - 1), np.clip((cand_f[:, 0] / world.res).astype(int), 0, n_lc - 1)]
            pf = np.select([cls_f == GRASS, cls_f == SHRUB, cls_f == TREE, cls_f == WET], [0.45, 0.65, 0.40, 0.50], 0.05)
            sel_f = cand_f[(rng.random(len(cand_f)) < pf) & corridor_mask(cand_f, corridor, 11.0) & ~no_prop(cand_f)]
            for i_f, (x, y) in enumerate(sel_f[:650]):
                if i_f % 4 == 0 and "fern_02" in ph_models:
                    A.place_pres_model(spec, ph_models["fern_02"], [x, y, hz(x, y) - 0.02], [0, 0, float(rng.uniform(0, 2 * np.pi))], group=G_DECOR)
                else:
                    mn = fern_meshes[int(rng.integers(len(fern_meshes)))]
                    mat = "leaf%d" % rng.integers(len(leaf_cols))
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn,
                        pos=[x, y, hz(x, y) - 0.02], euler=[0, 0, float(rng.uniform(0, 2 * np.pi))],
                        material=mat, group=G_DECOR, contype=0, conaffinity=0,
                    )
                nfern += 1
            # Souches, troncs couches et gros rochers photogrammetriques CC0
            tree_spots = cand[(cls == TREE) & corridor_mask(cand, corridor, 14.0) & ~no_prop(cand)]
            for x, y in tree_spots[:40]:
                z0 = hz(x, y)
                if rng.random() < 0.55 and "tree_stump_01" in ph_models:
                    A.place_pres_model(spec, ph_models["tree_stump_01"], [x, y, z0 - 0.03], [0, 0, float(rng.uniform(0, 2 * np.pi))], group=G_DECOR)
                elif "dead_tree_trunk_02" in ph_models:
                    A.place_pres_model(spec, ph_models["dead_tree_trunk_02"], [x, y, z0 - 0.04], [0, 0, float(rng.uniform(0, 2 * np.pi))], group=G_DECOR)
            boulder_keys = [k for k in ("boulder_01", "namaqualand_boulder_02", "namaqualand_boulder_03") if k in ph_models]
            if boulder_keys:
                rock_spots = cand[corridor_mask(cand, corridor, 14.0) & ~no_prop(cand)]
                for x, y in rock_spots[:24]:
                    bk = boulder_keys[int(rng.integers(len(boulder_keys)))]
                    A.place_pres_model(spec, ph_models[bk], [x, y, hz(x, y) - 0.05], [0, 0, float(rng.uniform(0, 2 * np.pi))], group=G_DECOR)

    # ---- rochers physiques pres de l'itineraire ----
    rock_names = A.build_rock_meshes(spec, rng, k=24, textured=is_pres)
    cand = rng.uniform(0, world.size, (20000, 2))
    cand = cand[corridor_mask(cand, corridor, 7.0)]
    n_lc = lc.shape[0]
    cls = lc[np.clip((cand[:, 1] / world.res).astype(int), 0, n_lc - 1), np.clip((cand[:, 0] / world.res).astype(int), 0, n_lc - 1)]
    dens = np.select([cls == BARE, cls == TREE, cls == SHRUB, cls == BUILT, cls == CROP], [0.12, 0.05, 0.04, 0.08, 0.01], 0.02)
    if len(craters):
        dc = np.min(np.hypot(cand[:, None, 0] - craters[None, :, 0], cand[:, None, 1] - craters[None, :, 1]) / craters[None, :, 2], axis=1)
        dens = dens + np.where(dc < 2.0, 0.2, 0.0)
    area = 20000 / world.size ** 2
    cand = cand[rng.random(len(cand)) < dens / area]
    for i, (x, y) in enumerate(cand[:400]):
        name, s = rock_names[int(rng.integers(len(rock_names)))]
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        spec.worldbody.add_geom(
            name="rock_g%d" % i, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
            pos=[x, y, hz(x, y) + 0.1 * s], quat=q.tolist(), material="rock", group=G_GROUND,
            friction=[0.8, 0.005, 0.0001],
        )
    nrock = min(len(cand), 400)

    # ---- boue : dalles molles et glissantes ----
    ii, jj = np.nonzero(world.mud)
    xy = np.c_[(jj + 0.5) * world.res, (ii + 0.5) * world.res]
    sel = corridor_mask(xy, corridor, 10.0) if len(xy) else np.zeros(0, bool)
    nmud = 0
    for x, y in xy[sel][:1500]:
        z = hz(x, y)
        gx = hz(x + 0.5, y) - hz(x - 0.5, y)
        gy = hz(x, y + 0.5) - hz(x, y - 0.5)
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.52, 0.52, 0.03], pos=[x, y, z + 0.04 - 0.03],
            euler=[float(np.arctan(gy)), float(-np.arctan(gx)), 0.0], material="mudpad", group=G_GROUND,
            friction=[0.45, 0.005, 0.0001], solref=[0.05, 1.0], solimp=[0.5, 0.95, 0.05, 0.5, 2],
            contype=2, conaffinity=0,          # boue : seuls les pieds (conaffinity bit 2, quad.py) la touchent ;
                                               # sinon les tibias accrochaient le bord des dalles et le Go2 tombait
        )
        nmud += 1

    # ---- flaques reflechissantes + zone depart + tranchee hero ----
    npuddles = 0
    if is_pres:
        npuddles = _add_puddles(spec, world, craters, corridor, hz, rng)
        _add_start_marker(spec, world, hz)
        _add_trench_outpost(spec, world, hz, rng, ph_models=ph_models)
    else:
        tr = getattr(world, "trench", np.zeros((0, 2)))
        for a, b in zip(tr[:-1], tr[1:]):
            c, L = (a + b) / 2, float(np.hypot(*(b - a)))
            yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2 + 0.6, 0.6, 0.05],
                pos=[c[0], c[1], hz(*c) + 0.03], euler=[0, 0, yaw],
                material="trench", group=G_DECOR, contype=0, conaffinity=0,
            )

    stats = {
        "quality": "presentation" if is_pres else "sim",
        "hfield_res_m": res,
        "rocks": nrock,
        "mud_pads": nmud,
        "bushes": nbush,
        "ferns": nfern,
        "puddles": npuddles,
        "craters_carved": int(len(craters)),
    }
    hmud = _bilinear(world.mud.astype(float), 2) > 0.5

    def surface(x, y):
        fx, fy = (x - world.res / 2) / res, (y - world.res / 2) / res
        j, i = int(np.clip(round(fx), 0, n - 1)), int(np.clip(round(fy), 0, n - 1))
        return hz(x, y) + (0.04 if hmud[i, j] else 0.0)

    stats["_surface"] = surface
    return np.array(made, int), stats
