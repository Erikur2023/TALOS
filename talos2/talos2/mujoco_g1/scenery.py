"""Scene MuJoCo « realiste » generee depuis le monde (synthetique World ou tuile reelle RealWorld : MNT Copernicus,
OpenStreetMap, ESA WorldCover, imagerie satellite). Meme principe que les convertisseurs OSM -> 3D (OSM2World,
Blender-OSM : couches cartographiques -> geometrie), ecrit ici directement en scene PHYSIQUE MuJoCo.

Ce qui est simule physiquement (et pas seulement dessine) :
- sol : relief raffine a 0,5 m (interpolation bilineaire du MNT), micro-rugosite, cratères d'obus creuses (cuvette
  + bourrelet), routes et chemins aplanis ;
- boue : dalles molles et glissantes (contact souple, frottement 0,45) posees dans le sol creuse de 4 cm : les pieds
  s'enfoncent et glissent ;
- rochers : polyedres convexes aleatoires (5 a 25 cm) sur lesquels le robot peut trebucher ;
- arbres : le tronc est la boite de collision exacte (meme rayon que la verite terrain de la navigation) ;
- ruines : murs de pierre le long des batiments OSM.
Dessine seulement (sans collision) : feuillage, buissons, texture du sol.

ASSUMPTIONS (hypotheses, a affiner) : profondeur des cratères 0,35 x rayon, bourrelet 12 cm ; boue : contact
solref (0,05 ; 1), solimp (0,5 ; 0,95 ; 0,05), frottement 0,45 ; rugosite 2 cm ; densites de rochers par type de sol.
Activation : TALOS_SCENE=real (sinon scene historique : hfield 1 m + cylindres)."""
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter, zoom

G_GROUND, G_OBST, G_DECOR = 2, 3, 4
# classes ESA WorldCover
TREE, SHRUB, GRASS, CROP, BUILT, BARE, WATER, WET = 10, 20, 30, 40, 50, 60, 80, 90
COL = {TREE: (70, 66, 42), SHRUB: (86, 90, 50), GRASS: (92, 110, 56), CROP: (122, 106, 74), BUILT: (122, 118, 108),
       BARE: (124, 110, 88), WATER: (40, 58, 70), WET: (66, 68, 46)}


def _noise(rng, shape, sigma):
    """Bruit gaussien lisse de longueur de correlation sigma (pixels), norme. Grandes echelles : calcule en petit puis
    agrandi (meme aspect, cout ~ constant)."""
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
    """Classe WorldCover par cellule (res m). Tuile reelle : couche lc fournie ; monde synthetique : deduite
    (foret si arbres, boue -> zone humide, forte pente -> sol nu, sinon prairie / champs selon un bruit)."""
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
    """Relief physique raffine (sommets au pas res/factor) avec cratères, routes, boue creusee.
    Retourne (h, mud_mask_fin, craters) ; h[i, j] = hauteur au point (j, i) * pas + res/2."""
    rng = np.random.default_rng(61_000 + int(getattr(world, "seed", 0)))
    res = world.res / factor
    h = _bilinear(world.height * relief_scale, factor)
    n = h.shape[0]
    # micro-rugosite (2 cm, longueur de correlation ~1 m)
    h = h + rough * _noise(rng, h.shape, 1.0 / res)
    xs = (np.arange(n) * res + world.res / 2)
    X, Y = np.meshgrid(xs, xs)
    # routes / chemins : lissage transversal (lit de route plat)
    tracks = list(getattr(world, "tracks", []) or [])
    if tracks:
        road = _line_mask(tracks, n, res, 3.5)
        hs = gaussian_filter(h, 2.0 / res)
        h = np.where(road, hs - 0.03, h)
    # cratères d'obus (tuile reelle : anomalies = cratères ; monde synthetique : aucun creuse)
    craters = np.zeros((0, 3))
    if crater_mode == "anomalies" and len(getattr(world, "anomalies", [])):
        craters = np.asarray(world.anomalies, float)
    elif crater_per_ha > 0:                  # monde synthetique : trous d'obus NON cartographies (danger inconnu)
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
    # boue : sol creuse de 4 cm sous les dalles molles
    mud = _bilinear(world.mud.astype(float), factor) > 0.5
    h = np.where(mud, h - 0.04, h)
    return h - min(0.0, float(h.min())), mud, craters, res


def ground_texture(world, lc, h, mud, craters, res_h, px=0.25, img_weight=0.55, max_px=2048):
    """Texture du sol (RGB, une image pour tout le terrain) : couleur par type de sol + bruit multi-echelle + sillons
    des champs + ombrage de pente + boue humide + routes + cratères ; imagerie satellite melangee si disponible."""
    rng = np.random.default_rng(62_000 + int(getattr(world, "seed", 0)))
    size = world.size
    n = int(round(size / px))
    n = min(n, max_px)
    px = size / n
    lcp = zoom(lc, n / lc.shape[0], order=0)[:n, :n]
    # couleurs par classe calculees a la resolution de la couche (1 m), adoucies (frontieres sans marches), agrandies
    small = np.zeros(lc.shape + (3,), np.float32)
    for k, c in COL.items():
        small[lc == k] = c
    small[small.sum(-1) == 0] = COL[GRASS]
    small = np.stack([gaussian_filter(small[..., i], 1.2) for i in range(3)], -1)
    base = zoom(small, (n / lc.shape[0], n / lc.shape[1], 1), order=1)[:n, :n]
    # bruit multi-echelle (taches de couleur, herbe, feuilles)
    nz = (0.5 * _noise(rng, (n, n), 6 / px) + 0.3 * _noise(rng, (n, n), 1.2 / px) + 0.25 * _noise(rng, (n, n), 0.25 / px)
          + 0.3 * rng.standard_normal((n, n)))
    tint = _noise(rng, (n, n), 15 / px)
    img = base * (1 + 0.12 * nz[..., None]) + np.stack([6 * tint, 9 * tint, -3 * tint], -1)
    # sillons des champs (orientation par parcelle de ~80 m)
    yy, xx = np.mgrid[0:n, 0:n] * px
    ang = np.pi * (0.5 + 0.5 * np.round(_noise(rng, (n, n), 40 / px)))
    furrow = np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 2 * np.pi / 0.75)
    crop = lcp == CROP
    img[crop] *= (1 + 0.06 * furrow[crop])[:, None]
    # ombrage de pente (soleil au nord-ouest)
    hz = zoom(h, n / h.shape[0], order=1)[:n, :n]
    gy, gx = np.gradient(hz, px)
    shade = np.clip(1 + 1.0 * (-0.6 * gx + 0.5 * gy), 0.75, 1.15)
    img *= shade[..., None]
    # imagerie satellite reelle (si tuile reelle) : vraie disposition des champs, haies, chemins
    sat = getattr(world, "img", None)
    if sat is not None:
        s = np.asarray(sat, np.float32)
        s = zoom(s, (n / s.shape[0], n / s.shape[1], 1), order=1)[:n, :n]
        img = img_weight * s * (1 + 0.08 * nz[..., None]) + (1 - img_weight) * img
    # boue : brun sombre humide avec flaques
    ms = gaussian_filter(world.mud.astype(np.float32), 0.8)                # contour adouci et irregulier
    mp = (zoom(ms, n / ms.shape[0], order=1)[:n, :n] + 0.12 * _noise(rng, (n, n), 0.6 / px)) > 0.5
    puddle = mp & (_noise(rng, (n, n), 1.5 / px) > 1.0)
    wet = (1 + 0.15 * nz[mp])[:, None]
    img[mp] = img[mp] * 0.25 + np.array([58, 44, 30]) * 0.75 * wet
    img[puddle] = img[puddle] * 0.3 + np.array([44, 40, 34]) * 0.7
    # routes / chemins : gravier clair, deux ornieres
    tracks = list(getattr(world, "tracks", []) or [])
    if tracks:
        road = _line_mask(tracks, n, px, 3.2)
        rut = _line_mask(tracks, n, px, 2.2) & ~_line_mask(tracks, n, px, 1.0)
        gravel = np.array([150, 140, 120]) * (1 + 0.15 * rng.standard_normal((road.sum(), 1)))
        img[road] = img[road] * 0.25 + gravel * 0.75
        img[rut & road] *= 0.78
    # cratères : terre retournee sombre + bourrelet clair
    for cx, cy, r in craters:
        sl = (slice(max(0, int((cy - 2 * r) / px)), int((cy + 2 * r) / px) + 1),
              slice(max(0, int((cx - 2 * r) / px)), int((cx + 2 * r) / px) + 1))
        rho = np.hypot(xx[sl] - cx, yy[sl] - cy) / r
        sub = img[sl]
        inner, rim = rho < 1, (rho >= 1) & (rho < 1.6)
        sub[inner] = sub[inner] * 0.35 + np.array([70, 58, 44]) * 0.65 * (0.8 + 0.2 * rho[inner, None])
        sub[rim] = sub[rim] * 0.6 + np.array([140, 124, 100]) * 0.4
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img[::-1]                       # ligne 0 = nord (y max), convention MuJoCo du hfield


def _tex(spec, name, img, repeat=(1, 1), uniform=False, rgba=(1, 1, 1, 1), spec_=0.1, rough=0.9):
    t = spec.add_texture(name=name + "_t", type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0], nchannel=3)
    t.data = np.ascontiguousarray(img).tobytes()
    return spec.add_material(name=name, textures=["", name + "_t"], texrepeat=list(repeat), texuniform=uniform,
                             rgba=list(rgba), specular=spec_, shininess=0.05, reflectance=0.0)


def _bark(rng, n=128):
    y = np.arange(n)[:, None]; x = np.arange(n)[None, :]
    stripes = np.sin(x * 2 * np.pi / 9 + 2.5 * gaussian_filter(rng.standard_normal((n, n)), [8, 1]))
    v = 70 + 22 * stripes + 10 * rng.standard_normal((n, n))
    return np.clip(np.stack([v, v * 0.82, v * 0.62], -1), 0, 255).astype(np.uint8)


def _leaves(rng, n=128, base=(52, 78, 34)):
    v = gaussian_filter(rng.standard_normal((n, n)), 1.2)
    v = v / v.std()
    img = np.array(base)[None, None, :] * (1 + 0.28 * v[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def _stone(rng, n=128):
    v = gaussian_filter(rng.standard_normal((n, n)), 2) * 18 + gaussian_filter(rng.standard_normal((n, n)), 0.6) * 8 + 118
    return np.clip(np.stack([v, v * 0.97, v * 0.9], -1), 0, 255).astype(np.uint8)


def _rock_meshes(spec, rng, k=24):
    """k rochers convexes de tailles 5 a 25 cm (MuJoCo n'echelonne pas un geom maillage : un maillage par rocher type)."""
    out = []
    for i in range(k):
        size = float(rng.uniform(0.05, 0.25))
        u = rng.normal(size=(24, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        u *= np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.35, 0.7)]) * rng.uniform(0.8, 1.15, (24, 1)) * size
        m = spec.add_mesh(name="rock_%d" % i)
        m.uservert = u.ravel().tolist()
        out.append((m.name, size))
    return out


def dress(spec, world, corridor_path, relief_scale=1.0, buffer_m=30.0, tree_height=5.0, crater_mode=None, decor=True):
    """Ajoute sol, vegetation, rochers, boue, ruines a spec. Retourne les noms des geoms obstacles (verite)."""
    from .scene import corridor_mask
    rng = np.random.default_rng(63_000 + int(getattr(world, "seed", 0)))
    corridor = np.asarray(corridor_path, float)
    # ---- ambiance : ciel, brume, soleil avec ombres ----
    for t in list(spec.textures):                # le ciel blanc du fichier robot (Playground) passerait devant le notre
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(t)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.42, 0.58, 0.78], rgb2=[0.78, 0.82, 0.86], width=512, height=512)
    vis = spec.visual
    vis.map.fogstart, vis.map.fogend = 60, 260
    vis.rgba.fog = [0.70, 0.75, 0.80, 1]
    vis.rgba.haze = [0.74, 0.79, 0.84, 1]
    vis.quality.shadowsize = 4096
    vis.headlight.ambient = [0.32, 0.32, 0.32]; vis.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.worldbody.add_light(pos=[world.size / 2, world.size / 2, 120], dir=[0.45, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.85, 0.82, 0.74], castshadow=True)
    # ---- sol ----
    import os
    h, mud, craters, res = ground(world, relief_scale, crater_mode=crater_mode,
                                  crater_per_ha=float(os.environ.get("TALOS_CRATERS_HA", "2.0")))
    n = h.shape[0]
    lc = landcover(world, int(world.size / world.res), world.res)
    tex = ground_texture(world, lc, h, mud, craters, res, px=0.08 if decor else 0.6, max_px=4096 if decor else 1024)
    _tex(spec, "ground", tex)
    hmax = float(h.max()) + 1e-3
    hf = spec.add_hfield(name="terrain", nrow=n, ncol=n, size=[(n - 1) / 2 * res, (n - 1) / 2 * res, hmax, 1.0])
    hf.userdata = (h / hmax).astype(np.float32).ravel().tolist()
    c0 = world.res / 2 + (n - 1) / 2 * res
    spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", pos=[c0, c0, 0],
                            material="ground", group=G_GROUND, friction=[0.9, 0.005, 0.0001])

    def hz(x, y):                           # hauteur physique (bilineaire sur la grille raffinee)
        fx, fy = (x - world.res / 2) / res, (y - world.res / 2) / res
        j, i = int(np.clip(np.floor(fx), 0, n - 2)), int(np.clip(np.floor(fy), 0, n - 2))
        ax, ay = fx - j, fy - i
        return float((1 - ay) * ((1 - ax) * h[i, j] + ax * h[i, j + 1]) + ay * ((1 - ax) * h[i + 1, j] + ax * h[i + 1, j + 1]))

    # ---- materiaux ----
    _tex(spec, "bark", _bark(rng), repeat=(1, 3), rgba=(1, 1, 1, 1))
    _tex(spec, "stone", _stone(rng), repeat=(2, 2))
    leaf_cols = [(52, 78, 34), (64, 88, 38), (44, 66, 32), (78, 92, 44), (38, 60, 36)]
    for i, c in enumerate(leaf_cols):
        _tex(spec, "leaf%d" % i, _leaves(rng, base=c), repeat=(2, 2))
    spec.add_material(name="rock", rgba=[0.50, 0.47, 0.42, 1], specular=0.05)
    spec.add_material(name="mudpad", rgba=[0.3, 0.24, 0.18, 0.0])
    spec.add_material(name="anomaly", rgba=[0.32, 0.30, 0.28, 1])
    spec.add_material(name="trench", rgba=[0.18, 0.14, 0.10, 1])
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
            continue                         # cratere : creuse dans le relief, pas de cylindre
        made.append(k)
        z0 = hz(x, y)
        is_tree = k < n_trees and kinds[k] == 0
        is_wall = (not is_tree) and kinds[k] == 0
        if is_tree:
            H = float(tree_h[k]) if tree_h is not None else rng.uniform(9, 17)
            trunk = min(max(2.5, 0.45 * H), tree_height + 2)
            if decor_near[k] and H > trunk + 0.5:            # partie haute du tronc (visuelle)
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.7 * r, 0, 0],
                                        fromto=[x, y, z0 + trunk - 0.4, x, y, z0 + 0.85 * H], material="bark",
                                        group=G_DECOR, contype=0, conaffinity=0)
            spec.worldbody.add_geom(name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, trunk / 2 + 0.3, 0],
                                    pos=[x, y, z0 + trunk / 2 - 0.3], material="bark", group=G_OBST)
            if decor_near[k]:
                conifer = rng.random() < 0.3
                mat = "leaf%d" % rng.integers(len(leaf_cols))
                base = 0.3 * H                               # bas de la couronne (premieres branches)
                if conifer:                                  # sapin : etages coniques empiles de la base au sommet
                    levels = 6
                    for s_ in range(levels):
                        f = s_ / (levels - 1)
                        rr = (0.22 * H) * (1.0 - 0.8 * f) + 0.3
                        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr, 0.12 * H],
                                                pos=[x, y, z0 + base + f * (H - base) * 0.92], material=mat,
                                                group=G_DECOR, contype=0, conaffinity=0)
                else:                                        # feuillu : grappes reparties dans un volume ovoide
                    crown = np.clip(0.22 * H, 1.5, 4.5)
                    cz = z0 + base + 0.55 * (H - base)
                    for s_ in range(int(rng.integers(7, 12))):
                        off = rng.normal(0, 1, 3) * np.array([0.55 * crown, 0.55 * crown, 0.35 * (H - base)])
                        rr = crown * rng.uniform(0.4, 0.65)
                        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr, rr * 0.85],
                                                pos=[x + off[0], y + off[1], cz + off[2]], material=mat,
                                                group=G_DECOR, contype=0, conaffinity=0)
                    # branches maitresses visibles sous la couronne
                    for b_ in range(3):
                        az = rng.uniform(0, 2 * np.pi)
                        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[max(0.04, 0.35 * r), 0, 0],
                                                fromto=[x, y, z0 + base, x + 0.5 * crown * np.cos(az), y + 0.5 * crown * np.sin(az), z0 + base + 0.35 * (H - base)],
                                                material="bark", group=G_DECOR, contype=0, conaffinity=0)
        elif is_wall:
            hw = rng.uniform(0.6, 2.4)
            spec.worldbody.add_geom(name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=[r, r, hw / 2 + 0.2],
                                    pos=[x, y, z0 + hw / 2 - 0.2], euler=[0, 0, rng.uniform(0, np.pi)], material="stone", group=G_OBST)
        else:                                # anomalie (debris, epave) : obstacle verite inchange, habille en gravats
            hgt = 1.6
            spec.worldbody.add_geom(name="obst_%d" % k, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hgt / 2 + 0.5, 0],
                                    pos=[x, y, z0 + hgt / 2 - 0.5], material="anomaly", group=G_OBST)
    # ---- buissons (feuillage seul) ----
    nbush = 0
    if decor:
        n_lc = lc.shape[0]
        cand = rng.uniform(0, world.size, (6000, 2))
        cls = lc[np.clip((cand[:, 1] / world.res).astype(int), 0, n_lc - 1), np.clip((cand[:, 0] / world.res).astype(int), 0, n_lc - 1)]
        p = np.select([cls == SHRUB, cls == TREE, cls == GRASS, cls == WET], [0.9, 0.35, 0.05, 0.25], 0.01)
        cand = cand[(rng.random(len(cand)) < p) & corridor_mask(cand, corridor, 18.0)]
        for x, y in cand[:500]:
            z0 = hz(x, y)
            mat = "leaf%d" % rng.integers(len(leaf_cols))
            for s in range(3):
                rr = rng.uniform(0.25, 0.6)
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[rr, rr * rng.uniform(0.8, 1.2), rr * 0.75],
                                        pos=[x + rng.normal(0, 0.3), y + rng.normal(0, 0.3), z0 + rr * 0.55],
                                        material=mat, group=G_DECOR, contype=0, conaffinity=0)
            nbush += 1
    # ---- rochers physiques pres de l'itineraire ----
    rock_names = _rock_meshes(spec, rng)
    cand = rng.uniform(0, world.size, (20000, 2))
    cand = cand[corridor_mask(cand, corridor, 7.0)]
    n_lc = lc.shape[0]
    cls = lc[np.clip((cand[:, 1] / world.res).astype(int), 0, n_lc - 1), np.clip((cand[:, 0] / world.res).astype(int), 0, n_lc - 1)]
    dens = np.select([cls == BARE, cls == TREE, cls == SHRUB, cls == BUILT, cls == CROP], [0.12, 0.05, 0.04, 0.08, 0.01], 0.02)
    if len(craters):
        dc = np.min(np.hypot(cand[:, None, 0] - craters[None, :, 0], cand[:, None, 1] - craters[None, :, 1]) / craters[None, :, 2], axis=1)
        dens = dens + np.where(dc < 2.0, 0.2, 0.0)
    area = 20000 / world.size ** 2                     # candidats par m2
    cand = cand[rng.random(len(cand)) < dens / area]
    for i, (x, y) in enumerate(cand[:400]):
        name, s = rock_names[int(rng.integers(len(rock_names)))]
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        spec.worldbody.add_geom(name="rock_g%d" % i, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                                pos=[x, y, hz(x, y) + 0.1 * s], quat=q.tolist(), material="rock", group=G_GROUND,
                                friction=[0.8, 0.005, 0.0001])
    nrock = min(len(cand), 400)
    # ---- boue : dalles molles et glissantes (cellules de 1 m pres de l'itineraire) ----
    ii, jj = np.nonzero(world.mud)
    xy = np.c_[(jj + 0.5) * world.res, (ii + 0.5) * world.res]
    sel = corridor_mask(xy, corridor, 10.0) if len(xy) else np.zeros(0, bool)
    nmud = 0
    for x, y in xy[sel][:1500]:
        z = hz(x, y)
        gx = (hz(x + 0.5, y) - hz(x - 0.5, y)); gy = (hz(x, y + 0.5) - hz(x, y - 0.5))
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.52, 0.52, 0.03], pos=[x, y, z + 0.04 - 0.03],
                                euler=[float(np.arctan(gy)), float(-np.arctan(gx)), 0.0], material="mudpad", group=G_GROUND,
                                friction=[0.45, 0.005, 0.0001], solref=[0.05, 1.0], solimp=[0.5, 0.95, 0.05, 0.5, 2])
        nmud += 1
    # ---- tranchee (decor) ----
    tr = getattr(world, "trench", np.zeros((0, 2)))
    for a, b in zip(tr[:-1], tr[1:]):
        c, L = (a + b) / 2, float(np.hypot(*(b - a)))
        yaw = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2 + 0.6, 0.6, 0.05], pos=[c[0], c[1], hz(*c) + 0.03],
                                euler=[0, 0, yaw], material="trench", group=G_DECOR, contype=0, conaffinity=0)
    stats = {"hfield_res_m": res, "rocks": nrock, "mud_pads": nmud, "bushes": nbush, "craters_carved": int(len(craters))}
    hmud = _bilinear(world.mud.astype(float), 2) > 0.5          # surface visible = dessus des dalles de boue

    def surface(x, y):
        fx, fy = (x - world.res / 2) / res, (y - world.res / 2) / res
        j, i = int(np.clip(round(fx), 0, n - 1)), int(np.clip(round(fy), 0, n - 1))
        return hz(x, y) + (0.04 if hmud[i, j] else 0.0)
    stats["_surface"] = surface
    return np.array(made, int), stats
