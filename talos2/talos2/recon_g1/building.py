"""Scene MuJoCo d'un batiment de plain-pied pour la reconnaissance par le G1 : plan fixe ci-dessous (16 x 12 m,
resultats publies) ou plan genere au hasard (housegen.py, meme constructeur build()).

Plan (x vers l'est, y vers le nord, origine au coin sud-ouest) : un couloir est-ouest (y 5..7) dessert six pieces
(trois au sud, trois au nord) par des portes de 1,2 m ; une porte interieure relie le salon a la cuisine ; une porte
d'entree a l'ouest du couloir. Murs 2,5 m, sans plafond (eclairage par le haut). Le mobilier et les objets sont des
modeles Poly Haven CC0 (voir fetch.py) ; une graine fait varier presence (p = 0,85), position (+-0,25 m) et orientation.

Groupes de geoms : 0/1 robot (fichier Unitree) et sol, 2 = murs + mobilier visibles (vus par la camera et le LiDAR),
4 = boites de collision du mobilier (invisibles, physiques), 5 = plafond (rendu seulement par la camera du robot). La verite terrain (objets, classes COCO, pieces) sert
uniquement a l'evaluation et a nommer la piece d'une detection ; l'exploration ne la lit pas."""
import json
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
from PIL import Image

from ..mujoco_g1.assets3d import add_tex
from ..mujoco_g1.g1_policy import G1_XML
from .fetch import MODELS, MODELS_DIR

G_VIS, G_COL, G_CEIL = 2, 4, 5
W, H = 16.0, 12.0                  # emprise du batiment (m)
WALL_T, WALL_H, DOOR_W = 0.12, 2.5, 1.2
CORR_Y0, CORR_Y1 = 5.0, 7.0
CAM_W, CAM_H, CAM_FOVY = 640, 480, 58.0      # ASSUMPTION : ~ RealSense D435 de la tete du G1 (RGB 69 x 42 deg)
CAM_POS = (0.08, 0.0, 0.44)        # par rapport au pelvis (tete), comme head_camera du fichier Unitree
CAM_PITCH = np.deg2rad(12.0)       # camera inclinee de 12 deg vers le bas

ROOMS = {   # nom -> (xmin, ymin, xmax, ymax)
    "salon": (0, 0, 6, CORR_Y0), "cuisine": (6, 0, 11, CORR_Y0), "bureau": (11, 0, 16, CORR_Y0),
    "chambre": (0, CORR_Y1, 6, H), "reserve": (6, CORR_Y1, 11, H), "salle de reunion": (11, CORR_Y1, 16, H),
    "couloir": (0, CORR_Y0, 16, CORR_Y1),
}
# murs : (x0, y0, x1, y1, [centres des portes le long du mur])
WALLS = [
    (0, 0, W, 0, []), (0, H, W, H, []), (W, 0, W, H, []), (0, 0, 0, H, [6.0]),      # porte d'entree ouest
    (0, CORR_Y0, W, CORR_Y0, [3.0, 8.5, 13.5]), (0, CORR_Y1, W, CORR_Y1, [2.5, 9.0, 14.0]),
    (6, 0, 6, CORR_Y0, [2.5]), (11, 0, 11, CORR_Y0, []), (6, CORR_Y1, 6, H, []), (11, CORR_Y1, 11, H, []),
]
START = (0.9, 6.0, 0.0)            # x, y, cap : dans le couloir, juste apres la porte d'entree

# Supports proceduraux (pas de classe COCO : une detection 'dining table'/'bench' dessus est ignoree, ni vraie ni fausse)
SUPPORTS = {   # nom -> (cx, cy, sx, sy, hauteur, couleur)
    "plan_travail": (10.55, 2.5, 0.6, 2.2, 0.9, (0.75, 0.74, 0.70)),
    "bureau_desk": (13.5, 0.5, 1.5, 0.7, 0.75, (0.45, 0.33, 0.22)),
    "chevet": (2.45, 11.65, 0.45, 0.45, 0.55, (0.40, 0.28, 0.18)),
}
# Placements : (modele, x, y, cap deg, support ou None, z mural ou None)
LAYOUT = [
    ("Sofa_01", 0.75, 2.4, -90, None, None),
    ("WoodenTable_01", 3.2, 0.5, 0, None, None),
    ("Television_01", 3.2, 0.5, 0, "WoodenTable_01", None),
    ("ArmChair_01", 4.9, 3.9, -135, None, None),
    ("potted_plant_01", 0.55, 4.45, 0, None, None),
    ("dining_table", 8.3, 2.1, 0, None, None),
    ("wine_bottles_01", 8.0, 2.1, 0, "dining_table", None),
    ("ceramic_vase_01", 8.9, 2.2, 0, "dining_table", None),
    ("vintage_microwave", 10.55, 2.5, -90, "plan_travail", None),
    ("dining_chair_02", 7.0, 3.9, 90, None, None),
    ("classic_laptop", 13.2, 0.55, 180, "bureau_desk", None),
    ("television_02", 13.95, 0.45, 180, "bureau_desk", None),
    ("plastic_monobloc_chair_01", 13.4, 1.5, 180, None, None),
    ("potted_plant_02", 15.45, 4.4, 0, None, None),
    ("wall_clock", 11.9, 0.09, 180, None, 1.55),
    ("GothicBed_01", 1.0, 10.9, 90, None, None),
    ("potted_plant_04", 2.45, 11.65, 0, "chevet", None),
    ("vintage_suitcase", 4.6, 11.75, 0, None, None),
    ("old_military_crate", 8.2, 11.4, 0, None, None),
    ("ammo_box", 8.0, 11.4, 90, "old_military_crate", None),
    ("painted_wooden_bench", 10.6, 9.4, 90, None, None),
    ("dining_table", 13.4, 9.9, 90, None, None),
    ("sofa_03", 15.45, 9.6, 90, None, None),
    ("potted_plant_02", 15.4, 6.0, 0, None, None),
]


@dataclass
class Plan:
    """Plan d'un batiment : emprise, pieces, murs (avec portes), depart, supports et placements d'objets.
    jitter=True : la graine fait varier presence / position / cap des objets (plan fixe) ; False : le generateur
    (housegen.py) a deja tire et verifie les placements."""
    W: float
    H: float
    rooms: dict
    walls: list
    start: tuple
    supports: dict
    layout: list
    jitter: bool = True
    name: str = "plan fixe"

    def room_of(self, x, y):
        for name, (x0, y0, x1, y1) in self.rooms.items():
            if name != "couloir" and x0 <= x <= x1 and y0 <= y <= y1:
                return name
        if "couloir" in self.rooms:
            x0, y0, x1, y1 = self.rooms["couloir"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "couloir"
        return "exterieur"


FIXED = Plan(W, H, ROOMS, WALLS, START, SUPPORTS, LAYOUT)


@dataclass
class GTObject:
    name: str
    model: str
    cls: str | None                 # classe COCO attendue (None = leurre ou support)
    xy: np.ndarray
    z0: float
    size: np.ndarray                # emprise (sx, sy, sz) apres rotation (boite englobante alignee)
    room: str
    ignore: bool = False            # support procedural : ni vrai ni faux positif


@dataclass
class Building:
    model: mujoco.MjModel
    plan: Plan
    objects: list = field(default_factory=list)
    cam_name: str = "recon_cam"

    @property
    def start(self):
        return self.plan.start

    def room_of(self, x, y):
        return self.plan.room_of(x, y)


def room_of(x, y):
    """Piece du plan fixe (compatibilite)."""
    return FIXED.room_of(x, y)


def _manifest(mid):
    with open(os.path.join(MODELS_DIR, mid, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def _bounds(parts):
    lo = np.min([p["bounds"][0] for p in parts], 0)
    hi = np.max([p["bounds"][1] for p in parts], 0)
    return lo, hi


def _register(spec, mid, cache):
    if mid in cache:
        return cache[mid]
    mdir = os.path.join(MODELS_DIR, mid)
    parts = _manifest(mid)
    out = []
    for p in parts:
        mname = f"rc_{mid}_{p['name']}"
        spec.add_mesh(name=mname, file=os.path.join(mdir, p["obj"]))
        mat = mname + "_mat"
        if p.get("tex") and os.path.exists(os.path.join(mdir, p["tex"])):
            im = np.asarray(Image.open(os.path.join(mdir, p["tex"])).convert("RGB"), np.uint8)
            add_tex(spec, mat, im, rgba=p.get("rgba", [1, 1, 1, 1]), specular=0.15, shininess=0.2)
        else:
            spec.add_material(name=mat, rgba=p.get("rgba", [0.6, 0.6, 0.6, 1]), specular=0.15)
        out.append((mname, mat))
    cache[mid] = (out, *_bounds(parts))
    return cache[mid]


def _wall_segments(x0, y0, x1, y1, doors):
    L = float(np.hypot(x1 - x0, y1 - y0))
    u = np.array([x1 - x0, y1 - y0]) / L
    cuts, s = [], 0.0
    for c in sorted(doors):
        cuts.append((s, c - DOOR_W / 2))
        s = c + DOOR_W / 2
    cuts.append((s, L))
    for a, b in cuts:
        if b - a > 1e-3:
            yield np.array([x0, y0]) + u * (a + b) / 2, (b - a) / 2, u


def _wall_texture(rng, base):
    n = 128
    noise = rng.normal(0, 6, (n, n, 1))
    img = np.clip(np.array(base, np.float32)[None, None, :] * 255 + noise, 0, 255).astype(np.uint8)
    return np.repeat(img, 1, axis=2)


def _photo_tex(name):
    """Texture CC0 Poly Haven telechargee par fetch.fetch_textures (uint8 RGB), ou None."""
    from .fetch import TEXTURES_DIR
    p = os.path.join(TEXTURES_DIR, name + ".jpg")
    if not os.path.exists(p):
        return None
    im = Image.open(p).convert("RGB")
    im.thumbnail((512, 512))
    a = np.asarray(im, np.float32)
    if name.startswith("plaster"):                 # platre photo trop sombre pour un mur interieur : niveaux remontes
        a = 150 + (a - a.mean()) * 0.6
    return np.clip(a, 0, 255).astype(np.uint8)


ELBOW_PIVOT = {"left": np.array([0.0157745, 0.146808, 0.105243]), "right": np.array([0.0157745, -0.146798, 0.105243])}


def _arms_down(spec, angle_deg=80.0):
    """Bras le long du corps. Dans g1_12dof.xml (Unitree) les bras n'ont pas d'articulation : avant-bras et mains sont
    des maillages fixes du pelvis dans la pose zero constructeur (coude plie a 90 deg, avant-bras a l'horizontale).
    On les tourne autour de l'axe du coude (tangage) pour les rabattre. La masse des bras est dans l'inertie explicite
    du pelvis, donc la dynamique et la politique ne changent pas ; leurs geoms de collision passent en visuel seul
    (sinon les mains toucheraient les cuisses)."""
    th = np.deg2rad(angle_deg)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    qr = np.array([np.cos(th / 2), 0.0, np.sin(th / 2), 0.0])
    for g in spec.body("pelvis").geoms:
        name = g.meshname or ""
        side = "left" if name.startswith("left_") else ("right" if name.startswith("right_") else None)
        if side is None or not ("elbow_link" in name or "rubber_hand" in name):
            continue
        piv = ELBOW_PIVOT[side]
        g.pos = (piv + R @ (np.asarray(g.pos) - piv)).tolist()
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qr, np.asarray(g.quat, float))
        g.quat = q.tolist()
        g.contype, g.conaffinity = 0, 0


def _presentation_dressing(spec, P, W, H):
    """Rendu de demonstration : parquet dans les pieces, carrelage au couloir, ombres du soleil, lampes plus chaudes,
    anticrenelage. Purement visuel (geoms sans collision, hors groupe LiDAR)."""
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.42, 0.41, 0.39]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.24]
    floor = _photo_tex("laminate_floor_02")
    if floor is not None:
        add_tex(spec, "floor_photo", floor, repeat=(0.45, 0.45), uniform=True, specular=0.25, shininess=0.35,
                reflectance=0.06)
        spec.worldbody.add_geom(name="floor_photo", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W / 2, H / 2, 0.001],
                                pos=[W / 2, H / 2, 0.0012], material="floor_photo", group=0, contype=0, conaffinity=0)
    tiles = _photo_tex("floor_tiles_06")
    if tiles is not None and "couloir" in P.rooms:
        x0, y0, x1, y1 = P.rooms["couloir"]
        add_tex(spec, "corridor_photo", tiles, repeat=(1.6, 1.6), uniform=True, specular=0.3, shininess=0.5,
                reflectance=0.08)
        spec.worldbody.add_geom(name="corridor_photo", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.001], pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0024],
                                material="corridor_photo", group=0, contype=0, conaffinity=0)
    sun = spec.light("sun")
    sun.castshadow = True
    sun.diffuse = [0.45, 0.42, 0.37]
    for name in P.rooms:
        lamp = spec.light("lamp_" + name.replace(" ", "_"))
        lamp.diffuse = [0.50, 0.45, 0.36]


def build(seed=0, plan=None, cam_w=CAM_W, cam_h=CAM_H, look="sim", arms_down=None, extras=None):
    """Batiment + G1 12 ddl + camera tete. plan=None : plan fixe (16 x 12 m) dont la graine fait varier les objets ;
    sinon un Plan (ex. housegen.random_plan). look="presentation" : textures photo CC0 (parquet, carrelage, platre),
    ombres et anticrenelage pour les videos de demo ; le rendu par defaut "sim" (resultats publies) ne change pas.
    Retourne Building (modele compile + verite terrain)."""
    pres = look == "presentation"
    if arms_down is None:
        arms_down = pres                 # rendu de demo : bras le long du corps ; missions publiees : pose Unitree
    P = plan or FIXED
    W, H, ROOMS, WALLS, SUPPORTS, LAYOUT = P.W, P.H, P.rooms, P.walls, P.supports, P.layout
    room_of = P.room_of
    rng = np.random.default_rng(1000 + seed)
    spec = mujoco.MjSpec.from_file(G1_XML)
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = max(cam_w, 1280)
    spec.visual.global_.offheight = max(cam_h, 720)
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]

    # camera tete : regard selon +x du pelvis, inclinee de CAM_PITCH vers le bas
    if arms_down:
        _arms_down(spec)
    pelvis = spec.body("pelvis")
    c, s = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    pelvis.add_camera(name="recon_cam", pos=list(CAM_POS), xyaxes=[0, -1, 0, s, 0, c], fovy=CAM_FOVY)

    # ciel, sol, lumieres
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.62, 0.70, 0.80], rgb2=[0.25, 0.30, 0.36], width=256, height=256)
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.52, 0.47, 0.40], rgb2=[0.47, 0.42, 0.36], width=256, height=256)
    spec.add_material(name="floor", textures=["", "floor_tex"], texrepeat=[1.5 * W, 1.5 * H], texuniform=False, reflectance=0.05)
    spec.add_material(name="outside", rgba=[0.30, 0.36, 0.24, 1])
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[40, 40, 0.1], pos=[W / 2, H / 2, -0.001],
                            material="outside", group=0)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W / 2, H / 2, 0.001], pos=[W / 2, H / 2, 0.0],
                            material="floor", group=0, contype=0, conaffinity=0)
    spec.worldbody.add_light(name="sun", pos=[W / 2, H / 2, 20], dir=[0.25, 0.15, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.55, 0.54, 0.50], specular=[0.1, 0.1, 0.1], castshadow=False)
    # plafond : groupe 5, masque dans les vues de dessus, rendu par la camera du robot (Perception active le groupe 5)
    spec.add_material(name="ceiling", rgba=[0.93, 0.93, 0.91, 1])
    spec.worldbody.add_geom(name="ceiling", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W / 2, H / 2, 0.02],
                            pos=[W / 2, H / 2, WALL_H + 0.02], material="ceiling", group=G_CEIL, contype=0, conaffinity=0)
    for name, (x0, y0, x1, y1) in ROOMS.items():
        spec.worldbody.add_light(name="lamp_" + name.replace(" ", "_"), pos=[(x0 + x1) / 2, (y0 + y1) / 2, 2.4],
                                 dir=[0, 0, -1], diffuse=[0.45, 0.44, 0.40], castshadow=False, attenuation=[1, 0.05, 0.02])

    # murs (couleur par piece cote couloir : simple, deterministe)
    wall_rgb = [(0.86, 0.84, 0.80), (0.80, 0.83, 0.86), (0.84, 0.80, 0.76)]
    plaster = _photo_tex("plastered_wall_04") if pres else None
    for k, rgb in enumerate(wall_rgb):
        if plaster is not None:
            add_tex(spec, f"wall{k}", plaster, repeat=(0.6, 0.6), uniform=True, rgba=(1, 1, 1, 1), specular=0.05)
        else:
            add_tex(spec, f"wall{k}", _wall_texture(np.random.default_rng(k), rgb), repeat=(4, 2), specular=0.05)
    if pres:
        _presentation_dressing(spec, P, W, H)
    for i, (x0, y0, x1, y1, doors) in enumerate(WALLS):
        for j, (cxy, half, u) in enumerate(_wall_segments(x0, y0, x1, y1, doors)):
            yaw = float(np.arctan2(u[1], u[0]))
            spec.worldbody.add_geom(name=f"wall_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[half + WALL_T / 2, WALL_T / 2, WALL_H / 2], pos=[cxy[0], cxy[1], WALL_H / 2],
                                    euler=[0, 0, yaw], material=f"wall{i % 3}", group=G_VIS)
        for c in doors:      # linteau au-dessus des portes (decor, la porte fait 2,1 m)
            cxy = np.array([x0, y0]) + (np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)) * c
            yaw = float(np.arctan2(y1 - y0, x1 - x0))
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[DOOR_W / 2, WALL_T / 2, 0.2],
                                    pos=[cxy[0], cxy[1], 2.3], euler=[0, 0, yaw], material=f"wall{i % 3}", group=G_VIS)

    objects = []
    top = {}
    for name, (cx, cy, sx, sy, hz, rgb) in SUPPORTS.items():
        spec.add_material(name="mat_" + name, rgba=[*rgb, 1], specular=0.1)
        spec.worldbody.add_geom(name="sup_" + name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, hz / 2],
                                pos=[cx, cy, hz / 2], material="mat_" + name, group=G_VIS)
        top[name] = hz
        objects.append(GTObject(name, name, None, np.array([cx, cy]), 0.0, np.array([sx, sy, hz]), room_of(cx, cy), ignore=True))

    cache = {}
    carriers = {l[4] for l in LAYOUT if l[4]}
    shift = {}          # deplacement (jitter + recadrage) d'un porteur, applique aux objets poses dessus
    for k, (mid, x, y, yaw_deg, sup, zwall) in enumerate(LAYOUT):
        x0n, y0n = x, y
        if sup in shift:
            x, y = x + shift[sup][0], y + shift[sup][1]
        decoy = MODELS.get(mid) is None
        r_keep, ux, uy, uyaw = rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)
        if P.jitter and not decoy and r_keep > 0.85 and sup is None and zwall is None and mid not in carriers:
            continue        # objet absent pour cette graine (supports, objets poses et muraux restent)
        parts, lo, hi = _register(spec, mid, cache)
        free = sup is None and zwall is None
        jit = (0.25 if free else (0.04 if zwall is None else 0.0)) if P.jitter else 0.0
        x, y = x + jit * ux, y + jit * uy
        yaw = np.deg2rad(yaw_deg + (20.0 * uyaw if free and P.jitter else 0.0))
        z = 0.0 if sup is None else top[sup]
        if zwall is not None:
            z = zwall - (hi[2] - lo[2]) / 2
        name = f"obj_{k}_{mid}"
        ext = hi - lo
        cz, sz = abs(np.cos(yaw)), abs(np.sin(yaw))
        fx, fy = ext[0] * cz + ext[1] * sz, ext[0] * sz + ext[1] * cz
        ccx, ccy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2       # ~0 (convertisseur centre en XY)
        gx = x + ccx * np.cos(yaw) - ccy * np.sin(yaw)
        gy = y + ccx * np.sin(yaw) + ccy * np.cos(yaw)
        if P.jitter and zwall is None and sup is None:        # rester dans la piece (murs de 12 cm + 5 cm de marge)
            rx0, ry0, rx1, ry1 = ROOMS[room_of(x, y)]
            mx, my = fx / 2 + WALL_T / 2 + 0.05, fy / 2 + WALL_T / 2 + 0.05
            dx = float(np.clip(gx, rx0 + mx, rx1 - mx)) - gx if rx1 - rx0 > 2 * mx else 0.0
            dy = float(np.clip(gy, ry0 + my, ry1 - my)) - gy if ry1 - ry0 > 2 * my else 0.0
            x, y, gx, gy = x + dx, y + dy, gx + dx, gy + dy
        for mname, mat in parts:
            spec.worldbody.add_geom(name=f"{name}_{mname}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                                    pos=[x, y, z], euler=[0, 0, yaw], material=mat, group=G_VIS, contype=0, conaffinity=0)
        if zwall is None:   # boite de collision invisible (le robot ne traverse pas les meubles)
            spec.worldbody.add_geom(name=name + "_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[ext[0] / 2, ext[1] / 2, (hi[2] - lo[2]) / 2],
                                    pos=[gx, gy, z + (hi[2] + lo[2]) / 2], euler=[0, 0, yaw], group=G_COL,
                                    rgba=[1, 0, 0, 0.3])
        top[mid] = z + hi[2]
        shift[mid] = (x - x0n, y - y0n)
        objects.append(GTObject(name, mid, MODELS.get(mid), np.array([gx, gy]), z, np.array([fx, fy, hi[2] - lo[2]]),
                                room_of(gx, gy)))
    if extras is not None:            # ajouts d'une demo (porte articulee, replique...) : extras(spec, objects, cache)
        extras(spec, objects, cache)
    m = spec.compile()
    return Building(model=m, plan=P, objects=objects)


if __name__ == "__main__":
    b = build(0)
    print(f"nbody={b.model.nbody} ngeom={b.model.ngeom} nmesh={b.model.nmesh}")
    for o in b.objects:
        print(f"{o.name:40s} {str(o.cls):14s} {o.room:16s} ({o.xy[0]:.2f}, {o.xy[1]:.2f}) z0={o.z0:.2f} size={np.round(o.size, 2)}")
