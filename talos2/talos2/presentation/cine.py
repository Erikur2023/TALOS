"""Rendus « cinéma » de la vraie scène MuJoCo (maison housegen + G1 + mobilier) pour le pitch.

La géométrie, le robot (pose issue de la vraie politique de marche) et les points LiDAR sont ceux de la simulation ;
seuls l'éclairage, le cadrage et l'étalonnage des couleurs sont retouchés pour la présentation.
Boîte à outils commune aux scripts `plans`, `nuage` et `carte_tactique` de ce dossier (voir README.md).
"""
import os
import types

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import talos2.recon_g1.building as _B
from talos2.mujoco_g1.g1_policy import G1Walker, SIM_DT
from talos2.recon_g1.building import G_CEIL, G_COL, G_VIS, build
from talos2.recon_g1.housegen import random_plan
from talos2.recon_g1.lidar3d_sim import Lidar3D

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # dossier talos2/ du dépôt
OUT = os.path.join(RACINE, "results", "presentation")
W, H, SS = 1920, 1080, 2           # sortie 1920x1080, rendu 2x (anticrénelage)
# Police des légendes : Bahnschrift (police système Windows, non redistribuée) si présente, sinon DejaVu Sans
# (livrée avec Matplotlib), sinon la police par défaut de Pillow. TALOS_FONT=chemin.ttf pour en imposer une.
_POLICES = [os.environ.get("TALOS_FONT", ""), r"C:\Windows\Fonts\bahnschrift.ttf"]


def police():
    for p in _POLICES:
        if p and os.path.exists(p):
            return p
    try:
        from matplotlib import font_manager
        return font_manager.findfont("DejaVu Sans")
    except Exception:  # noqa: BLE001
        return None


def set_out(path):
    """Dossier de sortie des images (créé au besoin)."""
    global OUT
    OUT = os.path.abspath(path)
    os.makedirs(OUT, exist_ok=True)
    return OUT


def scene(seed):
    b = build(seed, random_plan(seed), look="presentation")
    m = b.model
    m.vis.global_.offwidth, m.vis.global_.offheight = W * SS, H * SS
    m.vis.quality.shadowsize = 8192
    return b


def walk_to(b, x, y, yaw, secs=0.0, vx=0.0, wz=0.0, settle=1.0):
    m = b.model
    d = mujoco.MjData(m)
    w = G1Walker()
    d.qpos[:3] = [x, y, 0.80]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    w.reset(d)
    mujoco.mj_forward(m, d)
    for _ in range(int(settle / SIM_DT)):
        w.step(m, d, [0, 0, 0])
    for _ in range(int(secs / SIM_DT)):
        w.step(m, d, [vx, 0, wz])
    return d


def light(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, name)


def mood(m, warm_rooms=(), cool_rooms=(), keep=8):
    """Éclairage bas : lampes chaudes dans les pièces choisies, froides au couloir, le reste éteint."""
    m.vis.headlight.ambient[:] = [0.06, 0.07, 0.09]
    m.vis.headlight.diffuse[:] = [0.10, 0.11, 0.13]
    m.vis.headlight.specular[:] = [0.0, 0.0, 0.0]
    m.light_active[:] = 0
    sun = light(m, "sun")
    m.light_active[sun] = 1
    m.light_diffuse[sun] = [0.10, 0.12, 0.16]
    m.light_castshadow[sun] = 1
    n = 1
    for r in warm_rooms:
        i = light(m, "lamp_" + r.replace(" ", "_"))
        m.light_active[i] = 1
        m.light_diffuse[i] = [2.1, 1.35, 0.72]
        m.light_specular[i] = [0.3, 0.25, 0.2]
        m.light_castshadow[i] = 1
        m.light_attenuation[i] = [1, 0.10, 0.06]
        m.light_cutoff[i] = 85
        m.light_exponent[i] = 2
        n += 1
    for r in cool_rooms:
        i = light(m, "lamp_" + r.replace(" ", "_"))
        m.light_active[i] = 1
        m.light_diffuse[i] = [0.28, 0.38, 0.55]
        m.light_specular[i] = [0.1, 0.15, 0.2]
        m.light_castshadow[i] = 0
        m.light_attenuation[i] = [1, 0.12, 0.05]
        m.light_cutoff[i] = 80
        n += 1
    assert n <= keep


def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def render(b, d, c, ceiling=True, fovy=40.0):
    m = b.model
    m.vis.global_.fovy = fovy
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for g in (0, 1, G_VIS):
        opt.geomgroup[g] = 1
    opt.geomgroup[G_CEIL] = int(ceiling)
    opt.geomgroup[G_COL] = 0
    r = mujoco.Renderer(m, H * SS, W * SS)
    r.update_scene(d, camera=c, scene_option=opt)
    glc = r.scene.camera[0]
    pose = dict(pos=np.array(glc.pos), fwd=np.array(glc.forward), up=np.array(glc.up), fovy=fovy)
    rgb = r.render().astype(np.float32) / 255
    r.enable_depth_rendering()
    r.update_scene(d, camera=c, scene_option=opt)
    dep = r.render().copy()
    r.close()
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
    return rgb, dep, pose


def project(P, pose):
    """Points monde (N,3) -> pixels (u, v) et profondeur le long de l'axe."""
    f, up = pose["fwd"] / np.linalg.norm(pose["fwd"]), pose["up"] / np.linalg.norm(pose["up"])
    right = np.cross(f, up)
    v = P - pose["pos"]
    z = v @ f
    foc = (H / 2) / np.tan(np.deg2rad(pose["fovy"]) / 2)
    u = W / 2 + foc * (v @ right) / np.maximum(z, 1e-6)
    vv = H / 2 - foc * (v @ up) / np.maximum(z, 1e-6)
    return u, vv, z


def lidar_points(b, d, n_scans=4, seed=3):
    lid = Lidar3D(b.model, seed=seed)
    R, p = lid.sensor_pose(d)
    pts = [lid.scan(b.model, d) @ R.T + p for _ in range(n_scans)]
    return np.concatenate(pts), p


def overlay_points(rgb, dep, pose, P, src, color=(0.25, 0.9, 1.0), size=2, alpha=0.9, maxr=9.0):
    u, v, z = project(P, pose)
    ok = (z > 0.2) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    u, v, z, Pk = u[ok], v[ok], z[ok], P[ok]
    iu, iv = u.astype(int), v.astype(int)
    vis = z <= dep[iv, iu] + 0.06                 # caché par la géométrie : pas dessiné
    iu, iv, Pk = iu[vis], iv[vis], Pk[vis]
    rng = np.linalg.norm(Pk - src, axis=1)
    a = alpha * np.clip(1.15 - rng / maxr, 0.15, 1.0)
    layer = np.zeros((H, W), np.float32)
    np.maximum.at(layer, (iv, iu), a)
    if size > 1:
        layer = cv2.dilate(layer, np.ones((size, size), np.uint8))
    glow = cv2.GaussianBlur(layer, (0, 0), 6) * 1.6
    col = np.array(color, np.float32)[None, None, :]
    out = rgb * (1 - layer[..., None] * 0.85) + col * layer[..., None]
    return out + col * glow[..., None] * 0.35


def overlay_polyline(rgb, dep, pose, P, color=(1.0, 0.62, 0.18), width=4, glow=10):
    u, v, z = project(P, pose)
    layer = np.zeros((H, W), np.float32)
    pts = []
    for k in range(len(P)):
        if z[k] > 0.2 and 0 <= u[k] < W and 0 <= v[k] < H and z[k] <= dep[int(v[k]), int(u[k])] + 0.15:
            pts.append((u[k], v[k]))
        else:
            if len(pts) > 1:
                cv2.polylines(layer, [np.round(np.array(pts) * 4).astype(np.int32)], False, 1.0, width, cv2.LINE_AA, 2)
            pts = []
    if len(pts) > 1:
        cv2.polylines(layer, [np.round(np.array(pts) * 4).astype(np.int32)], False, 1.0, width, cv2.LINE_AA, 2)
    g = cv2.GaussianBlur(layer, (0, 0), glow)
    col = np.array(color, np.float32)[None, None, :]
    return rgb * (1 - layer[..., None] * 0.9) + col * (layer[..., None] + 0.8 * g[..., None])


def grade(rgb, dep, fog=(0.03, 0.06, 0.10), fog_k=0.06, focus=None, dof=0.0, bloom=0.35, vignette=0.55,
          seed=0, exposure=1.0):
    x = rgb * exposure
    f = 1 - np.exp(-np.clip(dep, 0, 60) * fog_k)
    x = x * (1 - f[..., None]) + np.array(fog, np.float32) * f[..., None]
    if focus is not None and dof > 0:
        b1 = cv2.GaussianBlur(x, (0, 0), 2.0)
        b2 = cv2.GaussianBlur(x, (0, 0), 5.0)
        c = np.clip(np.abs(dep - focus) * dof, 0, 2)[..., None]
        x = np.where(c < 1, x * (1 - c) + b1 * c, b1 * (2 - c) + b2 * (c - 1))
    lum = x.mean(-1, keepdims=True)
    br = np.clip(x - 0.62, 0, None)
    x = x + bloom * (cv2.GaussianBlur(br, (0, 0), 12) + cv2.GaussianBlur(br, (0, 0), 40))
    # étalonnage : ombres bleu-vert, hautes lumières ambrées, courbe en S douce
    sh = np.array([0.88, 1.0, 1.12], np.float32)
    hi = np.array([1.08, 1.0, 0.86], np.float32)
    t = np.clip(lum, 0, 1)
    x = x * (sh * (1 - t) + hi * t)
    x = np.clip(x, 0, None)
    x = x / (1 + 0.25 * x)                    # compression douce des hautes lumières
    x = np.clip(x * 1.22, 0, 1)
    x = x * x * (3 - 2 * x) * 0.35 + x * 0.65  # S
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / np.sqrt(2)
    x = x * (1 - vignette * r[..., None] ** 2.2)
    x = x + np.random.default_rng(seed).normal(0, 0.008, x.shape).astype(np.float32)
    return np.clip(x, 0, 1)


def save(x, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(p, quality=95)
    print("ecrit", p)
    return p


def label(img_path, items, size=26):
    """items : (x, y, texte, couleur) en pixels."""
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    p = police()
    ft = ImageFont.truetype(p, size) if p else ImageFont.load_default(size)
    for x, y, t, c in items:
        dr.text((x, y), t, font=ft, fill=c)
    im.save(img_path, quality=95)


# ---------------------------------------------------------------------------------------------------------------
# Habillage « zone de combat » : décor visuel ajouté à la vraie scène (gravats, dalle effondrée, débris, traces de
# brûlure, ruines autour). Sans collision (contype=conaffinity=0, groupe visuel) : le robot, la maison et le LiDAR
# restent ceux de la simulation. Pour récupérer le MjSpec construit par building.build, on remplace un instant
# building.mujoco par un espace de noms dont MjSpec.from_file garde le spec ; building.mujoco est rétabli ensuite.
_CAPT = {}


def _capture_spec():
    real = mujoco.MjSpec

    class _Proxy:
        @staticmethod
        def from_file(p):
            s = real.from_file(p)
            _CAPT["spec"] = s
            return s

    ns = types.SimpleNamespace(**{k: getattr(mujoco, k) for k in dir(mujoco) if not k.startswith("__")})
    ns.MjSpec = _Proxy
    _B.mujoco = ns


def _box(spec, name, pos, size, rgba, euler=(0, 0, 0), group=G_VIS, mat=None):
    g = spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size), pos=list(pos),
                                euler=list(euler), group=group, contype=0, conaffinity=0)
    if mat:
        g.material = mat
    else:
        g.rgba = list(rgba)
    return g


def _ell(spec, name, pos, size, rgba, euler=(0, 0, 0)):
    return spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=list(size), pos=list(pos),
                                   euler=list(euler), rgba=list(rgba), group=G_VIS, contype=0, conaffinity=0)


def combat_scene(seed, keep_clear=(), rubble=1.0, ruins=True):
    """Maison housegen `seed` habillée en zone de combat. keep_clear : [(x, y, r)] zones laissées libres (robot)."""
    _capture_spec()
    try:
        b = build(seed, random_plan(seed), look="presentation")
    finally:
        _B.mujoco = mujoco
    spec = _CAPT.pop("spec")
    P = b.plan
    rng = np.random.default_rng(77 + seed)
    spec.add_material(name="concrete", rgba=[0.52, 0.50, 0.46, 1], specular=0.05)
    spec.add_material(name="concrete_dk", rgba=[0.44, 0.42, 0.39, 1], specular=0.05)

    def clear(x, y, r=0.0):
        return all(np.hypot(x - cx, y - cy) > cr + r for cx, cy, cr in keep_clear)

    def pile(tag, cx, cy, n, spread, hmax):
        for k in range(n):
            x, y = cx + rng.normal(0, spread), cy + rng.normal(0, spread)
            if not clear(x, y, 0.15) or not (0.15 < x < P.W - 0.15 and 0.15 < y < P.H - 0.15):
                continue
            s = rng.uniform(0.03, 0.16) * np.array([1, rng.uniform(0.5, 1.4), rng.uniform(0.3, 0.9)])
            h = max(0.0, hmax * (1 - np.hypot(x - cx, y - cy) / (2.5 * spread))) * rng.random()
            c = rng.uniform(0.32, 0.6)
            col = [c, c * 0.96, c * 0.9, 1]
            eu = rng.uniform(-np.pi, np.pi, 3)
            if rng.random() < 0.6:
                _box(spec, f"rb_{tag}_{k}", (x, y, s[2] + h), s, col, eu)
            else:
                _ell(spec, f"rb_{tag}_{k}", (x, y, s[2] * 0.8 + h), s, col, eu)

    # gravats le long des murs et dans les coins de chaque pièce
    for name, (x0, y0, x1, y1) in P.rooms.items():
        tag = name.replace(" ", "_")
        for j in range(int(rubble * 3)):
            cx = rng.uniform(x0 + 0.3, x1 - 0.3) if rng.random() < 0.5 else (x0 + 0.35 if rng.random() < 0.5 else x1 - 0.35)
            cy = rng.uniform(y0 + 0.3, y1 - 0.3) if rng.random() < 0.5 else (y0 + 0.35 if rng.random() < 0.5 else y1 - 0.35)
            pile(f"{tag}{j}", cx, cy, int(28 * rubble), 0.35, 0.25)
        # éclats épars
        for k in range(int(40 * rubble)):
            x, y = rng.uniform(x0 + 0.2, x1 - 0.2), rng.uniform(y0 + 0.2, y1 - 0.2)
            if clear(x, y, 0.1):
                s = rng.uniform(0.015, 0.06, 3)
                c = rng.uniform(0.35, 0.6)
                _box(spec, f"ec_{tag}_{k}", (x, y, s[2]), s, [c, c * 0.97, c * 0.92, 1], rng.uniform(-np.pi, np.pi, 3))
        # planches et poutres tombées
        for k in range(int(2 * rubble)):
            x, y = rng.uniform(x0 + 0.5, x1 - 0.5), rng.uniform(y0 + 0.5, y1 - 0.5)
            if clear(x, y, 0.8):
                L = rng.uniform(0.8, 1.8)
                _box(spec, f"pl_{tag}_{k}", (x, y, 0.06 + rng.uniform(0, 0.25)), (L / 2, 0.05, 0.025),
                     [0.36, 0.25, 0.16, 1], (rng.uniform(-0.4, 0.4), rng.uniform(-0.25, 0.25), rng.uniform(-np.pi, np.pi)))
        # traces de brûlure au sol
        for k in range(2):
            x, y = rng.uniform(x0 + 0.5, x1 - 0.5), rng.uniform(y0 + 0.5, y1 - 0.5)
            R0 = rng.uniform(0.4, 0.9)
            for q, f in enumerate((1.0, 0.8, 0.6, 0.42, 0.25)):
                spec.worldbody.add_geom(name=f"br_{tag}_{k}_{q}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                        size=[R0 * f, 0.0005], pos=[x, y, 0.004 + 0.0006 * q],
                                        rgba=[0.05, 0.045, 0.04, 0.16], group=G_VIS, contype=0, conaffinity=0)
    # une dalle de plafond effondrée par grande pièce (posée en biais)
    big = sorted(P.rooms.items(), key=lambda kv: -(kv[1][2] - kv[1][0]) * (kv[1][3] - kv[1][1]))
    for name, (x0, y0, x1, y1) in big[:3]:
        if name == "couloir":
            continue
        cx, cy = x0 + 0.3 * (x1 - x0), y0 + 0.65 * (y1 - y0)
        if clear(cx, cy, 1.4):
            _box(spec, f"dalle_{name.replace(' ', '_')}", (cx, cy, 0.55), (0.9, 0.6, 0.07), None,
                 (0.0, 0.55, rng.uniform(-0.5, 0.5)), mat="concrete")
            pile(f"d_{name.replace(' ', '_')}", cx, cy, 40, 0.45, 0.35)
    if ruins:          # quartier détruit autour : coquilles d'immeubles, tas de gravats, carcasse de véhicule
        sites = []
        for k in range(14):
            for _ in range(50):
                side = rng.integers(4)
                dd = rng.uniform(4.5, 14)
                x = rng.uniform(-12, P.W + 12) if side < 2 else (-dd if side == 2 else P.W + dd)
                y = (-dd if side == 0 else P.H + dd) if side < 2 else rng.uniform(-12, P.H + 12)
                if all(np.hypot(x - a, y - c) > 6.5 for a, c in sites):
                    sites.append((x, y))
                    break
        for k, (x, y) in enumerate(sites):
            L1, L2 = rng.uniform(4, 8), rng.uniform(3, 6)
            hbase = rng.uniform(2.5, 7.5)
            mat = "concrete_dk" if rng.random() < 0.5 else "concrete"
            for leg, (ux, uy, L) in enumerate(((1, 0, L1), (0, 1, L2))):
                n = int(L / 0.6)
                for i in range(n):
                    h = hbase * (1 - 0.85 * (i / n) ** 1.3) * rng.uniform(0.55, 1.0)
                    if rng.random() < 0.15:
                        continue
                    px, py = x + ux * (i + 0.5) * 0.6, y + uy * (i + 0.5) * 0.6
                    _box(spec, f"ruine_{k}_{leg}_{i}", (px, py, h / 2),
                         (0.3 if ux else 0.13, 0.13 if ux else 0.3, h / 2), None, (0, 0, 0), mat=mat)
            pile(f"r{k}", x + L1 * 0.4, y + L2 * 0.4, 70, 1.3, 1.2)
        for k in range(10):
            pile(f"rx{k}", rng.uniform(-8, P.W + 8), rng.choice([-3.0, P.H + 3.0]) + rng.normal(0, 1), 40, 1.0, 0.7)
        car = (P.W + 3.5, P.H * 0.35)
        _box(spec, "epave", (car[0], car[1], 0.55), (2.1, 0.9, 0.42), [0.09, 0.08, 0.07, 1], (0, 0.05, 1.2))
        _box(spec, "epave_h", (car[0] - 0.2, car[1] - 0.1, 1.1), (1.1, 0.8, 0.25), [0.07, 0.065, 0.06, 1], (0, 0.08, 1.2))
    # impacts et suie sur les murs intérieurs (disques sombres plaqués)
    for i, (x0, y0, x1, y1, doors) in enumerate(P.walls):
        L = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        yaw = float(np.arctan2(uy, ux))
        for k in range(int(L * 1.2)):
            t = rng.uniform(0.3, L - 0.3)
            if any(abs(t - c) < 0.75 for c in doors):
                continue
            side = rng.choice([-1, 1])
            big = rng.random() < 0.3
            r = rng.uniform(0.25, 0.55) if big else rng.uniform(0.015, 0.035)
            z = rng.uniform(0.6, 2.0) if big else rng.uniform(0.5, 1.9)
            fs = (1.0, 0.75, 0.5, 0.3) if big else (1.0, 0.6)
            for q, f in enumerate(fs):
                o = 0.0615 + 0.0008 * q
                px, py = x0 + ux * t - side * uy * o, y0 + uy * t + side * ux * o
                spec.worldbody.add_geom(name=f"suie_{i}_{k}_{q}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                        size=[r * f, 0.0004], pos=[px, py, z], euler=[np.pi / 2, 0, yaw],
                                        rgba=[0.04, 0.035, 0.03, 0.14 if big else 0.6], group=G_VIS,
                                        contype=0, conaffinity=0)
    m = spec.compile()
    # murs salis, sol extérieur poussiéreux
    for i in range(m.nmat):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if nm.startswith("wall"):
            m.mat_rgba[i] = [0.72, 0.69, 0.64, 1]
        if nm == "outside":
            m.mat_rgba[i] = [0.46, 0.42, 0.36, 1]
    m.vis.global_.offwidth, m.vis.global_.offheight = W * SS, H * SS
    m.vis.quality.shadowsize = 8192
    b.model = m
    return b
