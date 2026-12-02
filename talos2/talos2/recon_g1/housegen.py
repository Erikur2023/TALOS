"""Generateur de maisons de plain-pied aleatoires (plan + mobilier) pour la reconnaissance G1.

  python -m talos2.recon_g1.housegen --n 12        # vues de dessus -> results/recon_g1_maisons/

Emprise 10-20 x 8-14 m. Avec un couloir (60 %) : bande de 1,8-2,2 m traversant la maison, pieces de part et d'autre,
chacune ouverte sur le couloir. Sans couloir : decoupage binaire recursif (pieces >= 2,8 m de cote). Les portes
(1,2 m) suivent un arbre couvrant des pieces voisines (toutes atteignables) plus quelques portes en plus ; une porte
d'entree sur la facade. Le plan est ensuite tourne d'un quart de tour une fois sur deux.
Pieces nommees par surface decroissante (salon d'abord) ; mobilier tire selon le type de piece (CATALOG), place contre
les murs (face avant vers la piece, fronts.py) ou au centre, sans chevauchement, a plus de 1 m des portes, et refuse
s'il rend une partie de la maison inaccessible au G1 (Reach). Seed -> plan identique (reproductible)."""
import argparse
import os

import numpy as np

from scipy import ndimage

from .building import DOOR_W, WALL_T, Plan, _bounds, _manifest, _wall_segments
from .fronts import face_vec

MIN_ROOM = 2.8
STEP = 0.5
SUPPORT_SPECS = {       # type -> (sx le long du mur, sy profondeur, hauteur, couleur)
    "comptoir": (2.0, 0.6, 0.9, (0.75, 0.74, 0.70)),
    "bureau_meuble": (1.4, 0.7, 0.75, (0.45, 0.33, 0.22)),
    "chevet": (0.45, 0.45, 0.55, (0.40, 0.28, 0.18)),
}
# type de piece -> liste de (probabilite, mode, modele ou support:<type>, objets poses dessus)
# modes : wall (dos au mur), center (au milieu, on peut tourner autour), free (n'importe ou), corner, clock (mural)
CATALOG = {
    "salon": [(1.0, "wall", ["Sofa_01", "sofa_03"], []), (1.0, "wall", ["WoodenTable_01"], ["Television_01"]),
              (0.8, "free", ["ArmChair_01"], []), (0.8, "corner", ["potted_plant_01", "potted_plant_02"], []),
              (0.3, "wall", ["painted_wooden_bench"], [])],
    "cuisine": [(1.0, "center", ["dining_table"], ["wine_bottles_01", "ceramic_vase_01"]),
                (1.0, "wall", ["support:comptoir"], ["vintage_microwave"]),
                (0.9, "free", ["dining_chair_02"], []), (0.5, "free", ["dining_chair_02"], [])],
    "chambre": [(1.0, "wall", ["GothicBed_01"], []), (0.9, "wall", ["support:chevet"], ["potted_plant_04"]),
                (0.7, "wall", ["vintage_suitcase"], []), (0.3, "free", ["ArmChair_01"], [])],
    "bureau": [(1.0, "wall", ["support:bureau_meuble"], ["classic_laptop", "television_02"]),
               (0.9, "free", ["plastic_monobloc_chair_01"], []), (0.7, "corner", ["potted_plant_02"], []),
               (0.8, "clock", ["wall_clock"], [])],
    "reserve": [(1.0, "wall", ["old_military_crate"], ["ammo_box"]), (0.7, "wall", ["painted_wooden_bench"], []),
                (0.5, "wall", ["vintage_suitcase"], []), (0.4, "wall", ["old_military_crate"], [])],
    "salle de reunion": [(1.0, "center", ["dining_table"], []), (0.8, "free", ["dining_chair_02"], []),
                         (0.6, "free", ["plastic_monobloc_chair_01"], []), (0.6, "wall", ["sofa_03", "Sofa_01"], []),
                         (0.5, "clock", ["wall_clock"], [])],
    "couloir": [(0.5, "corner", ["potted_plant_02", "potted_plant_01"], [])],
}
ROOM_TYPES = ["cuisine", "chambre", "bureau", "reserve", "salle de reunion"]


def _q(rng, lo, hi):
    """Coordonnee aleatoire sur la grille de STEP m dans [lo, hi]."""
    k0, k1 = int(np.ceil(lo / STEP)), int(np.floor(hi / STEP))
    return None if k1 < k0 else float(rng.integers(k0, k1 + 1) * STEP)


def _bsp(rng, rect, splits, leaves, axis_only=None, depth=0):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    area = w * h
    can_x = w >= 2 * MIN_ROOM and axis_only in (None, "x")
    can_y = h >= 2 * MIN_ROOM and axis_only in (None, "y")
    stop = area < 14 or (area < 30 and rng.random() < 0.45) or (area < 45 and rng.random() < 0.15)
    if stop or not (can_x or can_y):
        leaves.append(rect)
        return
    split_x = can_x and (not can_y or (w >= h if rng.random() < 0.8 else rng.random() < 0.5))
    if split_x:
        c = _q(rng, x0 + MIN_ROOM, x1 - MIN_ROOM)
        splits.append(("v", c, y0, y1))
        _bsp(rng, (x0, y0, c, y1), splits, leaves, axis_only, depth + 1)
        _bsp(rng, (c, y0, x1, y1), splits, leaves, axis_only, depth + 1)
    else:
        c = _q(rng, y0 + MIN_ROOM, y1 - MIN_ROOM)
        splits.append(("h", c, x0, x1))
        _bsp(rng, (x0, y0, x1, c), splits, leaves, axis_only, depth + 1)
        _bsp(rng, (x0, c, x1, y1), splits, leaves, axis_only, depth + 1)


def _shared(a, b):
    """Bord commun de deux rectangles : ('v', x, lo, hi) / ('h', y, lo, hi) ou None."""
    for o, i0, i1, j0, j1 in (("v", 0, 2, 1, 3), ("h", 1, 3, 0, 2)):
        if abs(a[i1] - b[i0]) < 1e-6 or abs(b[i1] - a[i0]) < 1e-6:
            c = a[i1] if abs(a[i1] - b[i0]) < 1e-6 else a[i0]
            lo, hi = max(a[j0], b[j0]), min(a[j1], b[j1])
            if hi - lo >= DOOR_W + 0.8:
                return (o, c, lo, hi)
    return None


def _geometry(rng):
    W = float(rng.integers(20, 41) * STEP)          # 10..20 m
    H = float(rng.integers(16, 29) * STEP)          # 8..14 m
    if H > W:
        W, H = H, W
    splits, leaves, corridor = [], [], None
    if rng.random() < 0.6 and H >= 2 * MIN_ROOM + 1.8:
        cw = float(rng.choice([1.8, 2.0, 2.2]))
        cy = _q(rng, MIN_ROOM, H - MIN_ROOM - cw)
        corridor = (0.0, cy, W, cy + cw)
        splits += [("h", cy, 0.0, W), ("h", cy + cw, 0.0, W)]
        _bsp(rng, (0.0, 0.0, W, cy), splits, leaves, axis_only="x")
        _bsp(rng, (0.0, cy + cw, W, H), splits, leaves, axis_only="x")
        leaves.append(corridor)
    else:
        _bsp(rng, (0.0, 0.0, W, H), splits, leaves)
    n = len(leaves)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            s = _shared(leaves[i], leaves[j])
            if s:
                edges.append((i, j, s))
    # portes : toutes les pieces sur le couloir ; sinon arbre couvrant aleatoire (Kruskal) + quelques portes en plus
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ci = n - 1 if corridor else None
    order = rng.permutation(len(edges))
    chosen = []
    for k in sorted(order, key=lambda k: 0 if ci in edges[k][:2] else 1):
        i, j, s = edges[k]
        if find(i) != find(j):
            parent[find(i)] = find(j)
            chosen.append(edges[k])
        elif rng.random() < 0.2:
            chosen.append(edges[k])
    doors = []
    for i, j, (o, c, lo, hi) in chosen:
        d = _q(rng, lo + 0.9, hi - 0.9) if hi - lo >= 2.8 else None
        doors.append((o, c, d if d is not None else (lo + hi) / 2))
    # porte d'entree : couloir si present, sinon une piece de facade
    cand = [ci] if corridor else [k for k, r in enumerate(leaves) if r[0] == 0 or r[1] == 0 or r[2] == W or r[3] == H]
    e = leaves[int(rng.choice(cand))]
    sides = [s for s, ok in (("O", e[0] == 0), ("E", e[2] == W), ("S", e[1] == 0), ("N", e[3] == H)) if ok]
    side = str(rng.choice(sides))
    if side in "OE":
        x = 0.0 if side == "O" else W
        y = _q(rng, e[1] + 0.9, e[3] - 0.9) or (e[1] + e[3]) / 2
        if corridor:
            y = (e[1] + e[3]) / 2
        entrance = ("v", x, y)
        start = (x + (0.9 if side == "O" else -0.9), y, 0.0 if side == "O" else np.pi)
    else:
        y = 0.0 if side == "S" else H
        x = _q(rng, e[0] + 0.9, e[2] - 0.9) or (e[0] + e[2]) / 2
        entrance = ("h", y, x)
        start = (x, y + (0.9 if side == "S" else -0.9), np.pi / 2 if side == "S" else -np.pi / 2)
    doors.append(entrance)
    lines = splits + [("h", 0.0, 0.0, W), ("h", H, 0.0, W), ("v", 0.0, 0.0, H), ("v", W, 0.0, H)]
    walls = []
    for o, c, lo, hi in lines:
        ds = sorted(d - lo for (oo, cc, d) in doors if oo == o and abs(cc - c) < 1e-6 and lo < d < hi)
        walls.append((o, c, lo, hi, ds))
    return W, H, leaves, ci, walls, start, doors


def _transpose(W, H, leaves, walls, start, doors):
    leaves = [(y0, x0, y1, x1) for (x0, y0, x1, y1) in leaves]
    walls = [("v" if o == "h" else "h", c, lo, hi, ds) for (o, c, lo, hi, ds) in walls]
    doors = [("v" if o == "h" else "h", c, d) for (o, c, d) in doors]
    start = (start[1], start[0], np.pi / 2 - start[2])
    return H, W, leaves, walls, start, doors


def _door_points(doors):
    return np.array([[c, d] if o == "v" else [d, c] for (o, c, d) in doors])


def _model_ext(mid, cache={}):
    if mid not in cache:
        lo, hi = _bounds(_manifest(mid))
        cache[mid] = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    return cache[mid]


def _aabb_dist(p, box):
    x0, y0, x1, y1 = box
    dx = max(x0 - p[0], 0, p[0] - x1)
    dy = max(y0 - p[1], 0, p[1] - y1)
    return float(np.hypot(dx, dy))


class Reach:
    """Controle d'accessibilite : grille 10 cm, murs (portes ouvertes) + meubles, gonflage du rayon du G1 (0,42 m,
    comme explore.ROBOT_R) ; un meuble est refuse s'il enferme de la surface ou coupe une piece du depart."""
    RES, R = 0.1, 0.42

    def __init__(self, W, H, walls, rooms, start):
        self.W, self.H, self.rooms = W, H, rooms
        n = (int(round(W / self.RES)), int(round(H / self.RES)))
        self.c = (np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij"), -1) + 0.5) * self.RES
        occ = (self.c[..., 0] < WALL_T / 2) | (self.c[..., 0] > W - WALL_T / 2) |               (self.c[..., 1] < WALL_T / 2) | (self.c[..., 1] > H - WALL_T / 2)
        for (x0, y0, x1, y1, ds) in walls:
            for cxy, half, u in _wall_segments(x0, y0, x1, y1, ds):
                d = self.c - cxy
                along, across = d @ u, d @ np.array([-u[1], u[0]])
                occ |= (np.abs(along) <= half + WALL_T / 2) & (np.abs(across) <= WALL_T / 2)
        self.walls_occ = occ
        self.boxes = []
        self.si = tuple(np.clip((np.array(start[:2]) / self.RES).astype(int), 0, np.array(n) - 1))
        self.base = self._trapped(occ)

    def _trapped(self, occ):
        trav = ndimage.distance_transform_edt(~occ) * self.RES > self.R
        lab, _ = ndimage.label(trav)
        reach = lab == lab[self.si] if lab[self.si] else np.zeros_like(trav)
        per_room = {k: int(np.sum(reach & (self.c[..., 0] > r[0]) & (self.c[..., 0] < r[2]) & (self.c[..., 1] > r[1])
                                  & (self.c[..., 1] < r[3]))) for k, r in self.rooms.items()}
        return float(np.sum(trav & ~reach)) * self.RES ** 2, per_room

    def ok(self, box):
        occ = self.walls_occ.copy()
        for b in self.boxes + [box]:
            occ |= (self.c[..., 0] >= b[0]) & (self.c[..., 0] <= b[2]) & (self.c[..., 1] >= b[1]) & (self.c[..., 1] <= b[3])
        trapped, per_room = self._trapped(occ)
        if trapped > self.base[0] + 0.3 or any(v < 100 for v in per_room.values()):      # 100 cellules = 1 m2
            return False
        self.boxes.append(box)
        return True


def _yaw_facing(mid, n):
    """Cap (deg) qui tourne la face avant du modele vers la direction n (normale entrante du mur)."""
    f = face_vec(mid)
    return float(np.degrees(np.arctan2(n[1], n[0]) - np.arctan2(f[1], f[0]))) % 360.0


def _rot_ext(ext, yaw):
    c, s = abs(np.cos(np.radians(yaw))), abs(np.sin(np.radians(yaw)))
    return ext[0] * c + ext[1] * s, ext[0] * s + ext[1] * c


NORMALS = {0: (0.0, 1.0), 1: (0.0, -1.0), 2: (1.0, 0.0), 3: (-1.0, 0.0)}     # mur sud, nord, ouest, est


def _furnish(rng, name, rtype, rect, doors_xy, placed, layout, supports, start, reach):
    x0, y0, x1, y1 = rect
    inset = WALL_T / 2 + 0.03
    for prob, mode, choices, carried in CATALOG.get(rtype, []):
        if rng.random() > prob:
            continue
        item = str(rng.choice(choices))
        if item.startswith("support:"):
            kind = item.split(":")[1]
            sx, sy, hz, rgb = SUPPORT_SPECS[kind]
            ext = (sx, sy)
        else:
            ext = _model_ext(item)
        for _ in range(80):
            if mode == "clock":
                side = int(rng.integers(4))
                if side in (0, 1):      # mur sud / nord
                    x = rng.uniform(x0 + 0.6, x1 - 0.6)
                    y = y0 + inset + 0.03 if side == 0 else y1 - inset - 0.03
                    n = (0.0, 1.0) if side == 0 else (0.0, -1.0)
                else:
                    y = rng.uniform(y0 + 0.6, y1 - 0.6)
                    x = x0 + inset + 0.03 if side == 2 else x1 - inset - 0.03
                    n = (1.0, 0.0) if side == 2 else (-1.0, 0.0)
                if len(doors_xy) and np.min(np.hypot(*(doors_xy - [x, y]).T)) < 1.2:
                    continue
                yaw = _yaw_facing(item, n)
                layout.append((item, round(x, 3), round(y, 3), round(yaw, 1), None, 1.55))
                break
            if mode in ("wall", "corner"):
                side = int(rng.integers(4))
                horiz = side in (0, 1)              # le long d'un mur sud / nord
                n = NORMALS[side]
                if item.startswith("support:"):     # boite : grand cote le long du mur
                    yaw = 0.0 if horiz else 90.0
                    fx, fy = (ext[0], ext[1]) if horiz else (ext[1], ext[0])
                else:                               # face avant tournee vers la piece
                    yaw = _yaw_facing(item, n)
                    fx, fy = _rot_ext(ext, yaw)
                if horiz:
                    lo, hi = x0 + inset + fx / 2, x1 - inset - fx / 2
                    if hi < lo:
                        continue
                    x = rng.choice([lo, hi]) if mode == "corner" else rng.uniform(lo, hi)
                    y = y0 + inset + fy / 2 if side == 0 else y1 - inset - fy / 2
                else:
                    lo, hi = y0 + inset + fy / 2, y1 - inset - fy / 2
                    if hi < lo:
                        continue
                    y = rng.choice([lo, hi]) if mode == "corner" else rng.uniform(lo, hi)
                    x = x0 + inset + fx / 2 if side == 2 else x1 - inset - fx / 2
                gap = 0.15
            else:
                n = None
                yaw = float(rng.choice([0.0, 90.0, 180.0, 270.0]) + (rng.uniform(-15, 15) if mode == "free" else 0))
                fx, fy = _rot_ext(ext, yaw)
                m = 0.9 if mode == "center" else 0.3
                lo_x, hi_x = x0 + inset + m + fx / 2, x1 - inset - m - fx / 2
                lo_y, hi_y = y0 + inset + m + fy / 2, y1 - inset - m - fy / 2
                if hi_x < lo_x or hi_y < lo_y:
                    continue
                x, y = rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)
                gap = 0.6 if mode == "center" else 0.35
            box = (x - fx / 2, y - fy / 2, x + fx / 2, y + fy / 2)
            if len(doors_xy) and min(_aabb_dist(d, box) for d in doors_xy) < 1.0:
                continue
            if _aabb_dist(start[:2], box) < 1.0:
                continue
            if any(not (box[2] + gap <= q[0] or q[2] + gap <= box[0] or box[3] + gap <= q[1] or q[3] + gap <= box[1])
                   for q in placed):
                continue
            if not reach.ok(box):
                continue
            placed.append(box)
            if item.startswith("support:"):
                sname = f"{item.split(':')[1]}_{len(supports)}"
                sxa, sya = (fx, fy)
                supports[sname] = (round(x, 3), round(y, 3), sxa, sya, SUPPORT_SPECS[kind][2], SUPPORT_SPECS[kind][3])
                carrier, clong = sname, (sxa >= sya)
            else:
                layout.append((item, round(x, 3), round(y, 3), round(yaw, 1), None, None))
                carrier, clong = item, fx >= fy
            if carried:
                L = max(fx, fy)
                offs = [0.0] if len(carried) == 1 else list(np.linspace(-0.22 * L, 0.22 * L, len(carried)))
                for mid, off in zip(carried, offs):
                    px, py = (x + off, y) if clong else (x, y + off)
                    cy = _yaw_facing(mid, n) if n is not None else yaw
                    layout.append((mid, round(float(px), 3), round(float(py), 3), round(cy, 1), carrier, None))
            break


def random_plan(seed):
    """Plan aleatoire reproductible (graine -> meme maison)."""
    rng = np.random.default_rng(50_000 + seed)
    W, H, leaves, ci, walls, start, doors = _geometry(rng)
    if rng.random() < 0.5:
        W, H, leaves, walls, start, doors = _transpose(W, H, leaves, walls, start, doors)
    # murs au format de building.py : (x0, y0, x1, y1, [distances des portes depuis (x0, y0)])
    walls_xy = [((c, lo, c, hi, ds) if o == "v" else (lo, c, hi, c, ds)) for (o, c, lo, hi, ds) in walls]
    rooms, types = {}, {}
    order = sorted([k for k in range(len(leaves)) if k != ci],
                   key=lambda k: -(leaves[k][2] - leaves[k][0]) * (leaves[k][3] - leaves[k][1]))
    pool = ["salon"] + list(rng.permutation(ROOM_TYPES))
    count = {}
    for i, k in enumerate(order):
        t = pool[i] if i < len(pool) else str(rng.choice(["chambre", "bureau", "salle de reunion"]))
        count[t] = count.get(t, 0) + 1
        name = t if count[t] == 1 else f"{t} {count[t]}"
        rooms[name], types[name] = tuple(map(float, leaves[k])), t
    if ci is not None:
        rooms["couloir"], types["couloir"] = tuple(map(float, leaves[ci])), "couloir"
    doors_xy = _door_points(doors)
    layout, supports, placed = [], {}, []
    reach = Reach(W, H, walls_xy, rooms, start)
    for name, rect in rooms.items():
        near = np.array([p for p in doors_xy if rect[0] - 0.1 <= p[0] <= rect[2] + 0.1 and rect[1] - 0.1 <= p[1] <= rect[3] + 0.1])
        _furnish(rng, name, types[name], rect, near, placed, layout, supports, start, reach)
    return Plan(W, H, rooms, walls_xy, tuple(map(float, start)), supports, layout, jitter=False, name=f"maison {seed}")


def overview(b, path, title=""):
    """Vue de dessus d'un batiment (sans plafond) avec le nom des pieces."""
    import mujoco
    from PIL import Image, ImageDraw
    m, P = b.model, b.plan
    d = mujoco.MjData(m)
    d.qpos[:3] = [P.start[0], P.start[1], 0.79]
    d.qpos[3:7] = [np.cos(P.start[2] / 2), 0, 0, np.sin(P.start[2] / 2)]
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 720, 960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = [P.W / 2, P.H / 2, 0]
    cam.elevation, cam.azimuth = -89.9, 90
    t = np.tan(np.deg2rad(22.5))                     # camera libre : champ vertical 45 deg
    cam.distance = 1.08 * max(P.H / 2 / t, P.W / 2 / (t * 960 / 720)) + 2.5
    r.update_scene(d, cam)
    img = Image.fromarray(r.render())
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 960, 22], fill=(0, 0, 0))
    dr.text((6, 5), title, fill=(255, 255, 255))
    img.save(path)
    r.close()
    return img


def main():
    from .building import build
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "recon_g1_maisons"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from PIL import Image
    tiles = []
    for s in range(a.first, a.first + a.n):
        P = random_plan(s)
        b = build(s, P)
        n_t = sum(1 for o in b.objects if o.cls and not o.ignore)
        title = (f"maison {s} : {P.W:.1f} x {P.H:.1f} m, {len(P.rooms)} zones"
                 f"{' (couloir)' if 'couloir' in P.rooms else ''}, {n_t} objets COCO, "
                 f"{sum(1 for o in b.objects if o.cls is None and not o.ignore)} leurres")
        print(title, flush=True)
        tiles.append(overview(b, os.path.join(a.out, f"maison_{s:03d}.png"), title))
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    tw, th = 480, 360
    sheet = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t.resize((tw, th)), ((i % cols) * tw, (i // cols) * th))
    sheet.save(os.path.join(a.out, "mosaique.jpg"), quality=85)


if __name__ == "__main__":
    main()
