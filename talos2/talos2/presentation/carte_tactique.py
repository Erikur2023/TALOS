"""Carte tactique : vraie grille LiDAR d'une fouille (pose SLAM) + vraies pièces (recon_g1.pieces) + scénario
ILLUSTRATIF placé à la main (arme, personne, blessé, porte suspecte) + itinéraire du groupe d'intervention qui
minimise l'exposition (calculé : Dijkstra sur la grille, lignes de vue tracées sur la grille d'occupation).

    python -m talos2.presentation.carte_tactique                       # maison 2, scénario du pitch
    python -m talos2.presentation.carte_tactique --dry                 # chiffres seulement (carte_tactique_chiffres.json)
    python -m talos2.presentation.carte_tactique --scenario '{"arme": [12.2, 4.6], "blesse": [5.6, 11.2]}'   # autre scénario

Clés du scénario (m, repère de la maison) : arme, personne, blesse, porte. Les menaces ne viennent PAS du robot.
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, RegularPolygon  # noqa: E402

from talos2.recon_g1.housegen import random_plan  # noqa: E402

_RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--maison", type=int, default=2, help="graine housegen de la fouille")
ap.add_argument("--res", default=os.path.join(_RACINE, "results", "fouille", "maison_2", "maison_2"),
                help="dossier de la fouille (grille.npz, detections.json, pieces.json)")
ap.add_argument("--pieces", default=None, help="pieces.json (défaut : RES/pieces.json)")
ap.add_argument("--out", default=os.path.join(_RACINE, "results", "presentation"), help="dossier des sorties")
ap.add_argument("--scenario", default=os.environ.get("SC", "{}"), help="JSON des positions du scénario illustratif")
ap.add_argument("--dry", action="store_true", help="calcule les itinéraires sans dessiner")
A = ap.parse_args()
RES, OUT = A.res, A.out
os.makedirs(OUT, exist_ok=True)
_FONT = os.environ.get("TALOS_FONT") or r"C:\Windows\Fonts\bahnschrift.ttf"
if os.path.exists(_FONT):            # Bahnschrift : police système Windows, non redistribuée ; sinon DejaVu Sans
    fm.fontManager.addfont(_FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=_FONT).get_name()
g = np.load(os.path.join(RES, "grille.npz"))
occ, free, seen = g["occupied"], g["free"], g["seen"]
res, org = float(g["resolution"]), g["origine"]
nx, ny = occ.shape
xs = org[0] + (np.arange(nx) + 0.5) * res
ys = org[1] + (np.arange(ny) + 0.5) * res
X, Y = np.meshgrid(xs, ys, indexing="ij")
P = random_plan(A.maison)
start = np.array(P.start[:2])                        # entrée du robot = point de départ du groupe
with open(A.pieces or os.path.join(RES, "pieces.json"), encoding="utf-8") as f:
    pieces = json.load(f)
with open(os.path.join(RES, "detections.json"), encoding="utf-8") as f:
    det = json.load(f)
objs = [o for v in det["objets_par_piece"].values() for o in v if o["verdict"] == "vrai"]

inside = (X > 0.05) & (X < P.W - 0.05) & (Y > 0.05) & (Y < P.H - 0.05)
walk = free & inside & ~occ
# pièces trouvées par le robot (>= 5 m2), cellule -> id
rooms = [r for r in pieces["pieces"] if r["surface_m2"] >= 5.0]
rid = np.zeros(occ.shape, int)
for r in sorted(rooms, key=lambda r: -r["surface_m2"]):
    x0, y0, x1, y1 = r["boite"]
    rid[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & walk] = r["id"]

# --- scénario illustratif (placé à la main, valeurs du pitch par défaut) ---
SC = json.loads(A.scenario)
threats = {"arme": np.array(SC.get("arme", [11.0, 5.4])), "personne": np.array(SC.get("personne", [6.0, 5.2]))}
casualty = np.array(SC.get("blesse", [1.8, 11.5]))
door = np.array(SC.get("porte", [4.5, 7.66]))

def los(src, maxr=14.0):
    """Cellules en vue directe de src (rayons sur la grille d'occupation)."""
    vis = np.zeros(occ.shape, bool)
    blk = ndimage.binary_dilation(occ, iterations=1)
    cells = np.argwhere(walk)
    pts = np.c_[xs[cells[:, 0]], ys[cells[:, 1]]]
    d = np.linalg.norm(pts - src, axis=1)
    near = d < maxr
    cells, pts, d = cells[near], pts[near], d[near]
    n = np.maximum(2, (d / (res * 0.5)).astype(int))
    nmax = n.max()
    t = np.linspace(0, 1, nmax)[None, :]
    sx = src[0] + (pts[:, 0:1] - src[0]) * t
    sy = src[1] + (pts[:, 1:2] - src[1]) * t
    ii = np.clip(((sx - org[0]) / res).astype(int), 0, nx - 1)
    jj = np.clip(((sy - org[1]) / res).astype(int), 0, ny - 1)
    hit = blk[ii, jj] & (t < 0.97) & (t > 0.03)
    ok = ~hit.any(1)
    vis[cells[ok, 0], cells[ok, 1]] = True
    return vis

expo = np.zeros(occ.shape, bool)
for s in threats.values():
    expo |= los(s)

# --- itinéraires : le plus court vs le moins exposé (Dijkstra sur la grille, couloir de 0,35 m de dégagement) ---
clear = ndimage.distance_transform_edt(~occ) * res
trav = walk & (clear > 0.32)
idx = np.full(occ.shape, -1, int); cells = np.argwhere(trav); idx[trav] = np.arange(len(cells))
def graph(cost):
    R, Cc, Wt = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = cells; b = a + [di, dj]
        ok = (b[:, 0] >= 0) & (b[:, 0] < nx) & (b[:, 1] >= 0) & (b[:, 1] < ny)
        a, b = a[ok], b[ok]; ok = trav[b[:, 0], b[:, 1]]; a, b = a[ok], b[ok]
        w = res * np.hypot(di, dj) * 0.5 * (cost[a[:, 0], a[:, 1]] + cost[b[:, 0], b[:, 1]])
        ia, ib = idx[a[:, 0], a[:, 1]], idx[b[:, 0], b[:, 1]]
        R += [ia, ib]; Cc += [ib, ia]; Wt += [w, w]
    n = len(cells)
    return csr_matrix((np.concatenate(Wt), (np.concatenate(R), np.concatenate(Cc))), shape=(n, n))
def nearest(p):
    return int(np.argmin(np.hypot(xs[cells[:, 0]] - p[0], ys[cells[:, 1]] - p[1])))
s_i, t_i = nearest(start), nearest(casualty)
def route(cost):
    _, pred = dijkstra(graph(cost), indices=s_i, return_predecessors=True)
    k, out = t_i, []
    while k >= 0:
        out.append(cells[k]); k = pred[k]
    c = np.array(out[::-1])
    return np.c_[xs[c[:, 0]], ys[c[:, 1]]], c
base = 1.0 + 0.6 * np.clip((0.7 - clear) / 0.4, 0, 1)
r_short, c_short = route(base)
near_door = np.hypot(X - door[0], Y - door[1]) < 1.2
r_safe, c_safe = route(base + 40.0 * expo + 60.0 * near_door)
def stats(c, r):
    L = np.sum(np.hypot(*np.diff(r, axis=0).T))
    seg = np.hypot(*np.diff(r, axis=0).T)
    e = expo[c[1:, 0], c[1:, 1]]
    return L, float(np.sum(seg[e]))
Ls, Es = stats(c_short, r_short); Lf, Ef = stats(c_safe, r_safe)
print(f"court {Ls:.1f} m dont {Es:.1f} m expose ; sur {Lf:.1f} m dont {Ef:.1f} m expose")
with open(os.path.join(OUT, "carte_tactique_chiffres.json"), "w") as f:
    json.dump({"maison": A.maison, "scenario": dict(arme=threats["arme"].tolist(), personne=threats["personne"].tolist(),
                                                    blesse=casualty.tolist(), porte=door.tolist()),
               "court_m": round(Ls, 1), "court_expose_m": round(Es, 1), "sur_m": round(Lf, 1),
               "sur_expose_m": round(Ef, 1)}, f, indent=2)

if A.dry:
    sys.exit(0)
# --- dessin ---
BG = "#060b14"
fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
ax = fig.add_axes([0.02, 0.05, 0.96, 0.9]); ax.set_facecolor(BG)
img = np.zeros(occ.shape + (4,))
img[walk & seen] = (0.08, 0.12, 0.18, 1)
green, orange, red = np.array([0.15, 0.78, 0.45]), np.array([1.0, 0.62, 0.15]), np.array([0.95, 0.22, 0.22])
level = {}
for r in rooms:
    m = rid == r["id"]
    e = (expo & m).sum() / max(1, m.sum())
    th = any((rid[int((p[0] - org[0]) / res), int((p[1] - org[1]) / res)] == r["id"]) for p in threats.values())
    lv = "rouge" if th else ("orange" if e > 0.25 else "vert")
    level[r["id"]] = lv
    c = {"rouge": red, "orange": orange, "vert": green}[lv]
    img[m] = (*(0.08 + (0.30 if lv == 'rouge' else 0.16) * c), 1)
img[expo & walk & (rid == 0)] = (*(0.08 + 0.16 * orange), 1)
img[occ & inside] = (0.70, 0.80, 0.90, 1)
ext = [org[0], org[0] + nx * res, org[1], org[1] + ny * res]
ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")
# zone battue par les menaces (hachures légères)
ex = np.zeros(occ.shape + (4,)); ex[expo & walk] = (*red, 0.22)
ax.imshow(np.transpose(ex, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")
glow = [pe.Stroke(linewidth=9, foreground="#22d3ee", alpha=0.25), pe.Normal()]
ax.plot(r_short[:, 0], r_short[:, 1], "--", color="#94a3b8", lw=2.2, alpha=0.8, dashes=(5, 4))
ax.plot(r_safe[:, 0], r_safe[:, 1], "-", color="#22d3ee", lw=4.0, path_effects=glow, solid_capstyle="round")
for f in (0.3, 0.6, 0.85):
    k = int(f * (len(r_safe) - 1)); d = r_safe[min(k + 3, len(r_safe) - 1)] - r_safe[k]
    ax.annotate("", xy=r_safe[k] + d, xytext=r_safe[k], arrowprops=dict(arrowstyle="-|>", color="#22d3ee", lw=0, mutation_scale=26))
for o in objs:
    ax.plot(o["x"], o["y"], "o", ms=4, color="#cbd5e1", alpha=0.55, mec="none")
def tag(x, y, t, c, dx=0.35, dy=0.35, fs=15):
    ax.text(x + dx, y + dy, t, color=c, fontsize=fs, 
            path_effects=[pe.withStroke(linewidth=4, foreground=BG)])
ax.add_patch(RegularPolygon(threats["arme"], 3, radius=0.42, color="#ef4444", ec="white", lw=1.5, zorder=5))
tag(*threats["arme"], "WEAPON", "#fecaca")
ax.add_patch(Circle(threats["personne"], 0.34, color="#ef4444", ec="white", lw=1.5, zorder=5))
tag(*threats["personne"], "ARMED PERSON?", "#fecaca", dx=-2.9, dy=0.5)
ax.add_patch(Circle(casualty, 0.42, color="#2563eb", ec="white", lw=1.5, zorder=5))
ax.plot(*casualty, marker="P", ms=17, color="white", zorder=6)
tag(*casualty, "CASUALTY", "#bfdbfe", dx=0.5, dy=0.45)
ax.add_patch(FancyBboxPatch(door - 0.28, 0.56, 0.56, boxstyle="round,pad=0.02", color="#f59e0b", ec="white", lw=1.5, zorder=5))
tag(*door, "SUSPECT DOOR", "#fde68a", dx=0.45, dy=-0.15, fs=13)
ax.plot(*start, marker="s", ms=13, color="#22d3ee", mec="white", mew=1.5, zorder=6)
tag(*start, "ENTRY", "#a5f3fc", dx=0.35, dy=-0.75)
for r in rooms:
    cx, cy = r["centre"]
    c = {"rouge": "#fca5a5", "orange": "#fdba74", "vert": "#86efac"}[level[r["id"]]]
    ax.text(cx, cy, f"P{r['id']}", color=c, fontsize=13, ha="center", va="center", alpha=0.9,
            path_effects=[pe.withStroke(linewidth=3, foreground=BG)])
ax.set_xlim(-0.6, P.W + 0.6); ax.set_ylim(-0.8, P.H + 0.6); ax.set_aspect("equal"); ax.axis("off")
# légende
items = [("#ef4444", "high-risk room"), ("#f59e0b", "exposed room"), ("#22c55e", "cleared"),
         ("#22d3ee", f"recommended route: {Lf:.1f} m, {Ef:.1f} m in line of sight"),
         ("#94a3b8", f"shortest path: {Ls:.1f} m, {Es:.1f} m in line of sight")]
from matplotlib.patches import Rectangle
for i, (c, t) in enumerate(items):
    x0 = [0.03, 0.14, 0.255, 0.44, 0.75][i]
    if i < 3:
        fig.patches.append(Rectangle((x0, 0.022), 0.011, 0.018, transform=fig.transFigure, color=c))
    else:
        fig.patches.append(Rectangle((x0 - 0.002, 0.029), 0.016, 0.004, transform=fig.transFigure, color=c))
    fig.text(x0 + 0.018, 0.031, t, color="#cbd5e1", fontsize=14, va="center")
fig.text(0.97, 0.965, f"ILLUSTRATIVE SCENARIO on the real LiDAR map (house {A.maison}, no GPS)", color="#64748b",
         fontsize=13, ha="right", va="center")
fig.savefig(os.path.join(OUT, "carte_tactique.png"), facecolor=BG)
print("ok ->", os.path.join(OUT, "carte_tactique.png"))
