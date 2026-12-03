"""Carte 3D de la fouille : nuage LiDAR 3D accumulé -> fichier .ply + image en perspective.

    python -m talos2.carte3d DOSSIER/seed_N

Entrée : DOSSIER/seed_N/nuage_3d.npz (format du plan d'équipe § 4.2) :
  points float32[N, 3] (repère monde, pose estimée, voxels de 5 cm), pose "slam" | "vrai".
Sorties : carte_3d.ply (binaire, x y z + couleur selon la hauteur ; s'ouvre dans CloudCompare / MeshLab) et
carte_3d.png (vue en perspective depuis un coin, plafond coupé à 2 m pour voir l'intérieur des pièces).
Aucune dépendance au simulateur : le module ne lit que le fichier de points.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

COUPE_PLAFOND = 2.0      # m : on retire le plafond (et ce qui est au-dessus) pour voir l'intérieur
SOL = 0.03               # m : sous cette hauteur, point du sol (affiché en gris clair, discret)
MARGE_EMPRISE = 0.5      # m : marge autour de l'emprise de la maison (cases vues de grille.npz)
Z_MIN, Z_MAX = -0.3, 3.5  # m : hauteurs gardées (le plafond reste dans le .ply, il est coupé à l'image)


def couleurs_hauteur(z: np.ndarray, zmax: float = COUPE_PLAFOND) -> np.ndarray:
    """Couleur RGB uint8 selon la hauteur (sol gris clair, puis bleu -> vert -> jaune -> rouge vers le haut)."""
    t = np.clip(z / zmax, 0.0, 1.0)
    # palette simple « turbo » approchée par 5 points de contrôle (pas de dépendance)
    pts = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    rgb = np.array([[48, 18, 160], [30, 160, 230], [60, 200, 90], [240, 200, 40], [210, 40, 30]], float)
    c = np.stack([np.interp(t, pts, rgb[:, k]) for k in range(3)], 1)
    c[z < SOL] = (205, 205, 200)
    return c.astype(np.uint8)


def ecrire_ply(chemin: str, pts: np.ndarray, rgb: np.ndarray) -> None:
    """PLY binaire little-endian : x y z (float32) + red green blue (uint8)."""
    n = len(pts)
    tete = ("ply\nformat binary_little_endian 1.0\ncomment TALOS carte 3D (LiDAR simule, pose estimee)\n"
            f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii")
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(chemin, "wb") as f:
        f.write(tete)
        f.write(rec.tobytes())


def lire_ply(chemin: str) -> tuple[np.ndarray, np.ndarray]:
    """Relit un PLY écrit par ecrire_ply (pour les tests)."""
    data = open(chemin, "rb").read()
    fin = data.index(b"end_header\n") + len(b"end_header\n")
    n = int([l for l in data[:fin].decode("ascii").split("\n") if l.startswith("element vertex")][0].split()[-1])
    rec = np.frombuffer(data[fin:], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"),
                                           ("b", "u1")], count=n)
    return np.c_[rec["x"], rec["y"], rec["z"]], np.c_[rec["r"], rec["g"], rec["b"]]


def vue_perspective(pts: np.ndarray, rgb: np.ndarray, w: int = 1400, h: int = 900, azimut: float = -55.0,
                    elevation: float = 50.0) -> np.ndarray:
    """Image en perspective (projection centrale, z-buffer par points, taille de point selon la distance)."""
    img = np.full((h, w, 3), 250, np.uint8)
    if len(pts) == 0:
        return img
    c = pts.mean(0)
    ext = float(np.max(pts.max(0) - pts.min(0)))
    az, el = np.radians(azimut), np.radians(elevation)
    d = 1.25 * ext + 2.0
    oeil = c + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    avant = (c - oeil) / np.linalg.norm(c - oeil)
    droite = np.cross(avant, [0.0, 0.0, 1.0])
    droite /= np.linalg.norm(droite)
    haut = np.cross(droite, avant)
    q = pts - oeil
    xc, yc, zc = q @ droite, q @ haut, q @ avant
    ok = zc > 0.1
    f = 0.95 * min(w, h) / (ext / d * 1.15)
    u = (w / 2 + f * xc[ok] / zc[ok]).astype(int)
    v = (h / 2 - f * yc[ok] / zc[ok]).astype(int)
    z, col = zc[ok], rgb[ok]
    dedans = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
    u, v, z, col = u[dedans], v[dedans], z[dedans], col[dedans]
    ordre = np.argsort(-z)                 # du plus loin au plus proche : les proches écrasent les lointains
    u, v, col = u[ordre], v[ordre], col[ordre]
    bgr = col[:, ::-1]
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):          # points de 2x2 pixels : surfaces pleines
        img[v + dv, u + du] = bgr
    return img


def legende(img: np.ndarray, info: dict) -> np.ndarray:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 34), (30, 30, 30), -1)
    txt = (f"Carte 3D TALOS  |  {info['n_points']:,} points (voxels 5 cm)  |  pose {info['pose']}  |  "
           f"plafond coupe a {COUPE_PLAFOND:.1f} m  |  couleur = hauteur").replace(",", " ")
    cv2.putText(img, txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    # échelle de couleur
    zs = np.linspace(0, COUPE_PLAFOND, 200)
    barre = couleurs_hauteur(zs)[:, ::-1]
    for i, cl in enumerate(barre):
        cv2.line(img, (w - 40, h - 30 - i), (w - 20, h - 30 - i), tuple(int(x) for x in cl), 1)
    cv2.putText(img, "0 m", (w - 80, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, f"{COUPE_PLAFOND:.0f} m", (w - 80, h - 226), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1,
                cv2.LINE_AA)
    return img


def emprise(dossier: str, pts: np.ndarray):
    """Boîte (xmin, ymin, xmax, ymax) de la maison. Le LiDAR voit jusqu'à ~40 m par les ouvertures : on ne garde que
    l'emprise des cases vues de la grille 2D (grille.npz, plan § 4.1) + 0,5 m ; à défaut, centiles 2–98 % + 1 m."""
    g = os.path.join(dossier, "grille.npz")
    if os.path.exists(g):
        z = np.load(g, allow_pickle=False)
        vu = np.argwhere(z["seen"])
        if len(vu):
            res, org = float(z["resolution"]), np.asarray(z["origine"], float)
            lo = org + vu.min(0) * res - MARGE_EMPRISE
            hi = org + (vu.max(0) + 1) * res + MARGE_EMPRISE
            return (lo[0], lo[1], hi[0], hi[1]), "grille.npz (cases vues) + 0,5 m"
    if len(pts) == 0:
        return None, "nuage vide"
    lo, hi = np.percentile(pts[:, :2], 2, 0) - 1.0, np.percentile(pts[:, :2], 98, 0) + 1.0
    return (lo[0], lo[1], hi[0], hi[1]), "centiles 2-98 % + 1 m (pas de grille.npz)"


def _sol_carte2d(dossier: str):
    g = os.path.join(dossier, "grille.npz")
    if not os.path.exists(g):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    z = np.load(g, allow_pickle=False)
    res, org = float(z["resolution"]), np.asarray(z["origine"], float)
    ij = np.argwhere(z["free"])
    sub = np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]])     # 4 points par case de 10 cm
    xy = (org + (ij[:, None, :] + sub[None]) * res).reshape(-1, 2)
    sol = np.c_[xy, np.zeros(len(xy))].astype(np.float32)
    return sol, np.full((len(sol), 3), (215, 212, 205), np.uint8)


def carte3d(dossier: str) -> dict:
    """Lit dossier/nuage_3d.npz, écrit carte_3d.ply et carte_3d.png ; retourne un petit résumé."""
    src = os.path.join(dossier, "nuage_3d.npz")
    z = np.load(src, allow_pickle=False)
    pts = np.asarray(z["points"], np.float32).reshape(-1, 3)
    pose = str(z["pose"]) if "pose" in z.files else "inconnue"
    pts = pts[np.isfinite(pts).all(1)]
    n_brut = len(pts)
    boite, source = emprise(dossier, pts)
    if boite is not None:
        x0, y0, x1, y1 = boite
        dedans = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
                  & (pts[:, 2] >= Z_MIN) & (pts[:, 2] <= Z_MAX))
        pts = pts[dedans]
    rgb = couleurs_hauteur(pts[:, 2])
    ecrire_ply(os.path.join(dossier, "carte_3d.ply"), pts, rgb)          # le .ply garde tout, plafond compris
    vis = pts[:, 2] < COUPE_PLAFOND
    # sol de l'image : cases LIBRES de la carte 2D (le LiDAR de tête, -7° à +52°, voit peu le sol) ; image seulement
    sol, rgb_sol = _sol_carte2d(dossier)
    info = dict(n_points=int(len(pts)), n_hors_maison_retires=int(n_brut - len(pts)), emprise_source=source,
                pose=pose,
                emprise_m=[round(float(x), 2) for x in (pts.max(0) - pts.min(0))] if len(pts) else [0, 0, 0])
    img = legende(vue_perspective(np.vstack([sol, pts[vis]]), np.vstack([rgb_sol, rgb[vis]])), info)
    cv2.imwrite(os.path.join(dossier, "carte_3d.png"), img)
    info.update(ply="carte_3d.ply", png="carte_3d.png")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="nuage_3d.npz -> carte_3d.ply + carte_3d.png")
    ap.add_argument("dossier", help="dossier d'une graine de mission (contient nuage_3d.npz)")
    a = ap.parse_args(argv)
    print(json.dumps(carte3d(a.dossier), ensure_ascii=False))


if __name__ == "__main__":
    main()
