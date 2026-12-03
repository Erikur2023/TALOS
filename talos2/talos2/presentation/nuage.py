"""Rendu du vrai nuage LiDAR 3D d'une fouille (nuage_3d.npz, pose SLAM) depuis la caméra du plan « doll ».

    python -m talos2.presentation.plans --plans doll      # écrit doll_pose.npy (la caméra)
    python -m talos2.presentation.nuage                   # écrit nuage.jpg dans le même dossier

Points colorés par hauteur, sol atténué ; trait orange : trajectoire estimée par le SLAM (pas la pose vraie).
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

from talos2.presentation import cine as C
from talos2.recon_g1.housegen import random_plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maison", type=int, default=2, help="graine housegen (pour les dimensions de la maison)")
    ap.add_argument("--res", default=os.path.join(C.RACINE, "results", "fouille", "maison_2", "maison_2"),
                    help="dossier de la fouille (nuage_3d.npz, trajectoire.npz)")
    ap.add_argument("--out", default=C.OUT, help="dossier des images (doit contenir doll_pose.npy)")
    ap.add_argument("--zmax", type=float, default=2.25, help="coupe en hauteur (m), plafond retiré")
    a = ap.parse_args(argv)
    W, H = C.W, C.H
    cam = os.path.join(a.out, "doll_pose.npy")
    if not os.path.exists(cam):
        raise SystemExit(f"{cam} absent : lancer d'abord python -m talos2.presentation.plans --plans doll")
    v = np.load(cam)
    pose = dict(pos=v[0:3], fwd=v[3:6], up=v[6:9], fovy=float(v[9]))
    P = np.load(os.path.join(a.res, "nuage_3d.npz"))["points"].astype(np.float64)
    tr = np.load(os.path.join(a.res, "trajectoire.npz"))
    plan = random_plan(a.maison)
    keep = (P[:, 2] < a.zmax) & (P[:, 0] > -0.5) & (P[:, 0] < plan.W + 0.5) & (P[:, 1] > -0.5) & (P[:, 1] < plan.H + 0.5)
    P = P[keep]
    u, vv, z = C.project(P, pose)
    ok = (z > 0.3) & (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
    u, vv, P = u[ok], vv[ok], P[ok]
    h = np.clip(P[:, 2] / a.zmax, 0, 1)
    floor = P[:, 2] < 0.08
    lo, mid, hi = np.array([0.05, 0.25, 0.55]), np.array([0.15, 0.80, 1.0]), np.array([0.85, 0.97, 1.0])
    col = np.where((h < 0.5)[:, None], lo + (mid - lo) * (h / 0.5)[:, None], mid + (hi - mid) * ((h - 0.5) / 0.5)[:, None])
    alpha = np.where(floor, 0.18, 0.55)
    acc = np.zeros((H, W, 3), np.float32)
    np.add.at(acc, (vv.astype(int), u.astype(int)), (col * alpha[:, None]).astype(np.float32))
    acc = cv2.GaussianBlur(acc, (0, 0), 0.7)
    glow = cv2.GaussianBlur(acc, (0, 0), 6) + 0.5 * cv2.GaussianBlur(acc, (0, 0), 18)
    img = 1 - np.exp(-(acc * 1.6 + glow * 0.9))
    bg = np.zeros_like(img) + np.array([0.012, 0.02, 0.035], np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    bg += np.array([0.02, 0.05, 0.09], np.float32) * np.clip(1 - r, 0, 1)[..., None]
    img = np.clip(bg + img, 0, 1)
    dep = np.full((H, W), 99.0, np.float32)                 # pas de géométrie : le trajet n'est jamais masqué
    path = np.c_[tr["est"][:, :2], np.full(len(tr["est"]), 0.05)][::3]
    img = np.clip(C.overlay_polyline(img, dep, pose, path, width=4, glow=7), 0, 1)
    out = os.path.join(a.out, "nuage.jpg")
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(out, quality=95)
    print("points", len(P), "->", out)


if __name__ == "__main__":
    main()
