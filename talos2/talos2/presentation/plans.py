"""Plans fixes dans la maison 2 habillée en zone de combat (rendus du pitch).

    python -m talos2.presentation.plans                          # tous les plans, rendu 2x (lent : ~1 min par plan)
    python -m talos2.presentation.plans --plans front,lidar --ss 1   # aperçu rapide en 1x

Plans : front (G1 de face dans le couloir), shoulder (par-dessus l'épaule, points LiDAR), lidar (vue plongeante,
nuage LiDAR simulé), couloir (vue de test du couloir), doll (maison en coupe + trajet réel de la fouille).
Les cadrages sont réglés pour la maison housegen graine 2 ; « doll » lit la trajectoire d'une fouille de cette maison
(--res, voir README.md) et écrit aussi doll_pose.npy, la caméra reprise par `nuage`.
"""
import argparse
import os

import mujoco
import numpy as np

from talos2.presentation import cine as C

TOUS = ("front", "shoulder", "lidar", "couloir", "doll")


def tint(m, name, rgba):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, name)
    if i >= 0:
        m.mat_rgba[i] = rgba


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", default=",".join(TOUS), help=f"liste séparée par des virgules parmi {', '.join(TOUS)}")
    ap.add_argument("--ss", type=int, default=2, help="suréchantillonnage (2 = qualité pitch, 1 = aperçu)")
    ap.add_argument("--maison", type=int, default=2, help="graine housegen (cadrages réglés pour 2)")
    ap.add_argument("--res", default=os.path.join(C.RACINE, "results", "fouille", "maison_2", "maison_2"),
                    help="dossier de la fouille (trajectoire.npz) pour le plan doll")
    ap.add_argument("--out", default=C.OUT, help="dossier des images")
    a = ap.parse_args(argv)
    which = [w.strip() for w in a.plans.split(",") if w.strip()]
    inconnus = set(which) - set(TOUS)
    if inconnus:
        ap.error(f"plans inconnus : {', '.join(sorted(inconnus))}")
    C.SS = a.ss
    C.set_out(a.out)

    lane = [(x, 6.9, 0.55) for x in np.arange(1.0, 12.0, 0.5)]      # couloir laissé libre pour le robot
    b = C.combat_scene(a.maison, keep_clear=lane)
    m = b.model
    tint(m, "corridor_photo", [0.50, 0.46, 0.42, 1])
    tint(m, "floor_photo", [0.62, 0.55, 0.48, 1])

    def lidar_layer(rgb, dep, pose, d, n=4, size=1, alpha=0.7, zmax=2.3):
        P, src = C.lidar_points(b, d, n_scans=n)
        P = P[P[:, 2] < zmax]
        return C.overlay_points(rgb, dep, pose, P, src, size=size, alpha=alpha)

    if "front" in which:
        d = C.walk_to(b, 10.2, 6.9, np.pi, secs=2.6, vx=0.45)
        C.mood(m, warm_rooms=["bureau 3", "reserve", "cuisine", "salon"], cool_rooms=["couloir"])
        x, y = d.qpos[0], d.qpos[1]
        c = C.cam([x - 0.2, y + 0.15, 0.95], 2.9, 14, 3)
        rgb, dep, pose = C.render(b, d, c, ceiling=True, fovy=34)
        C.save(C.grade(rgb, dep, fog=(0.10, 0.09, 0.08), fog_k=0.05, focus=2.9, dof=0.3, exposure=1.9, seed=1),
               "front.jpg")

    if "shoulder" in which:
        d = C.walk_to(b, 4.6, 6.9, 0.0, secs=2.6, vx=0.45)
        C.mood(m, warm_rooms=["bureau 3", "reserve", "cuisine", "chambre"], cool_rooms=["couloir"])
        x, y = d.qpos[0], d.qpos[1]
        c = C.cam([x + 1.6, y, 0.95], 3.4, -14, -6)
        rgb, dep, pose = C.render(b, d, c, ceiling=True, fovy=42)
        rgb = lidar_layer(rgb, dep, pose, d, n=2, alpha=0.35)
        C.save(C.grade(rgb, dep, fog=(0.10, 0.09, 0.08), fog_k=0.05, focus=3.4, dof=0.22, exposure=1.9, seed=2),
               "shoulder.jpg")

    if "lidar" in which:
        d = C.walk_to(b, 4.6, 6.9, 0.0, secs=2.6, vx=0.45)
        C.mood(m, warm_rooms=["bureau 3"], cool_rooms=["couloir"])
        x, y = d.qpos[0], d.qpos[1]
        c = C.cam([x + 2.5, y, 0.8], 6.5, -38, -22)
        rgb, dep, pose = C.render(b, d, c, ceiling=False, fovy=45)
        rgb = lidar_layer(rgb * 0.45, dep, pose, d, n=10, size=2, alpha=0.95, zmax=2.45)
        C.save(C.grade(rgb, dep, fog=(0.02, 0.04, 0.07), fog_k=0.04, exposure=1.3, bloom=0.5, seed=3), "lidar.jpg")

    if "couloir" in which:
        d = C.walk_to(b, 4.6, 6.9, 0.0, secs=2.6, vx=0.45)
        C.mood(m, warm_rooms=["bureau 3", "reserve"], cool_rooms=["couloir"])
        x, y = d.qpos[0], d.qpos[1]
        c = C.cam([x + 1.6, y, 0.95], 3.4, -14, -7)
        rgb, dep, pose = C.render(b, d, c, ceiling=True, fovy=42)
        P, src = C.lidar_points(b, d, n_scans=4)
        rgb = C.overlay_points(rgb, dep, pose, P, src, size=2, alpha=0.75)
        C.save(C.grade(rgb, dep, focus=3.4, dof=0.25, exposure=1.35), "test_couloir.jpg")

    if "doll" in which:
        f = os.path.join(a.res, "trajectoire.npz")
        if not os.path.exists(f):
            raise SystemExit(f"{f} absent : lancer d'abord la fouille de la maison (voir README.md) ou passer --res")
        tr = np.load(f)
        k = int(0.62 * len(tr["t"]))                    # robot arrêté aux 62 % de son trajet réel
        xr, yr, ar = tr["vrai"][k]
        d = C.walk_to(b, xr, yr, ar, secs=0.0)
        C.mood(m, warm_rooms=["salon", "cuisine", "reserve", "bureau 2", "chambre", "bureau"], cool_rooms=["couloir"])
        m.light_diffuse[C.light(m, "sun")] = [0.42, 0.42, 0.45]
        c = C.cam([10.0, 6.0, 0.0], 25.0, -62, -52)
        rgb, dep, pose = C.render(b, d, c, ceiling=False, fovy=40)
        path = np.c_[tr["vrai"][:k, :2], np.full(k, 0.06)][::3]
        rgb = C.overlay_polyline(rgb, dep, pose, path, width=5, glow=8)
        C.save(C.grade(rgb, dep, fog=(0.10, 0.09, 0.085), fog_k=0.018, exposure=1.45, vignette=0.6, seed=4), "doll.jpg")
        np.save(os.path.join(C.OUT, "doll_pose.npy"), np.r_[pose["pos"], pose["fwd"], pose["up"], pose["fovy"]])
    print("ok")


if __name__ == "__main__":
    main()
