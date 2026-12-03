"""Localisation sans la pose du simulateur : odométrie LiDAR KISS-ICP sur le LiDAR 3D simulé (``lidar3d_sim``).

KISS-ICP : MIT, https://github.com/PRBonn/kiss-icp (``pip install kiss-icp``, roues Windows disponibles).
Pas de FAST-LIO2 (GPL-2.0). Pas de fermeture de boucle : c'est une odométrie, la dérive s'accumule.

Initialisation : la pose de départ (entrée du bâtiment) est supposée connue, comme l'emprise du bâtiment
(ASSUMPTION, cohérente avec ``explore.GridMap.fence``). Ensuite seule la LiDAR est utilisée.

Mesure (pose vraie pour la commande, odométrie calculée en parallèle et comparée à la vérité MuJoCo) :

    python -m talos2.recon_g1.slam --seeds 0 1 2 3 4 5 --tmax 300 --out results/slam_odometrie
    python -m talos2.recon_g1.slam --houses --seeds 0 1 2 --tmax 300 --out results/slam_odometrie

Erreurs rapportées (2D, pelvis) : APE translation (médiane, RMSE, max), erreur de cap, dérive finale en % de la
distance parcourue, RPE sur des segments de 5 m.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP

from .lidar3d_sim import MOUNT_POS, RANGE_MAX

VOXEL = 0.10            # m, réglé sur la graine 0 du plan fixe uniquement (0,08 / 0,10 / 0,15 essayés, voir NOTES_slam.md)


def make_config(voxel=VOXEL) -> KISSConfig:
    c = KISSConfig()
    c.data.max_range = RANGE_MAX
    c.data.min_range = 0.3
    c.data.deskew = False            # image instantanée dans la simulation (voir lidar3d_sim)
    c.mapping.voxel_size = voxel
    c.mapping.max_points_per_voxel = 20
    c.adaptive_threshold.initial_threshold = 0.5
    c.adaptive_threshold.min_motion_th = 0.02
    c.registration.max_num_threads = 2
    return c


def yaw_from_R(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


class LidarOdometry:
    """Pose du pelvis (x, y, cap) estimée à partir des seules images LiDAR, après une pose initiale connue."""

    def __init__(self, R0: np.ndarray, p0: np.ndarray, voxel=VOXEL):
        """R0, p0 : orientation et position du capteur au départ (pose initiale supposée connue)."""
        self.T0 = np.eye(4)
        self.T0[:3, :3], self.T0[:3, 3] = R0, p0
        self.kiss = KissICP(make_config(voxel))
        self.T = self.T0.copy()
        self.n = 0
        self.t_icp = 0.0

    def update(self, pts: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self.kiss.register_frame(np.ascontiguousarray(pts, dtype=np.float64), np.zeros(len(pts)))
        self.t_icp += time.perf_counter() - t0
        self.n += 1
        self.T = self.T0 @ self.kiss.last_pose
        return self.T

    @property
    def pose2d(self) -> tuple[float, float, float]:
        R, p = self.T[:3, :3], self.T[:3, 3]
        pel = p - R @ MOUNT_POS                       # capteur -> pelvis (montage connu)
        return float(pel[0]), float(pel[1]), yaw_from_R(R)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def pose_errors(true_xyyaw: np.ndarray, est_xyyaw: np.ndarray, seg=5.0) -> dict:
    """APE / dérive / RPE 2D entre deux trajectoires synchrones (N, 3)."""
    tr, es = np.asarray(true_xyyaw, float), np.asarray(est_xyyaw, float)
    e = np.hypot(*(tr[:, :2] - es[:, :2]).T)
    ey = np.abs(wrap(tr[:, 2] - es[:, 2]))
    step = np.hypot(*np.diff(tr[:, :2], axis=0).T) if len(tr) > 1 else np.zeros(0)
    dist = float(step.sum())
    cum = np.r_[0.0, np.cumsum(step)]
    rpe = []
    j = 0
    for i in range(len(tr)):                      # segments de `seg` m (vérité), erreur de translation relative
        while j < len(tr) and cum[j] - cum[i] < seg:
            j += 1
        if j >= len(tr):
            break
        dt = tr[j, :2] - tr[i, :2]
        de = es[j, :2] - es[i, :2]
        c, s = np.cos(-tr[i, 2]), np.sin(-tr[i, 2])
        ce, se = np.cos(-es[i, 2]), np.sin(-es[i, 2])
        lt = np.array([c * dt[0] - s * dt[1], s * dt[0] + c * dt[1]])
        le = np.array([ce * de[0] - se * de[1], se * de[0] + ce * de[1]])
        rpe.append(np.linalg.norm(lt - le) / (cum[j] - cum[i]))
    return {
        "ape_mediane_m": round(float(np.median(e)), 3), "ape_rmse_m": round(float(np.sqrt(np.mean(e ** 2))), 3),
        "ape_max_m": round(float(e.max()), 3), "erreur_cap_mediane_deg": round(float(np.degrees(np.median(ey))), 2),
        "erreur_cap_max_deg": round(float(np.degrees(ey.max())), 2), "distance_m": round(dist, 1),
        "erreur_finale_m": round(float(e[-1]), 3),
        "derive_finale_pct": round(float(100 * e[-1] / max(dist, 1e-6)), 2),
        f"rpe_{seg:g}m_pct_moyenne": round(float(100 * np.mean(rpe)), 2) if rpe else None,
        "images": int(len(tr)),
    }


def main(argv=None):
    from .mission import ROOT, Mission
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--houses", action="store_true")
    ap.add_argument("--tmax", type=float, default=300.0)
    ap.add_argument("--voxel", type=float, default=VOXEL)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "slam_odometrie"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for s in a.seeds:
        plan = None
        if a.houses:
            from .housegen import random_plan
            plan = random_plan(s)
        tag = f"{'maison' if a.houses else 'seed'}_{s}"
        mis = Mission(s, tmax=a.tmax, out_dir=os.path.join(a.out, tag), video=False, plan=plan, pose="eval",
                      voxel=a.voxel, detect=False)
        r = mis.run(verbose=False)
        err = pose_errors(np.array(mis.odo_log["vrai"]), np.array(mis.odo_log["estime"]))
        err.update({"graine": s, "plan": mis.P.name, "duree_s": r["metriques"]["duree_s"], "fin": r["metriques"]["fin"],
                    "chutes": r["metriques"]["chutes"],
                    "icp_ms_par_image": round(1000 * mis.odo.t_icp / max(1, mis.odo.n), 1)})
        with open(os.path.join(a.out, tag, "odometrie.json"), "w", encoding="utf-8") as f:
            json.dump({"erreurs": err, **mis.odo_log}, f)
        print(json.dumps(err, ensure_ascii=False), flush=True)
        rows.append(err)
    res = {"commande": "python -m talos2.recon_g1.slam " + " ".join(argv or __import__("sys").argv[1:]),
           "voxel_m": a.voxel, "par_graine": rows,
           "ape_mediane_m_mediane": round(float(np.median([r["ape_mediane_m"] for r in rows])), 3),
           "derive_finale_pct_mediane": round(float(np.median([r["derive_finale_pct"] for r in rows])), 2)}
    with open(os.path.join(a.out, f"resume_{'maisons' if a.houses else 'plan_fixe'}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("ape_mediane_m_mediane", "derive_finale_pct_mediane")}), flush=True)


if __name__ == "__main__":
    main()
