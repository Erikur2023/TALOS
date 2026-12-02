"""Erreur de pente du LiDAR 3D selon le rayon d'ajustement du plan (vs gradient vrai du terrain)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco
from talos2.mujoco_g1 import quad as Q, lidar3d as L
from talos2.mujoco_g1.run import mujoco_params
rng = np.random.default_rng(0)
for R in (2.0, 3.0, 4.0, 6.0):
    errs = []
    for seed in (100, 102, 104, 106, 108, 110):
        M = Q.QuadMission(seed, mujoco_params(plan_slope_max=0.35), 1.0)
        l = L.Lidar3D(max_range=M.p.lidar_range)
        s, g = np.array(M.w.start, float), np.array(M.w.goal, float)
        yaw = float(np.arctan2(*(g - s)[::-1]))
        for f in np.linspace(0.02, 0.9, 25):
            p = s + f * (g - s)
            M.d.qpos[:2] = p; M.d.qpos[2] = M.w.height_at(*p) + 0.3
            M.d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; mujoco.mj_forward(M.m, M.d)
            origin = np.array([p[0], p[1], M.d.qpos[2] + 0.45])
            pts, gid, az = l.cloud(M.m, M.d, origin, yaw, rng)
            rel = pts - origin; hd = np.hypot(rel[:, 0], rel[:, 1])
            cand = (hd < R) & (rel[:, 2] < -0.3) & ~np.isin(gid, M.info["obst_geom"])
            if cand.sum() < 6: continue
            A = np.c_[rel[cand, 0], rel[cand, 1], np.ones(cand.sum())]; z = rel[cand, 2]
            for _ in range(2):
                c, *_ = np.linalg.lstsq(A, z, rcond=None); res = np.abs(A @ c - z); k = res < max(0.05, 2.5 * np.median(res)); A, z = A[k], z[k]
                if len(z) < 6: break
            gx, gy = M.w.grad_at(*p)
            errs.append(np.hypot(c[0] - gx, c[1] - gy))
    e = np.array(errs); print("R=%.0f m : erreur mediane %.3f, p95 %.3f (n=%d)" % (R, np.median(e), np.percentile(e, 95), len(e)))
