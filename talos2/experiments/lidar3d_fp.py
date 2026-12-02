"""Diagnostic : d'ou viennent les faux positifs 'obstacle' du LiDAR 3D (precision mediane 16 %) ?"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from talos2.mujoco_g1 import quad as Q, lidar3d as L
from talos2.mujoco_g1.run import mujoco_params
for seed in (100, 102, 104, 106):
    M = Q.QuadMission(seed, mujoco_params(plan_slope_max=0.35), 1.0)
    l = L.Lidar3D(max_range=M.p.lidar_range); rng = np.random.default_rng(0)
    # on marche un peu le long du trajet : positions echantillonnees le long de la ligne depart-but
    s, g = np.array(M.w.start, float), np.array(M.w.goal, float)
    fp_hd, fp_h, n_fp, n_pt = [], [], 0, 0
    for f in np.linspace(0.02, 0.9, 12):
        p = s + f * (g - s)
        z = M.w.height_at(*p)
        M.d.qpos[:2] = p; M.d.qpos[2] = z + 0.3
        import mujoco; mujoco.mj_forward(M.m, M.d)
        origin = np.array([p[0], p[1], M.d.qpos[2] + 0.45])
        yaw = float(np.arctan2(*(g - s)[::-1]))
        M.d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; mujoco.mj_forward(M.m, M.d)
        try:
            (ang, rr), sl = l.process(M, rng)
        except Exception as e:
            print("err", e); break
        hd, h, io, tr = l.dbg; fpm = io & ~tr
        fp_hd += list(hd[fpm]); fp_h += list(h[fpm])
    st = l.stats
    print(seed, "tp", st["tp"], "fp", st["fp"], "fn", st["fn"], "prec %.2f" % (st["tp"] / max(1, st["tp"] + st["fp"])))
    if fp_hd:
        fp_hd, fp_h = np.array(fp_hd), np.array(fp_h)
        print("   FP : distance mediane %.1f m (quartiles %s) ; hauteur au-dessus du sol mediane %.2f m" % (np.median(fp_hd), np.percentile(fp_hd, [25, 75]).round(1), np.median(fp_h)))
        print("   part FP a <6 m (plan local) : %.0f %%" % (100 * (fp_hd < 6).mean()))
