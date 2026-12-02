"""Diagnostic : pourquoi le LiDAR 3D bloque plus que le 2D ? Compare, a chaque scan, le pseudo-scan 2D et le 3D.
usage : python experiments/lidar3d_vs_2d.py SEED MAX_TIME"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
os.environ.setdefault("TALOS_GO1_POLICY", os.path.abspath("results/rl/go1_terrain_ua_v5e/policy.npz"))
from talos2.mujoco_g1 import run as R
from talos2.mujoco_g1.lidar3d import attach_lidar3d
seed, tmax = int(sys.argv[1]), float(sys.argv[2])
k = attach_lidar3d(); log = []; n = [0]
def scan_fn(M):
    ang, r3 = k["scan_fn"](M)
    a2, r2 = M.scan2d()
    n[0] += 1
    if n[0] % 20 == 0:
        fwd = np.abs(ang) < 0.6
        x, y, yaw = M.pose
        log.append({"t": n[0], "x": round(x, 1), "y": round(y, 1), "min2d": round(float(r2.min()), 2), "min3d": round(float(r3.min()), 2),
                    "fwd2d": round(float(r2[fwd].min()), 2), "fwd3d": round(float(r3[fwd].min()), 2),
                    "n_blocked2d": int((r2 < 3).sum()), "n_blocked3d": int((r3 < 3).sum()),
                    "rough": M.lidar3d.rough})
    return ang, r3
def state_ok(k): return k.get("slope") is not None
r = R.run(seed, robot="go1", max_time=tmax, scan_fn=scan_fn, slope_fn=k["slope_fn"])
print(json.dumps(r["metrics"])[:600])
for e in log: print(e)
