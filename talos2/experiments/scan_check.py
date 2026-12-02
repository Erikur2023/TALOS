import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco
from talos2.mujoco_g1 import ext_policies as E, quad as Q
from talos2.mujoco_g1.run import mujoco_params
from talos2.world import World
M = Q.ExtMission(100, mujoco_params(plan_slope_max=0.35), key="isaac_go1_rough")
m, d, w = M.m, M.d, M.walker
print("robot geom groups:", sorted({(int(m.geom_group[g]), int(m.geom_contype[g])) for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("obst")}))
s = w._scan(m, d)
print("scan min/mean/max", s.min(), s.mean(), s.max(), "trunk z", d.xpos[w.trunk][2], "terrain z", M.w.height_at(*d.qpos[:2]))
# qui est touche ?
p = d.xpos[w.trunk]; gid = np.zeros(1, np.int32)
hits = {}
for gx, gy in w.grid:
    o = np.array([p[0] + gx, p[1] + gy, p[2] + 20.0]); dist = mujoco.mj_ray(m, d, o, np.array([0, 0, -1.0]), w.ggroup, 1, -1, gid)
    hits[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid[0]) or "g%d" % gid[0]] = hits.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid[0]) or "g%d" % gid[0], 0) + 1
print(hits)
