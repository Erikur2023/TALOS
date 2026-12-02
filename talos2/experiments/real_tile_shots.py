"""Vues 3D d'une tuile REELLE (MNT Copernicus, OSM, WorldCover, imagerie Esri) dans la scene realiste, Go2 au depart.
Usage : python experiments/real_tile_shots.py POS-03 -> results/videos/tuile_POS-03.jpg"""
import os, sys, time
os.environ.setdefault("TALOS_SCENE", "real")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco, imageio
from talos_app import mission as MS, region as RG
from talos2.mujoco_g1.quad import QuadMission
from talos2.mujoco_g1.run import mujoco_params

pos = sys.argv[1] if len(sys.argv) > 1 else "POS-03"
R = RG.get()
a = [x for x in R.allied if x["id"] == pos][0]
x, y = map(float, RG.to_xy(a["lon"], a["lat"]))
x0, y0 = x - 300, y - 200
t = time.time()
T = MS.Tile(x0, y0, (120, 200), (300, 200), 1, "sat", True, True)
p = mujoco_params(plan_slope_max=0.35)
w = T.w
M = QuadMission(1, p, relief_scale=1.0, world=w, prior=T.prior(p, 1), model="go2")
print("tuile + scene %.1f s" % (time.time() - t), M.info.get("scenery"), "geoms", M.m.ngeom)
m, d = M.m, M.d
m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
m.vis.map.zfar = 600
r = mujoco.Renderer(m, 720, 1280)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1
cam = mujoco.MjvCamera()
_, _, yaw = M.pose
views = [(d.qpos[:3], 2.4, -14, np.degrees(yaw) + 150), (d.qpos[:3], 12, -20, np.degrees(yaw) + 120),
         (d.qpos[:3], 60, -28, np.degrees(yaw) + 170), (d.qpos[:3], 220, -45, 30)]
out = []
for la, dist, el, az in views:
    cam.lookat[:] = la; cam.distance, cam.elevation, cam.azimuth = dist, el, az
    r.update_scene(d, cam, opt); out.append(r.render().copy())
img = np.vstack([np.hstack([out[0], out[1]]), np.hstack([out[2], out[3]])])
pth = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "videos", "tuile_%s.jpg" % pos)
imageio.imwrite(pth, img[::2, ::2])
print(os.path.abspath(pth))
