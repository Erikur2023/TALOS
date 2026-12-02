"""Vues de la scene realiste (TALOS_SCENE=real) : robot au depart + 3 points du parcours.
Usage : python experiments/scene_shots.py 105 [go2|go1] -> results/videos/scene_<graine>.jpg"""
import os, sys, time
os.environ.setdefault("TALOS_SCENE", "real"); os.environ.setdefault("TALOS_FULLCOL", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco, imageio
from talos2.mujoco_g1.quad import QuadMission
from talos2.mujoco_g1.run import mujoco_params

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 105
model = sys.argv[2] if len(sys.argv) > 2 else "go2"
t = time.time()
M = QuadMission(seed, mujoco_params(plan_slope_max=0.35), relief_scale=1.0, model=model)
print("construction %.1f s" % (time.time() - t), M.info.get("scenery"), "geoms", M.m.ngeom)
m, d, w = M.m, M.d, M.w
m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
r = mujoco.Renderer(m, 720, 1280)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1
cam = mujoco.MjvCamera()
x, y, yaw = M.pose
out = []
cam.lookat[:] = d.qpos[:3]; cam.distance, cam.elevation, cam.azimuth = 2.2, -12, np.degrees(yaw) + 150
r.update_scene(d, cam, opt); out.append(r.render().copy())
for k, (px, py) in enumerate(np.linspace(w.start, w.goal, 7)[1:4]):
    cam.lookat[:] = [px, py, float(w.height_at(px, py)) + 0.5]
    cam.distance, cam.elevation, cam.azimuth = 6, -16, 40 + 70 * k
    r.update_scene(d, cam, opt); out.append(r.render().copy())
img = np.vstack([np.hstack([out[0], out[1]]), np.hstack([out[2], out[3]])])
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "videos", "scene_%d.jpg" % seed)
imageio.imwrite(p, img[::2, ::2])
print(os.path.abspath(p))
