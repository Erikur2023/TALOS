"""Video de la demarche, camera de cote : arret, 0,2, 0,6 puis 1,0 m/s (4 s chacun).
Usage : python experiments/gait_video.py results/rl/go2_bio_a/policy.npz [go2] [graine]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco, cv2, imageio
from talos2.mujoco_g1.quad import QuadMission
from talos2.mujoco_g1.run import mujoco_params

pol = sys.argv[1]
model = sys.argv[2] if len(sys.argv) > 2 else "go2"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 101
name = os.path.basename(os.path.dirname(pol))
M = QuadMission(seed, mujoco_params(plan_slope_max=0.35), model=model, policy_path=pol)
m, d = M.m, M.d
W, H = 1280, 720
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera(); opt = mujoco.MjvOption()
fg = [m.geom(n).id for n in ("FR", "FL", "RR", "RL")]
frames = []
for vx, lab in ((0.0, "arret"), (0.2, "marche lente 0,2 m/s"), (0.6, "0,6 m/s"), (1.0, "1,0 m/s")):
    for k in range(200):                                   # 4 s a 50 Hz
        M.walker.control_step(m, d, [vx, 0, 0])
        if k % 2:
            continue
        w_, x_, y_, z_ = d.qpos[3:7]
        yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
        cam.lookat[:] = d.qpos[:3]; cam.distance, cam.elevation, cam.azimuth = 1.6, -8, np.degrees(yaw) + 90
        r.update_scene(d, cam, opt)
        img = r.render().copy()
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        c = [bool(np.any((g1 == g) | (g2 == g))) for g in fg]
        cv2.rectangle(img, (0, 0), (W, 40), (10, 15, 21), -1)
        cv2.putText(img, "%s  -  %s" % (name, lab), (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 240, 245), 2, cv2.LINE_AA)
        for i, (n, on) in enumerate(zip(("AvD", "AvG", "ArD", "ArG"), c)):
            x0 = 860 + i * 100
            cv2.rectangle(img, (x0, 8), (x0 + 86, 34), (60, 200, 90) if on else (70, 70, 70), -1)
            cv2.putText(img, n, (x0 + 18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
out = os.path.join(os.path.dirname(__file__), "..", "results", "videos", "demarche_%s.mp4" % name)
os.makedirs(os.path.dirname(out), exist_ok=True)
with imageio.get_writer(out, fps=25, codec="libx264", quality=7) as wr:
    for f in frames:
        wr.append_data(f)
print(os.path.abspath(out))
