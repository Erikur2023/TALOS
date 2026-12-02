"""Video du moment ou le Go1 tombe en mission (MuJoCo CPU, LiDAR 3D, meme reglage que le benchmark).
Rejoue la mission (deterministe), filme en continu (25 i/s, camera de poursuite), garde les dernieres secondes,
continue 1,5 s apres la chute, puis ecrit : vitesse reelle + ralenti x4 des 2,5 dernieres secondes.
Usage : python experiments/fall_video.py --seed 171 --out results/videos/chute_171.mp4"""
import argparse, collections, os, sys
import numpy as np
import mujoco, cv2, imageio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from talos2.mujoco_g1 import run as R, quad
from talos2.mujoco_g1.lidar3d import attach_lidar3d

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=171)
ap.add_argument("--keep", type=float, default=8.0, help="secondes gardees avant la chute")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "videos", "chute_%d.mp4" % a.seed)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

W, H, FPS = 960, 540, 25
frames = collections.deque(maxlen=int(a.keep * FPS) + 80)
st = {"r": None, "k": 0, "t": 0.0, "cmd": (0, 0, 0)}


def grab(m, d, cmd, label=""):
    if st["r"] is None:
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.map.zfar = 200
        st["r"] = mujoco.Renderer(m, H, W)
        st["cam"] = mujoco.MjvCamera(); st["opt"] = mujoco.MjvOption(); st["opt"].geomgroup[:] = 1
    cam = st["cam"]
    w_, x_, y_, z_ = d.qpos[3:7]
    yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.qpos[:3]
    cam.distance, cam.elevation, cam.azimuth = 2.4, -14, np.degrees(yaw) + 150
    st["r"].update_scene(d, cam, st["opt"])
    img = st["r"].render().copy()
    R_ = np.zeros(9); mujoco.mju_quat2Mat(R_, d.qpos[3:7]); tilt = np.degrees(np.arccos(np.clip(R_[8], -1, 1)))
    txt = "t=%5.1f s   consigne v=%.2f m/s  rotation=%.2f rad/s   inclinaison %2.0f deg %s" % (st["t"], cmd[0], cmd[2], tilt, label)
    cv2.rectangle(img, (0, 0), (W, 34), (10, 15, 21), -1)
    cv2.putText(img, txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 240, 245) if tilt < 45 else (255, 120, 120), 1, cv2.LINE_AA)
    frames.append(img)


orig_step = quad.Go1Walker.control_step


def step(self, m, d, cmd):
    orig_step(self, m, d, cmd)
    st["k"] += 1
    st["t"] += quad.CTRL_DT
    if st["k"] % 2 == 0:
        grab(m, d, cmd)


quad.Go1Walker.control_step = step
orig_adv = quad.QuadMission.advance


def advance(self, vc, wc, t, dt=0.1):
    st["t"] = t
    r = orig_adv(self, vc, wc, t, dt)
    if r[2]:                                    # chute : on continue a filmer 1,5 s (moteurs sur la derniere consigne)
        for _ in range(75):
            orig_step(self.walker, self.m, self.d, [0, 0, 0]); st["t"] += quad.CTRL_DT; st["k"] += 1
            if st["k"] % 2 == 0:
                grab(self.m, self.d, (0, 0, 0), "  -> CHUTE")
    return r


quad.QuadMission.advance = advance
res = R.run(a.seed, robot="go1", relief_scale=1.0, **attach_lidar3d())
m = res["metrics"]
print("mission", a.seed, m["status"], "t=%.1f" % m["time_s"], m.get("fall_info"))
fr = list(frames)
slow = []
for f in fr[-int(2.5 * FPS):]:
    g = f.copy(); cv2.putText(g, "RALENTI x4", (W - 190, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (45, 224, 255), 2, cv2.LINE_AA)
    slow += [g] * 4
with imageio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8) as wr:
    for f in fr + slow:
        wr.append_data(f)
print("video :", os.path.abspath(out), len(fr) + len(slow), "images")
