"""Video d'une mission (scene realiste par defaut) : camera de poursuite 3/4 arriere, 25 i/s, bandeau d'infos.
Usage : python experiments/mission_video.py --seed 105 --robot go2 --seconds 30 [--start 0]"""
import argparse, os, sys
os.environ.setdefault("TALOS_SCENE", "real")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco, cv2, imageio
from talos2.mujoco_g1 import run as R, quad
from talos2.mujoco_g1.lidar3d import attach_lidar3d

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=105)
ap.add_argument("--robot", default="go2")
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--start", type=float, default=0.0, help="ne filmer qu'a partir de t (s)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join(os.path.dirname(__file__), "..", "results", "videos", "mission_%s_%d.mp4" % (a.robot, a.seed))
W, H = 1280, 720
st = {"r": None, "k": 0, "t": 0.0, "frames": []}


def grab(m, d, cmd):
    if st["r"] is None:
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.map.zfar = 300
        st["r"] = mujoco.Renderer(m, H, W)
        st["cam"] = mujoco.MjvCamera(); st["opt"] = mujoco.MjvOption(); st["opt"].geomgroup[:] = 1
        st["yaw"] = None
    w_, x_, y_, z_ = d.qpos[3:7]
    yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    st["yaw"] = yaw if st["yaw"] is None else st["yaw"] + 0.08 * ((yaw - st["yaw"] + np.pi) % (2 * np.pi) - np.pi)
    cam = st["cam"]
    cam.lookat[:] = d.qpos[:3] + [0, 0, 0.1]
    cam.distance, cam.elevation, cam.azimuth = 2.6, -16, np.degrees(st["yaw"]) + 155
    st["r"].update_scene(d, cam, st["opt"])
    img = st["r"].render().copy()
    cv2.rectangle(img, (0, 0), (W, 36), (10, 15, 21), -1)
    cv2.putText(img, "TALOS - Go2 simule (MuJoCo)  t=%5.1f s   consigne %.2f m/s, %.2f rad/s" % (st["t"], cmd[0], cmd[2]),
                (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 240, 245), 1, cv2.LINE_AA)
    st["frames"].append(img)


orig = quad.Go1Walker.control_step


def step(self, m, d, cmd):
    orig(self, m, d, cmd)
    st["k"] += 1; st["t"] += quad.CTRL_DT
    if st["k"] % 2 == 0 and st["t"] >= a.start:
        grab(m, d, cmd)


quad.Go1Walker.control_step = step
res = R.run(a.seed, robot=a.robot, relief_scale=1.0, max_time=a.start + a.seconds, **attach_lidar3d())
print("mission", a.seed, res["metrics"]["status"], res["metrics"].get("scenery") or "")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with imageio.get_writer(out, fps=25, codec="libx264", quality=7) as wr:
    for f in st["frames"]:
        wr.append_data(f)
print("video :", os.path.abspath(out), len(st["frames"]), "images")
