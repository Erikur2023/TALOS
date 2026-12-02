"""Video de demonstration : le G1 marche dans le batiment, filme en vue suivie (troisieme personne) et par sa camera tete.

  python -m talos2.recon_g1.demo_render --secs 8 --look presentation --out results/recon_g1_demo
Rendu purement visuel (look="presentation" : textures CC0, ombres) ; la physique et la politique sont celles des missions."""
import argparse
import os

import imageio
import mujoco
import numpy as np
from PIL import Image

from ..mujoco_g1.g1_policy import G1Walker, SIM_DT
from .building import G_CEIL, build

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--look", default="presentation", choices=["sim", "presentation"])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "recon_g1_demo"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = build(0, look=a.look)
    m, d = b.model, mujoco.MjData(b.model)
    x0, y0, yaw0 = b.start
    d.qpos[:3] = [x0, y0, 0.80]
    d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
    w = G1Walker()
    w.reset(d)
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / SIM_DT)):
        w.step(m, d, [0, 0, 0])
    tp = mujoco.Renderer(m, 720, 1280)
    head = mujoco.Renderer(m, 480, 640)
    opt_head = mujoco.MjvOption()
    opt_head.geomgroup[G_CEIL] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 2.6, -14.0
    steps_per_frame = int(round(1.0 / (a.fps * SIM_DT)))
    n_frames = int(a.secs * a.fps)
    vid = imageio.get_writer(os.path.join(a.out, f"marche_{a.look}.mp4"), fps=a.fps, codec="libx264", quality=7,
                             macro_block_size=8)
    cam_az = None
    for k in range(n_frames):
        t = k / a.fps
        cmd = [0.45, 0.0, 0.0] if t < a.secs - 1.0 else [0.0, 0.0, 0.0]
        for _ in range(steps_per_frame):
            w.step(m, d, cmd)
        yaw = np.degrees(yaw_of(d.qpos[3:7]))
        cam_az = yaw if cam_az is None else cam_az + 0.1 * ((yaw - cam_az + 180) % 360 - 180)   # suivi lisse
        cam.azimuth = cam_az
        cam.lookat = [float(d.qpos[0]), float(d.qpos[1]), 0.95]
        tp.update_scene(d, cam)
        third = tp.render()
        head.update_scene(d, "recon_cam", scene_option=opt_head)
        pip = np.asarray(Image.fromarray(head.render()).resize((384, 288)))
        frame = third.copy()
        frame[16:16 + 288, 1280 - 16 - 384:1280 - 16] = pip                 # incrustation camera tete
        vid.append_data(frame)
        if k in (int(n_frames * 0.25), int(n_frames * 0.75)):
            Image.fromarray(frame).save(os.path.join(a.out, f"image_{a.look}_{k:03d}.png"))
    vid.close()
    print(f"ok : {n_frames} images, robot en ({d.qpos[0]:.2f}, {d.qpos[1]:.2f}), z={d.qpos[2]:.2f}")


if __name__ == "__main__":
    main()
