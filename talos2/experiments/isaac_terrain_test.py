"""Banc terrain synthetique pour IsaacGo1Walker (hfield 1 m comme les missions) : plan incline (montee / descente /
traversee) et plan + bruit de relief a 1 m. 8 essais par cas (graines de bruit / cap), 25 s, consigne vx fixe.
  python experiments/isaac_terrain_test.py [--res 1.0] [--vx 0.5]"""
import argparse, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco
from multiprocessing import Pool


def build(slope, heading, noise, res, seed):
    from talos2.mujoco_g1 import ext_policies as E
    spec = E.isaac_go1_spec(3.0)
    n = int(60 / res) + 1
    rng = np.random.default_rng(seed)
    xs = (np.arange(n) - n // 2) * res
    X, Y = np.meshgrid(xs, xs)                          # colonne = x, ligne = y
    # relief lisse (grandes ondulations 8-20 m) + bruit a la maille
    h = slope * (np.cos(heading) * X + np.sin(heading) * Y)
    if noise > 0:
        from scipy.ndimage import gaussian_filter
        g = gaussian_filter(rng.normal(size=(n, n)), 1.0 / res); g = g / (g.std() + 1e-9) * noise
        h = h + g
    h = h - h[n // 2, n // 2]
    hmax = float(h.max() - h.min()) + 1e-3; hmin = float(h.min())
    hf = spec.add_hfield(name="terrain", nrow=n, ncol=n, size=[(n - 1) / 2 * res, (n - 1) / 2 * res, hmax, 1.0])
    hf.userdata = ((h - hmin) / hmax).astype(np.float32).ravel().tolist()
    spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", group=2,
                            pos=[0, 0, hmin], friction=[0.9, 0.005, 0.0001])
    return spec.compile(), h, xs


def trial(a):
    slope, heading, noise, res, vx, seed = a
    from talos2.mujoco_g1 import ext_policies as E
    m, h, xs = build(slope, heading, noise, res, seed)
    d = mujoco.MjData(m); W = E.IsaacGo1Walker(m)
    W.reset(d)
    d.qpos[:3] = [0, 0, 0.0 + W.home_z + 0.05]
    d.qpos[3:7] = [1, 0, 0, 0]
    # le robot regarde +x ; le plan monte dans la direction 'heading' -> on tourne le robot : yaw = heading
    d.qpos[3:7] = [np.cos(heading / 2), 0, 0, np.sin(heading / 2)]
    mujoco.mj_forward(m, d)
    for _ in range(25):
        W.control_step(m, d, [0, 0, 0])
    p0 = d.qpos[:2].copy()
    fell, T = False, 25.0
    for k in range(int(T / 0.02)):
        W.control_step(m, d, [vx, 0, 0])
        if W.upright(d) < 0.5:
            fell = True; break
    dist = float(np.hypot(*(d.qpos[:2] - p0)))
    return fell, k * 0.02, dist


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=float, default=1.0); ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--cases", default="")
    a = ap.parse_args()
    # (nom, pente, cap relatif robot, bruit)
    cases = [("plat", 0, 0, 0), ("mont 0.2", 0.2, 0, 0), ("desc 0.2", -0.2, 0, 0), ("travers 0.2", 0.2, np.pi / 2, 0),
             ("mont 0.4", 0.4, 0, 0), ("bruit 0.1m", 0, 0, 0.1), ("bruit 0.2m", 0, 0, 0.2), ("bruit 0.3m", 0, 0, 0.3),
             ("mont 0.2+bruit 0.2", 0.2, 0, 0.2)]
    if a.cases:
        cases = [c for c in cases if c[0] in a.cases.split(",")]
    with Pool(a.procs) as p:
        for name, s, hd, nz in cases:
            r = p.map(trial, [(s, hd, nz, a.res, a.vx, sd) for sd in range(8)])
            f = sum(x[0] for x in r)
            print("res=%.1f vx=%.1f %-20s chutes %d/8  t_med %.1f s  dist_med %.1f m  [M]" % (
                a.res, a.vx, name, f, np.median([x[1] for x in r]), np.median([x[2] for x in r])), flush=True)
