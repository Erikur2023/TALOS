import numpy as np, mujoco
from talos2.mujoco_g1 import quad as Q, scene as S
from talos2.mujoco_g1.run import mujoco_params


def test_lidar_scan_matches_physical_ground():
    M = Q.QuadMission(104, mujoco_params(plan_slope_max=0.35), 1.0, policy_path="results/rl/go1_terrain_ua_v5e/policy.npz")
    m, d = M.m, M.d
    scan = Q.make_lidar_height_scan(m)
    px = d.qpos[0] + np.linspace(-0.4, 1.2, 9); py = np.full(9, d.qpos[1]) + 0.2
    h0, hh = scan(d, px, py)
    gg = np.zeros(6, np.uint8); gg[S.G_GROUND] = 1; gid = np.zeros(1, np.int32)
    ray = lambda a, b: 20 - mujoco.mj_ray(m, d, np.array([a, b, 20.0]), np.array([0, 0, -1.0]), gg, 1, -1, gid)
    phys = np.array([ray(a, b) for a, b in zip(px, py)])
    assert np.abs(hh - phys).max() < 0.03
    assert abs(h0 - ray(d.xpos[m.body("trunk").id][0], d.xpos[m.body("trunk").id][1])) < 0.03
