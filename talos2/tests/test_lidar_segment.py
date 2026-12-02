"""Lidar3D.segment : coeur de segmentation sans simulateur, utilise par le noeud Go2 (deploy/talos_go2_node.py)."""
import numpy as np
from talos2.mujoco_g1.lidar3d import Lidar3D


def synthetic(slope=0.0, pole_at=(3.0, 0.0)):
    rng = np.random.default_rng(0)
    xy = rng.uniform(-8, 8, (6000, 2))
    xy = xy[np.hypot(*xy.T) > 0.4]
    z = -0.77 + slope * xy[:, 0]
    ground = np.c_[xy, z]
    a = np.linspace(0, 2 * np.pi, 40)
    zz = np.linspace(-0.6, 0.8, 15)
    A, Z = np.meshgrid(a, zz)
    pole = np.c_[pole_at[0] + 0.15 * np.cos(A.ravel()), pole_at[1] + 0.15 * np.sin(A.ravel()),
                 Z.ravel() + slope * pole_at[0]]
    rel = np.r_[ground, pole]
    return rel, np.arctan2(rel[:, 1], rel[:, 0])


def test_flat_ground_and_pole():
    rel, az = synthetic()
    seg = Lidar3D(max_range=25.0).segment(rel, az)
    ang, rr = seg["scan"]
    i = np.argmin(np.abs(ang))                      # colonne face au robot
    assert abs(rr[i] - 2.85) < 0.3                  # le poteau (rayon 0,15 m) est vu a ~2,85 m
    assert seg["is_obst"][:-600].mean() < 0.02      # le sol n'est presque jamais classe obstacle
    assert abs(seg["plane"][0]) < 0.02 and abs(seg["plane"][2] + 0.77) < 0.03


def test_slope_measured():
    rel, az = synthetic(slope=0.2)
    seg = Lidar3D(max_range=25.0).segment(rel, az)
    assert abs(seg["plane"][0] - 0.2) < 0.03        # pente longitudinale retrouvee
    assert seg["is_obst"][:-600].mean() < 0.05      # le relief qui monte n'est pas un obstacle
