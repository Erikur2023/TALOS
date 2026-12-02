"""Que voit le LiDAR L1 du Go2 (monte sous le menton, URDF radar_joint) compare au LiDAR 3D 'dorsal' simule jusqu'ici ?
Compte, au depart de plusieurs missions, les points d'obstacles (troncs) et leur portee apres la segmentation TALOS.
Usage (WSL, venv ~/unitree_dds) : python experiments/l1_visibility.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim_go2_mission as SG
import talos_go2_node as TN
from talos2.mujoco_g1.lidar3d import Lidar3D

for seed in (100, 101, 102, 103):
    sim = SG.Go2Sim(seed, SG.os.path.join(SG.ROOT, "results", "rl", "go1_v5hs_c", "policy.npz"))
    d = sim.d
    # L1 (menton)
    pts = sim.l1_cloud()
    rel = TN.level_cloud(pts.astype(float), d.qpos[3:7])
    l3 = Lidar3D(max_range=sim.p.lidar_range)
    seg = l3.segment(rel, np.arctan2(rel[:, 1], rel[:, 0]))
    o = seg["is_obst"]; hd = seg["hd"]
    rr = seg["scan"][1]
    # LiDAR 3D dorsal (modele des benchmarks : tronc + 0,45 m, couches ELEV_DEG, 360 deg)
    yaw = SG.yaw_of(d.qpos[3:7])
    origin = np.array([d.qpos[0], d.qpos[1], d.qpos[2] + 0.45])
    l3b = Lidar3D(max_range=sim.p.lidar_range)
    pb, _, az = l3b.cloud(sim.m, d, origin, yaw, np.random.default_rng(0))
    segb = l3b.segment(pb - origin, az)
    ob = segb["is_obst"]
    print("graine %d | L1 : %4d pts, %3d obstacles, portee obst. med %.1f m max %.1f, colonnes vues %d/%d | dorsal : %4d pts, %3d obstacles, max %.1f m, colonnes %d"
          % (seed, len(rel), o.sum(), np.median(hd[o]) if o.any() else 0, hd[o].max() if o.any() else 0,
             (rr < l3.max_range).sum(), len(rr), len(pb), ob.sum(), segb["hd"][ob].max() if ob.any() else 0,
             (segb["scan"][1] < l3.max_range).sum()))
