"""Reconnaissance batiment G1 + YOLOX : scene, carte LiDAR, fusion des detections, detecteur sur une image rendue."""
import os

import numpy as np
import pytest

from talos2.recon_g1.fetch import MODELS_DIR, weights_path

HAVE_MODELS = os.path.exists(os.path.join(MODELS_DIR, "potted_plant_02", "manifest.json"))
HAVE_YOLOX = os.path.exists(weights_path("yolox_s"))
need_assets = pytest.mark.skipif(not HAVE_MODELS, reason="mobilier absent (python -m talos2.recon_g1.fetch)")


@need_assets
def test_building_deterministic_and_objects_inside_rooms():
    from talos2.recon_g1.building import ROOMS, build
    a, b = build(3), build(3)
    assert [(o.model, tuple(np.round(o.xy, 3))) for o in a.objects] == [(o.model, tuple(np.round(o.xy, 3))) for o in b.objects]
    targets = [o for o in a.objects if o.cls and not o.ignore]
    assert len(targets) >= 15
    for o in a.objects:
        x0, y0, x1, y1 = ROOMS[o.room]
        assert x0 - 0.05 <= o.xy[0] <= x1 + 0.05 and y0 - 0.05 <= o.xy[1] <= y1 + 0.05


@need_assets
def test_lidar_map_sees_corridor_walls_and_plans():
    import mujoco
    from talos2.recon_g1 import explore as X
    from talos2.recon_g1.building import START, build
    b = build(0)
    d = mujoco.MjData(b.model)
    d.qpos[:3] = [START[0], START[1], 0.79]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(b.model, d)
    M = X.GridMap(b.plan.W, b.plan.H)
    M.scan(b.model, d, START[0], START[1], 0.0)
    occ = M.occupied()
    # mur sud du couloir (y = 5) vu a x = 1 m, et cellule du robot libre
    assert occ[tuple(X.to_cell((1.0, 5.0)))] or occ[tuple(X.to_cell((1.0, 4.95)))]
    assert M.free()[tuple(X.to_cell((2.0, 6.0)))]
    g = M.plan_graph((START[0], START[1]))
    goal = M.choose_goal(g, START[:2])
    assert goal is not None
    path = M.path_to(g, goal[0])
    assert path is not None and len(path) >= 2


def test_tracker_fuses_classes_and_scores():
    from talos2.recon_g1.building import GTObject
    from talos2.recon_g1.tracker import Tracker, evaluate
    T = Tracker()
    for k in range(8):                       # plante vue 8 fois, 'vase' sur son pot 2 fois moins fort
        T.add("potted plant", np.array([1.0, 1.0, 0.5]), 0.9, 2.0, k, k)
        if k < 5:
            T.add("vase", np.array([1.05, 1.0, 0.35]), 0.5, 2.0, k, k)
    for k in range(6):                       # objet dans le vide
        T.add("chair", np.array([5.0, 1.0, 0.4]), 0.7, 3.0, k, k)
    T.add("tv", np.array([3.0, 3.0, 0.8]), 0.9, 2.0, 0, 0)       # vu une seule fois : non confirme
    conf = T.confirmed()
    assert sorted(t.cls for t in conf) == ["chair", "potted plant"]
    gt = [GTObject("p", "potted_plant_01", "potted plant", np.array([1.0, 1.1]), 0.0, np.array([0.7, 0.7, 1.3]), "salon"),
          GTObject("t", "Television_01", "tv", np.array([3.0, 3.0]), 0.5, np.array([0.6, 0.5, 0.5]), "salon")]
    m, rows = evaluate(conf, gt)
    assert m["objets_trouves"] == 1 and m["objets_poses"] == 2 and m["faux_positifs"] == 1
    assert m["faux_positifs_causes"]["rien"] == 1


@need_assets
@pytest.mark.skipif(not HAVE_YOLOX, reason="poids YOLOX absents (python -m talos2.recon_g1.fetch)")
def test_yolox_detects_rendered_plant_and_locates_it():
    import mujoco
    from talos2.mujoco_g1.g1_policy import DEFAULT
    from talos2.recon_g1.building import build
    from talos2.recon_g1.fetch import verify_weights
    from talos2.recon_g1.perception import HeadCamera, YoloX
    verify_weights("yolox_s")
    b = build(0)
    plant = next(o for o in b.objects if o.room == "couloir" and o.cls == "potted plant")
    d = mujoco.MjData(b.model)
    d.qpos[:3] = [plant.xy[0] - 3.5, plant.xy[1], 0.79]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:19] = DEFAULT
    mujoco.mj_forward(b.model, d)
    cam = HeadCamera(b.model)
    rgb, dep = cam.grab(d)
    dets = [x for x in YoloX("yolox_s")(rgb) if x[5] == "potted plant"]
    assert dets, "plante non detectee"
    p, z = cam.locate(d, dep, dets[0][:4])
    assert np.hypot(*(p[:2] - plant.xy)) < 0.6 and 2.5 < z < 4.0


@need_assets
def test_random_houses_connected_and_doors_clear():
    from talos2.recon_g1.housegen import _aabb_dist, random_plan
    for seed in range(8):
        P = random_plan(seed)
        assert random_plan(seed).layout == P.layout                     # reproductible
        doors = []
        for (x0, y0, x1, y1, ds) in P.walls:
            u = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
            doors += [np.array([x0, y0]) + u * d for d in ds]
        names = list(P.rooms)

        def rooms_at(p):
            return [n for n in names if P.rooms[n][0] - 1e-6 <= p[0] <= P.rooms[n][2] + 1e-6
                    and P.rooms[n][1] - 1e-6 <= p[1] <= P.rooms[n][3] + 1e-6]
        adj = {n: set() for n in names}
        for p in doors:
            r = rooms_at(p)
            for a in r:
                adj[a] |= set(r) - {a}
        seen, todo = set(), [P.room_of(*P.start[:2])]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += list(adj[n])
        assert seen == set(names), f"maison {seed} : pieces non reliees {set(names) - seen}"
        boxes = [(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2) for (x, y, sx, sy, _h, _c) in P.supports.values()]
        for p in doors:
            assert all(_aabb_dist(p, b) >= 0.99 for b in boxes)


# --- slam/nuit (Claude, PC Arlann) : LiDAR 3D simule et odometrie LiDAR ---------------------------------------------
def _standing(seed=0):
    import mujoco
    from talos2.recon_g1.building import build
    b = build(seed)
    d = mujoco.MjData(b.model)
    x0, y0, yaw0 = b.start
    d.qpos[:3] = [x0, y0, 0.78]
    d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
    mujoco.mj_forward(b.model, d)
    return b, d


@need_assets
def test_lidar3d_point_count_and_robot_excluded():
    from talos2.recon_g1.lidar3d_sim import N_POINTS, Lidar3D
    b, d = _standing(0)
    lid = Lidar3D(b.model, seed=0)
    pts, (R, p) = lid.scan(b.model, d, return_truth=True)
    # 3 % de pertes + rayons sortant par la porte d'entree ouverte sans rien toucher (pas de plafond dehors)
    assert 0.75 * N_POINTS < len(pts) <= N_POINTS
    w = pts @ R.T + p
    near = np.hypot(w[:, 0] - d.qpos[0], w[:, 1] - d.qpos[1]) < 0.35
    assert not np.any(near & (w[:, 2] > 0.06))              # aucun point sur le corps du robot
    assert np.any(np.abs(w[:, 2]) < 0.06)                   # le sol est vu
    assert not np.allclose(lid.directions(), Lidar3D(b.model).directions())   # motif non repetitif (image suivante)


@need_assets
def test_lidar_odometry_error_bounded_on_short_path():
    import mujoco
    from talos2.recon_g1.lidar3d_sim import Lidar3D
    from talos2.recon_g1.slam import LidarOdometry, pose_errors
    b, d = _standing(0)
    lid = Lidar3D(b.model, seed=1)
    odo = LidarOdometry(*lid.sensor_pose(d))
    x0, y0, _ = b.start
    true, est = [], []
    for k in range(60):                                     # 2,4 m tout droit puis un quart de tour (cinematique)
        yaw = 0.0 if k < 40 else (k - 40) * np.pi / 40
        d.qpos[0] = x0 + 0.06 * min(k, 40)
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(b.model, d)
        odo.update(lid.scan(b.model, d))
        true.append((d.qpos[0], d.qpos[1], yaw))
        est.append(odo.pose2d)
    e = pose_errors(np.array(true), np.array(est))
    assert e["ape_max_m"] < 0.15 and e["erreur_cap_max_deg"] < 3.0, e


def test_pose_errors_zero_and_drift():
    from talos2.recon_g1.slam import pose_errors
    t = np.c_[np.linspace(0, 10, 101), np.zeros(101), np.zeros(101)]
    assert pose_errors(t, t)["ape_max_m"] == 0.0
    e = t.copy()
    e[:, 0] *= 1.01                                         # 1 % d'erreur d'echelle -> 1 % de derive finale
    assert abs(pose_errors(t, e)["derive_finale_pct"] - 1.0) < 1e-6


def test_body_to_world_keeps_height_and_moves_with_estimate():
    from talos2.recon_g1.mission import body_to_world
    p = body_to_world([2.0, 1.0, 0.7], (1.0, 1.0, 0.0), (1.0, 1.5, np.pi / 2))
    assert np.allclose(p, [1.0, 2.5, 0.7])                  # 1 m devant le robot, cap estime +90 deg
    assert np.allclose(body_to_world([3.0, 4.0], (0.0, 0.0, 0.3), (0.0, 0.0, 0.3)), [3.0, 4.0])


def test_voxel_cloud_one_point_per_voxel():
    from talos2.recon_g1.mission import VoxelCloud
    c = VoxelCloud(0.05)
    c.add(np.array([[0.01, 0.01, 0.01], [0.02, 0.03, 0.04], [0.06, 0.0, 0.0], [-0.01, 0.0, 0.0]]))
    c.add(np.array([[0.011, 0.0, 0.0]]))
    p = c.points()
    assert p.dtype == np.float32 and len(p) == 3
    assert np.allclose(p[np.argsort(p[:, 0])][1], [0.01, 0.01, 0.01])     # le premier point du voxel est garde


@need_assets
def test_mission_sorties_fouille_formats(tmp_path):
    """--sorties-fouille : grille.npz, nuage_3d.npz, trajectoire.npz au format du plan d'equipe (§ 4.1-4.3)."""
    import json
    from talos2.recon_g1 import explore as X
    from talos2.recon_g1.housegen import random_plan
    from talos2.recon_g1.mission import Mission
    mis = Mission(0, tmax=20.0, out_dir=str(tmp_path), video=False, plan=random_plan(0), pose="slam", detect=False,
                  sorties_fouille=True)
    r = mis.run(verbose=False)
    assert r["fin"] in ("tmax", "maison entierement fouillee") and r["metriques"]["chutes"] == 0
    assert json.load(open(tmp_path / "detections.json", encoding="utf-8"))["fin"] == r["fin"]
    g = np.load(tmp_path / "grille.npz")
    shape = mis.map.shape
    for k in ("occupied", "seen", "free"):
        assert g[k].dtype == bool and g[k].shape == shape, k
    assert g["occupied"].any() and g["free"].any() and g["seen"].any()
    assert not (g["occupied"] & g["free"]).any()
    assert float(g["resolution"]) == X.RES and np.allclose(g["origine"], X.ORIGIN) and str(g["pose"]) == "slam"
    n = np.load(tmp_path / "nuage_3d.npz")
    P = n["points"]
    assert P.dtype == np.float32 and P.ndim == 2 and P.shape[1] == 3 and len(P) > 1000 and str(n["pose"]) == "slam"
    assert len(np.unique(np.floor(P.astype(np.float64) / 0.05).astype(np.int64), axis=0)) == len(P)     # un point par voxel de 5 cm
    assert P[:, 2].min() > -0.3 and P[:, 2].max() < 4.0                           # sol ~0, plafond
    tr = np.load(tmp_path / "trajectoire.npz")
    K = len(tr["t"])
    assert K > 100 and tr["est"].shape == (K, 3) and tr["vrai"].shape == (K, 3) and np.all(np.diff(tr["t"]) > 0)
    assert np.median(np.hypot(*(tr["est"][:, :2] - tr["vrai"][:, :2]).T)) < 0.2
