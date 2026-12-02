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
