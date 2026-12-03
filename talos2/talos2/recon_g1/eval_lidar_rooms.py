"""Mesure hors ligne de la segmentation sur des cartes LiDAR de mission partielles.

La mission et son choix des cibles restent inchanges. L'evaluation compare
uniquement le sol libre connu aux rectangles du plan utilises comme reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..marche.banc import verify_policy
from . import explore
from .mission import Mission
from .rooms import segment_grid


def evaluate_snapshot(grid, plan, doorway_width=1.4):
    segmentation = segment_grid(grid, doorway_width=doorway_width)
    cells = np.argwhere(grid.free() & grid.fence)
    reference = np.zeros(grid.shape, dtype=int)
    for cell in cells:
        x, y = explore.to_xy(cell)
        name = plan.room_of(x, y)
        if name in plan.rooms:
            reference[tuple(cell)] = list(plan.rooms).index(name) + 1
    overlaps = np.zeros((len(plan.rooms), len(segmentation.rooms)), dtype=int)
    for i in range(len(plan.rooms)):
        for j in range(len(segmentation.rooms)):
            overlaps[i, j] = np.count_nonzero((reference == i + 1) & (segmentation.labels == j + 1))
    rows, cols = linear_sum_assignment(overlaps, maximize=True)
    count = int(np.count_nonzero(reference))
    return segmentation, {"reference_rooms_with_known_free": int(np.count_nonzero(overlaps.sum(axis=1))),
                          "segmented_regions": len(segmentation.rooms), "candidate_passages": len(segmentation.doors),
                          "known_free_cells_in_reference": count,
                          "matched_fraction_known_free": float(overlaps[rows, cols].sum() / count) if count else None,
                          "camera_seen_fraction_known_free": float(np.count_nonzero(grid.seen & (reference > 0)) / count)
                          if count else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tmax", type=float, default=120.)
    p.add_argument("--interval", type=float, default=30.)
    p.add_argument("--houses", action="store_true", help="utiliser une maison aleatoire")
    p.add_argument("--pose", choices=['vrai', 'slam'], default='vrai')
    p.add_argument("--out", type=Path, default=Path("results/recon_g1_pieces/lidar_seed_0"))
    a = p.parse_args()
    if not np.isfinite(a.interval) or not np.isfinite(a.tmax) or a.interval <= 0 or a.tmax <= 0:
        p.error("les durees doivent etre positives et finies")
    a.out.mkdir(parents=True, exist_ok=True)
    verify_policy()
    plan = None
    if a.houses:
        from .housegen import random_plan
        plan = random_plan(a.seed)
    mission = Mission(a.seed, tmax=a.tmax, out_dir=str(a.out / "mission"), video=False, plan=plan, pose=a.pose)
    original_scan = mission.map.scan
    start_time = mission.d.time
    next_snapshot = a.interval
    snapshots = []

    def scan_and_capture(*args, **kwargs):
        nonlocal next_snapshot
        original_scan(*args, **kwargs)
        elapsed = float(mission.d.time - start_time)
        if elapsed + 1e-6 >= next_snapshot:
            seg, stats = evaluate_snapshot(mission.map, mission.P)
            stats["time_s"] = round(elapsed, 2)
            snapshots.append(stats)
            np.savez_compressed(a.out / f"carte_{len(snapshots):02}.npz", labels=seg.labels,
                                free=mission.map.free(), seen=mission.map.seen, occupied=mission.map.occupied())
            print(f"segmentation t={elapsed:.1f}s: {stats}", flush=True)
            next_snapshot += a.interval

    mission.map.scan = scan_and_capture
    result = mission.run()
    output = {"seed": a.seed, "tmax_s": a.tmax, "interval_s": a.interval, "pose": a.pose, "houses": a.houses,
              "snapshots": snapshots, "mission_metrics": result["metriques"],
              "limitations": "Correspondance sur cellules libres connues uniquement; "
                             "les labels de pieces peuvent changer entre deux cartes."}
    (a.out / "evaluation.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
