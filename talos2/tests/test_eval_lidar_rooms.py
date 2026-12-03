"""La comparaison porte sur les cellules connues, pas sur le plan entier."""
from types import SimpleNamespace

import numpy as np

from talos2.recon_g1.eval_lidar_rooms import evaluate_snapshot


def test_snapshot_metrics_only_include_known_free_space():
    free = np.zeros((40, 40), bool)
    free[10:30, 10:30] = True
    seen = np.zeros_like(free)
    seen[10:20, 10:30] = True
    grid = SimpleNamespace(shape=free.shape, free=lambda: free, fence=np.ones_like(free), seen=seen)
    plan = SimpleNamespace(rooms={"a": (0, 0, 1, 2), "b": (1, 0, 2, 2)},
                           room_of=lambda x, y: "a" if x < 1 else "b")
    _, stats = evaluate_snapshot(grid, plan)
    assert stats["known_free_cells_in_reference"] == 400
    assert stats["reference_rooms_with_known_free"] == 2
    assert stats["camera_seen_fraction_known_free"] == .5
    assert stats["matched_fraction_known_free"] == .5
