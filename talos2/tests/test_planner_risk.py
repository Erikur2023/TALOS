import numpy as np
from types import SimpleNamespace
from talos2.params import Params
from talos2.planner import Planner, risk_map


def _prior(n=40, ridge=(10, 30), open_rows=(0, 8)):
    slope = np.zeros((n, n))
    slope[:, 18:22] = 0.6                     # crete raide sur toute la largeur...
    slope[open_rows[0]:open_rows[1], 18:22] = 0.0   # ...sauf un col plat au nord (detour)
    return SimpleNamespace(size=float(n), slope=slope, world_res=1.0, trees=[],
                           mud=np.zeros((n, n), bool))


def _crosses_ridge_rows(path):
    ridge = path[(path[:, 0] > 18) & (path[:, 0] < 22)]
    return ridge[:, 1]


def test_risk_map_zero_below_ref():
    r = risk_map(np.array([0.0, 0.25, 0.5]), 0.25, 2.0)
    assert r[0] == 0 and r[1] == 0 and abs(r[2] - 2.0) < 1e-9


def test_risk_off_is_identical_to_default():
    p = Params(plan_slope_cost=0.0, plan_inflation=0.5)
    a = Planner(_prior(), p).plan((3, 30), (36, 30))
    b = Planner(_prior(), p, risk_k=0.0).plan((3, 30), (36, 30))
    assert np.array_equal(a, b)


def test_risk_on_avoids_ridge():
    p = Params(plan_slope_cost=0.0, plan_inflation=0.5)
    off = Planner(_prior(), p).plan((3, 30), (36, 30))
    on = Planner(_prior(), p, risk_k=50.0, risk_slope_ref=0.25).plan((3, 30), (36, 30))
    assert _crosses_ridge_rows(off).mean() > 20          # tout droit sur la crete
    assert _crosses_ridge_rows(on).max() < 12            # detour par le col plat
