"""Entraînement v3 : même CEM que entrainement.py (v1 conservée), joué avec RobotV3, départ depuis les paramètres v1,
et score pénalisé si le bras approche ses butées (< 5°) ou dépasse 60 % de sa vitesse maximale constructeur.
    python -m talos2.poignee.entrainement_v3 --gens 40 --pop 48 --portes 6 --procs 15
"""
import json, os, sys

import numpy as np

from . import entrainement as E
from .controle_v3 import RobotV3
from .scene import Porte
from .sequence import Params, episode, score

OUT = os.path.join("results", "poignee", "entrainement_v3")


def score_v3(r, rob):
    s = score(r)
    marge = np.degrees(rob.marge_min)
    s -= 4.0 * np.clip(5.0 - marge, 0, None).sum()
    s -= 30.0 * np.clip(rob.vit_frac - 0.6, 0, None).sum()
    return float(s)


def _job(args):
    u, door_seed, ep_seed = args
    box = {}

    class R(RobotV3):
        def __init__(self, m):
            super().__init__(m)
            box["r"] = self
    try:
        r = episode(Porte.tirer(np.random.default_rng(door_seed)), E.to_params(u), seed=ep_seed, robot_cls=R)
        rob = box["r"]
        r = dict(r, marge_min_deg=float(np.degrees(rob.marge_min).min()), vit_frac_max=float(rob.vit_frac.max()))
        return score_v3(r, rob), r
    except Exception as e:
        return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err=str(e))


E._job = _job
if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", OUT]
    v1 = json.load(open(os.path.join(E.OUT, "params_best.json"), encoding="utf-8"))["params"]
    E.Params.__init__.__defaults__  # noqa
    _orig = E.to_u
    E.to_u = lambda p: _orig(Params(**v1)) if p == Params() else _orig(p)   # départ = paramètres v1
    E.main()
