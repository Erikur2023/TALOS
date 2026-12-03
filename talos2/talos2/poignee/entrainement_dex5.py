"""Entraînement de la séquence d'ouverture avec la main Dex5-1 (dex5.py) : portes variées (Porte.tirer_varie), même CEM et même score pénalisé que la v3
(butées < 5°, vitesses > 60 % du maximum constructeur), garde-fous v3, départ depuis les paramètres v1 (Dex3).
    python -m talos2.poignee.entrainement_dex5 --gens 50 --pop 48 --portes 6 --procs 15 --sigma0 0.2
"""
import json, os, sys

import numpy as np

from . import entrainement as E
from . import entrainement_v3 as V3
from .controle_v3 import RobotV3
from .dex5 import CLOSED_DEX5, FINGERS_DEX5, SCENE_KW
from .scene import Porte
from .sequence import Params, episode

OUT = os.path.join("results", "poignee", "entrainement_dex5")


class RobotDex5V3(RobotV3):
    FINGERS = FINGERS_DEX5
    CLOSED = CLOSED_DEX5


def _job(args):
    u, door_seed, ep_seed = args
    box = {}

    class R(RobotDex5V3):
        def __init__(self, m):
            super().__init__(m)
            box["r"] = self
    try:
        r = episode(Porte.tirer_varie(np.random.default_rng(door_seed)), E.to_params(u), seed=ep_seed, robot_cls=R,
                    scene_kw=SCENE_KW)
        rob = box["r"]
        r = dict(r, marge_min_deg=float(np.degrees(rob.marge_min).min()), vit_frac_max=float(rob.vit_frac.max()))
        return V3.score_v3(r, rob), r
    except Exception as e:
        return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err=str(e))


E._job = _job
if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", OUT]
    v1 = json.load(open(os.path.join(E.OUT, "params_best.json"), encoding="utf-8"))["params"]
    _orig = E.to_u
    E.to_u = lambda p: _orig(Params(**v1)) if p == Params() else _orig(p)
    E.main()
