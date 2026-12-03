"""Main Dex5-1, porte poussée : entraînement visant une porte GRANDE OUVERTE (>= 60°), assez pour que le robot passe.

Différences avec entrainement_dex5 (inchangé) :
- réussite = porte >= 60° (au lieu de 30°), angle de porte compté jusqu'à 90° dans le score ;
- poussée plus longue autorisée (t_push jusqu'à 7 s) et pas de côté qui suit la béquille (Params.ky, entraîné) ;
- départ depuis les meilleurs paramètres Dex5-1 actuels (results/poignee/entrainement_dex5/params_best.json).
Mêmes portes variées (Porte.tirer_varie), mêmes garde-fous et pénalités v3 (butées < 5°, vitesses > 60 % du max).
    python -m talos2.poignee.entrainement_dex5_60 --gens 40 --pop 48 --portes 8 --procs 15 --sigma0 0.12
"""
import json
import os
import sys

import numpy as np

from . import entrainement as E
from . import sequence as S
from .controle_v3 import RobotV3  # noqa: F401  (garde-fous v3 via RobotDex5V3)
from .dex5 import SCENE_KW
from .entrainement_dex5 import RobotDex5V3
from .scene import Porte
from .sequence import Params, episode

OUT = os.path.join("results", "poignee", "entrainement_dex5_60")
PORTE_OK = 60.0
S.OPEN_OK_DEG = PORTE_OK                       # « success » des épisodes = porte >= 60°
_bornes = Params.bornes


def _bornes_60():
    b = _bornes()
    b["t_push"] = (2.0, 7.0)
    return b


Params.bornes = staticmethod(_bornes_60)
E.LO = np.array([_bornes_60()[n][0] for n in E.NAMES])      # bornes de entrainement.py recalculées
E.HI = np.array([_bornes_60()[n][1] for n in E.NAMES])


def score_60(r, rob):
    if r["fell"]:
        s = -50.0 + 0.2 * r["max_handle_deg"]
    else:
        s = (min(r["max_door_deg"], 90.0) + 0.3 * min(r["max_handle_deg"], 45.0)
             + (25.0 if r["max_door_deg"] >= PORTE_OK else 0.0) - 0.2 * max(0.0, r["max_tilt_deg"] - 15.0))
    s -= 4.0 * np.clip(5.0 - np.degrees(rob.marge_min), 0, None).sum()
    s -= 30.0 * np.clip(rob.vit_frac - 0.6, 0, None).sum()
    return float(s)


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
        return score_60(r, rob), r
    except Exception as e:
        return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err=str(e))


E._job = _job
DEPART = os.path.join("results", "poignee", "entrainement_dex5", "params_best.json")

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", OUT]
    d5 = json.load(open(DEPART, encoding="utf-8"))["params"]
    d5.update(ky=0.8, t_push=6.5)          # test court (8 portes) : 0/8 -> 2/8 portes >= 60°, angle moyen 31° -> 50°
    _orig = E.to_u
    E.to_u = lambda p: _orig(Params(**d5)) if p == Params() else _orig(p)
    E.main()
