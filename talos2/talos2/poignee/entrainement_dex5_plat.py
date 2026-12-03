"""Main Dex5-1, porte poussée, NOUVELLE MÉTHODE « main à plat » : la main déverrouille à la béquille, puis, passé un
angle de porte entraîné (plat_ang), lâche la béquille et pousse le vantail près du chant (poing fermé) en suivant
l'arc d'ouverture ; le bassin accompagne le vantail (garde sa pose relative à la porte, suivi_arc). But : porte >= 60°, assez pour passer.

Même score, mêmes portes variées et mêmes garde-fous que entrainement_dex5_60 ; départ depuis ses meilleurs
paramètres (phase béquille) + valeurs par défaut de la phase main à plat.
    python -m talos2.poignee.entrainement_dex5_plat --gens 40 --pop 48 --portes 8 --procs 15 --sigma0 0.15
"""
import json
import os
import sys

import numpy as np

from . import entrainement as E
from . import entrainement_dex5_60 as T
from .dex5 import SCENE_KW
from .scene import Porte
from .sequence import Params, episode

OUT = os.path.join("results", "poignee", "entrainement_dex5_plat")
DEPART = os.path.join("results", "poignee", "entrainement_dex5_60", "params_best.json")


def _job(args):
    u, door_seed, ep_seed = args[:3]
    plat, arc = args[3:5] if len(args) > 3 else (True, True)
    box = {}

    class R(T.RobotDex5V3):
        def __init__(self, m):
            super().__init__(m)
            box["r"] = self
    try:
        r = episode(Porte.tirer_varie(np.random.default_rng(door_seed)), E.to_params(u), seed=ep_seed, robot_cls=R,
                    scene_kw=SCENE_KW, plat=plat, suivi_arc=arc)
        rob = box["r"]
        r = dict(r, marge_min_deg=float(np.degrees(rob.marge_min).min()), vit_frac_max=float(rob.vit_frac.max()))
        return T.score_60(r, rob), r
    except Exception as e:
        return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err=str(e))


E._job = _job


def _bornes_plat():
    b = T._bornes_60()
    b["ky"] = (0.0, 2.5)
    return b


Params.bornes = staticmethod(_bornes_plat)
E.LO = np.array([_bornes_plat()[n][0] for n in E.NAMES])
E.HI = np.array([_bornes_plat()[n][1] for n in E.NAMES])

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", OUT]
    d = json.load(open(DEPART, encoding="utf-8"))["params"]
    # test court (8 portes) : béquille tenue 2/8 portes >= 60° ; main à plat + suivi de l'arc (ky 1,5) : 4/8, 0 chute
    d.update(ky=1.5, plat_dl=0.15, plat_dz=0.05)
    _orig = E.to_u
    E.to_u = lambda p: _orig(Params(**d)) if p == Params() else _orig(p)
    E.main()
