"""Essai A (court réglage, pas un entraînement complet) : béquille au bord GAUCHE de la porte (Porte.cote = "gauche"),
ouverte avec la main droite croisée devant le buste. Même CEM et même score que entrainement_dex5, portes variées,
départ depuis les paramètres Dex5 du moment. Mesure aussi les contacts bras droit <-> buste.
    python -m talos2.poignee.entrainement_croise --gens 12 --pop 24 --portes 4 --procs 6
"""
import json, os, sys

import mujoco
import numpy as np

from . import entrainement as E
from . import entrainement_v3 as V3
from .dex5 import SCENE_KW
from .entrainement_dex5 import RobotDex5V3
from .scene import Porte
from .sequence import Params, episode

OUT = os.path.join("results", "poignee", "essai_croise")
BRAS = ("right_shoulder", "right_elbow", "right_wrist", "right_hand")
BUSTE = ("torso_link", "pelvis", "waist", "left_shoulder")


def _job(args):
    u, door_seed, ep_seed = args
    box = {"buste": 0}

    class R(RobotDex5V3):
        def __init__(self, m):
            super().__init__(m)
            box["r"] = self

        def step(self, m, d):
            super().step(m, d)
            for c in d.contact[:d.ncon]:
                a, b = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
                if (a.startswith(BRAS) and b.startswith(BUSTE)) or (b.startswith(BRAS) and a.startswith(BUSTE)):
                    box["buste"] += 1
                    break
    try:
        p = Porte.tirer_varie(np.random.default_rng(door_seed))
        p.cote = "gauche"
        r = episode(p, E.to_params(u), seed=ep_seed, robot_cls=R, scene_kw=SCENE_KW)
        rob = box["r"]
        r = dict(r, marge_min_deg=float(np.degrees(rob.marge_min).min()), vit_frac_max=float(rob.vit_frac.max()),
                 contact_buste=box["buste"])
        return V3.score_v3(r, rob) - 0.05 * box["buste"], r
    except Exception as e:
        return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err=str(e))


E._job = _job
if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", OUT]
    d5 = json.load(open(os.path.join("results", "poignee", "entrainement_dex5", "params_best.json"), encoding="utf-8"))["params"]
    _orig = E.to_u
    E.to_u = lambda p: _orig(Params(**d5)) if p == Params() else _orig(p)
    E.main()
