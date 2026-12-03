"""Évaluation Dex5-1 sur portes VARIÉES jamais vues (Porte.tirer_varie, graines 10 000 000+), réussite = porte >= 60°
(assez pour passer). Réutilise le classement et le résumé de evaluation.py (Arlann) sans le modifier.
    python -m talos2.poignee.evaluation_dex5 --params results/poignee/entrainement_dex5_plat/params_best.json \
        --plat --portes 100 --procs 15 --out results/poignee/evaluation_dex5_plat
Sans --plat : séquence Dex5-1 d'origine (béquille tenue, avance droite) pour comparer.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from . import evaluation as EV
from . import sequence as S
from .dex5 import SCENE_KW
from .entrainement_dex5 import RobotDex5V3
from .scene import Porte
from .sequence import Params, episode

SEUIL = 60.0
S.OPEN_OK_DEG = SEUIL
EV.OPEN_OK_DEG = SEUIL


def _job(args):
    params_dict, door_seed, plat = args
    porte = Porte.tirer_varie(np.random.default_rng(door_seed))
    try:
        r = episode(porte, Params(**params_dict), seed=door_seed, robot_cls=RobotDex5V3, scene_kw=SCENE_KW,
                    plat=plat, suivi_arc=plat)
    except Exception as e:
        r = dict(fell=False, success=False, max_handle_deg=0.0, max_door_deg=0.0, max_tilt_deg=0.0,
                 handle_unlock_deg=float(np.degrees(porte.angle_deverrouillage)), err=repr(e))
    r = {k: v for k, v in r.items() if k != "trace"}
    r.update(graine_porte=door_seed, forme=porte.lever_shape, frottement=round(porte.lever_friction, 2),
             ferme_porte=round(porte.closer_k, 2))
    r["issue"] = EV.classify(r)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--plat", action="store_true")
    ap.add_argument("--portes", type=int, default=100)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "evaluation_dex5"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    prm = EV.load_params(a.params)
    seeds = [EV.SEED0 + i for i in range(a.portes)]
    t0 = time.time()
    with mp.Pool(a.procs) as pool:
        rows = pool.map(_job, [(prm.dict(), s, a.plat) for s in seeds], chunksize=1)
    res = EV.summarize(rows)
    res.update(commande="python -m talos2.poignee.evaluation_dex5 " + " ".join(argv or sys.argv[1:]),
               methode="main a plat + suivi de l'arc" if a.plat else "bequille tenue, avance droite",
               main="Dex5-1 droite", portes_variees=True, params=prm.dict(), graines_portes=[seeds[0], seeds[-1]],
               duree_min=round((time.time() - t0) / 60, 1), par_porte=rows)
    json.dump(res, open(os.path.join(a.out, "evaluation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("par_porte", "params")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
