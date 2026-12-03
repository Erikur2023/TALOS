"""Évaluation de l'ouverture à distance au crochet sur des portes à tirer variées JAMAIS VUES (graines 40 000 000+),
séquence COMPLÈTE (pose du crochet, lâcher, recul à l'abri, traction).
    python -m talos2.poignee.evaluation_crochet --params results/poignee/reglage_crochet/params_best.json --portes 50
Réussite = crochet posé + porte déverrouillée + entrouverte >= 15 deg + pas de chute.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .scene import Porte
from .sequence_crochet import ParamsCrochet, episode_crochet

SEED0 = 40_000_000


def _job(a):
    prm, g, sans_fp = a
    p = Porte.tirer_varie(np.random.default_rng(g))
    p.sens, p.cote, p.a_cle = "tirer", "droite", False
    if sans_fp:
        p.closer_k = 0.0                       # porte intérieure : pas de ferme-porte
    try:
        r = episode_crochet(p, ParamsCrochet(**prm), seed=g)
    except Exception as e:
        r = dict(err=repr(e), succes=False, pose_ok=False, fell=False)
    r.update(graine=g, forme=p.lever_shape, ferme_porte=round(p.closer_k, 2), deverrouillage_deg=round(float(np.degrees(p.angle_deverrouillage)), 1))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    ap.add_argument("--portes", type=int, default=50)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "evaluation_crochet"))
    ap.add_argument("--sans-ferme-porte", action="store_true", help="portes intérieures (closer_k = 0)")
    a = ap.parse_args(argv)
    prm = json.load(open(a.params, encoding="utf-8"))["params"] if a.params else {}
    prm["rapide"] = False
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = pool.map(_job, [(prm, SEED0 + i, a.sans_ferme_porte) for i in range(a.portes)], chunksize=1)
    n = len(rows)
    ok_pose = [r for r in rows if r.get("pose_ok")]
    ouv = [r for r in rows if r.get("succes")]
    res = dict(
        portes=n, reussite=round(len(ouv) / n, 3), pose_reussie=round(len(ok_pose) / n, 3),
        deverrouillees=round(sum(bool(r.get("deverrouille")) for r in rows) / n, 3),
        chutes=int(sum(bool(r.get("fell")) for r in rows)),
        force_pose_max_N=max((r.get("f_pose_max_N", 0) for r in rows), default=0),
        force_pose_mediane_N=round(float(np.median([r["f_pose_max_N"] for r in ok_pose])), 2) if ok_pose else None,
        bequille_pendant_pose_max_deg=max((r.get("bequille_pendant_pose_deg", 0) for r in rows), default=0),
        porte_mediane_si_reussite_deg=round(float(np.median([r["max_door_deg"] for r in ouv])), 1) if ouv else None,
        distance_robot_porte_mediane_m=round(float(np.median([r["robot_porte_quand_elle_bouge_m"] for r in ouv
                                                              if r.get("robot_porte_quand_elle_bouge_m")])), 2) if ouv else None,
        echecs={}, params=prm, duree_min=round((time.time() - t0) / 60, 1), par_porte=rows)
    for r in rows:
        if not r.get("succes"):
            cause = ("erreur" if r.get("err") else "chute" if r.get("fell") else "crochet non pose" if not r.get("pose_ok")
                     else "porte verrouillee" if not r.get("deverrouille") else "porte pas assez ouverte")
            res["echecs"][cause] = res["echecs"].get(cause, 0) + 1
    json.dump(res, open(os.path.join(a.out, "evaluation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "par_porte"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
