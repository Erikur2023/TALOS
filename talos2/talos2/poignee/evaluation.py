"""Évaluation d'un jeu de paramètres de séquence sur des portes jamais vues pendant l'entraînement.

    python -m talos2.poignee.evaluation --params results/poignee/entrainement_s1/params_best.json \
        --portes 100 --procs 15 --out results/poignee/evaluation_s1 [--videos 3]

Portes : graines 10 000 000 .. 10 000 000 + N - 1 (``Porte.tirer``), jamais tirées par l'entraînement (graines
< 1 000 000). Graine d'épisode = graine de porte (bruit de placement du robot reproductible).
Sortie ``<out>/evaluation.json`` : taux de succès, chutes, angles médians de béquille et de porte, échecs classés :
  - « chute » : le robot est tombé ;
  - « béquille pas assez abaissée » : angle max de béquille < angle de déverrouillage de cette porte ;
  - « porte pas poussée » : béquille déverrouillée mais porte ouverte de moins de OPEN_OK_DEG.
Vidéos : les ``--videos`` premières portes (la dernière en gros plan), ``<out>/porte_<graine>.mp4``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from .scene import Porte
from .sequence import OPEN_OK_DEG, Params, episode

SEED0 = 10_000_000


def load_params(path: str) -> Params:
    with open(path, encoding="utf-8") as f:
        js = json.load(f)
    p = js.get("params", js)              # params_best.json ({"params": {...}}) ou dict de paramètres seul
    return Params(**p)


def classify(r: dict) -> str:
    if r.get("err"):
        return "simulation instable"
    if r["fell"]:
        return "chute"
    if r["success"]:
        return "succes"
    if r["max_handle_deg"] < r["handle_unlock_deg"]:
        return "bequille pas assez abaissee"
    return "porte pas poussee"


def _job(args):
    params_dict, door_seed = args
    porte = Porte.tirer(np.random.default_rng(door_seed))
    try:
        r = episode(porte, Params(**params_dict), seed=door_seed)
    except Exception as e:  # une simulation instable compte comme un échec, sans arrêter l'évaluation
        r = dict(fell=False, success=False, max_handle_deg=0.0, max_door_deg=0.0, max_tilt_deg=0.0,
                 handle_unlock_deg=float(np.degrees(porte.angle_deverrouillage)), err=repr(e))
    r = {k: v for k, v in r.items() if k != "trace"}
    r["graine_porte"] = door_seed
    r["issue"] = classify(r)
    return r


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    issues = {}
    for r in rows:
        issues[r["issue"]] = issues.get(r["issue"], 0) + 1
    return {
        "portes": n,
        "taux_succes": round(sum(r["success"] for r in rows) / max(1, n), 3),
        "chutes": int(sum(bool(r["fell"]) for r in rows)),
        "bequille_max_deg_mediane": round(float(np.median([r["max_handle_deg"] for r in rows])), 1),
        "porte_max_deg_mediane": round(float(np.median([r["max_door_deg"] for r in rows])), 1),
        "issues": dict(sorted(issues.items(), key=lambda kv: -kv[1])),
        "seuil_succes_porte_deg": OPEN_OK_DEG,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--portes", type=int, default=100)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "evaluation"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    prm = load_params(a.params)
    seeds = [SEED0 + i for i in range(a.portes)]
    t0 = time.time()
    with mp.Pool(a.procs) as pool:
        rows = pool.map(_job, [(prm.dict(), s) for s in seeds], chunksize=1)
    res = summarize(rows)
    res.update({"commande": "python -m talos2.poignee.evaluation " + " ".join(argv or __import__("sys").argv[1:]),
                "params": prm.dict(), "graines_portes": [seeds[0], seeds[-1]],
                "duree_min": round((time.time() - t0) / 60, 1), "par_porte": rows})
    for i in range(min(a.videos, len(seeds))):
        gros = i == min(a.videos, len(seeds)) - 1
        s = seeds[i]
        path = os.path.join(a.out, f"porte_{s}{'_gros_plan' if gros else ''}.mp4")
        episode(Porte.tirer(np.random.default_rng(s)), prm, video=path, seed=s, gros_plan=gros)
        res.setdefault("videos", []).append(os.path.basename(path))
    with open(os.path.join(a.out, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("par_porte", "params")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
