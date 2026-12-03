"""Réglage automatique (CEM) de l'ouverture à distance au crochet, sur portes à tirer variées.

Chaque essai part du crochet posé au repos sur la béquille et du robot au point de traction (ParamsCrochet.rapide) :
la pose est mesurée à part (evaluation_crochet). Paramètres réglés : point de pose, distance de traction, course,
seuil de tension, vitesse, hauteur accroupie. Score : réussite (déverrouillée + entrouverte >= 15 deg, sans chute)
+ angle de porte + angle de béquille - chute.
    python -m talos2.poignee.reglage_crochet --gens 8 --pop 16 --portes 6 --procs 15
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from .scene import Porte
from .sequence_crochet import ParamsCrochet, episode_crochet

BORNES = dict(gy=(0.05, 0.11), dist_traction=(1.2, 2.4), course=(0.5, 2.4), seuil=(120.0, 350.0),
              v_traction=(0.15, 0.35), accroupi=(0.55, 0.74))
NOMS = list(BORNES)
LO = np.array([BORNES[n][0] for n in NOMS])
HI = np.array([BORNES[n][1] for n in NOMS])
OUT = os.path.join("results", "poignee", "reglage_crochet")


def vers_params(u):
    x = LO + np.clip(u, 0, 1) * (HI - LO)
    return ParamsCrochet(rapide=True, **{n: float(v) for n, v in zip(NOMS, x)})


def porte_tirer(graine):
    p = Porte.tirer_varie(np.random.default_rng(graine))
    p.sens, p.cote, p.a_cle = "tirer", "droite", False
    return p


def score(r):
    if r.get("err"):
        return -100.0
    s = 100.0 * r["succes"] + min(r["max_door_deg"], 60.0) + 0.3 * min(r["max_handle_deg"], 45.0)
    return s - (60.0 if r["fell"] else 0.0)


def job(a):
    u, graine = a
    try:
        r = episode_crochet(porte_tirer(graine), vers_params(np.asarray(u)), seed=graine)
    except Exception as e:  # une simulation instable ne doit pas arrêter le réglage
        r = dict(err=repr(e), succes=False, fell=True, max_door_deg=0.0, max_handle_deg=0.0)
    return score(r), r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--elite", type=int, default=4)
    ap.add_argument("--portes", type=int, default=6)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--sigma0", type=float, default=0.2)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    p0 = ParamsCrochet(gy=0.084, dist_traction=1.5, course=1.6, seuil=220.0)   # corde élastique : plus de course
    mu = (np.array([getattr(p0, n) for n in NOMS]) - LO) / (HI - LO)
    sig = np.full(len(NOMS), a.sigma0)
    best = dict(score=-1e9)
    log = open(os.path.join(OUT, "journal.jsonl"), "a", encoding="utf-8")
    t0 = time.time()
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            U = np.clip(mu + sig * rng.standard_normal((a.pop, len(NOMS))), 0, 1)
            U[0] = mu                                            # garder la moyenne courante dans la population
            portes = [3_000_000 + 1000 * gen + k for k in range(a.portes)]
            out = pool.map(job, [(u.tolist(), g) for u in U for g in portes])
            S = np.array([np.mean([out[i * a.portes + k][0] for k in range(a.portes)]) for i in range(a.pop)])
            succ = np.array([np.mean([out[i * a.portes + k][1]["succes"] for k in range(a.portes)]) for i in range(a.pop)])
            chutes = np.mean([o[1]["fell"] for o in out])
            el = np.argsort(-S)[:a.elite]
            mu, sig = U[el].mean(0), np.maximum(U[el].std(0), 0.03)
            if S[el[0]] > best["score"]:
                best = dict(score=float(S[el[0]]), succes=float(succ[el[0]]), gen=gen,
                            params=asdict(vers_params(U[el[0]])))
                json.dump(best, open(os.path.join(OUT, "params_best.json"), "w", encoding="utf-8"), indent=1)
            ligne = dict(gen=gen, t_min=round((time.time() - t0) / 60, 1), score_best=round(float(S[el[0]]), 1),
                         succes_best=round(float(succ[el[0]]), 2), succes_pop=round(float(succ.mean()), 2),
                         chutes_pop=round(float(chutes), 2), mu=dict(zip(NOMS, np.round(LO + mu * (HI - LO), 3).tolist())))
            print(json.dumps(ligne, ensure_ascii=False), flush=True)
            log.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
