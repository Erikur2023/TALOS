"""Entraînement des paramètres de la séquence d'ouverture : méthode de l'entropie croisée (CEM), en parallèle.

Chaque génération : `pop` jeux de paramètres tirés d'une gaussienne diagonale (espace normalisé [0, 1] des bornes de
Params), chacun joué sur `portes` portes tirées au hasard (géométrie, masses, ressorts, frottements, placement du
robot : voir Porte.tirer). Score moyen (sequence.score) ; les `elite` meilleurs mettent à jour la gaussienne.
Les portes d'entraînement viennent des graines 0..999 999 ; l'évaluation (evaluation.py) utilise des graines
>= 10 000 000, jamais vues.

    python -m talos2.poignee.entrainement --gens 40 --pop 48 --portes 6 --procs 15
Reprise : --reprendre results/poignee/entrainement/etat.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import fields

import numpy as np

from .scene import Porte
from .sequence import Params, episode, score

OUT = os.path.join("results", "poignee", "entrainement")
NAMES = [f.name for f in fields(Params)]
LO = np.array([Params.bornes()[n][0] for n in NAMES])
HI = np.array([Params.bornes()[n][1] for n in NAMES])


def to_params(u):
    return Params.from_vec(LO + np.clip(u, 0, 1) * (HI - LO))


def to_u(p: Params):
    return (p.vec() - LO) / (HI - LO)


def _job(args):
    u, door_seed, ep_seed = args
    porte = Porte.tirer(np.random.default_rng(door_seed))
    try:
        r = episode(porte, to_params(u), seed=ep_seed)
    except Exception as e:  # une simulation instable ne doit pas tuer l'entraînement
        r = dict(fell=True, max_handle_deg=0.0, max_door_deg=0.0, success=False, max_tilt_deg=90.0, err=str(e))
    return score(r), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--elite", type=int, default=10)
    ap.add_argument("--portes", type=int, default=6)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--sigma0", type=float, default=0.18)
    ap.add_argument("--reprendre", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    mu = to_u(Params())
    sig = np.full(len(NAMES), a.sigma0)
    gen0 = 0
    best = dict(score=-1e9)
    hist = []
    if a.reprendre:
        st = json.load(open(a.reprendre, encoding="utf-8"))
        mu, sig, gen0, best, hist = np.array(st["mu"]), np.array(st["sigma"]), st["gen"] + 1, st["best"], st["hist"]
        rng = np.random.default_rng(a.seed + 1000 * gen0)
    pool = mp.Pool(a.procs)
    t0 = time.time()
    for g in range(gen0, gen0 + a.gens):
        U = np.clip(mu + sig * rng.standard_normal((a.pop, len(NAMES))), 0, 1)
        U[0] = np.clip(mu, 0, 1)                      # la moyenne courante est toujours réévaluée
        doors = rng.integers(0, 1_000_000, size=a.portes)
        jobs = [(U[i], int(doors[j]), int(1000 * g + j)) for i in range(a.pop) for j in range(a.portes)]
        out = pool.map(_job, jobs, chunksize=1)
        S = np.array([o[0] for o in out]).reshape(a.pop, a.portes)
        succ = np.array([o[1].get("success", False) for o in out]).reshape(a.pop, a.portes)
        falls = np.array([o[1].get("fell", False) for o in out]).reshape(a.pop, a.portes)
        hdeg = np.array([o[1].get("max_handle_deg", 0.0) for o in out]).reshape(a.pop, a.portes)
        ddeg = np.array([o[1].get("max_door_deg", 0.0) for o in out]).reshape(a.pop, a.portes)
        m = S.mean(1)
        order = np.argsort(-m)
        el = U[order[:a.elite]]
        mu = 0.7 * el.mean(0) + 0.3 * mu
        sig = np.maximum(0.7 * el.std(0) + 0.3 * sig, 0.02)
        i = order[0]
        if m[i] > best["score"]:
            best = dict(score=float(m[i]), gen=g, success_rate=float(succ[i].mean()), params=to_params(U[i]).dict())
            json.dump(best, open(os.path.join(a.out, "params_best.json"), "w", encoding="utf-8"), indent=1)
        rec = dict(gen=g, t_min=round((time.time() - t0) / 60, 1), score_best=round(float(m[i]), 2),
                   score_mean=round(float(m.mean()), 2), succes_best=float(succ[i].mean()),
                   succes_pop=round(float(succ.mean()), 3), chutes_pop=round(float(falls.mean()), 3),
                   bequille_best=round(float(hdeg[i].mean()), 1), porte_best=round(float(ddeg[i].mean()), 1),
                   sigma_moy=round(float(sig.mean()), 3), episodes=len(jobs))
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(dict(mu=mu.tolist(), sigma=sig.tolist(), gen=g, best=best, hist=hist, names=NAMES,
                       mu_params=to_params(mu).dict()),
                  open(os.path.join(a.out, "etat.json"), "w", encoding="utf-8"), indent=1)
    pool.close()


if __name__ == "__main__":
    main()
