"""Entraînement (CEM) de la traction À GENOUX, corde au bras via la poulie au sol : mise à genoux en deux étapes
(positions et durées réglées), penché en arrière, distance de la poulie. Départ crochet posé (rapide).
    python -m talos2.poignee.reglage_genou --gens 25 --pop 24 --portes 8 --procs 15
Score : temps tenu sans chute (guide la recherche) + béquille appuyée + porte qui bouge + réussite.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from . import reglage_crochet as RC
from .sequence_crochet import ParamsCrochet, episode_crochet

BORNES = dict(ga_h=(-1.9, -0.8), ga_k=(2.0, 2.85), ga_a=(-0.8, 0.5), ga_t=(1.0, 4.0),
              gb_h=(-1.0, 0.3), gb_k=(1.2, 2.6), gb_a=(-0.6, 0.5), gb_t=(1.0, 4.0),
              penche_h=(0.1, 0.9), renvoi_dx=(0.3, 1.0), accroupi_g=(0.52, 0.65))
NOMS = list(BORNES)
LO = np.array([BORNES[n][0] for n in NOMS])
HI = np.array([BORNES[n][1] for n in NOMS])
BASE = dict(gy=0.084, attache="outil", renvoi=True, forme="n_avant", bras_tendu=True, genou=True, seuil=250.0,
            dist_traction=1.5, rapide=True)
OUT = os.path.join("results", "poignee", "reglage_genou")


def vers_params(u):
    x = LO + np.clip(u, 0, 1) * (HI - LO)
    return ParamsCrochet(**BASE, **{n: float(v) for n, v in zip(NOMS, x)})


def score(r):
    if r.get("err"):
        return -100.0
    s = 2.0 * min(r.get("t", 0.0), 25.0)                     # tenir longtemps sans tomber
    s += 0.5 * min(r["max_handle_deg"], 45.0) + min(r["max_door_deg"], 60.0) + 100.0 * r["succes"]
    return s - (40.0 if r["fell"] else 0.0)


def job(a):
    u, g = a
    try:
        r = episode_crochet(RC.porte_tirer(g), vers_params(np.asarray(u)), seed=g)
    except Exception as e:
        r = dict(err=repr(e), succes=False, fell=True, max_door_deg=0.0, max_handle_deg=0.0, t=0.0)
    return score(r), r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--portes", type=int, default=8)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--sigma0", type=float, default=0.25)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    p0 = ParamsCrochet(**BASE)
    mu = np.clip((np.array([getattr(p0, n) for n in NOMS]) - LO) / (HI - LO), 0, 1)
    sig = np.full(len(NOMS), a.sigma0)
    best = dict(score=-1e9)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for gen in range(a.gens):
            U = np.clip(mu + sig * rng.standard_normal((a.pop, len(NOMS))), 0, 1)
            U[0] = mu
            portes = [5_000_000 + 1000 * gen + k for k in range(a.portes)]
            out = pool.map(job, [(u.tolist(), g) for u in U for g in portes])
            S = np.array([np.mean([out[i * a.portes + k][0] for k in range(a.portes)]) for i in range(a.pop)])
            R_ = [[out[i * a.portes + k][1] for k in range(a.portes)] for i in range(a.pop)]
            el = np.argsort(-S)[:a.elite]
            mu, sig = U[el].mean(0), np.maximum(U[el].std(0), 0.03)
            b = el[0]
            stat = lambda key: round(float(np.mean([bool(x.get(key)) for x in R_[b]])), 2)
            if S[b] > best["score"]:
                best = dict(score=float(S[b]), gen=gen, params=asdict(vers_params(U[b])))
                json.dump(best, open(os.path.join(OUT, "params_best.json"), "w", encoding="utf-8"), indent=1)
            ligne = dict(gen=gen, t_min=round((time.time() - t0) / 60, 1), score_best=round(float(S[b]), 1),
                         chute_best=stat("fell"), deverr_best=stat("deverrouille"), succes_best=stat("succes"),
                         chute_pop=round(float(np.mean([x["fell"] for o in R_ for x in o])), 2))
            print(json.dumps(ligne), flush=True)


if __name__ == "__main__":
    main()
