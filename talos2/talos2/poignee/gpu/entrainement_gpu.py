"""Entraînement de la séquence d'ouverture (main Dex5-1, portes variées) sur GPU avec MuJoCo Warp.

Même CEM que entrainement.py (gaussienne diagonale dans l'espace normalisé des bornes de Params, élites, lissage 0,7 /
0,3, sigma >= 0,02, la moyenne toujours réévaluée), même score que entrainement_dex5 (entrainement_v3.score_v3 : score
de sequence + pénalités butées < 5° et vitesses > 60 % du maximum constructeur), mêmes portes (Porte.tirer_varie,
graines 0..999 999), mêmes graines d'épisode (1000 * gen + j). Seule différence : les pop x portes épisodes d'une
génération sont joués ensemble sur le GPU (env_warp.EnvWarp) au lieu de 15 processus CPU.
Départ : results/poignee/entrainement_dex5/params_best.json (copie figée dans le dossier de sortie).

    python -m talos2.poignee.gpu.entrainement_gpu --gens 60 --pop 64 --portes 8 --sigma0 0.12
Reprise : --reprendre results/poignee/entrainement_gpu/etat.json

Garde-fou (règle du hackathon : validation MuJoCo) : refuse de démarrer si la validation CPU/GPU
(results/poignee/gpu/validation.json, produit par gpu.validation) est absente ou compte plus de 3 désaccords sur 20,
sauf --sans-validation (essais techniques seulement ; les paramètres obtenus ne valent alors rien pour le CPU / le robot).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np

OUT = os.path.join("results", "poignee", "entrainement_gpu")
DEPART = os.path.join("results", "poignee", "entrainement_dex5", "params_best.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elite", type=int, default=12)
    ap.add_argument("--portes", type=int, default=8)
    ap.add_argument("--lot", type=int, default=0, help="mondes par lot GPU (0 : pop x portes en un lot)")
    ap.add_argument("--sigma0", type=float, default=0.12)
    ap.add_argument("--depart", default=DEPART)
    ap.add_argument("--reprendre", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validation", default=os.path.join("results", "poignee", "gpu", "validation.json"))
    ap.add_argument("--sans-validation", action="store_true")
    a = ap.parse_args()
    v = json.load(open(a.validation, encoding="utf-8")) if os.path.exists(a.validation) else None
    if not a.sans_validation and (v is None or v["desaccords"] > 3):
        raise SystemExit(f"Validation CPU/GPU non satisfaite ({a.validation} : "
                         f"{'absente' if v is None else str(v['desaccords']) + ' désaccords / ' + str(v['n'])}) : "
                         "entraînement GPU refusé (voir gpu/validation.py).")

    import torch
    torch.set_num_threads(1)                      # le CPU est partagé : 1 fil pour torch
    from .. import entrainement as E
    from ..scene import Porte
    from ..sequence import Params
    from .env_warp import EnvWarp

    os.makedirs(a.out, exist_ok=True)
    NAMES = E.NAMES
    rng = np.random.default_rng(a.seed)
    gen0, best, hist = 0, dict(score=-1e9), []
    if a.reprendre:
        st = json.load(open(a.reprendre, encoding="utf-8"))
        mu, sig, gen0, best, hist = np.array(st["mu"]), np.array(st["sigma"]), st["gen"] + 1, st["best"], st["hist"]
        rng = np.random.default_rng(a.seed + 1000 * gen0)
    else:
        dep = os.path.join(a.out, "depart_params.json")
        shutil.copy(a.depart, dep)
        mu = E.to_u(Params(**json.load(open(dep, encoding="utf-8"))["params"]))
        sig = np.full(len(NAMES), a.sigma0)
    n_ep = a.pop * a.portes
    lot = a.lot or n_ep
    env = EnvWarp(lot)
    t0 = time.time()
    for g in range(gen0, gen0 + a.gens):
        tg = time.time()
        U = np.clip(mu + sig * rng.standard_normal((a.pop, len(NAMES))), 0, 1)
        U[0] = np.clip(mu, 0, 1)
        doors = rng.integers(0, 1_000_000, size=a.portes)
        jobs = [(U[i], int(doors[j]), int(1000 * g + j)) for i in range(a.pop) for j in range(a.portes)]
        out = []
        for k in range(0, len(jobs), lot):
            part = jobs[k:k + lot]
            out += env.jouer([Porte.tirer_varie(np.random.default_rng(d)) for _, d, _ in part],
                             [E.to_params(u) for u, _, _ in part], [s for _, _, s in part])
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
            best = dict(score=float(m[i]), gen=g, success_rate=float(succ[i].mean()), params=E.to_params(U[i]).dict())
            json.dump(best, open(os.path.join(a.out, "params_best.json"), "w", encoding="utf-8"), indent=1)
        rec = dict(gen=g, t_min=round((time.time() - t0) / 60, 1), score_best=round(float(m[i]), 2),
                   score_mean=round(float(m.mean()), 2), succes_best=float(succ[i].mean()),
                   succes_pop=round(float(succ.mean()), 3), chutes_pop=round(float(falls.mean()), 3),
                   bequille_best=round(float(hdeg[i].mean()), 1), porte_best=round(float(ddeg[i].mean()), 1),
                   sigma_moy=round(float(sig.mean()), 3), episodes=len(jobs),
                   ep_par_min=round(len(jobs) / ((time.time() - tg) / 60), 1), contacts_max=env.max_nacon)
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(dict(mu=mu.tolist(), sigma=sig.tolist(), gen=g, best=best, hist=hist, names=NAMES,
                       mu_params=E.to_params(mu).dict()),
                  open(os.path.join(a.out, "etat.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
