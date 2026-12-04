"""Enrouleur motorisé au pied du G1 pour la traction à distance au crochet (« hook and line » de démineur).

Pourquoi : une corde libre traîne au sol (le robot marche dessus en reculant) et pend quand il se déplace. Avec un
enrouleur motorisé, la corde est TOUJOURS tendue : elle se dévide quand le robot s'éloigne, se ré-enroule quand il
s'approche, sert à tirer, puis ramène le crochet. Une corde tendue est une ligne droite : le tendon MuJoCo (longueur
maximale = longueur dévidée L) est alors le bon modèle ; le moteur pilote L.
Placé au PIED gauche (pas à la ceinture) : la traction passe à quelques centimètres du sol, sous le centre de masse ;
tirée à la ceinture (~0,8 m), un G1 debout de 35 kg basculerait vers 40 N.

Modes du moteur (pas de commande 20 ms) :
- « libre » (pose du crochet) : roue libre, 5 cm de mou, aucune force sur le crochet ;
- « tendu » : tension de maintien ~1 N, dévidage jusqu'à 1 m/s, ré-enroulement du mou jusqu'à 1 m/s ;
- « traction » : enroule à 0,25 m/s tant que la tension < 150 N (au-delà, l'embrayage patine) ; robot pieds plantés ;
- « rembobinage » : enroule à 0,4 m/s sous 25 N pour ramener le crochet ; si la tension dépasse 120 N pendant 2 s
  (crochet coincé), la ligne est libérée (coupée) et le crochet abandonné.
Hypothèses à vérifier sur un vrai matériel : forces, vitesses, masse de l'enrouleur (non modélisée à part).

    python -m talos2.poignee.enrouleur --graine 40000006 --out results/poignee/enrouleur
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import outil as O

DT = 0.02
F_TENDU, V_DEVIDE, V_MOU = 1.0, 1.0, 1.0
F_TRACTION = float(os.environ.get("ENR_F", "150"))
V_TRACTION = float(os.environ.get("ENR_V", "0.6"))
F_REMBOB, V_REMBOB, F_COINCE, T_COINCE = 25.0, 0.4, 120.0, 2.0


def scene_kw_enrouleur(attache="cheville", renvoi=False, forme="n"):
    return O.scene_kw("cheville", False, forme)


class RobotEnrouleur(O.RobotOutil):
    def __init__(self, m):
        super().__init__(m)
        self.mode, self.L, self.coupee, self._coince = "libre", 1.0, False, 0.0

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.mode, self.coupee, self._coince = "libre", False, 0.0
        self.L = float(d.ten_length[self.corde]) + 0.002
        m.tendon_range[self.corde] = [0.0, self.L]

    def enrouleur(self, mode):
        self.mode = mode

    # l'ancienne interface (bobine libre / bloquée) devient : corde tendue par l'enrouleur
    def bobine_libre(self, m):
        self.mode = "tendu"

    def bobine_bloquee(self, m, d, mou=0.005):
        self.mode = "traction"

    def _moteur(self, m, d):
        if self.coupee:
            m.tendon_range[self.corde] = [0.0, 30.0]
            return
        ln, f = float(d.ten_length[self.corde]), self.tension_corde(m, d)
        L = self.L
        if self.mode == "libre":                         # roue libre pendant la pose : un peu de mou, aucune force
            L = ln + 0.05
        elif self.mode == "tendu":
            if f > F_TENDU:
                L += V_DEVIDE * DT * min(1.0, (f - F_TENDU) / 20.0 + 0.2)
            elif ln < L - 0.003:
                L = max(ln + 0.002, L - V_MOU * DT)
        elif self.mode == "traction":
            L = L - V_TRACTION * DT if f < F_TRACTION else L + 0.002
        elif self.mode == "rembobinage":
            if ln < L - 0.003:
                L = max(ln + 0.002, L - V_MOU * DT)
            elif f < F_REMBOB:
                L -= V_REMBOB * DT
            self._coince = self._coince + DT if f > F_COINCE else 0.0
            if self._coince > T_COINCE:                     # crochet coincé : ligne libérée, crochet abandonné
                self.coupee = True
        self.L = max(0.30, L)
        m.tendon_range[self.corde] = [0.0, self.L]

    def step(self, m, d):
        self._moteur(m, d)
        super().step(m, d)


def main(argv=None):
    from . import sequence_enrouleur as SE
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=40_000_006)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "enrouleur"))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    prm = dict(gy=0.08394668649280733, stand_x=0.44, stand_y=0.16, pre_h=0.08, v_desc=0.015,
               dist_traction=1.5098331661278452, course=1.4, seuil=1000.0, v_traction=0.25631975955689884)
    p = SE.Porte.tirer_varie(np.random.default_rng(a.graine))
    p.sens, p.cote, p.a_cle, p.closer_k = "tirer", "droite", False, 0.0
    os.makedirs(a.out, exist_ok=True)
    r = SE.episode_crochet(p, SE.ParamsCrochet(**prm), seed=a.graine,
                           video=None if a.no_video else os.path.join(a.out, f"enrouleur_{a.graine}.mp4"),
                           cam_w=960, cam_h=540)
    r = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
    json.dump(r, open(os.path.join(a.out, f"enrouleur_{a.graine}.json"), "w", encoding="utf-8"), ensure_ascii=False,
              indent=1, default=str)
    print(json.dumps(r, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
