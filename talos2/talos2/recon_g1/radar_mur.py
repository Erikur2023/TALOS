"""Radar à travers les murs — MODÈLE STATISTIQUE (pas une simulation des ondes), annoncé comme tel.

Les radars portatifs du commerce détectent, à travers un mur ou une porte, une personne qui BOUGE et, pour certains,
une personne immobile par sa RESPIRATION, à quelques mètres ; ils donnent surtout une présence et une distance, pas
une image. MuJoCo ne simule pas les ondes radio : ce module part de la position vraie des personnes de la scène et la
dégrade comme le ferait un capteur, avec des paramètres de fiche technique à confirmer.

Modèle, à chaque mesure (robot immobile, radar posé ou tenu contre la paroi) :
- obstacles traversés comptés en lançant un rayon MuJoCo du radar vers la personne (murs, portes, meubles) ;
- probabilité de détection p = p0 x exp(-d / D_ATT) x ATT_MUR ** n_murs, nulle au-delà de la portée ;
  p0 plus faible et portée plus courte pour une personne immobile (respiration) que pour une personne qui bouge ;
- distance mesurée = distance vraie + bruit (ECART_DIST), direction connue seulement par secteur de 30° ;
- fausses alertes : FAUSSE_ALERTE par mesure, à une distance tirée au hasard.

ASSUMPTION (aucune fiche technique vérifiée à ce jour, valeurs d'ordre de grandeur à remplacer) :
  portée mouvement 8 m, respiration 4 m ; p0 mouvement 0,95, respiration 0,8 ; atténuation par mur 0,75 ;
  D_ATT 15 m ; écart-type distance 0,3 m ; 2 % de fausses alertes par mesure ; durée de mesure 3 s.
La vérité du simulateur n'entre que dans ce modèle de capteur ; la commande du robot n'utilise que sa sortie.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

PORTEE = {"mouvement": 8.0, "respiration": 4.0}
P0 = {"mouvement": 0.95, "respiration": 0.80}
ATT_MUR = 0.75
D_ATT = 15.0
ECART_DIST = 0.3
FAUSSE_ALERTE = 0.02
SECTEUR_DEG = 30.0
DUREE_MESURE_S = 3.0


@dataclass
class Personne:
    xyz: np.ndarray                 # centre du torse (m)
    etat: str = "respiration"       # "respiration" (immobile) ou "mouvement"
    nom: str = "personne"


@dataclass
class Detection:
    distance_m: float
    secteur_deg: float              # direction approximative (milieu du secteur), dans le repère du radar
    fausse_alerte: bool = False     # vérité, pour l'évaluation seulement (jamais utilisée par le robot)


@dataclass
class RadarMur:
    m: mujoco.MjModel
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    exclure_corps: int = -1         # corps du robot (les rayons partent de lui)

    def _murs_traverses(self, d, a, b):
        """Nombre d'obstacles (géométries) traversés entre a et b (rayons successifs)."""
        n, p = 0, np.asarray(a, float).copy()
        cible = np.asarray(b, float)
        gid = np.zeros(1, np.int32)
        for _ in range(8):
            v = cible - p
            L = float(np.linalg.norm(v))
            if L < 1e-3:
                break
            u = v / L
            dist = mujoco.mj_ray(self.m, d, p, u, None, 1, self.exclure_corps, gid)
            if dist < 0 or dist >= L - 0.05:
                break
            n += 1
            p = p + u * (dist + 0.25)                       # traverse l'obstacle (épaisseur supposée <= 25 cm)
        return n

    def mesure(self, d, pos_radar, cap_radar, personnes: list[Personne]):
        """Une mesure (robot immobile pendant DUREE_MESURE_S). Retourne la liste des détections."""
        out = []
        for pe in personnes:
            v = pe.xyz - pos_radar
            dist = float(np.linalg.norm(v[:2]))
            if dist > PORTEE[pe.etat]:
                continue
            n = self._murs_traverses(d, pos_radar, pe.xyz)
            p = P0[pe.etat] * np.exp(-dist / D_ATT) * ATT_MUR ** n
            if self.rng.random() < p:
                ang = np.degrees(np.arctan2(v[1], v[0]) - cap_radar)
                ang = (ang + 180) % 360 - 180
                sect = (np.floor(ang / SECTEUR_DEG) + 0.5) * SECTEUR_DEG
                out.append(Detection(round(max(0.2, dist + self.rng.normal(0, ECART_DIST)), 1), float(sect)))
        if self.rng.random() < FAUSSE_ALERTE:
            out.append(Detection(round(float(self.rng.uniform(0.5, PORTEE["mouvement"])), 1),
                                 float(self.rng.choice(np.arange(-165, 180, SECTEUR_DEG))), fausse_alerte=True))
        return out

    @staticmethod
    def texte(dets):
        vraies = [x for x in dets]
        if not vraies:
            return "radar : rien détecté derrière la paroi"
        return "radar : présence à " + ", ".join(f"~{x.distance_m:.1f} m" for x in vraies)
