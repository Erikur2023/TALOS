"""Securite de marche, opt-in (TALOS_GUARD=1) : exploite l'IMU (inclinaison, vitesse de basculement) et la rugosite
mesuree par le LiDAR 3D pour ralentir / s'arreter AVANT la chute. Fonctions pures, testees (tests/test_safety.py).

Principe : la politique de marche est aveugle (pas de carte de hauteurs). Ce garde-fou ajoute une couche reflexe
au niveau de la consigne (vx, wz), sans reentrainer :
  - inclinaison du tronc > tilt_stop ou vitesse de basculement > rate_stop -> consigne nulle pendant hold_s
    (le Go1 a l'arret se stabilise, pattes ecartees) ; entre tilt_slow et tilt_stop, vitesse reduite lineairement ;
  - rugosite locale du sol (MAD des residus au plan ajuste) -> facteur de vitesse.
Les seuils sont des HYPOTHESES a calibrer, pas des valeurs mesurees : voir experiments/ pour le reglage.
"""
import numpy as np


def tilt_from_gravity(g):
    """Angle (rad) entre l'axe z du tronc et la verticale, g = gravite projetee dans le repere corps (unitaire)."""
    g = np.asarray(g, float)
    return float(np.arccos(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1.0, 1.0)))


class FallGuard:
    def __init__(self, tilt_slow=0.20, tilt_stop=0.45, rate_stop=1.2, hold_s=1.5, dt=0.02):
        self.tilt_slow, self.tilt_stop, self.rate_stop, self.hold_s = tilt_slow, tilt_stop, rate_stop, hold_s
        self.prev, self.hold_until, self.t = None, -1.0, 0.0
        self.triggers = 0
        self.dt = dt

    def update(self, t, tilt):
        """Retourne le facteur de consigne dans [0, 1]."""
        rate = 0.0 if self.prev is None else (tilt - self.prev) / max(t - self.t, 1e-6)
        self.prev, self.t = tilt, t
        if t < self.hold_until:
            return 0.0
        if tilt > self.tilt_stop or rate > self.rate_stop:
            self.hold_until = t + self.hold_s
            self.triggers += 1
            return 0.0
        if tilt > self.tilt_slow:
            return float(np.clip(1.0 - (tilt - self.tilt_slow) / (self.tilt_stop - self.tilt_slow), 0.0, 1.0))
        return 1.0


def roughness_speed_factor(rough_m, r0=0.02, r1=0.06, vmin=0.5):
    """Rugosite (m) -> facteur de vitesse : 1 sous r0, vmin au-dela de r1."""
    if rough_m is None:
        return 1.0
    return float(np.clip(1.0 - (1.0 - vmin) * (rough_m - r0) / (r1 - r0), vmin, 1.0))
