"""Perception proprioceptive du sol : le robot « sent » la surface sous ses pattes et en tire des indices CONTINUS.

Signaux utilises (tous disponibles sur le vrai Go2 : rt/sportmodestate donne foot_force[4], foot_position_body[12],
foot_speed_body[12] ; rt/lowstate les couples moteurs ; le LiDAR L1 la hauteur de la surface visible) :
- glissement : vitesse horizontale d'un pied en appui (un pied qui ne devrait pas bouger) ;
- enfoncement : hauteur des pieds en appui sous la surface vue par le LiDAR (la boue cache le pied) ;
- effort : cout de transport = puissance mecanique / (masse x g x vitesse) ;
- rugosite / instabilite : agitation du tronc (vitesses angulaires de roulis/tangage).

Chaque indice est filtre (moyenne glissante exponentielle) et ramene a [0, 1] par une rampe douce. Ce n'est pas une
classification « boue / herbe » : un sol peut etre a la fois un peu glissant, un peu mou et cahoteux.
Sorties : indices, une estimation du frottement disponible mu_hat, et un facteur de vitesse et de rotation (melange
continu des indices). ASSUMPTION : seuils des rampes regles sur la simulation (experiments/terrain_sense_eval.py)."""
import numpy as np


def ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


class TerrainSense:
    def __init__(self, mass_kg=15.0, tau=1.5):
        self.m = mass_kg
        self.tau = tau
        self.ema = {"slip": 0.0, "sink": 0.0, "cot": 0.6, "shake": 0.0}
        self.n = 0

    def update(self, dt, stance, foot_v_xy, foot_depth, power_w, v_body, gyro_rp):
        """stance : (4,) bool, pieds en appui ; foot_v_xy : (4,2) vitesses horizontales des pieds (m/s, repere monde) ;
        foot_depth : (4,) enfoncement (m, >0 = sous la surface) ; power_w : puissance mecanique positive (W) ;
        v_body : vitesse d'avance (m/s) ; gyro_rp : (2,) vitesses de roulis/tangage (rad/s)."""
        a = min(1.0, dt / self.tau)
        st = np.asarray(stance, bool)
        if st.any():
            slip = float(np.median(np.hypot(*np.asarray(foot_v_xy)[st].T)))
            sink = float(np.median(np.asarray(foot_depth)[st]))
            self.ema["slip"] += a * (slip - self.ema["slip"])
            self.ema["sink"] += a * (max(0.0, sink) - self.ema["sink"])
        if abs(v_body) > 0.12:
            cot = power_w / (self.m * 9.81 * abs(v_body))
            self.ema["cot"] += a * (min(cot, 5.0) - self.ema["cot"])
        self.ema["shake"] += a * (float(np.hypot(*gyro_rp)) - self.ema["shake"])
        self.n += 1
        return self.state()

    def state(self):
        e = self.ema
        s = {"slip": ramp(e["slip"], 0.04, 0.20), "sink": ramp(e["sink"], 0.01, 0.05),
             "effort": ramp(e["cot"], 0.9, 2.2), "rough": ramp(e["shake"], 0.25, 0.9)}
        s["mu_hat"] = round(0.9 - 0.5 * s["slip"] - 0.15 * s["sink"], 2)           # adherence estimee
        # adaptation continue : chaque indice retire une part de la vitesse, sans couper (plancher 35 %)
        s["v_factor"] = round(max(0.35, (1 - 0.45 * s["slip"]) * (1 - 0.30 * s["sink"]) * (1 - 0.20 * s["effort"]) * (1 - 0.35 * s["rough"])), 3)
        s["w_factor"] = round(max(0.4, (1 - 0.5 * s["slip"]) * (1 - 0.3 * s["rough"])), 3)  # tourner moins vite si ca glisse
        s["raw"] = {k: round(v, 3) for k, v in e.items()}
        return s
