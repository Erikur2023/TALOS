"""[MODÈLE NON PHYSIQUE, garder pour comparaison : voir enrouleur_physique.py. Ici la corde est un tendon (trait
droit sans masse ni contact : il traverse la porte, le sol et le robot) et la reprise du crochet est une liaison
posée dans la pose courante à 8 cm près.]
Enrouleur motorisé au pied du G1 pour la traction à distance au crochet (« hook and line » de démineur).

Pourquoi : une corde libre traîne au sol (le robot marche dessus en reculant) et pend quand il se déplace. Avec un
enrouleur motorisé, la corde est TOUJOURS tendue : elle se dévide quand le robot s'éloigne, se ré-enroule quand il
s'approche, sert à tirer, puis ramène le crochet. Une corde tendue est une ligne droite : le tendon MuJoCo (longueur
maximale = longueur dévidée L) est alors le bon modèle ; le moteur pilote L.
Placé au PIED gauche (pas à la ceinture) : la traction passe à quelques centimètres du sol, sous le centre de masse ;
tirée à la ceinture (~0,8 m), un G1 debout de 35 kg basculerait vers 40 N.

Modes du moteur (pas de commande 20 ms) :
- « libre » (pose du crochet) : roue libre, 5 cm de mou, aucune force sur le crochet ;
- « tendu » : corde juste tendue : dévide sans résistance quand le pied s'éloigne, reprend aussitôt le mou ;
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
    L_MIN = 0.30

    def tension_corde(self, m, d):
        import mujoco
        f = 0.0
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON and d.efc_id[i] == self.tc:
                f += abs(d.efc_force[i])
        return f

    def __init__(self, m):
        super().__init__(m)
        self.mode, self.L, self.coupee, self._coince = "libre", 1.0, False, 0.0
        self.tc = self.corde                              # tendon piloté par le moteur

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.mode, self.coupee, self._coince = "libre", False, 0.0
        self.L = float(d.ten_length[self.tc]) + 0.002
        m.tendon_range[self.tc] = [0.0, self.L]

    def enrouleur(self, mode):
        self.mode = mode

    # l'ancienne interface (bobine libre / bloquée) devient : corde tendue par l'enrouleur
    def bobine_libre(self, m):
        self.mode = "tendu"

    def bobine_bloquee(self, m, d, mou=0.005):
        self.mode = "traction"

    def _moteur(self, m, d):
        if self.coupee:
            m.tendon_range[self.tc] = [0.0, 30.0]
            return
        ln, f = float(d.ten_length[self.tc]), self.tension_corde(m, d)
        L = self.L
        if self.mode == "libre":                         # roue libre pendant la pose : un peu de mou, aucune force
            L = ln + 0.05
        elif self.mode == "tendu":                       # corde juste tendue : 3 cm de marge (entre deux mises à jour
            L = ln + 0.03                                 # du moteur, 20 ms, le pied peut s'éloigner de plusieurs cm)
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
        self.L = max(self.L_MIN, L)
        m.tendon_range[self.tc] = [0.0, self.L]

    def step(self, m, d):
        self._moteur(m, d)
        super().step(m, d)


# réglage utilisé pour la démo et les mesures de l'enrouleur (evaluation_crochet --variante hanche)
PRM = dict(gy=0.08394668649280733, stand_x=0.44, stand_y=0.16, pre_h=0.08, v_desc=0.015,
           dist_traction=1.5098331661278452, course=1.4, seuil=1000.0, v_traction=0.25631975955689884)


def main(argv=None):
    import importlib
    SE = importlib.import_module(".sequence_" + os.environ.get("ENR_VARIANTE", "hanche"), __package__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=40_000_006)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "enrouleur"))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    prm = dict(PRM)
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


# ---------------------------------------------------------------------------------------------------------------
# Variante « hanche » : enrouleur de STOCKAGE sur la hanche droite (là où se trouve l'outil, bras au repos) et
# TREUIL-BLOQUEUR motorisé à la cheville droite : pendant le recul et la traction, la corde est pincée à la cheville,
# qui fait seule le travail (force au ras du sol). Essai écarté : simple anneau de renvoi à la cheville et traction
# par l'enrouleur de la hanche -> le brin cheville-hanche soulève le pied (9 chutes sur 15).
# Récupération : le bloqueur s'ouvre, la corde va directement du crochet à l'enrouleur de la hanche, qui ramène le
# crochet jusqu'à l'outil ; le verrou de l'outil se referme dessus : crochet de nouveau en main.
BRAS_REPOS = np.array([0.05, -0.15, 0.0, 1.3, 0.0, 0.0, 0.0])
ARM_J = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
         "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def robot_spec_hanche(forme="n"):
    """Matériel réel, fixé au robot, côté DROIT (main, enrouleur) : boîtier d'enrouleur sur une patte vissée au flanc du
    bassin, au-dessus de la cuisse ; passe-corde à l'extérieur du tibia ; treuil-bloqueur sur la cheville ; passe-corde
    arrière du bassin pour le retour. Les points de passage de la corde sont SUR ces pièces (rien dans le vide) et
    hors du volume de la jambe (la cuisse droite est centrée à ~12 cm du bassin, sa face externe à ~18 cm)."""
    import mujoco
    s = O.robot_spec("cheville", False, forme)
    t = s.tendon("corde")                                       # corde d'origine (cheville gauche) : inutilisée
    t.range, t.rgba = [0.0, 1000.0], [0, 0, 0, 0]
    noir, gris = [0.12, 0.12, 0.13, 1], [0.30, 0.31, 0.33, 1]
    box, sph = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE
    cyl = mujoco.mjtGeom.mjGEOM_CYLINDER
    kw = dict(contype=0, conaffinity=0, group=1)
    pel = s.body("pelvis")
    pel.add_geom(name="enrouleur_patte", type=box, pos=[0.0, -0.13, -0.02], size=[0.02, 0.06, 0.012], mass=0.08,
                 rgba=gris, **kw)
    pel.add_geom(name="enrouleur_boitier", type=cyl, pos=[0.0, -0.215, -0.02], size=[0.05, 0.025, 0],
                 euler=[1.5708, 0, 0], mass=0.40, rgba=noir, **kw)
    pel.add_site(name="enrouleur", pos=[0.0, -0.215, -0.075], size=[0.006, 0, 0], rgba=[0.9, 0.6, 0.1, 1])
    pel.add_geom(name="passe_corde_arriere", type=sph, pos=[-0.07, -0.215, -0.06], size=[0.012, 0, 0], mass=0.01,
                 rgba=gris, **kw)
    pel.add_site(name="guide_hanche", pos=[-0.07, -0.215, -0.06], size=[0.004, 0, 0])
    s.body("right_knee_link").add_geom(name="passe_corde_tibia", type=box, pos=[0.012, -0.075, -0.12],
                                       size=[0.015, 0.018, 0.012], mass=0.01, rgba=gris, **kw)
    s.body("right_knee_link").add_site(name="guide_genou", pos=[0.012, -0.093, -0.12], size=[0.004, 0, 0])
    s.body("right_ankle_roll_link").add_geom(name="treuil_bloqueur", type=box, pos=[0.02, -0.055, 0.0],
                                             size=[0.03, 0.018, 0.022], mass=0.15, rgba=noir, **kw)
    s.body("right_ankle_roll_link").add_site(name="bloqueur", pos=[0.02, -0.073, 0.0], size=[0.004, 0, 0])
    jaune = [0.85, 0.6, 0.1, 1]
    for nom, sites, rgba in (("corde_trac", ("oeillet", "bloqueur"), [0, 0, 0, 0]),          # physique de la traction
                             ("corde_renvoi", ("oeillet", "bloqueur", "guide_genou", "enrouleur"), jaune),  # dessin
                             ("corde_directe", ("oeillet", "guide_hanche", "enrouleur"), [0, 0, 0, 0]),     # retour
                             ("corde_finale", ("oeillet", "enrouleur"), [0, 0, 0, 0])):         # derniers cm
        tt = s.add_tendon(name=nom, limited=True, range=[0.0, 30.0], width=0.003, rgba=rgba,
                          solref_limit=[0.015, 1.0])
        for w in sites:
            tt.wrap_site(w)
    return s


def scene_kw_hanche(attache="cheville", renvoi=False, forme="n"):
    return dict(robot_spec=lambda: robot_spec_hanche(forme), palm_pos=O.PALM_POS)


class RobotHanche(RobotEnrouleur):
    L_MIN = 0.02

    def __init__(self, m):
        super().__init__(m)
        self.t_renvoi, self.t_direct = m.tendon("corde_renvoi").id, m.tendon("corde_directe").id
        self.t_trac = m.tendon("corde_trac").id
        self.t_final = m.tendon("corde_finale").id
        self.s_guide = m.site("guide_hanche").id
        self.tc = self.t_trac                             # traction : treuil-bloqueur à la cheville (crochet -> cheville)
        self.s_enr = m.site("enrouleur").id
        self.arm_q = [m.joint(j).qposadr[0] for j in ARM_J]

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        import mujoco
        O.RobotOutil.reset(self, m, d, xy, yaw)
        self.tc = self.t_trac
        for t, a in ((self.t_renvoi, 1.0), (self.t_direct, 0.0), (self.t_final, 0.0)):
            m.tendon_rgba[t, 3] = a
            m.tendon_range[t] = [0.0, 30.0]
        mujoco.mj_forward(m, d)
        self.mode, self.coupee, self._coince = "libre", False, 0.0
        self.L = float(d.ten_length[self.tc]) + 0.002
        m.tendon_range[self.tc] = [0.0, self.L]

    def ouvrir_renvoi(self, m, d):
        """L'anneau de renvoi s'ouvre : la corde va directement du crochet à l'enrouleur."""
        m.tendon_range[self.t_trac] = [0.0, 30.0]
        m.tendon_rgba[self.t_renvoi, 3] = 0.0
        m.tendon_rgba[self.t_direct, 3] = 1.0
        self.tc = self.t_direct
        self.L = float(d.ten_length[self.t_direct]) + 0.002

    def step(self, m, d):
        # retour : arrivé au guide de la hanche, le crochet quitte le guide et monte droit jusqu'à l'outil
        if self.tc == self.t_direct and np.linalg.norm(d.site_xpos[m.site("oeillet").id] - d.site_xpos[self.s_guide]) < 0.12:
            m.tendon_range[self.t_direct] = [0.0, 30.0]
            m.tendon_rgba[self.t_direct, 3] = 0.0
            m.tendon_rgba[self.t_final, 3] = 1.0
            self.tc = self.t_final
            self.L = float(d.ten_length[self.t_final]) + 0.002
        super().step(m, d)

    def reprendre_crochet(self, m, d):
        """Verrou de l'outil refermé sur le crochet arrivé à l'enrouleur (pose relative actuelle conservée)."""
        import mujoco
        wb, cb = m.body("right_wrist_yaw_link").id, m.body("crochet").id
        Rw = d.xmat[wb].reshape(3, 3)
        e = self.eq_prise
        m.eq_data[e, 3:6] = Rw.T @ (d.xpos[cb] - d.xpos[wb])
        qw_inv, q = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qw_inv, d.xquat[wb])
        mujoco.mju_mulQuat(q, qw_inv, d.xquat[cb])
        m.eq_data[e, 6:10] = q
        self.grip = 1.0
        self.mode = "libre"
