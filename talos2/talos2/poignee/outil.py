"""Outil sur mesure au poignet droit du G1 (à la place de la main) : porte-crochet à verrou, et crochet de traction.

Le G1 réel n'a pas de mains : l'outil est conçu pour être vissé sur la bride du poignet (impression 3D + un petit
servomoteur pour le verrou). En simulation :
- outil = poutre + bloc fixés au poignet (« right_wrist_yaw_link ») + languette de verrou articulée
  (« right_hand_verrou », pilotée comme les doigts par `Robot.grip` : 1 = verrou fermé, 0 = ouvert) ;
- crochet = corps libre en « ∩ » (arc posé SUR la béquille, deux jambes égales de 7 cm de part et d'autre, œillet de
  la corde en bas de la jambe côté robot : la traction plaque la jambe avant contre la béquille). Essais : jambe
  avant trop courte + jambe arrière lourde -> le crochet bascule et glisse ; œillet au-dessus de la béquille -> il
  se retourne par-dessus ;
- tant que le verrou est fermé, le crochet est tenu par une liaison rigide (« prise_crochet », modèle du verrou
  mécanique) ; ouvrir le verrou désactive cette liaison : le crochet ne tient plus sur la béquille que par
  son poids et le contact ;
- corde = câble inextensible (tendon MuJoCo à longueur maximale réglable) de l'œillet à la cheville gauche du
  robot : « bobine libre » (longueur max grande, la corde file) ou « bobine bloquée » (longueur max = longueur
  actuelle : la corde tire).
Orientation de prise : la même que pour saisir la béquille par le dessus (sequence.R_TOP), que le bras sait atteindre.
Hypothèses (à vérifier sur un vrai outil) : masses (outil 0,35 kg, crochet 0,15 kg), géométrie du crochet.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .controle_v3 import RobotV3
from .scene import G1_29H_XML
from .sequence import R_TOP

PALM_POS = (0.15, 0.0, 0.0)          # point de tenue du crochet (origine du repère crochet), repère du poignet
ATTACHE = "left_ankle_roll_link"     # extrémité de la corde côté robot (essais : 5/8 portes, 0 chute)
# repère crochet (x vers la porte, y le long de la béquille, z vers le haut) exprimé dans le repère du site palm :
# site = béquille @ R_TOP  =>  crochet = site @ R_TOP^T
R_CROCHET = R_TOP.T


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


ATTACHES = {"cheville": ("left_ankle_roll_link", [0.0, 0.0, -0.03]),
            "outil": ("right_wrist_yaw_link", [0.0, 0.0, 0.0]),           # corde au CENTRE du poignet : aucun bras
                                                                           # de levier sur le poignet (5 N.m max)
            "ceinture": ("pelvis", [-0.05, 0.0, -0.05])}                   # à hauteur de la main bras baissé


def robot_spec(attache="cheville", renvoi=False, forme="n"):
    s = mujoco.MjSpec.from_file(G1_29H_XML)
    wrist = s.body("right_wrist_yaw_link")
    for g in list(wrist.geoms):                      # paume Dex3
        if g.meshname == "right_hand_palm_link":
            s.delete(g)
    for b in list(wrist.bodies):                     # doigts Dex3
        if b.name.startswith("right_hand_"):
            s.delete(b)
    for a in list(s.actuators):
        if a.name.startswith("right_hand_") or a.target.startswith("right_hand_"):
            s.delete(a)
    P = np.array(PALM_POS)
    haut = R_CROCHET @ np.array([0.0, 0.0, 1.0])     # « haut » du crochet dans le repère du poignet
    gris = [0.25, 0.27, 0.30, 1]
    bloc = P + haut * 0.075
    wrist.add_geom(name="right_hand_outil_poutre", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.014, 0, 0],
                   fromto=list(np.r_[[0.03, 0.0, 0.0], bloc]), mass=0.15, rgba=gris)
    wrist.add_geom(name="right_hand_outil_bloc", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.022, 0.022, 0.022],
                   pos=list(bloc), mass=0.15, rgba=gris)
    lang = wrist.add_body(name="right_hand_languette", pos=list(P + haut * 0.05))
    lang.add_joint(name="right_hand_verrou", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0.0, 1.2],
                   damping=0.05)
    lang.add_geom(name="right_hand_languette_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.012],
                  mass=0.05, rgba=[0.85, 0.55, 0.1, 1], contype=0, conaffinity=0)
    s.add_actuator(name="right_hand_verrou", target="right_hand_verrou", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                   forcerange=[-1.0, 1.0], forcelimited=1)
    # crochet : corps libre dans le monde (placé à la main du robot au début de l'épisode)
    c = s.worldbody.add_body(name="crochet", pos=[0, 0, 0.05])
    c.add_freejoint(name="crochet_libre")
    metal = [0.35, 0.36, 0.38, 1]
    kw = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.005, 0, 0], rgba=metal, friction=[0.6, 0.005, 0.0001])
    if forme == "C":
        # crochet CAPTIF en C, ouvert côté robot (-x) : haut, fond côté porte, bas jusqu'à l'axe ; œillet juste SOUS
        # le centre de la béquille : la traction (vers le bas par le renvoi, puis vers le robot) passe par l'axe de la
        # béquille, ne fait pas basculer le crochet et plaque la béquille contre le haut et le fond, loin de l'ouverture
        c.add_geom(name="crochet_haut", fromto=[-0.03, 0, 0.03, 0.028, 0, 0.03], mass=0.04, **kw)
        c.add_geom(name="crochet_fond", fromto=[0.028, 0, 0.03, 0.028, 0, -0.03], mass=0.04, **kw)
        c.add_geom(name="crochet_bas", fromto=[0.028, 0, -0.03, -0.004, 0, -0.03], mass=0.03, **kw)
        c.add_site(name="oeillet", pos=[0.0, 0, -0.034], size=[0.006, 0, 0])
    else:
        c.add_geom(name="crochet_arc", fromto=[-0.022, 0, 0.034, 0.022, 0, 0.034], mass=0.05, **kw)
        # deux jambes égales de 7 cm (le crochet pend droit) ; œillet EN BAS de la jambe côté robot : tirer vers le
        # robot plaque la jambe avant contre la béquille ; un œillet au-dessus fait basculer le crochet (essayé)
        c.add_geom(name="crochet_avant", fromto=[0.022, 0, 0.034, 0.022, 0, -0.04], mass=0.05, **kw)
        c.add_geom(name="crochet_arriere", fromto=[-0.022, 0, 0.034, -0.022, 0, -0.04], mass=0.05, **kw)
        # œillet : forme "n" = bas de la jambe côté robot (traction depuis la cheville, sans renvoi) ;
        # forme "n_avant" = bas de la jambe côté porte (traction par le renvoi, vers le bas puis vers le robot : le
        # couple plaque alors cette jambe contre la béquille)
        c.add_site(name="oeillet", pos=[0.022 if forme == "n_avant" else -0.022, 0, -0.04], size=[0.006, 0, 0])
    eq = s.add_equality(name="prise_crochet", type=mujoco.mjtEq.mjEQ_WELD, name1="right_wrist_yaw_link",
                        name2="crochet", objtype=mujoco.mjtObj.mjOBJ_BODY)
    data = np.zeros(11)
    data[3:6] = P
    data[6:10] = _quat(R_CROCHET)
    data[10] = 1.0
    eq.data = list(data)
    s.add_exclude(bodyname1="right_wrist_yaw_link", bodyname2="crochet")
    s.add_exclude(bodyname1="right_hand_languette", bodyname2="crochet")
    corps, pos = ATTACHES[attache]
    s.body(corps).add_site(name="attache_corde", pos=pos, size=[0.01, 0, 0])
    if renvoi:   # poulie de renvoi au sol au pied de la porte (position fixée au début de l'épisode)
        r = s.worldbody.add_body(name="renvoi", pos=[0, 0, -1.0])
        r.add_site(name="renvoi_s", size=[0.012, 0, 0], rgba=[0.2, 0.7, 0.3, 1])
        r.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.02, 0], rgba=[0.2, 0.6, 0.3, 1],
                   contype=0, conaffinity=0, euler=[1.5708, 0, 0])
    # corde légèrement élastique (une corde de nylon s'allonge de quelques %) : limite « molle » qui amortit les
    # à-coups des pas ; une corde parfaitement raide à la cheville faisait trébucher le robot
    t = s.add_tendon(name="corde", limited=True, range=[0.0, 30.0], width=0.003, rgba=[0.85, 0.6, 0.1, 1],
                     solref_limit=[0.015, 1.0])
    t.wrap_site("oeillet")
    if renvoi:
        t.wrap_site("renvoi_s")
    t.wrap_site("attache_corde")
    return s


def scene_kw(attache="cheville", renvoi=False, forme="n"):
    return dict(robot_spec=lambda: robot_spec(attache, renvoi, forme), palm_pos=PALM_POS)


class RobotOutil(RobotV3):
    """Contrôle v3 (garde-fous) avec l'outil : `grip` pilote le verrou (1 fermé : crochet tenu, 0 ouvert : lâché)."""
    FINGERS = ["right_hand_verrou"]
    CLOSED = np.array([1.1])          # consigne languette = (1 - grip) * 1,1 rad : grip 1 -> 0 (fermé), 0 -> 1,1 (ouvert)

    def __init__(self, m):
        super().__init__(m)
        self.eq_prise = m.equality("prise_crochet").id
        self.crochet_q = m.joint("crochet_libre").qposadr[0]
        self.crochet_d = m.joint("crochet_libre").dofadr[0]
        self.corde = m.tendon("corde").id
        self.grip = 1.0

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.grip = 1.0
        d.eq_active[self.eq_prise] = 1
        m.tendon_range[self.corde] = [0.0, 30.0]
        self.placer_crochet_en_main(m, d)

    def placer_crochet_en_main(self, m, d):
        mujoco.mj_forward(m, d)
        sid = self.palm
        R = d.site_xmat[sid].reshape(3, 3) @ R_CROCHET
        d.qpos[self.crochet_q:self.crochet_q + 3] = d.site_xpos[sid]
        d.qpos[self.crochet_q + 3:self.crochet_q + 7] = _quat(R)
        d.qvel[self.crochet_d:self.crochet_d + 6] = 0
        mujoco.mj_forward(m, d)

    dur = None        # posture des 15 articulations jambes + taille imposée « en dur » (GR00T coupé) ou None

    def _policy(self, d):
        if self.dur is not None:      # traction « en dur » : pieds plantés, posture calculée, pas de politique de marche
            self.target15 = self.dur.copy()
            return
        super()._policy(d)

    def posture_traction(self, q15, s):
        """Posture « assis en arrière » à la fraction s (0..1) : genoux fléchis, bassin reculé, buste droit, pieds à
        plat (hanche -d, genou +2d, cheville -d), légère bascule arrière par les chevilles."""
        q = q15.copy()
        dflex, recul = 0.45 * s, 0.10 * s
        for h, k, a in ((0, 3, 4), (6, 9, 10)):
            q[h] -= dflex
            q[k] += 2 * dflex
            q[a] -= dflex - recul
        return q

    a_genoux = False

    def posture_genoux(self, q15, s, hanche=-0.15, genou=2.0, cheville=-0.7):
        """Interpolation (s 0..1) de q15 vers la posture à genoux (cuisses presque verticales, tibias au sol)."""
        q = q15.copy()
        for h, k, a in ((0, 3, 4), (6, 9, 10)):
            q[h] += (hanche - q15[h]) * s
            q[k] += (genou - q15[k]) * s
            q[a] += (cheville - q15[a]) * s
        q[12:15] += (0.0 - q15[12:15]) * s
        return q

    def penche(self, qg, s, hanche=0.45, taille=0.0):
        """À genoux, se pencher en arrière (s 0..1) : hanches qui s'ouvrent (buste vers l'arrière)."""
        q = qg.copy()
        q[0] += hanche * s
        q[6] += hanche * s
        q[14] += taille * s
        return q

    def fallen(self, d):
        if not self.a_genoux:
            return super().fallen(d)
        from .controle import grav_body
        g = grav_body(d.qpos[3:7])
        return bool(d.qpos[2] < 0.22 or g[2] > -0.6)          # à genoux : bassin bas normal, on juge l'inclinaison

    def step(self, m, d):
        # verrou : grip 1 -> languette fermée (0 rad), grip 0 -> ouverte (1,1 rad) ; la liaison suit le verrou
        g, self.grip = self.grip, 1.0 - self.grip            # le contrôleur applique grip * CLOSED aux « doigts »
        try:
            super().step(m, d)
        finally:
            self.grip = g
        d.eq_active[self.eq_prise] = 1 if self.grip >= 0.5 else 0

    # --- corde
    def bobine_libre(self, m):
        m.tendon_range[self.corde] = [0.0, 30.0]

    def bobine_bloquee(self, m, d, mou=0.005):
        m.tendon_range[self.corde] = [0.0, float(d.ten_length[self.corde]) + mou]

    def tension_corde(self, m, d):
        f = 0.0
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON and d.efc_id[i] == self.corde:
                f += abs(d.efc_force[i])
        return f


SCENE_KW = dict(robot_spec=robot_spec, palm_pos=PALM_POS)
