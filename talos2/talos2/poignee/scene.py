"""Scène MuJoCo : G1 29 ddl avec mains Dex3-1 face à une porte à béquille.

Repère : le robot part à l'origine, regard vers +x. La porte est dans le plan x = door_x, elle s'ouvre en poussant
(vers +x). Charnière à gauche du robot (y = hinge_y), bord libre à droite (y = hinge_y - largeur).

Mécanique de la porte (aucune force fictive, que des articulations et du contact) :
- charnière « door_hinge » : ressort de rappel (ferme-porte) + amortissement + frottement sec ;
- béquille « handle_hinge » (axe = normale de la porte) : ressort avec précharge, butée haute à 0, course 0..0,9 rad ;
- pêne « latch_slide » couplé à la béquille par une contrainte d'égalité (rentre de `latch_gain` m par rad) ;
- gâche « keeper » fixée au bâti : bloque le pêne tant qu'il dépasse du chant de la porte.
La porte ne s'ouvre donc que si la béquille est abaissée au-delà de ~ protrusion / latch_gain rad.
Porte « à tirer » (Porte.sens = "tirer") : le vantail s'ouvre vers le robot (axe de charnière inversé, gâche du côté
robot du pêne, arrêt de porte du côté opposé) ; la béquille reste côté robot, le pêne est engagé au repos.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
G1_29H_XML = os.path.join(REPO, "unitree_rl_gym", "resources", "robots", "g1_description", "g1_29dof_with_hand.xml")

# Semelles : 7 capsules par pied (18,6 x 5,4 cm), mêmes valeurs que le modèle g1.xml d'unitree_rl_mjlab (BSD-3) :
# le modèle g1_29dof_with_hand n'a que 4 sphères de 5 mm par pied, trop peu pour tenir debout bras chargé.
_Q_FWD = [0.7071067811865476, 0.0, -0.7071067811865476, 0.0]
_Q_TIP = [0.7071067811865476, 0.0, 0.7071067811865476, 0.0]
_SOLE = [((0.075, -0.026, -0.025), _Q_TIP, 0.025), ((0.0395, -0.018, -0.025), _Q_FWD, 0.0835),
         ((0.039, -0.01, -0.025), _Q_FWD, 0.091), ((0.039, 0.0, -0.025), _Q_FWD, 0.093),
         ((0.039, 0.01, -0.025), _Q_FWD, 0.091), ((0.0395, 0.018, -0.025), _Q_FWD, 0.0835),
         ((0.075, 0.026, -0.025), _Q_TIP, 0.025)]


@dataclass
class Porte:
    """Paramètres d'une porte (tirés au hasard pour l'entraînement et l'évaluation)."""
    door_x: float = 0.50          # distance robot -> face de la porte côté robot (m)
    hinge_y: float = 0.30         # position latérale de la charnière (m)
    width: float = 0.83           # largeur du vantail (m)
    mass: float = 12.0            # masse du vantail (kg)
    closer_k: float = 3.0         # ferme-porte : raideur (N.m/rad)
    closer_pre: float = 2.0       # ferme-porte : précharge (N.m)
    hinge_damp: float = 2.0       # amortissement charnière (N.m.s/rad)
    hinge_fric: float = 0.3       # frottement sec charnière (N.m)
    handle_h: float = 1.00        # hauteur de l'axe de béquille (m)
    lever_len: float = 0.12       # longueur utile de la béquille (m)
    lever_r: float = 0.010        # rayon de la béquille (m)
    handle_k: float = 2.5         # ressort de béquille (N.m/rad)
    handle_pre: float = 0.5       # précharge du ressort de béquille (N.m)
    latch_prot: float = 0.012     # dépassement du pêne au repos (m)
    latch_gain: float = 0.035     # rentrée du pêne par radian de béquille (m/rad)
    friction: float = 1.0         # frottement main / béquille
    # --- variété (Porte.tirer_varie) ; valeurs par défaut = porte d'origine (v1/v2 inchangées)
    lever_shape: str = "rond"     # section de la béquille : rond, carre, plat
    lever_gap: float = 0.05       # distance face de la porte -> axe de la barre (m)
    lever_friction: float = 0.0   # 0 : comme `friction` ; sinon frottement propre de la béquille (prioritaire)
    door_rgba: tuple = (0.55, 0.38, 0.22, 1.0)
    lever_rgba: tuple = (0.82, 0.82, 0.85, 1.0)
    lever_shine: float = 0.5      # brillance / réflexion de la béquille (rendu seulement)
    cote: str = "droite"          # bord de la porte où est la béquille, vu du robot (gauche : porte en miroir)
    a_cle: bool = False           # fermée à clé : pêne dormant engagé, le vantail ne bouge pas même béquille abaissée
    sens: str = "pousser"         # sens d'ouverture vu du robot : pousser (vers +x) ou tirer (vers le robot)

    @staticmethod
    def tirer(rng: np.random.Generator, robot_jitter: bool = True) -> "Porte":
        p = Porte(
            door_x=float(rng.uniform(0.46, 0.56)) if robot_jitter else 0.50,
            hinge_y=float(rng.uniform(0.22, 0.38)) if robot_jitter else 0.30,
            width=float(rng.uniform(0.73, 0.93)),
            mass=float(rng.uniform(6.0, 25.0)),
            closer_k=float(rng.uniform(0.5, 6.0)),
            closer_pre=float(rng.uniform(0.5, 4.0)),
            hinge_damp=float(rng.uniform(0.5, 4.0)),
            hinge_fric=float(rng.uniform(0.05, 0.8)),
            handle_h=float(rng.uniform(0.92, 1.06)),
            lever_len=float(rng.uniform(0.10, 0.14)),
            lever_r=float(rng.uniform(0.008, 0.012)),
            handle_k=float(rng.uniform(1.0, 3.0)),
            handle_pre=float(rng.uniform(0.2, 1.2)),
            latch_prot=float(rng.uniform(0.010, 0.016)),
            latch_gain=float(rng.uniform(0.025, 0.045)),
            friction=float(rng.uniform(0.6, 1.2)),
        )
        return p

    @staticmethod
    def tirer_varie(rng: np.random.Generator) -> "Porte":
        """Portes plus variées : béquilles rondes / carrées / plates, glissantes à rugueuses, plus ou moins
        décollées de la porte, ressorts de béquille et ferme-portes de très doux à durs, couleurs et reflets."""
        p = Porte.tirer(rng)
        p.lever_shape = str(rng.choice(["rond", "carre", "plat"]))
        p.lever_gap = float(rng.uniform(0.04, 0.07))
        p.lever_len = float(rng.uniform(0.09, 0.16))
        p.lever_r = float(rng.uniform(0.007, 0.014))
        p.lever_friction = float(rng.choice([rng.uniform(0.25, 0.5), rng.uniform(0.5, 0.9), rng.uniform(0.9, 1.4)]))
        p.handle_k = float(rng.uniform(0.8, 5.0))
        p.handle_pre = float(rng.uniform(0.2, 2.0))
        p.closer_k = float(rng.uniform(0.5, 10.0))
        p.closer_pre = float(rng.uniform(0.5, 6.0))
        p.mass = float(rng.uniform(5.0, 40.0))
        p.hinge_fric = float(rng.uniform(0.05, 1.5))
        bois = [(0.55, 0.38, 0.22), (0.85, 0.82, 0.76), (0.30, 0.20, 0.13), (0.93, 0.93, 0.92), (0.35, 0.40, 0.45)]
        metal = [(0.82, 0.82, 0.85), (0.78, 0.62, 0.30), (0.10, 0.10, 0.10), (0.95, 0.95, 0.95), (0.55, 0.55, 0.58)]
        p.door_rgba = (*bois[rng.integers(len(bois))], 1.0)
        p.lever_rgba = (*metal[rng.integers(len(metal))], 1.0)
        p.lever_shine = float(rng.uniform(0.05, 1.0))
        return p

    @property
    def angle_deverrouillage(self) -> float:
        """Angle de béquille (rad) à partir duquel le pêne ne retient plus la porte."""
        return (self.latch_prot - 0.003) / self.latch_gain   # 3 mm : jeu mesuré contact pêne-gâche

    def dict(self):
        return asdict(self)


THICK = 0.04     # épaisseur du vantail
DOOR_H = 2.0


def _add_soles(spec):
    for side in ("left", "right"):
        b = spec.body(f"{side}_ankle_roll_link")
        for g in list(b.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and abs(g.size[0] - 0.005) < 1e-4:
                spec.delete(g)
        for k, (pos, quat, half) in enumerate(_SOLE):
            b.add_geom(name=f"{side}_sole{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=list(pos), quat=quat,
                       size=[0.01, half, 0], contype=1, conaffinity=1, condim=3, priority=1,
                       friction=[0.8, 0.005, 0.0001], group=3)


def build(porte: Porte, robot_xy=(0.0, 0.0), visuel: bool = False, decor=None, robot_spec=None,
          palm_pos=(0.10, 0.05, 0.0), palm_l_pos=None):
    """Construit le modèle. Retourne (MjModel, infos) ; infos contient les adresses utiles.
    palm_l_pos : si donné, site « palm_l » sur le poignet gauche (main gauche utilisée, dex5.SCENE_KW_2)."""
    s = robot_spec() if robot_spec is not None else mujoco.MjSpec.from_file(G1_29H_XML)
    s.option.timestep = 0.002
    s.option.gravity = [0, 0, -9.81]
    _add_soles(s)
    # Contacts des doigts : frottement plus fort (pulpes caoutchouc) + condim 4 (torsion) pour la prise
    for b in s.bodies:
        if b.name.startswith("right_hand_") or b.name == "right_wrist_yaw_link" or (
                palm_l_pos is not None and (b.name.startswith("left_hand_") or b.name == "left_wrist_yaw_link")):
            for g in b.geoms:
                if g.contype or g.conaffinity:
                    g.friction = [porte.friction, 0.01, 0.0001]
                    g.condim = 4
    s.visual.global_.offwidth = 1280
    s.visual.global_.offheight = 720
    w = s.worldbody
    for g in list(w.geoms):
        if g.name == "floor":
            g.friction = [0.8, 0.005, 0.0001]

    dx, hy, W = porte.door_x, porte.hinge_y, porte.width
    xc = dx + THICK / 2           # plan médian du vantail
    grey = [0.75, 0.73, 0.70, 1]
    sg = 1.0 if porte.cote == "droite" else -1.0      # -1 : tout le bâti et le vantail en miroir (béquille à gauche)
    tire = porte.sens == "tirer"
    sx = -1.0 if tire else 1.0                        # -1 : le vantail s'ouvre vers le robot (-x)
    yc = hy - W / 2

    def Y(y):
        return y if sg > 0 else 2 * yc - y
    wood = [0.55, 0.38, 0.22, 1]
    # Bâti : montant côté charnière, montant côté gâche (avec la gâche), traverse, murs
    w.add_geom(name="jamb_hinge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.03, DOOR_H / 2 + 0.05],
               pos=[xc, Y(hy + 0.035), DOOR_H / 2 + 0.05], rgba=grey)
    y_strike = hy - W - 0.004           # chant libre du vantail (porte fermée)
    w.add_geom(name="jamb_strike", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.03, DOOR_H / 2 + 0.05],
               pos=[xc + 0.02, Y(y_strike - 0.035 - 0.02), DOOR_H / 2 + 0.05], rgba=grey)
    # Gâche : bloc côté ouverture (x > plan du pêne), dans la feuillure du montant
    w.add_geom(name="keeper", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.012, 0.03],
               pos=[xc - (0.012 + 0.008 + 0.001) if tire else xc + 0.012 + 0.008 + 0.001, Y(hy - W - 0.012), porte.handle_h - 0.07], rgba=[0.6, 0.6, 0.62, 1])
    # Arrêt de porte (empêche d'ouvrir dans le mauvais sens) côté montant de gâche
    w.add_geom(name="door_stop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.02, DOOR_H / 2],
               pos=[dx + THICK + 0.007 if tire else dx - 0.007, Y(y_strike - 0.01), DOOR_H / 2], rgba=grey)
    w.add_geom(name="wall_l", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.6, 1.2],
               pos=[xc, Y(hy + 0.065 + 0.6), 1.2], rgba=[0.88, 0.86, 0.82, 1])
    w.add_geom(name="wall_r", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.6, 1.2],
               pos=[xc + 0.02, Y(y_strike - 0.065 - 0.6 - 0.02), 1.2], rgba=[0.88, 0.86, 0.82, 1])

    door = w.add_body(name="door_leaf", pos=[xc, Y(hy), 0.0])
    door.add_joint(name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, sg * sx], range=[0.0, 0.002 if porte.a_cle else 1.75],
                   stiffness=porte.closer_k, springref=-porte.closer_pre / max(porte.closer_k, 1e-3),
                   damping=porte.hinge_damp, frictionloss=porte.hinge_fric, armature=0.05)
    door.add_geom(name="door_panel", type=mujoco.mjtGeom.mjGEOM_BOX, size=[THICK / 2, W / 2, DOOR_H / 2 - 0.005],
                  pos=[0, -sg * W / 2, DOOR_H / 2 + 0.005], mass=porte.mass, rgba=list(porte.door_rgba))
    # Rosace (décor, côté robot)
    y_sp = -W + 0.065                   # axe de béquille à 6,5 cm du chant
    door.add_geom(name="rosette", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, 0.004, 0],
                  pos=[-THICK / 2 - 0.004, sg * y_sp, porte.handle_h], euler=[0, np.pi / 2, 0],
                  rgba=[0.7, 0.7, 0.72, 1], contype=0, conaffinity=0)
    hb = door.add_body(name="handle", pos=[-THICK / 2 - 0.008, sg * y_sp, porte.handle_h])
    # axe -x : angle positif = béquille abaissée (bout de béquille vers le bas)
    hb.add_joint(name="handle_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-sg, 0, 0], range=[0.0, 0.9],
                 stiffness=porte.handle_k, springref=-porte.handle_pre / porte.handle_k, damping=0.05,
                 frictionloss=0.03, armature=0.002)
    gap = porte.lever_gap
    mat = f"lever_mat"
    s.add_material(name=mat, rgba=list(porte.lever_rgba), specular=porte.lever_shine, shininess=porte.lever_shine,
                   reflectance=0.3 * porte.lever_shine)
    hb.add_geom(name="handle_neck", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.009, gap / 2, 0],
                pos=[-gap / 2, 0, 0], euler=[0, np.pi / 2, 0], mass=0.12, material=mat)
    # béquille : barre vers la charnière (+y), décalée de `lever_gap` de la porte
    L = porte.lever_len
    fr = porte.lever_friction or porte.friction
    kw = dict(name="handle_lever", pos=[-gap, sg * L / 2, 0], mass=0.15, material=mat, friction=[fr, 0.01, 0.0001],
              condim=4, priority=2 if porte.lever_friction else 0)
    if porte.lever_shape == "carre":
        hb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[porte.lever_r, L / 2, porte.lever_r], **kw)
    elif porte.lever_shape == "plat":
        hb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[porte.lever_r * 0.6, L / 2, porte.lever_r * 1.4], **kw)
    else:
        hb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[porte.lever_r, L / 2, 0], euler=[np.pi / 2, 0, 0], **kw)
    lb = door.add_body(name="latch", pos=[0, -sg * W, porte.handle_h - 0.07])
    lb.add_joint(name="latch_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -sg, 0], range=[-0.03, 0.0],
                 damping=0.5, armature=0.01)
    # pêne : dépasse de latch_prot au repos (pos 0) ; longueur 4 cm, logé dans le vantail
    lb.add_geom(name="latch_bolt", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.007, 0.02, 0.01],
                pos=[0, sg * (0.02 - porte.latch_prot), 0], mass=0.05, rgba=[0.8, 0.75, 0.4, 1])
    eq = s.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="latch_slide", name2="handle_hinge")
    eq.data[:5] = [0.0, -porte.latch_gain, 0.0, 0.0, 0.0]
    eq.solref = [0.005, 1.0]
    # Pas de contact vantail <-> bâti côté charnière (la charnière est idéale) ni pêne <-> vantail
    s.add_exclude(bodyname1="world", bodyname2="door_leaf")
    s.add_exclude(bodyname1="door_leaf", bodyname2="latch")
    s.add_exclude(bodyname1="door_leaf", bodyname2="handle")

    # Site « paume » sur la main droite (point de prise, entre pouce et doigts) et cible
    s.body("right_wrist_yaw_link").add_site(name="palm", pos=list(palm_pos), size=[0.008, 0, 0],
                                             rgba=[1, 0, 0, 0.6], group=4)
    if palm_l_pos is not None:
        s.body("left_wrist_yaw_link").add_site(name="palm_l", pos=list(palm_l_pos), size=[0.008, 0, 0],
                                                rgba=[0, 0, 1, 0.6], group=4)
    hb.add_site(name="lever_grip", pos=[-gap, sg * L * 0.55, 0], size=[0.008, 0, 0], rgba=[0, 1, 0, 0.6], group=4)
    if visuel:
        w.add_light(pos=[-1.0, -1.0, 3.0], dir=[0.4, 0.3, -1.0], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    if decor is not None:        # ajouts d'une autre scène (maison de la démo fusionnée) : decor(spec)
        decor(s)
    m = s.compile()
    info = dict(
        handle_q=m.joint("handle_hinge").qposadr[0], door_q=m.joint("door_hinge").qposadr[0],
        latch_q=m.joint("latch_slide").qposadr[0], robot_xy=tuple(robot_xy),
        door_bodies={m.body(n).id for n in ("door_leaf", "handle", "latch")},
    )
    return m, info
