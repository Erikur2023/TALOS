"""G1 29 ddl avec main droite Unitree Dex5-1 (la main gauche reste la Dex3-1 du modèle Unitree, inutilisée ici).

Sources : modèle G1 `unitree_rl_gym/.../g1_29dof_with_hand.xml` et main `unitree_ros/robots/dexterous_hand_description/
dex5_1/Dex5-URDF-R` (Unitree Robotics, BSD-3-Clause). Unitree ne publie pas d'assemblage G1 + Dex5 : le montage est fait ici.

HYPOTHÈSES (à vérifier sur le robot réel, signalées dans le rapport) :
- Bride : la Dex5 est fixée au même endroit que la paume Dex3 (face à x = 0,041 m dans right_wrist_yaw_link), même
  orientation (doigts selon +x du poignet, paume vers +y) ; centre de bride de la Dex5 pris au centre de sa face -y.
- Le fichier Unitree donne un couple nul pour les doigts 2 à 5 : on prend 0,93 N.m (valeur donnée pour le pouce).
- Dex5-1 : 16 ddl actifs + 4 passifs ; les 4 phalanges distales (Pitch_x4) sont traitées comme couplées à la
  phalange médiane (consigne = 0,9 x médiane), les 16 autres sont actives.
- Masses et inerties du fichier Unitree gardées telles quelles (main : 0,98 kg).
"""
from __future__ import annotations

import os
import re

import mujoco
import numpy as np

from .controle import Robot
from .controle_v2 import RobotV2
from .scene import G1_29H_XML, REPO

_REL = ("unitree_ros", "robots", "dexterous_hand_description", "dex5_1", "Dex5-URDF-R")
DEX5_DIR = next((os.path.join(r, *_REL) for r in (os.environ.get("TALOS_UNITREE_ROS_PARENT", ""), REPO,
                                                   os.path.join(REPO, "..", "Hackathon"))
                 if r and os.path.isdir(os.path.join(r, *_REL))), os.path.join(REPO, *_REL))
PREFIX = "right_hand_dex5_"
TAU_DOIGT = 0.93
# Rotation main -> poignet : y_main (doigts) -> +x, z_main (paume) -> +y, x_main (pouce) -> +z
R_MONT = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
BRIDE_MAIN = np.array([0.0, -0.049, -0.008])      # centre de la face de bride, repère main
BRIDE_POIGNET = np.array([0.041, 0.0, 0.0])
POS_MONT = BRIDE_POIGNET - R_MONT @ BRIDE_MAIN
# Point de prise (site « palm ») : base des doigts index-majeur, côté paume ; repère main -> poignet
PALM_MAIN = np.array([-0.012, 0.10, 0.035])
PALM_POS = tuple(POS_MONT + R_MONT @ PALM_MAIN)

ACTIFS = ["Yaw_11R", "Roll_12R", "Pitch_13R", "Pitch_14R"] + [f"{a}_{k}{b}R" for k in (2, 3, 4, 5)
                                                             for a, b in (("Roll", 1), ("Pitch", 2), ("Pitch", 3))]
DISTAUX = [f"Pitch_{k}4R" for k in (2, 3, 4, 5)]
# prise en crochet : doigts fléchis, pouce replié contre la paume (rad)
FERME = {"Yaw_11R": 0.3, "Roll_12R": 1.2, "Pitch_13R": 0.6, "Pitch_14R": 0.6}
for k in (2, 3, 4, 5):
    FERME.update({f"Roll_{k}1R": 0.0, f"Pitch_{k}2R": 1.3, f"Pitch_{k}3R": 1.4, f"Pitch_{k}4R": 1.26})


def _main_spec():
    src = open(os.path.join(DEX5_DIR, "Dex5-URDF-R.urdf"), encoding="utf-8").read()
    src = re.sub(r"<mujoco>.*?</mujoco>", "<mujoco><compiler meshdir=\"%s\" discardvisual=\"false\"/></mujoco>"
                 % os.path.join(DEX5_DIR, "meshes").replace("\\", "/"), src, flags=re.S)
    src = re.sub(r'filename="[^"]*/([^/"]+)"', r'filename="\1"', src)
    return mujoco.MjSpec.from_string(src)


def robot_spec():
    s = mujoco.MjSpec.from_file(G1_29H_XML)
    wrist = s.body("right_wrist_yaw_link")
    for g in list(wrist.geoms):                      # paume Dex3 (maillage right_hand_palm_link)
        if g.meshname == "right_hand_palm_link":
            s.delete(g)
    for b in list(wrist.bodies):                     # doigts Dex3
        if b.name.startswith("right_hand_"):
            s.delete(b)
    for a in list(s.actuators):
        if a.name.startswith("right_hand_") or a.target.startswith("right_hand_"):
            s.delete(a)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_MONT.reshape(9))
    fr = wrist.add_frame(pos=list(POS_MONT), quat=list(q))
    hand = _main_spec()
    fr.attach_body(hand.body("base_link00"), PREFIX, "")
    for n in ACTIFS + DISTAUX:
        s.add_actuator(name=PREFIX + n, target=PREFIX + n, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                       forcerange=[-TAU_DOIGT, TAU_DOIGT], forcelimited=1)
    return s


FINGERS_DEX5 = [PREFIX + n for n in ACTIFS + DISTAUX]
CLOSED_DEX5 = np.array([FERME[n] for n in ACTIFS + DISTAUX])


class RobotDex5(RobotV2):
    """Contrôle v2 (garde-fous butées / lacet du poignet) avec la main Dex5-1 droite."""
    FINGERS = FINGERS_DEX5
    CLOSED = CLOSED_DEX5


SCENE_KW = dict(robot_spec=robot_spec, palm_pos=PALM_POS)
