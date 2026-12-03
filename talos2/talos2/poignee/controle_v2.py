"""Version 2 du contrôle du bras droit : mêmes paramètres entraînés que la v1 (conservée telle quelle dans controle.py),
plus deux garde-fous mécaniques mesurés sur la v1 (limites officielles g1_29dof.urdf d'Unitree) :
- marge de 10° avant les butées du coude et du poignet (lacet, tangage, roulis) dans la cinématique inverse ;
- consigne du lacet du poignet limitée en vitesse (la v1 l'amenait en butée à ~22 rad/s, sa vitesse maximale).
Usage : episode(porte, params, robot_cls=RobotV2).
"""
import numpy as np

from .controle import Robot

MARGE = np.radians(10.0)
V_LACET_POIGNET = 4.0      # rad/s, consigne (limite constructeur 22 rad/s)
DT_CMD = 0.02              # commande 50 Hz


class RobotV2(Robot):
    def __init__(self, m):
        super().__init__(m)
        # indices dans le bras droit : 3 coude, 4 roulis, 5 tangage, 6 lacet du poignet
        for i in (3, 4, 5, 6):
            self.arm_r_lo[i] += MARGE
            self.arm_r_hi[i] -= MARGE

    def set_right_arm(self, q):
        q = np.clip(np.asarray(q, float), self.arm_r_lo, self.arm_r_hi)
        prev = self.arm_tgt[13]
        q[6] = prev + np.clip(q[6] - prev, -V_LACET_POIGNET * DT_CMD, V_LACET_POIGNET * DT_CMD)
        self.arm_tgt[7:] = q
