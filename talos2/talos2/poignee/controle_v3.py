"""Version 3 : garde-fous de la v2 étendus au roulis d'épaule, et mesure en continu des marges aux butées et des vitesses
du bras droit (utilisées par entrainement_v3 pour pénaliser les gestes durs). v1 et v2 inchangées."""
import numpy as np

from .controle import JOINTS29, Robot
from .controle_v2 import MARGE, RobotV2


class RobotV3(RobotV2):
    def __init__(self, m):
        super().__init__(m)
        self.arm_r_lo[1] += MARGE          # roulis d'épaule
        self.arm_r_hi[1] -= MARGE
        self.rng7 = np.array([m.jnt_range[m.joint(n).id] for n in JOINTS29[22:29]])
        self.vmax7 = np.array([37, 37, 37, 37, 37, 22, 22], float)   # g1_29dof.urdf (Unitree)
        self.marge_min = np.full(7, 9.0)
        self.vit_frac = np.zeros(7)

    def step(self, m, d):
        Robot.step(self, m, d)
        q = d.qpos[self.qadr[22:29]]
        self.marge_min = np.minimum(self.marge_min, np.minimum(q - self.rng7[:, 0], self.rng7[:, 1] - q))
        self.vit_frac = np.maximum(self.vit_frac, np.abs(d.qvel[self.dadr[22:29]]) / self.vmax7)
