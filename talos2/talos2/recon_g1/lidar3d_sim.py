"""LiDAR 3D simulé (Livox MID-360 de la tête du G1) et IMU simulée, pour la localisation sans pose du simulateur.

LiDAR : ``mujoco.mj_multiRay`` depuis un repère fixé au pelvis (le capteur bouge avec le tronc pendant la marche :
roulis, tangage et oscillations sont donc vus par l'odométrie, comme sur le robot réel). Les rayons touchent murs,
mobilier, boîtes de collision et plafond (groupes ``G_VIS``, ``G_COL``, ``G_CEIL``) ; le sol (plan z = 0, groupe 0
partagé avec le robot) est intersecté analytiquement, si bien que le robot lui-même n'est jamais touché.

ASSUMPTION (non vérifié sur fiche technique, à confirmer) :
  - champ MID-360 : 360° horizontal, −7° à +52° vertical, ~200 000 points/s, image à 10 Hz ;
  - motif non répétitif imité par une suite quasi aléatoire (Halton 2-3) décalée à chaque image ; on tire
    ``N_POINTS`` = 6000 rayons par image au lieu de ~20 000 (coût de calcul ; KISS-ICP sous-échantillonne de toute
    façon par voxels) ;
  - capteur monté droit sur la tête, à ``MOUNT_POS`` du pelvis (même ordre de grandeur que la caméra tête) ;
  - bruit de distance gaussien σ = 2 cm, 3 % de retours perdus, portée 0,1 à 40 m ;
  - image instantanée (pas de distorsion de mouvement pendant les 0,1 s du balayage).
IMU : gyroscope et accéléromètre du pelvis (repère corps), bruit blanc + biais constant tiré à la création
(gyro σ = 0,005 rad/s, biais σ = 0,002 rad/s ; accéléro σ = 0,05 m/s², biais σ = 0,05 m/s²) ; ASSUMPTION : ordres de
grandeur d'une IMU MEMS grand public, pas la fiche de l'IMU du G1.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .building import G_CEIL, G_COL, G_VIS

N_POINTS = 6000
ELEV_MIN, ELEV_MAX = np.deg2rad(-7.0), np.deg2rad(52.0)
MOUNT_POS = np.array([0.0, 0.0, 0.47])      # par rapport au pelvis (~1,2 m du sol en marche)
RANGE_MIN, RANGE_MAX = 0.1, 40.0
SIGMA_RANGE = 0.02
DROPOUT = 0.03
GRAVITY = np.array([0.0, 0.0, -9.81])


def _halton(i: np.ndarray, base: int) -> np.ndarray:
    f, r, i = np.ones(len(i)), np.zeros(len(i)), i.astype(np.int64).copy()
    while np.any(i > 0):
        f = f / base
        r = r + f * (i % base)
        i = i // base
    return r


class Lidar3D:
    """Un appel ``scan(m, d)`` = une image : points (N, 3) dans le repère capteur, bruités, robot exclu."""

    def __init__(self, m: mujoco.MjModel, seed: int = 0, n_points: int = N_POINTS, body: str = "pelvis"):
        self.n = n_points
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        self.rng = np.random.default_rng(seed)
        self.frame = 0
        self.gg = np.zeros(6, np.uint8)
        self.gg[[G_VIS, G_COL, G_CEIL]] = 1
        self.gid = np.zeros(n_points, np.int32)
        self.dist = np.zeros(n_points)

    def directions(self) -> np.ndarray:
        """Directions unitaires (repère capteur) de l'image courante : motif quasi aléatoire non répétitif."""
        idx = np.arange(self.frame * self.n, (self.frame + 1) * self.n) + 1
        az = 2 * np.pi * _halton(idx, 2)
        # uniforme sur la portion de sphère : sin(élévation) uniforme
        s = np.sin(ELEV_MIN) + (np.sin(ELEV_MAX) - np.sin(ELEV_MIN)) * _halton(idx, 3)
        c = np.sqrt(1 - s * s)
        return np.c_[c * np.cos(az), c * np.sin(az), s]

    def sensor_pose(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        R = d.xmat[self.body].reshape(3, 3).copy()
        p = d.xpos[self.body] + R @ MOUNT_POS
        return R, p

    def scan(self, m: mujoco.MjModel, d: mujoco.MjData, return_truth: bool = False):
        R, p = self.sensor_pose(d)
        u = self.directions()
        self.frame += 1
        vw = u @ R.T
        mujoco.mj_multiRay(m, d, p, vw.ravel(), self.gg, 1, -1, self.gid, self.dist, None, self.n, RANGE_MAX)
        r = np.where(self.dist < 0, np.inf, self.dist)
        # sol : plan z = 0 (groupe 0, partagé avec le robot, donc traité à part)
        down = vw[:, 2] < -1e-6
        t_floor = np.full(self.n, np.inf)
        t_floor[down] = -p[2] / vw[down, 2]
        r = np.minimum(r, t_floor)
        keep = (r >= RANGE_MIN) & (r <= RANGE_MAX) & (self.rng.random(self.n) >= DROPOUT)
        r_noisy = r[keep] + self.rng.normal(0.0, SIGMA_RANGE, keep.sum())
        pts = u[keep] * r_noisy[:, None]
        if return_truth:
            return pts, (R, p)
        return pts


class IMU:
    """Gyroscope + accéléromètre du pelvis (repère corps). Appeler ``read(d, dt)`` à pas régulier."""

    def __init__(self, m: mujoco.MjModel, seed: int = 0, body: str = "pelvis",
                 gyro_sigma=0.005, gyro_bias=0.002, acc_sigma=0.05, acc_bias=0.05):
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        self.rng = np.random.default_rng(10_000 + seed)
        self.gs, self.as_ = gyro_sigma, acc_sigma
        self.bg = self.rng.normal(0, gyro_bias, 3)
        self.ba = self.rng.normal(0, acc_bias, 3)
        self.v_prev = None
        self.res = np.zeros(6)

    def read(self, m: mujoco.MjModel, d: mujoco.MjData, dt: float):
        R = d.xmat[self.body].reshape(3, 3)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.body, self.res, 0)   # [ang, lin] monde
        w_world, v_world = self.res[:3].copy(), self.res[3:].copy()
        a_world = np.zeros(3) if self.v_prev is None else (v_world - self.v_prev) / dt
        self.v_prev = v_world
        gyro = R.T @ w_world + self.bg + self.rng.normal(0, self.gs, 3)
        acc = R.T @ (a_world - GRAVITY) + self.ba + self.rng.normal(0, self.as_, 3)
        return gyro, acc
