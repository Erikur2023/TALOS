"""Politique de marche G1 12 ddl pre-entrainee (unitree_rl_gym, BSD-3, (c) Unitree Robotics).
Boucle reprise de unitree_rl_gym/deploy/deploy_mujoco/deploy_mujoco.py et configs/g1.yaml (credit : Unitree),
reecrite en classe pour etre appelee par notre boucle de mission. Rien n'est modifie dans la politique."""
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RL_GYM = os.path.join(ROOT, "unitree_rl_gym")
G1_XML = os.path.join(RL_GYM, "resources", "robots", "g1_description", "g1_12dof.xml")
POLICY = os.path.join(RL_GYM, "deploy", "pre_train", "g1", "motion.pt")

# configs/g1.yaml (unitree_rl_gym)
SIM_DT = 0.002
DECIM = 10
KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], np.float32)
KDS = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], np.float32)
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0], np.float32)
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25], np.float32)
NA, NOBS = 12, 47


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


STAND_POSE = np.array(
    [-0.20, 0.02, 0.0, 0.40, -0.20, 0.0, -0.20, -0.02, 0.0, 0.40, -0.20, 0.0], np.float32
)
STAND_KPS = np.array([200, 200, 120, 250, 80, 80, 200, 200, 120, 250, 80, 80], np.float32)
STAND_KDS = np.array([8, 8, 4, 10, 5, 5, 8, 8, 4, 10, 5, 5], np.float32)
TAU_MAX = np.array([88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50], np.float32)


class G1Walker:
    """Applique la politique a 50 Hz et le PD a 500 Hz sur un MjData dont qpos[7:19] = 12 articulations des jambes."""

    def __init__(self, stable_stand=None):
        import torch                      # import paresseux : le reste du paquet (Go2, DDS) n'a pas besoin de torch
        self._torch = torch
        torch.set_num_threads(1)
        self.policy = torch.jit.load(POLICY)
        self.stable_stand = (os.environ.get("TALOS_G1_STAND", "1") == "1") if stable_stand is None else bool(stable_stand)
        self.action = np.zeros(NA, np.float32)
        self.target = DEFAULT.copy()
        self.obs = np.zeros(NOBS, np.float32)
        self.counter = 0
        self.stand_mode = False
        self.recover_until = 0.0
        self.stop_cmd_t = None
        self.stand_enter_t = 0.0
        self.enter_q = DEFAULT.copy()
        self.pitch_int = 0.0
        self.roll_int = 0.0
        self.w_filt = np.zeros(2, np.float64)

    def reset(self, d):
        d.qpos[7:19] = DEFAULT
        self.action[:] = 0
        self.target = DEFAULT.copy()
        self.counter = 0
        self.stand_mode = False
        self.recover_until = 0.0
        self.stop_cmd_t = None
        self.stand_enter_t = 0.0
        self.enter_q = DEFAULT.copy()
        self.pitch_int = 0.0
        self.roll_int = 0.0
        self.w_filt[:] = 0.0

    def _wake_from_stand(self, cooldown_t=0.0):
        """Sort du mode arret stable et prepare la reprise immediate de motion.pt."""
        self.stand_mode = False
        if cooldown_t > 0.0:
            self.recover_until = cooldown_t
        self.action[:] = 0
        self.target = DEFAULT.copy()
        self.counter = (self.counter // DECIM) * DECIM + (DECIM - 1)

    def _walk_step(self, m, d, cmd):
        import mujoco
        d.ctrl[:NA] = (self.target - d.qpos[7:19]) * KPS - d.qvel[6:18] * KDS
        mujoco.mj_step(m, d)
        self.counter += 1
        if self.counter % DECIM == 0:
            o = self.obs
            o[:3] = d.qvel[3:6] * ANG_VEL_SCALE
            o[3:6] = gravity_orientation(d.qpos[3:7])
            o[6:9] = np.asarray(cmd, np.float32) * CMD_SCALE
            o[9:21] = (d.qpos[7:19] - DEFAULT) * DOF_POS_SCALE
            o[21:33] = d.qvel[6:18] * DOF_VEL_SCALE
            o[33:45] = self.action
            ph = (self.counter * SIM_DT) % 0.8 / 0.8
            o[45:47] = np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)
            with self._torch.no_grad():
                self.action = self.policy(self._torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
            self.target = self.action * ACTION_SCALE + DEFAULT

    def _stand_step(self, m, d, t, g, w):
        """Maintien statique PI aux chevilles sans pietinement (avec lissage d'entree)."""
        import mujoco
        alpha = min(1.0, (t - self.stand_enter_t) / 0.25)
        base_q = (1.0 - alpha) * self.enter_q + alpha * STAND_POSE
        self.pitch_int = float(np.clip(self.pitch_int + g[0] * SIM_DT, -0.4, 0.4))
        self.roll_int = float(np.clip(self.roll_int + g[1] * SIM_DT, -0.3, 0.3))
        dp = 2.5 * g[0] + 0.35 * w[1] + 0.6 * self.pitch_int
        dr = -1.5 * g[1] - 0.25 * w[0] - 0.4 * self.roll_int
        tgt = base_q.copy()
        tgt[4] += dp
        tgt[10] += dp
        tgt[5] += dr
        tgt[11] += dr
        d.ctrl[:NA] = np.clip((tgt - d.qpos[7:19]) * STAND_KPS - d.qvel[6:18] * STAND_KDS, -TAU_MAX, TAU_MAX)
        mujoco.mj_step(m, d)
        self.counter += 1
        self.target = tgt

    def step(self, m, d, cmd):
        """Un pas physique (SIM_DT). cmd = [vx, vy, wz] repere corps."""
        if not self.stable_stand:
            return self._walk_step(m, d, cmd)
        t = self.counter * SIM_DT
        w = d.qvel[3:6]
        self.w_filt = 0.85 * self.w_filt + 0.15 * w[:2]
        cmd_mag = float(np.hypot(cmd[0], cmd[1]) + abs(cmd[2]))
        if cmd_mag > 0.02:
            if self.stand_mode:
                self._wake_from_stand()
            self.stop_cmd_t = None
            return self._walk_step(m, d, cmd)

        if self.stop_cmd_t is None:
            self.stop_cmd_t = t
        g = gravity_orientation(d.qpos[3:7])
        w_mag = float(np.hypot(*self.w_filt))

        if self.stand_mode and (abs(g[0]) > 0.14 or abs(g[1]) > 0.11 or w_mag > 1.10):
            self._wake_from_stand(cooldown_t=t + 1.5)
            return self._walk_step(m, d, cmd)

        if (not self.stand_mode) and (t >= self.recover_until) and (t - self.stop_cmd_t >= 0.4):
            q_legs = d.qpos[7:19]
            asym = float(np.max(np.abs(q_legs[:6] - q_legs[6:12])))
            v_lin = float(np.hypot(d.qvel[0], d.qvel[1]))
            if abs(g[0]) < 0.10 and abs(g[1]) < 0.08 and asym < 0.24 and v_lin < 0.22 and w_mag < 0.55:
                self.stand_mode = True
                self.stand_enter_t = t
                self.enter_q = q_legs.copy()
                self.pitch_int = 0.0
                self.roll_int = 0.0

        if self.stand_mode:
            return self._stand_step(m, d, t, g, w)
        return self._walk_step(m, d, cmd)
