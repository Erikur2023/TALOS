"""Contrôle du G1 29 ddl avec mains Dex3-1.

- Jambes + taille (15 ddl) : NVIDIA GR00T-WholeBodyControl, politiques ONNX « Balance » (consigne nulle) et « Walk »
  (code Apache-2.0, poids NVIDIA Open Model License ; dépôt cloné hors TALOS dans $TALOS_EXT). Contrôleur découplé :
  les bras ne sont pas dans ses actions, ce qui permet de les commander librement (mesuré par l'agent équilibre :
  0/42 chute bras imposés, seule politique publique qui tient la saisie d'une béquille).
- Bras (14 ddl) : PD articulaire ; le bras droit suit une cible cartésienne (position + orientation du site « palm »)
  par cinématique inverse (moindres carrés amortis) recalculée à 50 Hz.
- Doigts Dex3-1 : PD, consigne d'ouverture continue 0 (ouverte) .. 1 (fermée).
Bras : PD + compensation de gravité (qfrc_bias). Couples limités aux valeurs constructeur du G1 (épaule / coude 25 N.m, poignet tangage / lacet 5 N.m).
Physique 500 Hz, commande 50 Hz. Gravité -9,81, aucune force extérieure appliquée.
"""
from __future__ import annotations

import collections
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def ext_dir():
    for c in (os.environ.get("TALOS_EXT"), os.path.join(REPO, "ext"), os.path.join(REPO, "..", "Hackathon", "ext")):
        if c and os.path.isdir(os.path.join(c, "GR00T-WholeBodyControl")):
            return os.path.abspath(c)
    raise FileNotFoundError("GR00T-WholeBodyControl introuvable : cloner https://github.com/NVlabs/GR00T-WholeBodyControl "
                            "dans un dossier ext/ et définir TALOS_EXT")


def gr00t_dir():
    return os.path.join(ext_dir(), "GR00T-WholeBodyControl", "decoupled_wbc", "sim2mujoco", "resources", "robots", "g1")


JOINTS29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
ARM_TAU = np.array([25, 25, 25, 25, 25, 5, 5] * 2, float)
ARM_KP = np.array([120, 120, 80, 80, 40, 40, 40] * 2, float)
ARM_KD = np.array([3.0, 3.0, 2.0, 2.0, 1.0, 0.8, 0.8] * 2)
ARMS_DOWN = np.array([0.05, 0.15, 0.0, 1.30, 0.0, 0.0, 0.0, 0.05, -0.15, 0.0, 1.30, 0.0, 0.0, 0.0])
RIGHT_FINGERS = ["right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
                 "right_hand_middle_0_joint", "right_hand_middle_1_joint",
                 "right_hand_index_0_joint", "right_hand_index_1_joint"]
RIGHT_CLOSED = np.array([0.0, -0.7, -1.2, 1.25, 1.3, 1.25, 1.3])


def _sess(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def grav_body(quat):
    w, x, y, z = quat
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


_POL = {}


class Robot:
    HIST = 6
    FINGERS = RIGHT_FINGERS      # doigts de la main droite pilotés par `grip` (Dex3-1 par défaut)
    CLOSED = RIGHT_CLOSED

    def __init__(self, m: mujoco.MjModel):
        import yaml
        g = gr00t_dir()
        self.c = yaml.safe_load(open(os.path.join(g, "g1_gear_wbc.yaml")))
        if "bal" not in _POL:
            _POL["bal"] = _sess(os.path.join(g, "policy", "GR00T-WholeBodyControl-Balance.onnx"))
            _POL["walk"] = _sess(os.path.join(g, "policy", "GR00T-WholeBodyControl-Walk.onnx"))
        self.bal, self.walk = _POL["bal"], _POL["walk"]
        self.kp15 = np.array(self.c["kps"], float)
        self.kd15 = np.array(self.c["kds"], float)
        self.q0_15 = np.array(self.c["default_angles"], float)
        self.q0 = np.zeros(29)
        self.q0[:15] = self.q0_15
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS29])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in JOINTS29])
        act_j = [m.actuator_trnid[a, 0] for a in range(m.nu)]
        self.act29 = np.array([act_j.index(m.joint(n).id) for n in JOINTS29])
        hand = [m.joint(i).name for i in range(m.njnt) if "_hand_" in m.joint(i).name]
        self.hq = np.array([m.joint(n).qposadr[0] for n in hand])
        self.hd = np.array([m.joint(n).dofadr[0] for n in hand])
        self.hact = np.array([act_j.index(m.joint(n).id) for n in hand])
        self.rf_idx = np.array([hand.index(n) for n in self.FINGERS])
        m.dof_armature[self.hd] = 0.001
        m.dof_damping[self.hd] = 0.02
        m.dof_armature[self.dadr] = 0.01
        m.dof_damping[self.dadr] = 0.02
        self.gyro = m.sensor("imu-pelvis-angular-velocity").adr[0]
        self.palm = m.site("palm").id
        # IK : 7 ddl du bras droit
        self.arm_r = list(range(22, 29))
        self.arm_r_dof = self.dadr[22:29]
        self.arm_r_q = self.qadr[22:29]
        self.arm_r_lo = np.array([m.jnt_range[m.joint(JOINTS29[i]).id][0] for i in self.arm_r])
        self.arm_r_hi = np.array([m.jnt_range[m.joint(JOINTS29[i]).id][1] for i in self.arm_r])
        self.dk = mujoco.MjData(m)
        self.home_z = 0.79

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = [xy[0], xy[1], self.home_z + 0.02]
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[self.qadr] = self.q0
        d.qpos[self.qadr[15:]] = ARMS_DOWN
        mujoco.mj_forward(m, d)
        self.act = np.zeros(15)
        self.target15 = self.q0_15.copy()
        self.hist = collections.deque([np.zeros(86, np.float32)] * self.HIST, maxlen=self.HIST)
        self.arm_tgt = ARMS_DOWN.copy()
        self.grip = 0.0
        self.cmd = np.zeros(3)

    # ------------------------------------------------------------------ jambes (GR00T)
    def _policy(self, d):
        c = self.c
        o = np.zeros(86, np.float32)
        o[0:3] = self.cmd * np.array(c["cmd_scale"])
        o[3] = c["height_cmd"]
        o[4:7] = c["rpy_cmd"]
        o[7:10] = d.sensordata[self.gyro:self.gyro + 3] * c["ang_vel_scale"]
        o[10:13] = grav_body(d.qpos[3:7])
        o[13:42] = (d.qpos[self.qadr] - self.q0) * c["dof_pos_scale"]
        o[42:71] = d.qvel[self.dadr] * c["dof_vel_scale"]
        o[71:86] = self.act
        self.hist.append(o)
        x = np.concatenate(list(self.hist))[None].astype(np.float32)
        pol = self.bal if np.linalg.norm(self.cmd) <= 0.05 else self.walk
        self.act = pol.run(None, {"input": x})[0][0].astype(float)
        self.target15 = self.act * c["action_scale"] + self.q0_15

    # ------------------------------------------------------------------ bras droit (IK)
    def ik(self, m, d, pos, rot, w_rot=0.35, iters=12, rest=None):
        """Angles du bras droit pour amener le site palm en (pos, rot) ; part de l'état courant."""
        dk = self.dk
        dk.qpos[:] = d.qpos
        q = d.qpos[self.arm_r_q].copy() if rest is None else rest.copy()
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        qe = np.zeros(4)
        qc = np.zeros(4)
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, np.asarray(rot, float).reshape(9))
        for _ in range(iters):
            dk.qpos[self.arm_r_q] = q
            mujoco.mj_kinematics(m, dk)
            mujoco.mj_comPos(m, dk)
            e_p = pos - dk.site_xpos[self.palm]
            mujoco.mju_mat2Quat(qc, dk.site_xmat[self.palm])
            mujoco.mju_negQuat(qe, qc)
            mujoco.mju_mulQuat(qe, qt, qe)
            e_r = np.zeros(3)
            mujoco.mju_quat2Vel(e_r, qe, 1.0)
            mujoco.mj_jacSite(m, dk, jp, jr, self.palm)
            J = np.vstack([jp[:, self.arm_r_dof], w_rot * jr[:, self.arm_r_dof]])
            e = np.concatenate([e_p, w_rot * e_r])
            lam = 0.02
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            # léger rappel vers une posture coude bas (espace nul approché)
            dq += 0.02 * (np.array([0.0, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0]) - q) * 0.1
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.arm_r_lo, self.arm_r_hi)
            if np.linalg.norm(e_p) < 0.002 and np.linalg.norm(e_r) < 0.02:
                break
        return q, float(np.linalg.norm(e_p))

    def set_right_arm(self, q):
        self.arm_tgt[7:] = q

    # ------------------------------------------------------------------ pas de commande 50 Hz
    def step(self, m, d):
        self._policy(d)
        fing = np.zeros(len(self.hq))
        fing[self.rf_idx] = self.grip * self.CLOSED
        for _ in range(10):
            tau_leg = self.kp15 * (self.target15 - d.qpos[self.qadr[:15]]) - self.kd15 * d.qvel[self.dadr[:15]]
            # PD + compensation de gravité / Coriolis (anticipation, comme le contrôleur bras du SDK Unitree)
            tau_arm = ARM_KP * (self.arm_tgt - d.qpos[self.qadr[15:]]) - ARM_KD * d.qvel[self.dadr[15:]]                 + d.qfrc_bias[self.dadr[15:]]
            d.ctrl[self.act29[:15]] = tau_leg
            d.ctrl[self.act29[15:]] = np.clip(tau_arm, -ARM_TAU, ARM_TAU)
            d.ctrl[self.hact] = np.clip(1.0 * (fing - d.qpos[self.hq]) - 0.03 * d.qvel[self.hd], -1.4, 1.4)
            mujoco.mj_step(m, d)

    def fallen(self, d):
        g = grav_body(d.qpos[3:7])
        return bool(d.qpos[2] < 0.5 or g[2] > -0.6)

    def tilt_deg(self, d):
        g = grav_body(d.qpos[3:7])
        return float(np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
