"""Adaptateurs de politiques 29 ddl pour g1_29dof_with_hand.xml (44 articulations, mains Dex3-1 tenues en PD).

Aucune dependance aux anciens modules supprimes de origin/main. Charge :
- politiques publiques tierces (via TALOS_EXT : unitree_rl_mjlab Apache-2.0, GR00T-WBC Apache-2.0/NVIDIA, Holosoma Apache-2.0) ;
- politiques entrainees localement exportees au format .npz (sans pickle).
"""
import collections
import os

import mujoco
import numpy as np

from .models import proj_gravity, yaw_quat

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_EXT = os.path.join(REPO_ROOT, "..", "Hackathon", "ext")
if not os.path.isdir(DEFAULT_EXT):
    DEFAULT_EXT = os.path.join(REPO_ROOT, "..", "ext")
EXT = os.environ.get("TALOS_EXT", DEFAULT_EXT)

MJLAB_DIR = os.path.join(EXT, "unitree_rl_mjlab")
GR00T_DIR = os.path.join(EXT, "GR00T-WholeBodyControl", "decoupled_wbc", "sim2mujoco", "resources", "robots", "g1")
HOLO_ONNX = os.path.join(
    EXT, "holosoma", "src", "holosoma_inference", "holosoma_inference", "models", "loco", "g1_29dof",
    os.environ.get("TALOS_HOLO_ALGO", "fastsac") + "_g1_29dof.onnx",
)

# Ordre canonique des 29 articulations corps (jambes 12 + taille 3 + bras gauche 7 + bras droit 7)
G1_29_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

ARM_POSES = {
    "arms_down": {
        15: 0.05, 16: 0.15, 17: 0.0, 18: 0.20, 19: 0.0, 20: 0.0, 21: 0.0,
        22: 0.05, 23: -0.15, 24: 0.0, 25: 0.20, 26: 0.0, 27: 0.0, 28: 0.0,
    },
    "arms_default": {
        15: 0.35, 16: 0.18, 17: 0.0, 18: 0.87, 19: 0.0, 20: 0.0, 21: 0.0,
        22: 0.35, 23: -0.18, 24: 0.0, 25: 0.87, 26: 0.0, 27: 0.0, 28: 0.0,
    },
    "right_arm_reach": {
        15: 0.05, 16: 0.15, 17: 0.0, 18: 0.20, 19: 0.0, 20: 0.0, 21: 0.0,
        22: -0.75, 23: -0.10, 24: 0.0, 25: 0.35, 26: 0.0, 27: 0.0, 28: 0.0,
    },
    "both_arms_reach": {
        15: -0.75, 16: 0.10, 17: 0.0, 18: 0.35, 19: 0.0, 20: 0.0, 21: 0.0,
        22: -0.75, 23: -0.10, 24: 0.0, 25: 0.35, 26: 0.0, 27: 0.0, 28: 0.0,
    },
}


def available_29h_policies():
    out = []
    if os.path.exists(os.path.join(MJLAB_DIR, "deploy", "robots", "g1", "config", "policy", "velocity", "v0", "exported", "policy.onnx")):
        out.append("unitree_mjlab")
    if os.path.exists(HOLO_ONNX):
        out.append("holo_g1")
    if os.path.exists(os.path.join(GR00T_DIR, "policy", "GR00T-WholeBodyControl-Walk.onnx")):
        out.append("gr00t_wbc")
    return out


def _ort_sess(path):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


class NpPlaygroundMLP:
    """MLP exporte depuis JAX/Brax (policy.npz) : normalisation -> couches denses (swish) -> tanh(moyenne)."""

    def __init__(self, path):
        z = np.load(path)
        self.mean = z["obs_mean"]
        self.std = z["obs_std"]
        self.W = []
        k = 0
        while f"W{k}" in z:
            self.W.append((z[f"W{k}"], z[f"b{k}"]))
            k += 1

    def __call__(self, obs):
        x = (obs - self.mean) / np.maximum(self.std, 1e-6)
        for i, (W, b) in enumerate(self.W):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        na = x.shape[-1] // 2
        return np.tanh(x[..., :na])


class G129HandRunner:
    """Pilote g1_29dof_with_hand.xml a 50 Hz (physique 500 Hz, dt = 0,002 s) avec mains Dex3-1 en PD."""

    def __init__(self, m, policy_key, arm_override=None, fingers="open", npz_path=None):
        import yaml
        self.key = policy_key
        self.arm_override = arm_override
        self.fingers = fingers

        self.qadr = np.array([m.joint(n).qposadr[0] for n in G1_29_JOINTS])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in G1_29_JOINTS])
        act_jnt = np.array([m.actuator(i).trnid[0] for i in range(m.nu)])
        self.j29_act = np.array([int(np.where(act_jnt == m.joint(n).id)[0][0]) for n in G1_29_JOINTS])

        self.hand_names = [m.joint(i).name for i in range(1, m.njnt) if m.joint(i).name not in G1_29_JOINTS and "hand_" in m.joint(i).name]
        self.h_qadr = np.array([m.joint(n).qposadr[0] for n in self.hand_names], dtype=int)
        self.h_dadr = np.array([m.joint(n).dofadr[0] for n in self.hand_names], dtype=int)
        self.h_act = np.array([int(np.where(act_jnt == m.joint(n).id)[0][0]) for n in self.hand_names], dtype=int)

        if len(self.h_dadr):
            m.dof_armature[self.h_dadr] = 0.001
            m.dof_damping[self.h_dadr] = 0.02

        self.gyro_adr = m.sensor("imu-pelvis-angular-velocity").adr[0]
        self.pelvis_id = m.body("pelvis").id

        if policy_key == "unitree_mjlab":
            base = os.path.join(MJLAB_DIR, "deploy", "robots", "g1", "config", "policy", "velocity", "v0")
            c = yaml.safe_load(open(os.path.join(base, "params", "deploy.yaml"), encoding="utf-8"))
            self.pi = _ort_sess(os.path.join(base, "exported", "policy.onnx"))
            self.kp = np.array(c["stiffness"], float)
            self.kd = np.array(c["damping"], float)
            self.q0 = np.array(c["default_joint_pos"], float)
            self.scale = np.array(c["actions"]["JointPositionAction"]["scale"], float)
            self.offset = np.array(c["actions"]["JointPositionAction"]["offset"], float)
            self.tau_max = self.scale * self.kp / 0.25
            self.period = float(c["observations"]["gait_phase"]["params"]["period"])
            m.dof_armature[self.dadr] = self.kp / (2 * np.pi * 10.0) ** 2
            m.dof_damping[self.dadr] = 0.0
            self.home_z = 0.78
        elif policy_key == "holo_g1":
            self.pi = _ort_sess(HOLO_ONNX)
            self.q0 = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], float)
            lk = [40.179238471, 99.098427777, 40.179238471, 99.098427777, 28.501246196, 28.501246196]
            ld = [2.557889765, 6.308801854, 2.557889765, 6.308801854, 1.814445687, 1.814445687]
            self.kp = np.array(lk * 2 + [40.179238471, 28.501246196, 28.501246196] + ([14.250623098] * 5 + [16.778327481] * 2) * 2, float)
            self.kd = np.array(ld * 2 + [2.557889765, 1.814445687, 1.814445687] + ([0.907222843] * 5 + [1.068141502] * 2) * 2, float)
            self.tau_max = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + ([25] * 5 + [5, 5]) * 2, float)
            m.dof_armature[self.dadr] = 0.01
            m.dof_damping[self.dadr] = 0.02
            self.home_z = 0.793
        elif policy_key == "gr00t_wbc":
            c = yaml.safe_load(open(os.path.join(GR00T_DIR, "g1_gear_wbc.yaml"), encoding="utf-8"))
            self.c = c
            self.bal = _ort_sess(os.path.join(GR00T_DIR, "policy", "GR00T-WholeBodyControl-Balance.onnx"))
            self.walk = _ort_sess(os.path.join(GR00T_DIR, "policy", "GR00T-WholeBodyControl-Walk.onnx"))
            self.kp15 = np.array(c["kps"], float)
            self.kd15 = np.array(c["kds"], float)
            self.q0_15 = np.array(c["default_angles"], float)
            self.q0 = np.zeros(29, float)
            self.q0[:15] = self.q0_15
            m.dof_armature[self.dadr] = 0.01
            m.dof_damping[self.dadr] = 0.02
            self.home_z = 0.79
        elif policy_key == "np_g1":
            if not npz_path or not os.path.exists(npz_path):
                raise FileNotFoundError(f"Politique .npz introuvable: {npz_path}")
            self.pi = NpPlaygroundMLP(npz_path)
            self.q0 = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0.073] + [0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], float)
            self.kp = np.array([75, 75, 75, 75, 20, 2] * 2 + [75, 75, 75] + ([75, 75, 75, 75, 2, 2, 2]) * 2, float)
            self.kd = np.array([2, 2, 2, 2, 1, 0.2] * 2 + [2, 2, 2] + ([2, 2, 2, 2, 0.2, 0.2, 0.2]) * 2, float)
            self.tau_max = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + ([25] * 5 + [5, 5]) * 2, float)
            arm_pg = np.array([0.01017752, 0.025101925, 0.01017752, 0.025101925, 0.00721945, 0.00721945] * 2
                              + [0.01017752, 0.00721945, 0.00721945]
                              + ([0.003609725] * 5 + [0.00425] * 2) * 2)
            m.dof_armature[self.dadr] = arm_pg
            m.dof_damping[self.dadr] = 0.0
            self.home_z = 0.78
        else:
            raise ValueError(f"Politique inconnue: {policy_key}")

        self._finger_target = self._make_finger_target(fingers)
        self.t = 0.0
        self.act = np.zeros(15 if policy_key == "gr00t_wbc" else 29, float)
        self.target = self.q0_15.copy() if policy_key == "gr00t_wbc" else self.q0.copy()
        self.phase = np.array([0.0, np.pi], float)
        self.standing = False
        self.hist = collections.deque([np.zeros(86, np.float32)] * 6, maxlen=6)

    def _make_finger_target(self, mode):
        tgt = np.zeros(len(self.hand_names), float)
        if mode == "closed":
            for i, n in enumerate(self.hand_names):
                if "thumb_1" in n:
                    tgt[i] = 0.6 if "left" in n else -0.6
                elif "thumb_2" in n:
                    tgt[i] = 1.1 if "left" in n else -1.1
                elif "middle" in n or "index" in n:
                    tgt[i] = -1.1 if "left" in n else 1.1
        return tgt

    def set_fingers(self, mode):
        self.fingers = mode
        self._finger_target = self._make_finger_target(mode)

    def reset(self, d, yaw=0.0):
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.xfrc_applied[:] = 0
        d.qpos[:3] = [0.0, 0.0, self.home_z + 0.02]
        d.qpos[3:7] = yaw_quat(yaw)
        d.qpos[self.qadr] = self.q0
        self.t = 0.0
        self.act[:] = 0.0
        self.target = self.q0_15.copy() if self.key == "gr00t_wbc" else self.q0.copy()
        self.phase = np.array([0.0, np.pi], float)
        self.standing = False
        self.hist = collections.deque([np.zeros(86, np.float32)] * 6, maxlen=6)

    def control_step(self, m, d, cmd, custom_arm_targets=None):
        cmd = np.asarray(cmd, float)
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3]
        grav = proj_gravity(d.qpos[3:7])

        if self.key == "unitree_mjlab":
            self.t += 0.02
            ph = (self.t % self.period) / self.period
            phase = np.zeros(2) if np.linalg.norm(cmd) < 0.1 else np.array([np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)])
            obs = np.concatenate([gyro, grav, cmd, phase, d.qpos[self.qadr] - self.q0, d.qvel[self.dadr], self.act]).astype(np.float32)[None]
            self.act = self.pi.run(None, {"obs": obs})[0][0].astype(float)
            self.target = self.offset + self.scale * self.act
        elif self.key == "holo_g1":
            vx, vy, wz = map(float, cmd)
            self.phase = np.fmod(self.phase + 2 * np.pi * 0.02 + np.pi, 2 * np.pi) - np.pi
            if np.hypot(vx, vy) < 0.01 and abs(wz) < 0.01:
                self.phase[:] = np.pi
                self.standing = True
            elif self.standing:
                self.phase = np.array([0.0, np.pi])
                self.standing = False
            obs = np.concatenate([
                self.act, gyro * 0.25, [wz], [vx, vy], np.cos(self.phase),
                d.qpos[self.qadr] - self.q0, d.qvel[self.dadr] * 0.05, grav, np.sin(self.phase),
            ])
            obs = np.clip(obs, -100, 100).astype(np.float32)[None]
            self.act = np.clip(self.pi.run(None, {"actor_obs": obs})[0][0], -100, 100).astype(float)
            self.target = self.q0 + 0.25 * self.act
        elif self.key == "gr00t_wbc":
            c = self.c
            o = np.zeros(86, np.float32)
            o[0:3] = cmd * np.array(c["cmd_scale"])
            o[3] = c["height_cmd"]
            o[4:7] = c["rpy_cmd"]
            o[7:10] = gyro * c["ang_vel_scale"]
            o[10:13] = grav
            o[13:42] = (d.qpos[self.qadr] - self.q0) * c["dof_pos_scale"]
            o[42:71] = d.qvel[self.dadr] * c["dof_vel_scale"]
            o[71:86] = self.act
            self.hist.append(o)
            x = np.concatenate(list(self.hist))[None].astype(np.float32)
            pol = self.bal if np.linalg.norm(cmd) <= 0.05 else self.walk
            self.act = pol.run(None, {"input": x})[0][0].astype(float)
            self.target = self.act * c["action_scale"] + self.q0_15
        elif self.key == "np_g1":
            R = d.xmat[self.pelvis_id].reshape(3, 3)
            linvel = R.T @ d.qvel[0:3]
            if np.linalg.norm(cmd) <= 0.01:
                self.phase[:] = np.pi
            else:
                self.phase = np.fmod(self.phase + 2 * np.pi * 0.02 * 1.35 + np.pi, 2 * np.pi) - np.pi
            obs = np.concatenate([
                linvel, gyro, grav, cmd, d.qpos[self.qadr] - self.q0, d.qvel[self.dadr],
                self.act, np.cos(self.phase), np.sin(self.phase),
            ])
            self.act = self.pi(obs)
            self.target = self.q0 + 0.5 * self.act

        arm_dict = {}
        if self.arm_override and self.arm_override in ARM_POSES:
            arm_dict.update(ARM_POSES[self.arm_override])
        if custom_arm_targets:
            arm_dict.update(custom_arm_targets)

        for _ in range(10):
            if self.key == "gr00t_wbc":
                tau_low = self.kp15 * (self.target - d.qpos[self.qadr[:15]]) - self.kd15 * d.qvel[self.dadr[:15]]
                arm_tgt = np.zeros(14, float)
                for idx, val in arm_dict.items():
                    arm_tgt[idx - 15] = val
                tau_arm = 100.0 * (arm_tgt - d.qpos[self.qadr[15:]]) - 1.5 * d.qvel[self.dadr[15:]]
                d.ctrl[self.j29_act[:15]] = tau_low
                d.ctrl[self.j29_act[15:]] = tau_arm
            else:
                tgt = self.target.copy()
                kp = self.kp.copy()
                kd = self.kd.copy()
                tmax = self.tau_max.copy()
                for idx, val in arm_dict.items():
                    tgt[idx] = val
                    kp[idx] = 60.0
                    kd[idx] = 1.5
                    tmax[idx] = 25.0
                d.ctrl[self.j29_act] = np.clip(kp * (tgt - d.qpos[self.qadr]) - kd * d.qvel[self.dadr], -tmax, tmax)
            if len(self.h_act):
                d.ctrl[self.h_act] = np.clip(0.8 * (self._finger_target - d.qpos[self.h_qadr]) - 0.03 * d.qvel[self.h_dadr], -1.4, 1.4)
            mujoco.mj_step(m, d)
